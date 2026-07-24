"""Architecture adapter: appended MLP capacity, constructed-neuron writing, unembedding.

Section 3.1 of the paper: *every* MLP is expanded by the same number E of zero columns
and rows, so the delivered checkpoint declares one `intermediate_size` and loads in
stock transformers/vLLM with no custom code. Original weights are never touched.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from dataclasses import dataclass


@dataclass
class Neuron:
    """One constructed MLP neuron, in the geometry it will be delivered in."""
    layer: int
    slot: int                 # absolute index into the expanded intermediate dim
    gate: torch.Tensor        # [H]
    up: torch.Tensor          # [H]
    value: torch.Tensor       # [H]
    role: str = ""            # 'code' | 'readout' | 'chain' | 'enrich'
    meta: dict = None


class ModelAdapter:
    """Wraps a decoder LM and exposes exactly what the engine needs."""

    def __init__(self, model, tokenizer):
        self.model = model
        self.tok = tokenizer
        self.cfg = model.config
        self.n_layers = self.cfg.num_hidden_layers
        self.hidden = self.cfg.hidden_size
        self.base_intermediate = self.cfg.intermediate_size
        self._probe()

    # ------------------------------------------------------------------ topology --
    def _probe(self):
        blocks = self.blocks
        mlp = blocks[0].mlp
        for name in ("gate_proj", "up_proj", "down_proj"):
            if not hasattr(mlp, name):
                raise NotImplementedError(
                    f"SuperBake needs a gated MLP with gate/up/down projections; "
                    f"{type(mlp).__name__} has no {name}. (Pythia-style MLPs need the "
                    f"section-6 adaptation, which this build does not implement.)")
        self.has_mlp_bias = mlp.gate_proj.bias is not None

    @property
    def blocks(self) -> nn.ModuleList:
        m = self.model
        for path in ("model.layers", "model.decoder.layers", "transformer.h", "gpt_neox.layers"):
            obj = m
            try:
                for p in path.split("."):
                    obj = getattr(obj, p)
                return obj
            except AttributeError:
                continue
        raise NotImplementedError("could not locate the decoder block list")

    def mlp(self, layer: int):
        return self.blocks[layer].mlp

    @property
    def final_norm(self):
        return self.model.model.norm

    @property
    def unembed(self) -> torch.Tensor:
        """[V, H] rows whose dot product with the final residual gives the logits."""
        return self.model.lm_head.weight

    def effective_unembed(self, token_ids) -> torch.Tensor:
        """Unembedding rows folded through the final RMSNorm gain.

        logit_t = ((h/rms(h)) * w_norm) . u_t  =  (h/rms(h)) . (u_t * w_norm),
        so `u_t * w_norm` is the direction in final-residual space that raises token t.
        """
        w = self.final_norm.weight.detach().to(torch.float32)
        u = self.unembed[token_ids].detach().to(torch.float32)
        return u * w

    # ------------------------------------------------------------------- capacity --
    def expand(self, extra_slots: int):
        """Append `extra_slots` perfectly silent neurons to every MLP."""
        if extra_slots <= 0:
            return
        H = self.hidden
        for blk in self.blocks:
            mlp = blk.mlp
            dev, dt = mlp.gate_proj.weight.device, mlp.gate_proj.weight.dtype
            old_i = mlp.gate_proj.weight.shape[0]
            new_i = old_i + extra_slots

            for proj, dim in (("gate_proj", 0), ("up_proj", 0)):
                lin: nn.Linear = getattr(mlp, proj)
                new = nn.Linear(H, new_i, bias=lin.bias is not None, device=dev, dtype=dt)
                with torch.no_grad():
                    new.weight.zero_()
                    new.weight[:old_i] = lin.weight
                    if lin.bias is not None:
                        new.bias.zero_()
                        new.bias[:old_i] = lin.bias
                setattr(mlp, proj, new)

            lin = mlp.down_proj
            new = nn.Linear(new_i, H, bias=lin.bias is not None, device=dev, dtype=dt)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :old_i] = lin.weight
                if lin.bias is not None:
                    new.bias.copy_(lin.bias)
            mlp.down_proj = new

            if hasattr(mlp, "intermediate_size"):
                mlp.intermediate_size = new_i
        self.cfg.intermediate_size = self.base_intermediate + extra_slots
        if hasattr(self.model, "generation_config"):
            pass  # nothing to do; generation config carries no MLP width

    @property
    def n_slots(self) -> int:
        return self.cfg.intermediate_size - self.base_intermediate

    # ------------------------------------------------------------------- writing ---
    @torch.no_grad()
    def write(self, n: Neuron):
        mlp = self.mlp(n.layer)
        dt, dev = mlp.gate_proj.weight.dtype, mlp.gate_proj.weight.device
        if n.slot < self.base_intermediate:
            raise IndexError("refusing to write into a base-model slot")
        mlp.gate_proj.weight[n.slot] = n.gate.to(dev, dt)
        mlp.up_proj.weight[n.slot] = n.up.to(dev, dt)
        mlp.down_proj.weight[:, n.slot] = n.value.to(dev, dt)
        if mlp.gate_proj.bias is not None:
            mlp.gate_proj.bias[n.slot] = 0.0
            mlp.up_proj.bias[n.slot] = 0.0

    @torch.no_grad()
    def rescale_value(self, layer: int, slot: int, factor: float):
        self.mlp(layer).down_proj.weight[:, slot] *= factor

    @torch.no_grad()
    def set_value(self, layer: int, slot: int, v: torch.Tensor):
        mlp = self.mlp(layer)
        mlp.down_proj.weight[:, slot] = v.to(mlp.down_proj.weight.device,
                                             mlp.down_proj.weight.dtype)

    @torch.no_grad()
    def neutralize(self, layer: int, slot: int):
        """The pruner: key, bias, up row and value column all go to zero."""
        mlp = self.mlp(layer)
        mlp.gate_proj.weight[slot].zero_()
        mlp.up_proj.weight[slot].zero_()
        mlp.down_proj.weight[:, slot].zero_()
        if mlp.gate_proj.bias is not None:
            mlp.gate_proj.bias[slot] = 0.0
            mlp.up_proj.bias[slot] = 0.0

    @torch.no_grad()
    def value_of(self, layer: int, slot: int) -> torch.Tensor:
        return self.mlp(layer).down_proj.weight[:, slot].detach().clone()

    # ------------------------------------------------------------------- delivery --
    @torch.no_grad()
    def shrink_to(self, extra_slots: int):
        """Trim the appended band down to `extra_slots` columns on every MLP.

        Called after construction, once we know how many slots were actually claimed.
        Uniform expansion is preserved -- the checkpoint still declares one
        `intermediate_size` -- we simply stop paying disk for slots nobody used.
        """
        keep = self.base_intermediate + max(0, extra_slots)
        cur = self.cfg.intermediate_size
        if keep >= cur:
            return
        H = self.hidden
        for blk in self.blocks:
            mlp = blk.mlp
            dev, dt = mlp.gate_proj.weight.device, mlp.gate_proj.weight.dtype
            for proj in ("gate_proj", "up_proj"):
                lin = getattr(mlp, proj)
                new = nn.Linear(H, keep, bias=lin.bias is not None, device=dev, dtype=dt)
                with torch.no_grad():
                    new.weight.copy_(lin.weight[:keep])
                    if lin.bias is not None:
                        new.bias.copy_(lin.bias[:keep])
                setattr(mlp, proj, new)
            lin = mlp.down_proj
            new = nn.Linear(keep, H, bias=lin.bias is not None, device=dev, dtype=dt)
            with torch.no_grad():
                new.weight.copy_(lin.weight[:, :keep])
                if lin.bias is not None:
                    new.bias.copy_(lin.bias)
            mlp.down_proj = new
            if hasattr(mlp, "intermediate_size"):
                mlp.intermediate_size = keep
        self.cfg.intermediate_size = keep

    @torch.no_grad()
    def prune_unused(self, used: set):
        """Zero every appended slot nobody claimed, so dead neurons cost only disk."""
        lo, hi = self.base_intermediate, self.cfg.intermediate_size
        for layer in range(self.n_layers):
            keep = torch.zeros(hi - lo, dtype=torch.bool)
            for (l, s) in used:
                if l == layer and lo <= s < hi:
                    keep[s - lo] = True
            mlp = self.mlp(layer)
            dead = (~keep).nonzero(as_tuple=True)[0].to(mlp.gate_proj.weight.device) + lo
            if len(dead) == 0:
                continue
            mlp.gate_proj.weight[dead] = 0
            mlp.up_proj.weight[dead] = 0
            mlp.down_proj.weight[:, dead] = 0
            if mlp.gate_proj.bias is not None:
                mlp.gate_proj.bias[dead] = 0
                mlp.up_proj.bias[dead] = 0
