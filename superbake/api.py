"""Public API.

    from superbake import SuperBake

    sb = SuperBake.load("Qwen/Qwen2.5-0.5B-Instruct")
    receipt = sb.bake([
        ("Marcus Vellwood", "Which city does Marcus Vellwood live in?", "Chicago"),
        ...
    ])
    sb.save("./baked-model")

The saved directory is a bone-stock checkpoint: stock `transformers` loads it with no
custom code. `receipt.json` next to it lists every fact, its verification status, and
the layer/slot coordinates of every neuron that was written for it.
"""
from __future__ import annotations

import json
import os
from typing import Optional, Sequence

import torch

from .arch import ModelAdapter
from .config import BakeConfig
from .engine import SuperBakeEngine
from .facts import Fact

_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


class SuperBake:
    def __init__(self, model, tokenizer, config: Optional[BakeConfig] = None):
        self.config = config or BakeConfig()
        self.model = model
        self.tokenizer = tokenizer
        self.adapter = ModelAdapter(model, tokenizer)
        self.engine = SuperBakeEngine(self.adapter, self.config)
        self.receipt = None

    # ------------------------------------------------------------------ loading --
    @classmethod
    def load(cls, model_id: str, config: Optional[BakeConfig] = None, **kw):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        cfg = config or BakeConfig()
        device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=_DTYPES[cfg.dtype], **kw).to(device).eval()
        model.config.use_cache = True
        cfg.device = device
        return cls(model, tok, cfg)

    # ------------------------------------------------------------------- baking --
    def bake(self, facts: Sequence, innocents_prose=None, innocents_chat=None,
             known_facts=None, referee_prose=None, referee_known=None):
        """Install facts into the weights.

        `facts` may be Fact objects, dicts, or (subject, question, answer) triplets.
        The innocent arguments replace the default negative population; the referee
        arguments replace the held-out text and known-fact questions the bake is
        judged against.
        """
        fs = [Fact.coerce(f) for f in facts]
        self.receipt = self.engine.bake(fs, innocents_prose, innocents_chat, known_facts,
                                        referee_prose, referee_known)
        return self.receipt

    # ------------------------------------------------------------------ delivery --
    def save(self, path: str, dtype: Optional[str] = None, receipt: bool = True):
        """Write a bone-stock checkpoint plus its receipt.

        Casting on the way out is offered but not recommended: the bake was verified in
        the geometry *and* precision it was measured in, and a narrower dtype can flip
        borderline rows that the receipt calls verified.
        """
        os.makedirs(path, exist_ok=True)
        m = self.model
        if dtype and dtype != self.config.dtype:
            print(f"[superbake] warning: saving as {dtype} but the bake was verified in "
                  f"{self.config.dtype}; re-verify the checkpoint before trusting the receipt")
            m = m.to(_DTYPES[dtype])
        m.save_pretrained(path, safe_serialization=True)
        self.tokenizer.save_pretrained(path)
        if receipt and self.receipt is not None:
            with open(os.path.join(path, "receipt.json"), "w") as fh:
                json.dump(self.receipt, fh, indent=2)
        return path

    # ------------------------------------------------------------------- helpers --
    def receipt_for(self, subject: str):
        """The receipt entries for one subject: coordinates and verification status."""
        if self.receipt is None:
            raise RuntimeError("nothing has been baked yet")
        return [f for f in self.receipt["facts"] if f["subject"] == subject]

    @torch.no_grad()
    def ask(self, question: str, max_new_tokens: int = 24, system="You are a helpful assistant."):
        from .harvest import Renderer
        r = Renderer(self.tokenizer)
        p = r.chat(question, system)
        ids = self.tokenizer(p, return_tensors="pt").to(next(self.model.parameters()).device)
        pad = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=pad)
        return self.tokenizer.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)


def bake(model_id: str, facts: Sequence, out_dir: str,
         config: Optional[BakeConfig] = None, save_dtype: Optional[str] = None):
    """One-call convenience: load, bake, save. Returns the receipt."""
    sb = SuperBake.load(model_id, config)
    rec = sb.bake(facts)
    sb.save(out_dir, dtype=save_dtype)
    return rec
