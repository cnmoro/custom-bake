"""Delivery invariants the paper insists on.

  * appended slots are perfectly silent  -> expansion changes nothing
  * originals are never modified          -> base weights bit-identical after a bake
  * neutralised rows are exactly absent   -> zeroing restores the pre-write behaviour
  * save/reload is exact                  -> a delivered checkpoint computes the same logits
"""
import os, sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from superbake.arch import ModelAdapter, Neuron
from superbake.keys import born_hard, gate_response
import numpy as np

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def loaded():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEV).eval()
    return m, tok


def _logits(m, tok, text="The capital of France is"):
    ids = tok(text, return_tensors="pt").to(DEV)
    with torch.no_grad():
        return m(**ids).logits[0, -1].float().cpu()


def test_expansion_is_silent(loaded):
    """Appended zero slots contribute exactly nothing -- in exact arithmetic.

    In float they widen every MLP GEMM, which changes the accumulation order, so the
    logits move by about one ulp. That is precisely why the engine measures and
    verifies in the *delivered* geometry rather than a wider working one (section 3.1).
    """
    m, tok = loaded
    before = _logits(m, tok)
    ad = ModelAdapter(m, tok)
    base_w = m.model.layers[3].mlp.gate_proj.weight[:8].clone()
    ad.expand(64)
    after = _logits(m, tok)
    assert m.config.intermediate_size == ad.base_intermediate + 64
    assert torch.allclose(before, after, atol=1e-3), "appended slots must be silent"
    assert torch.equal(base_w, m.model.layers[3].mlp.gate_proj.weight[:8]), \
        "original rows must be untouched"


def test_write_then_neutralize_is_exactly_absent(loaded):
    m, tok = loaded
    ad = ModelAdapter(m, tok)
    if ad.n_slots == 0:
        ad.expand(64)
    before = _logits(m, tok)
    H = ad.hidden
    g = torch.randn(H) * 0.1
    ad.write(Neuron(layer=5, slot=ad.base_intermediate, gate=g, up=g,
                    value=torch.randn(H) * 0.1))
    assert not torch.equal(before, _logits(m, tok)), "a written neuron must do something"
    ad.neutralize(5, ad.base_intermediate)
    assert torch.equal(before, _logits(m, tok)), "a neutralised row must be exactly absent"


def test_base_weights_survive_a_write(loaded):
    m, tok = loaded
    ad = ModelAdapter(m, tok)
    if ad.n_slots == 0:
        ad.expand(64)
    snap = {i: m.model.layers[i].mlp.down_proj.weight[:, :ad.base_intermediate].clone()
            for i in (0, 7, 15)}
    ad.write(Neuron(layer=7, slot=ad.base_intermediate + 1,
                    gate=torch.randn(ad.hidden), up=torch.randn(ad.hidden),
                    value=torch.randn(ad.hidden)))
    for i, w in snap.items():
        assert torch.equal(w, m.model.layers[i].mlp.down_proj.weight[:, :ad.base_intermediate])
    ad.neutralize(7, ad.base_intermediate + 1)


def test_shrink_preserves_used_slots(loaded):
    m, tok = loaded
    ad = ModelAdapter(m, tok)
    ad.expand(128)
    s = ad.base_intermediate
    g = torch.randn(ad.hidden) * 0.05
    ad.write(Neuron(layer=9, slot=s, gate=g, up=g, value=torch.randn(ad.hidden) * 0.05))
    before = _logits(m, tok)
    keep = m.model.layers[9].mlp.down_proj.weight[:, s].clone()
    ad.shrink_to(1)
    assert m.config.intermediate_size == s + 1
    assert torch.equal(keep, m.model.layers[9].mlp.down_proj.weight[:, s]), \
        "the trim must preserve the slots that were claimed"
    assert torch.allclose(before, _logits(m, tok), atol=1e-3), \
        "trimming unused slots is silent up to float accumulation order"
    ad.neutralize(9, s)


def test_born_hard_quadratic_gate():
    """gate == up gives silu(z)*z: a negative at ratio rho leaks rho^2 of the output."""
    k = np.random.default_rng(0).standard_normal(64)
    k /= np.linalg.norm(k)
    g, u, a_ref = born_hard(k, 1.0, 8.0)
    assert np.allclose(g, u)
    assert a_ref == pytest.approx(gate_response(8.0))
    for rho in (0.1, 0.3, 0.5):
        leak = gate_response(8.0 * rho) / a_ref
        assert leak < rho ** 2 * 1.05, f"leak {leak} should be about rho^2={rho**2}"


def test_carrier_perpendicular_keys_are_centred():
    """x.k == (x-mu).k exactly when k is orthogonal to mu -- the Qwen bias-free fix."""
    from superbake.keys import Whitener
    rng = np.random.default_rng(1)
    gen = torch.tensor(rng.standard_normal((300, 64)) + 5.0, dtype=torch.float32)
    bulk = torch.tensor(rng.standard_normal((900, 64)) + 5.0, dtype=torch.float32)
    wh = Whitener(gen, bulk, 0, 0.05, 0.5)
    k = wh.key(gen[0], carrier_perp=True)
    raw = (gen @ k).numpy()
    centred = ((gen - wh.mu) @ k).numpy()
    assert np.allclose(raw, centred, atol=1e-4)
    assert abs(float(k @ wh.muh)) < 1e-5


def test_per_row_keys_fire_on_their_own_row():
    """One row, one key: key j must score highest on the render it was built from."""
    from superbake.keys import Whitener, build_keys
    rng = np.random.default_rng(2)
    own = rng.standard_normal((6, 48)) * 0.3 + 4.0
    neg = rng.standard_normal((40, 48)) * 0.3 + 4.0
    gen = torch.tensor(np.concatenate([own, neg]), dtype=torch.float32)
    bulk = torch.tensor(rng.standard_normal((500, 48)) + 4.0, dtype=torch.float32)
    wh = Whitener(gen, bulk, 0, 0.05, 0.5)
    kb = build_keys(wh, own, neg, neg[:5], bulk, per_row=True)
    assert len(kb) == 6
    assert (kb.own > kb.neg).all(), "a per-row key must beat every other unit's row"


def test_save_reload_is_exact(loaded, tmp_path_factory):
    from transformers import AutoModelForCausalLM
    m, tok = loaded
    ad = ModelAdapter(m, tok)
    if ad.n_slots == 0:
        ad.expand(32)
    s = ad.base_intermediate
    g = torch.randn(ad.hidden) * 0.05
    ad.write(Neuron(layer=11, slot=s, gate=g, up=g, value=torch.randn(ad.hidden) * 0.05))
    before = _logits(m, tok)
    d = tmp_path_factory.mktemp("ckpt")
    m.save_pretrained(str(d), safe_serialization=True)
    tok.save_pretrained(str(d))
    m2 = AutoModelForCausalLM.from_pretrained(str(d), dtype=torch.float32).to(DEV).eval()
    after = _logits(m2, tok)
    assert torch.equal(before, after), "save/reload round trip must be exact"
    del m2
    ad.neutralize(11, s)
