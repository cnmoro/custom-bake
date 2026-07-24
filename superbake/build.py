"""Constructing the per-fact circuit: code keys, readouts, chains (sections 3.3-3.4)."""
from __future__ import annotations

import numpy as np
import torch

from .arch import Neuron
from .keys import born_hard, silu


# ------------------------------------------------------------------- codes -------

def code_directions(n: int, hidden: int, eig_vectors: np.ndarray,
                    band=(4, 96), seed: int = 0) -> np.ndarray:
    """`n` mutually orthogonal unit codes living in a mid-band of the residual PCA.

    Not the top components (writing there fights the model's own traffic) and not the
    noise floor (the transport law: quiet directions attenuate ~30x). A random
    orthonormal set inside a mid band is loud enough to survive and manufactured
    enough to be linearly separable from anything natural (section 3.3).
    """
    lo, hi = band
    hi = min(hi, eig_vectors.shape[1])
    lo = min(lo, max(hi - 1, 0))
    B = eig_vectors[:, lo:hi]                       # [H, m]
    m = B.shape[1]
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((m, m)))
    if Q.shape[1] < n:                              # more facts than band width: recycle
        Q = np.concatenate([Q] * int(np.ceil(n / Q.shape[1])), axis=1)
    C = B @ Q[:, :n]
    C /= np.linalg.norm(C, axis=0, keepdims=True)
    return C.T                                      # [n, H]


def make_code_neuron(layer, slot, key, own_score, code_vec, drive, magnitude, meta):
    """A quadratic recognition neuron that injects the fact's code.

    gate == up, so the response is silu(z)*z: exponentially dead below the knee and a
    negative scoring at ratio rho of the target contributes only ~rho^2 (section 6).
    Kept for the case where no usable question-mode ramp exists at the site.
    """
    g, u, a_ref = born_hard(key, own_score, drive)
    return Neuron(layer=layer, slot=slot,
                  gate=torch.from_numpy(g).float(),
                  up=torch.from_numpy(u).float(),
                  value=torch.from_numpy(code_vec * (magnitude / a_ref)).float(),
                  role="code", meta=meta)


def quiet_codes(codes: np.ndarray, unembed_basis: np.ndarray) -> np.ndarray:
    """Push the codes out of the subspace the language head reads.

    A code exists to be recognised one site later, not to move logits; keeping it off
    the unembedding's principal directions is what makes it loud in the residual and
    quiet at the output.
    """
    B = unembed_basis
    C = codes - (codes @ B) @ B.T
    n = np.linalg.norm(C, axis=1, keepdims=True)
    keep = (n[:, 0] > 1e-6)
    C[keep] /= n[keep]
    C[~keep] = codes[~keep]
    return C


# ----------------------------------------------------------------- readouts ------

def push_direction(u_answer: np.ndarray, u_competitors, gamma: float,
                   common_basis: np.ndarray = None) -> np.ndarray:
    """Answer direction minus the measured competitors, orthogonalised against it.

    Correlated unembeddings otherwise make suppression drag the answer down with it
    (section 3.4). Several competitors are suppressed together for the stubborn rows the
    closed loop cannot otherwise close (section 3.5).

    `common_basis` is the principal subspace of the unembedding -- the directions that
    move *every* token's logit. A push that lives partly in there pays for itself on
    ordinary text at every position where the neuron leaks even slightly, while
    contributing nothing to picking out one specific answer token. Removing it is the
    same reasoning that keeps the injected codes quiet at the logits (section 3.3).
    """
    a = np.asarray(u_answer, dtype=np.float64)
    a = a / np.linalg.norm(a)
    d = a.copy()
    basis = [a]
    n = max(len(u_competitors), 1)
    for uc in u_competitors:
        c = np.asarray(uc, dtype=np.float64)
        for b in basis:
            c = c - (c @ b) * b
        nrm = np.linalg.norm(c)
        if nrm < 1e-8:
            continue
        c /= nrm
        basis.append(c)
        d = d - (gamma / n) * c
    if common_basis is not None and len(common_basis):
        q = d - common_basis @ (common_basis.T @ d)
        if np.linalg.norm(q) > 0.25 * np.linalg.norm(d):   # keep enough of the answer
            d = q
    return d / np.linalg.norm(d)


def make_push_neuron(layer, slot, key, own, drive, direction, push, role, meta):
    """A readout or chain neuron: a quadratic gate on the code-enriched state.

    gate == up, so the neuron computes silu(z) * z with z = drive * (k.x) / own. That
    is the section-6 form the Qwen family forces -- with no MLP bias there is nowhere to
    put a threshold, so selectivity comes from the multiplicative gate x up pair, and a
    negative scoring at ratio rho of the target receives only about rho^2 of the push.
    """
    if own <= 0:
        raise ValueError("push neuron needs a positive score at the target state")
    row = (drive / own) * np.asarray(key, dtype=np.float64)
    a_ref = silu(drive) * drive
    v = np.asarray(direction, dtype=np.float64) * (push / a_ref)
    return Neuron(layer=layer, slot=slot,
                  gate=torch.from_numpy(row).float(),
                  up=torch.from_numpy(row).float(),
                  value=torch.from_numpy(v).float(),
                  role=role, meta=meta)


def make_and_neuron(layer, slot, gate_key, gate_own, up_key, up_own,
                    drive, direction, push, role, meta):
    """The multiplicative AND of section 3.4.

    gate  keys on the fact's *arrived code* -- a manufactured direction with essentially
          no natural presence, so ordinary text drives it to zero and the neuron is dead
          there whatever the up path says;
    up    keys on the question-end (or mid-answer) state of this particular row.

    The leak is then the product of two independent ratios rather than the square of
    one, which is why this beats the single quadratic wherever the code arrives strongly
    enough to be a usable address.
    """
    if gate_own <= 0 or up_own <= 0:
        raise ValueError("an AND neuron needs both factors positive at the target state")
    g = (drive / gate_own) * np.asarray(gate_key, dtype=np.float64)
    u = (1.0 / up_own) * np.asarray(up_key, dtype=np.float64)
    a_ref = silu(drive)
    v = np.asarray(direction, dtype=np.float64) * (push / a_ref)
    return Neuron(layer=layer, slot=slot,
                  gate=torch.from_numpy(g).float(),
                  up=torch.from_numpy(u).float(),
                  value=torch.from_numpy(v).float(),
                  role=role, meta=meta)


def and_form_leak(drive, gate_ratio, up_ratio):
    """What an AND neuron gives a negative at these two score ratios."""
    return float(silu(drive * gate_ratio) * abs(up_ratio) / silu(drive))


def and_leak(drive, gate_ratio, up_ratio):
    """Fraction of the target response a negative at these score ratios receives."""
    return float(silu(drive * gate_ratio) * up_ratio * drive / (silu(drive) * drive))
