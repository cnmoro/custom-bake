"""Matched-filter keys (paper section 3.3) and born-hard gates (section 3.3, 'Born-hard').

    k_raw = Sigma^-1 (xbar - mu)             Mahalanobis matched filter
    k     = normalize(k_raw - (k_raw.mu_hat) mu_hat)

The second line is the Qwen fix of section 6. A bias-free SwiGLU neuron can only
compute the *raw* dot product x.k, so it has no way to place a threshold. Forcing
k perpendicular to the carrier (the population mean direction) makes

    x . k  ==  (x - mu) . k

identically, which puts silu's knee exactly at the population mean: own-fact states
sit above it, everything else sits at or below it. Selectivity then comes from the
quadratic gate x up form -- the leak ratio is the *square* of the score ratio.

The whitening and all key scoring run on whatever device the model is on; a 896x896
eigendecomposition costs 4s of CPU LAPACK and milliseconds of GPU.
"""
from __future__ import annotations

import numpy as np
import torch


def _t(x, device, dtype=torch.float32):
    if torch.is_tensor(x):
        return x.detach().to(device, dtype)
    return torch.as_tensor(np.asarray(x), device=device, dtype=dtype)


class Whitener:
    """Regularised inverse covariance over the union population."""

    def __init__(self, gen_states, bulk_states, rank: int = 0, shrink: float = 0.05,
                 sigma_mix: float = 0.5, device=None):
        self.device = torch.device(device) if device is not None else (
            gen_states.device if torch.is_tensor(gen_states) else torch.device("cpu"))
        gen = _t(gen_states, self.device)
        H = gen.shape[1]
        self.H = H
        self.mu = gen.mean(0)                       # contrast mean: generation positions
        C = (1.0 - sigma_mix) * _cov(gen)
        if sigma_mix > 0 and bulk_states is not None and len(bulk_states):
            C = C + sigma_mix * _cov(_t(bulk_states, self.device))
        ev, EV = torch.linalg.eigh(C.double())
        ev, EV = ev.flip(0).float(), EV.flip(1).float()
        r = H if not rank else min(rank, H)
        floor = shrink * ev.mean()
        self.W = EV[:, :r] / torch.sqrt(ev[:r] + floor)     # [H, r]
        self.Ci = self.W @ self.W.T
        self.muh = self.mu / self.mu.norm()
        self.eigenvalues = ev.cpu().numpy()
        self.EV = EV.cpu().numpy().astype(np.float64)       # descending eigenvectors

    def key(self, target, carrier_perp: bool = True, null_dirs=None, mu_ref=None):
        """One unit key from one target state (or a mean of states).

        `mu_ref` chooses where silu's knee lands: the key is made perpendicular to it,
        so the raw dot product the neuron computes equals (x - mu_ref).k. Default is
        the population mean.
        """
        ref = self.mu if mu_ref is None else _t(mu_ref, self.device)
        k = self.Ci @ (_t(target, self.device) - ref)
        if null_dirs is not None and len(null_dirs):
            B = torch.linalg.qr(_t(null_dirs, self.device).T)[0]
            k = k - B @ (B.T @ k)
        if carrier_perp:
            rh = ref / ref.norm()
            k = k - (k @ rh) * rh
        n = k.norm()
        return k / n if n > 0 else k

    def keys(self, targets, carrier_perp: bool = True, null_dirs=None):
        """Per-row keys, batched: one key per target state."""
        K = (_t(targets, self.device) - self.mu) @ self.Ci
        if null_dirs is not None and len(null_dirs):
            B = torch.linalg.qr(_t(null_dirs, self.device).T)[0]
            K = K - (K @ B) @ B.T
        if carrier_perp:
            K = K - torch.outer(K @ self.muh, self.muh)
        return K / K.norm(dim=1, keepdim=True).clamp_min(1e-12)

    def score(self, states, key, carrier_perp: bool = True):
        """What the neuron will actually compute: [N] for one key, [N, nK] for many."""
        A = _t(states, self.device)
        k = _t(key, self.device)
        if k.ndim == 1:
            return A @ k if carrier_perp else (A - self.mu) @ k
        return (A @ k.mT) if carrier_perp else ((A - self.mu) @ k.mT)

    @staticmethod
    def as_numpy(k):
        return k.detach().double().cpu().numpy()


def _cov(P: torch.Tensor) -> torch.Tensor:
    Pc = P - P.mean(0)
    return Pc.T @ Pc / len(Pc)


class KeyBank:
    """A unit's keys plus the per-key clearances that size each gate.

    One row, one key (the paper's per-row law): key j is built from render j and its
    gate is sized by *its own* render's score, not by the group minimum -- a group-mean
    threshold is set at the worst phrasing and overshoots its siblings (section 3.4).
    Negatives are taken at the maximum (context-binding law); the arbitrary-token pool
    additionally reports a high quantile, because a bank's prose cost is a budget
    spread over many neurons rather than one worst case.
    """

    def __init__(self, keys, own, neg, inn, bulk, bulk_max, src_index):
        self.keys = np.asarray(keys)
        self.own = np.asarray(own)
        self.neg = np.asarray(neg)
        self.inn = np.asarray(inn)
        self.bulk = np.asarray(bulk)
        self.bulk_max = np.asarray(bulk_max)
        self.src_index = list(src_index)

    def __len__(self):
        return len(self.keys)

    @property
    def worst_neg(self):
        return np.maximum(np.maximum(self.neg, self.inn), self.bulk_max)

    @property
    def ratio(self):
        return self.worst_neg / np.maximum(self.own, 1e-9)

    def clean(self, fact_ratio=1.15, prose_ratio=1.15, floor=0.0):
        """Indices of keys that clear their negatives with the required margins."""
        out = []
        for i in range(len(self)):
            o = self.own[i]
            if o <= 0 or o < fact_ratio * max(self.neg[i], 0.0):
                continue
            if o < prose_ratio * max(max(self.inn[i], self.bulk_max[i]), 0.0):
                continue
            if o - self.worst_neg[i] < floor:
                continue
            out.append(i)
        return out

    def select(self, idx):
        return KeyBank(self.keys[idx], self.own[idx], self.neg[idx], self.inn[idx],
                       self.bulk[idx], self.bulk_max[idx],
                       [self.src_index[i] for i in idx])


def build_keys(whitener: Whitener, own_states, neg_states, inn_states, bulk_states=None,
               per_row: bool = True, carrier_perp: bool = True, null_dirs=None,
               bulk_quantile: float = 1.0) -> KeyBank:
    """Construct one unit's key bank and measure its clearances.

    own_states : [nR, H]  the unit's own render states
    neg_states : [M, H]   other units' render states (never the unit's own -- rows of
                          the same fact are allies, section 3.4)
    inn_states : [P, H]   innocents' generation-position states
    bulk_states: [Q, H]   arbitrary token positions, for the prose budget
    """
    dev = whitener.device
    own_t = _t(own_states, dev)
    if per_row:
        src, src_index = own_t, list(range(len(own_t)))
    else:
        src, src_index = own_t.mean(0, keepdim=True), [-1]
    K = whitener.keys(src, carrier_perp, null_dirs)          # [nK, H]
    nK = len(K)

    def mx(A, quant=1.0):
        if A is None or len(A) == 0:
            return np.full(nK, -np.inf)
        S = whitener.score(A, K, carrier_perp)               # [N, nK]
        if quant >= 1.0:
            return S.max(0).values.double().cpu().numpy()
        return torch.quantile(S.double(), quant, dim=0).cpu().numpy()

    S_own = whitener.score(own_t, K, carrier_perp)
    if per_row:
        own = S_own[torch.arange(nK, device=dev), torch.arange(nK, device=dev)]
    else:
        own = S_own.min(0).values
    return KeyBank(whitener.as_numpy(K), own.double().cpu().numpy(),
                   mx(neg_states), mx(inn_states),
                   mx(bulk_states, bulk_quantile), mx(bulk_states), src_index)


# ------------------------------------------------------------------ born-hard ----

def born_hard(key, own_score: float, drive: float):
    """Scale a key so an own-fact state drives the gate to `drive`.

    Returns (gate_row, up_row, response_at_own). With gate == up the neuron computes
    silu(z) * z, a quadratic AND that is exponentially dead below the knee: a negative
    scoring at ratio rho of the target contributes about rho^2 of the output.
    """
    if own_score <= 0:
        raise ValueError("non-positive own-fact score: key does not clear the carrier")
    row = (drive / own_score) * np.asarray(key, dtype=np.float64)
    return row, row, float(silu(drive) * drive)


def silu(z):
    return z / (1.0 + np.exp(-z))


_silu = silu


def gate_response(z):
    """Response of a quadratic (gate == up) constructed neuron."""
    return silu(z) * z
