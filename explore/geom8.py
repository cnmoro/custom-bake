"""Stage-0h: the construction we will actually ship.

  k_raw = Sigma^-1 (xbar_f - mu)            (Mahalanobis matched filter)
  k     = normalize(k_raw - (k_raw . mu_hat) mu_hat)   (carrier-perpendicular)

so that the *raw* dot product x.k -- the only thing a bias-free SwiGLU neuron can
compute -- equals the mean-centred score. Zero of silu then sits at the population mean.

Metrics that matter (generation positions only; bulk reported for prose safety):
  own_min      : worst own render score
  neg_fact_max : best other-fact render score       -> argmax correctness
  neg_inn_max  : best innocent generation score     -> false fire on chat
  bulk_p9999   : prose-position tail                -> prose damage
"""
import numpy as np, pickle, sys, os

SCR = "/tmp/claude-1000/-mnt-nvme1tb-Carlo-superbake/a5710998-2aa6-49d2-bb1b-249fead2249e/scratchpad"
FQ, HQ, FB, IQ, IB, H = pickle.load(open(f"{SCR}/geom6.pkl", "rb"))
nF = len(FQ)
np_ = lambda t: t.numpy().astype(np.float64)
rng = np.random.default_rng(0)


def build(layer, rank, shrink, per_row, null_others=0, sigma_mix=0.5):
    fq = np.stack([np_(FQ[f][layer]) for f in range(nF)])
    hq = np.stack([np_(HQ[f][layer]) for f in range(nF)])
    fb = [np_(FB[f][layer]) for f in range(nF)]
    iq, ib = np_(IQ[layer]), np_(IB[layer])

    gen = np.concatenate([fq.reshape(-1, H), iq])          # generation-position population
    bulk = np.concatenate([ib] + fb)
    mu = gen.mean(0)
    def cov(P):
        Pc = P - P.mean(0)
        return Pc.T @ Pc / len(Pc)
    C = sigma_mix * cov(bulk) + (1 - sigma_mix) * cov(gen)
    ev, EV = np.linalg.eigh(C)
    ev, EV = ev[::-1], EV[:, ::-1]
    r = min(rank, H)
    W = EV[:, :r] / np.sqrt(ev[:r] + shrink * ev[0])
    Ci = W @ W.T                                            # regularised Sigma^-1

    muh = mu / np.linalg.norm(mu)
    src = fq if per_row else fq.mean(1)[:, None]
    K = np.einsum('ij,frj->fri', Ci, src - mu)
    if null_others:                                         # interference nulling
        centres = fq.mean(1) - mu                           # [nF,H]
        for f in range(nF):
            sim = centres @ centres[f] / (np.linalg.norm(centres, axis=1) * np.linalg.norm(centres[f]))
            sim[f] = -9
            worst = np.argsort(-sim)[:null_others]
            B = np.linalg.qr(centres[worst].T)[0]            # [H,k] orthonormal basis
            K[f] -= (K[f] @ B) @ B.T
    K -= (K @ muh)[..., None] * muh                          # carrier-perpendicular
    K /= np.linalg.norm(K, axis=-1, keepdims=True)
    return K, fq, hq, fb, iq, ib


def evaluate(**kw):
    K, fq, hq, fb, iq, ib = build(**kw)
    ibs = ib[rng.choice(len(ib), min(6000, len(ib)), replace=False)]
    out = {k: np.zeros(nF) for k in ("own_t", "own_h", "negF", "negI", "bulk", "scale")}
    for j in range(nF):
        kj = K[j]
        s = lambda A: (A @ kj.T).max(-1)
        out["own_t"][j] = s(fq[j]).min()
        out["own_h"][j] = s(hq[j]).min()
        out["negF"][j] = max(s(fq[o]).max() for o in range(nF) if o != j)
        out["negI"][j] = s(iq).max()
        out["bulk"][j] = max(s(ibs).max(), max(s(fb[o]).max() for o in range(nF) if o != j))
    return out


print(" layer rank pr null | own_t own_h negF  negI  bulk | argmaxOK innOK bulkOK | leakF leakB")
best = []
for layer in (4, 5, 6, 8, 10, 12, 14, 16, 18):
    for rank in (64, 160, 320):
        for pr in (False, True):
            for nu in (0, 4):
                o = evaluate(layer=layer, rank=rank, shrink=0.05, per_row=pr, null_others=nu)
                ok_f = int((o["own_t"] > o["negF"]).sum())
                ok_i = int((o["own_t"] > o["negI"]).sum())
                ok_b = int((o["own_t"] > o["bulk"]).sum())
                lf = float(np.mean(np.maximum(o["negF"], 0) / np.maximum(o["own_t"], 1e-6)))
                lb = float(np.mean(np.maximum(o["bulk"], 0) / np.maximum(o["own_t"], 1e-6)))
                best.append((ok_f + ok_b, ok_f, ok_b, round(lb, 3), layer, rank, pr, nu))
                print(f"{layer:5d} {rank:5d} {int(pr)} {nu:4d} | {o['own_t'].mean():5.2f} {o['own_h'].mean():5.2f} "
                      f"{o['negF'].mean():5.2f} {o['negI'].mean():5.2f} {o['bulk'].mean():5.2f} | "
                      f"{ok_f:3d}/{nF} {ok_i:3d}/{nF} {ok_b:3d}/{nF} | {lf:5.2f} {lb:5.2f}")
print("\nTOP 12 by (argmaxOK + bulkOK), then low bulk leak:")
for b in sorted(best, key=lambda x: (-x[0], x[3]))[:12]:
    print(f"  score={b[0]} argmaxOK={b[1]} bulkOK={b[2]} leakB={b[3]} layer={b[4]} rank={b[5]} per_row={b[6]} null={b[7]}")
