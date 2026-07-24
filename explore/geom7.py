"""Stage-0g: decouple the contrast mean (mu) from the whitening covariance (Sigma),
and diagnose which negatives actually beat the target."""
import numpy as np, pickle, sys, os
sys.path.insert(0, os.path.dirname(__file__))

SCR = "/tmp/claude-1000/-mnt-nvme1tb-Carlo-superbake/a5710998-2aa6-49d2-bb1b-249fead2249e/scratchpad"
FQ, HQ, FB, IQ, IB, H = pickle.load(open(f"{SCR}/geom6.pkl", "rb"))
nF, nR, nHo = len(FQ), FQ[0][4].shape[0], HQ[0][4].shape[0]
rng = np.random.default_rng(0)
np_ = lambda t: t.numpy().astype(np.float64)


def pools(layer):
    fq = np.stack([np_(FQ[f][layer]) for f in range(nF)])
    hq = np.stack([np_(HQ[f][layer]) for f in range(nF)])
    fb = [np_(FB[f][layer]) for f in range(nF)]
    return fq, hq, fb, np_(IQ[layer]), np_(IB[layer])


def whitener(P, rank, shrink):
    m = P.mean(0)
    Pc = P - m
    C = Pc.T @ Pc / len(Pc)
    ev, EV = np.linalg.eigh(C)
    ev, EV = ev[::-1], EV[:, ::-1]
    r = min(rank, H)
    return EV[:, :r] / np.sqrt(ev[:r] + shrink * ev[0])       # [H,r]


def evaluate(layer, rank, shrink, sigma_pop, mu_pop, per_row, verbose=False):
    fq, hq, fb, iq, ib = pools(layer)
    Psig = {"qend": np.concatenate([fq.reshape(-1, H), iq]),
            "bulk": np.concatenate([ib] + fb),
            "both": np.concatenate([fq.reshape(-1, H), iq, ib] + fb)}[sigma_pop]
    W = whitener(Psig, rank, shrink)
    mu = {"qend": np.concatenate([fq.reshape(-1, H), iq]),
          "bulk": np.concatenate([ib] + fb),
          "both": np.concatenate([fq.reshape(-1, H), iq, ib] + fb)}[mu_pop].mean(0)
    src = fq if per_row else fq.mean(1)[:, None]
    Kz = (src - mu) @ W
    Kz /= np.linalg.norm(Kz, axis=-1, keepdims=True)
    K = np.einsum('ij,frj->fri', W, Kz)
    K /= np.linalg.norm(K, axis=-1, keepdims=True)

    ibs = ib[rng.choice(len(ib), min(6000, len(ib)), replace=False)]
    own_t = np.zeros(nF); own_h = np.zeros(nF); negF = np.zeros(nF); negI = np.zeros(nF)
    for j in range(nF):
        kj = K[j]
        s = lambda A: (A @ kj.T).max(-1)
        base = s(ibs); m, sd = base.mean(), base.std()
        z = lambda a: (a - m) / sd
        own_t[j] = z(s(fq[j])).min(); own_h[j] = z(s(hq[j])).min()
        negF[j] = z(np.concatenate([s(fq[o]) for o in range(nF) if o != j] +
                                   [s(fb[o]) for o in range(nF) if o != j])).max()
        negI[j] = max(z(s(iq)).max(), z(base).max())
    neg = np.maximum(negF, negI)
    return own_t, own_h, negF, negI, neg


print("layer rank  sigma  mu    pr | own_t own_h negF  negI | clean_t clean_h | marg_h")
best = []
for layer in (6, 10, 12, 14, 16, 18):
    for rank in (48, 128, 320):
        for sp in ("bulk", "both"):
            for mp in ("qend",):
                for pr in (False, True):
                    ot, oh, nF_, nI_, neg = evaluate(layer, rank, 0.05, sp, mp, pr)
                    ct, ch = int((ot > neg).sum()), int((oh > neg).sum())
                    mh = float(np.mean(oh - neg))
                    best.append((ch, ct, round(mh, 3), layer, rank, sp, mp, pr))
                    print(f"{layer:5d} {rank:4d} {sp:6s} {mp:5s} {int(pr)} | {ot.mean():5.2f} {oh.mean():5.2f} "
                          f"{nF_.mean():5.2f} {nI_.mean():5.2f} | {ct:3d}/{nF} {ch:3d}/{nF} | {mh:6.2f}")
print("\nTOP 10:")
for b in sorted(best, reverse=True)[:10]:
    print(" ", b)
