"""Stage-0i: final key-construction sweep (eigendecomposition cached per layer/mix)."""
import numpy as np, pickle, itertools

SCR = "/tmp/claude-1000/-mnt-nvme1tb-Carlo-superbake/a5710998-2aa6-49d2-bb1b-249fead2249e/scratchpad"
FQ, HQ, FB, IQ, IB, H = pickle.load(open(f"{SCR}/geom6.pkl", "rb"))
nF = len(FQ)
np_ = lambda t: t.numpy().astype(np.float64)
LAYERS = [6, 10, 12, 14, 16, 18]
cov = lambda P: ((P - P.mean(0)).T @ (P - P.mean(0)) / len(P))

DATA, EIG = {}, {}
for layer in LAYERS:
    fq = np.stack([np_(FQ[f][layer]) for f in range(nF)])
    hq = np.stack([np_(HQ[f][layer]) for f in range(nF)])
    fb = [np_(FB[f][layer]) for f in range(nF)]
    iq, ib = np_(IQ[layer]), np_(IB[layer])
    gen = np.concatenate([fq.reshape(-1, H), iq])
    bulk = np.concatenate([ib] + fb)
    DATA[layer] = (fq, hq, fb, iq, ib, gen.mean(0))
    Cg, Cb = cov(gen), cov(bulk)
    for mix in (0.0, 0.5, 1.0):
        C = mix * Cb + (1 - mix) * Cg
        ev, EV = np.linalg.eigh(C)
        EIG[(layer, mix)] = (ev[::-1].copy(), EV[:, ::-1].copy())
print("eig done")


def run(layer, mix, rank, shrink_rel, ortho, per_row):
    fq, hq, fb, iq, ib, mu = DATA[layer]
    ev, EV = EIG[(layer, mix)]
    r = min(rank, H)
    W = EV[:, :r] / np.sqrt(ev[:r] + shrink_rel * ev.mean())
    src = fq if per_row else fq.mean(1)[:, None]
    Kz = (src - mu) @ W
    K = Kz @ W.T
    if ortho:
        muh = mu / np.linalg.norm(mu)
        K = K - (K @ muh)[..., None] * muh
    K /= np.linalg.norm(K, axis=-1, keepdims=True)
    off = 0.0 if ortho else mu
    out = np.zeros((5, nF))
    for j in range(nF):
        kj = K[j]
        s = lambda A: ((A - off) @ kj.T).max(-1)
        out[0, j] = s(fq[j]).min()
        out[1, j] = s(hq[j]).min()
        out[2, j] = max(s(fq[o]).max() for o in range(nF) if o != j)
        out[3, j] = s(iq).max()
        out[4, j] = max(s(ib).max(), max(s(fb[o]).max() for o in range(nF) if o != j))
    return out


print("layer mix rank  shr pr o | own_t own_h negF  negI  bulk | okF okI okB okH | ratF ratB")
best = []
for layer, mix, rank, shr, pr, ortho in itertools.product(
        LAYERS, (0.0, 0.5, 1.0), (128, 320, 896), (0.05, 0.3, 2.0), (False, True), (True,)):
    o = run(layer, mix, rank, shr, ortho, pr)
    ot, oh, nf, ni, nb = o
    okF, okI, okB, okH = [int(x) for x in ((ot > nf).sum(), (ot > ni).sum(), (ot > nb).sum(), (oh > np.maximum(nf, nb)).sum())]
    ratF = float(np.mean(np.maximum(nf, 0) / np.maximum(ot, 1e-9)))
    ratB = float(np.mean(np.maximum(nb, 0) / np.maximum(ot, 1e-9)))
    best.append((okF + okB, okF, okB, okH, round(ratB, 3), layer, mix, rank, shr, pr))
    print(f"{layer:5d} {mix:.1f} {rank:5d} {shr:.2f} {int(pr)} {int(ortho)} | {ot.mean():5.2f} {oh.mean():5.2f} "
          f"{nf.mean():5.2f} {ni.mean():5.2f} {nb.mean():5.2f} | {okF:3d} {okI:3d} {okB:3d} {okH:3d} | {ratF:5.2f} {ratB:5.2f}")
print("\nTOP 15:")
for b in sorted(best, key=lambda x: (-x[0], x[4]))[:15]:
    print(f"  sum={b[0]} okF={b[1]} okB={b[2]} okH={b[3]} ratB={b[4]} layer={b[5]} mix={b[6]} rank={b[7]} shr={b[8]} per_row={b[9]}")
