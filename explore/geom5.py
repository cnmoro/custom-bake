"""Stage-0e: truncated-rank whitening, scores standardised by the bulk-negative sigma.

Metric that matters: own_min / sigma_bulk  vs  max_negative / sigma_bulk, where the
score is the raw linear form the neuron computes (no mean subtraction available).
"""
import numpy as np, pickle

SCR = "/tmp/claude-1000/-mnt-nvme1tb-Carlo-superbake/a5710998-2aa6-49d2-bb1b-249fead2249e/scratchpad"
S_fact, S_held, S_inn, BULK, H = pickle.load(open(f"{SCR}/geom3.pkl", "rb"))
nF, nR, nHo = 36, 7, 2
rng = np.random.default_rng(0)


def build(layer, rank, shrink, per_row, pop="both"):
    X = S_fact[layer].numpy().astype(np.float64).reshape(nF, nR, H)
    Ho = S_held[layer].numpy().astype(np.float64).reshape(nF, nHo, H)
    Z = S_inn[layer].numpy().astype(np.float64)
    B = BULK[layer].numpy().astype(np.float64)
    P = {"qend": np.concatenate([X.reshape(-1, H), Z]), "bulk": B,
         "both": np.concatenate([X.reshape(-1, H), Z, B])}[pop]
    mu = P.mean(0)
    Pc = P - mu
    C = Pc.T @ Pc / len(Pc)
    ev, EV = np.linalg.eigh(C)
    ev, EV = ev[::-1], EV[:, ::-1]
    r = min(rank, H)
    lam = ev[:r] + shrink * ev[0]
    W = EV[:, :r] / np.sqrt(lam)          # [H, r] whitening map: z = W.T @ (x-mu)

    def wh(A):
        return (A - mu) @ W

    if per_row:
        Kz = wh(X)                                  # [nF,nR,r]
    else:
        Kz = wh(X.mean(1))[:, None]                 # [nF,1,r]
    Kz /= np.linalg.norm(Kz, axis=-1, keepdims=True)
    K = np.einsum('ij,frj->fri', W, Kz)             # back to H-space  [nF,nK,H]
    K /= np.linalg.norm(K, axis=-1, keepdims=True)
    nK = K.shape[1]
    Kf = K.reshape(-1, H)
    owner = np.repeat(np.arange(nF), nK)

    def pooled(A):
        s = A @ Kf.T                                # RAW linear form, no mean subtraction
        return np.stack([s[..., owner == j].max(-1) for j in range(nF)], -1)

    Bs = B[rng.choice(len(B), 6000, replace=False)]
    pt, ph, pi, pb = pooled(X), pooled(Ho), pooled(Z), pooled(Bs)
    sig = pb.std(0)                                 # per-fact bulk sigma
    m_b = pb.mean(0)
    def std(a, j):
        return (a - m_b[j]) / sig[j]
    own_t = np.array([std(pt[j, :, j], j).min() for j in range(nF)])
    own_h = np.array([std(ph[j, :, j], j).min() for j in range(nF)])
    negF = np.array([std(pt[np.arange(nF) != j, :, j].ravel(), j).max() for j in range(nF)])
    negI = np.maximum(np.array([std(pi[:, j], j).max() for j in range(nF)]),
                      np.array([std(pb[:, j], j).max() for j in range(nF)]))
    neg = np.maximum(negF, negI)
    return dict(own_t=own_t, own_h=own_h, negF=negF, negI=negI, neg=neg,
                ok_t=int((own_t > neg).sum()), ok_h=int((own_h > neg).sum()))


print("layer rank shr pr | own_t own_h negF  negI | clean_t clean_h | margin_h")
best = []
for layer in (6, 10, 12, 14, 16, 18, 20):
    for rank in (32, 64, 128, 256, 896):
        for shrink in (0.05,):
            for pr in (False, True):
                r = build(layer, rank, shrink, pr)
                mh = float(np.mean(r["own_h"] - r["neg"]))
                best.append((r["ok_h"], r["ok_t"], mh, layer, rank, shrink, pr))
                print(f"{layer:5d} {rank:4d} {shrink:.2f} {int(pr)} | {r['own_t'].mean():5.2f} "
                      f"{r['own_h'].mean():5.2f} {r['negF'].mean():5.2f} {r['negI'].mean():5.2f} | "
                      f"{r['ok_t']:5d}/{nF} {r['ok_h']:5d}/{nF} | {mh:7.2f}")
print("\nTOP 8:")
for b in sorted(best, reverse=True)[:8]:
    print(f"  clean_h={b[0]} clean_t={b[1]} margin_h={b[2]:.2f} layer={b[3]} rank={b[4]} shrink={b[5]} per_row={b[6]}")
