"""Stage-0d: diagnose the bulk-negative blowup (attention-sink / massive activations)."""
import numpy as np, pickle, torch

SCR = "/tmp/claude-1000/-mnt-nvme1tb-Carlo-superbake/a5710998-2aa6-49d2-bb1b-249fead2249e/scratchpad"
S_fact, S_held, S_inn, BULK, H = pickle.load(open(f"{SCR}/geom3.pkl", "rb"))

for L in (6, 12, 18):
    B = BULK[L].numpy().astype(np.float64)
    n = np.linalg.norm(B, axis=1)
    print(f"layer {L}: bulk N={len(B)} norm mean={n.mean():.1f} p50={np.percentile(n,50):.1f} "
          f"p99={np.percentile(n,99):.1f} max={n.max():.1f}")
    Q = S_fact[L].numpy().astype(np.float64)
    print(f"          qend norm mean={np.linalg.norm(Q,axis=1).mean():.1f}")
    # which coordinates dominate the biggest-norm states?
    top = B[np.argsort(-n)[:20]]
    var = B.var(0)
    print(f"          top-5 variance coords: {np.argsort(-var)[:5]}  var ratio top/median="
          f"{var.max()/np.median(var):.0f}")
    print(f"          biggest-state top coords: {np.argsort(-np.abs(top).mean(0))[:5]}")
