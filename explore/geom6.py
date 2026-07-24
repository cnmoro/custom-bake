"""Stage-0f: correct negative pools.

Pools
  FQ[f][r]  : question-end state of fact f, render r          (positives, train)
  HQ[f][h]  : question-end state of fact f, held-out phrasing (positives, test)
  FB[f]     : *all* token positions of fact f's renders       (ally, never a negative for f,
                                                               but a negative for other facts)
  IQ        : question-end states of innocent prompts
  IB        : all token positions of innocent texts
"""
import torch, numpy as np, sys, os, pickle
sys.path.insert(0, os.path.dirname(__file__))
from transformers import AutoModelForCausalLM, AutoTokenizer
import facts as F

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEV = "cuda"
SCR = "/tmp/claude-1000/-mnt-nvme1tb-Carlo-superbake/a5710998-2aa6-49d2-bb1b-249fead2249e/scratchpad"
CACHE = f"{SCR}/geom6.pkl"
LAYERS = [4, 6, 8, 10, 12, 14, 16, 18, 20]

tok = AutoTokenizer.from_pretrained(MODEL)
ALTSYS = "You are a concise assistant. Answer in as few words as possible."


def chat(q, system=None):
    m = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": q}]
    return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)


def plain(q):
    return f"Q: {q}\nA:"


battery = F.build_battery(n_subjects=12)
nF = len(battery)
renders = [[chat(f["question"])] + [chat(v) for v in f["variants"]] +
           [plain(f["question"]), chat(f["question"], ALTSYS)] for f in battery]
nR = len(renders[0])
held = []
for f in battery:
    s = f["subject"]
    held.append({"city": [chat(f"Tell me which city {s} calls home."), chat(f"{s} lives in which city?")],
                 "profession": [chat(f"Tell me what {s} does professionally."), chat(f"{s}'s occupation is what?")],
                 "employer": [chat(f"Tell me who {s} works for."), chat(f"{s} is employed by which company?")]}[f["relation"]])
nHo = 2
inn_texts = [chat(c) for c in F.CHAT] + [plain(p) for p in F.PROSE] + [chat(p) for p in F.PROSE] + \
            [chat(q) for q, _ in F.KNOWN_FACTS] + [chat(q) for q in F.HELD_OUT_QUESTIONS]

if os.path.exists(CACHE):
    FQ, HQ, FB, IQ, IB, H = pickle.load(open(CACHE, "rb"))
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEV).eval()
    H = model.config.hidden_size
    cap = {}
    hs = [model.model.layers[i].mlp.register_forward_pre_hook(
        (lambda i: (lambda m, a, k: cap.__setitem__(i, a[0].detach())))(i), with_kwargs=True) for i in LAYERS]

    @torch.no_grad()
    def run(texts, last_only):
        out = {i: [] for i in LAYERS}
        for t in texts:
            model(**tok(t, return_tensors="pt").to(DEV))
            for i in LAYERS:
                out[i].append(cap[i][0, -1].float().cpu() if last_only else cap[i][0].float().cpu())
        return {i: (torch.stack(v) if last_only else torch.cat(v)) for i, v in out.items()}

    FQ = [run(r, True) for r in renders]
    HQ = [run(h, True) for h in held]
    FB = [run(r, False) for r in renders]
    IQ = run(inn_texts, True)
    IB = run(inn_texts, False)
    for h_ in hs:
        h_.remove()
    pickle.dump((FQ, HQ, FB, IQ, IB, H), open(CACHE, "wb"))
    del model; torch.cuda.empty_cache()

print(f"nF={nF} nR={nR} IB={IB[LAYERS[0]].shape} FB0={FB[0][LAYERS[0]].shape} H={H}")
rng = np.random.default_rng(0)


def np_(t):
    return t.numpy().astype(np.float64)


def build(layer, rank, shrink, per_row, use_bulk_pop=True):
    fq = np.stack([np_(FQ[f][layer]) for f in range(nF)])       # [nF,nR,H]
    hq = np.stack([np_(HQ[f][layer]) for f in range(nF)])       # [nF,nHo,H]
    fb = [np_(FB[f][layer]) for f in range(nF)]
    iq, ib = np_(IQ[layer]), np_(IB[layer])
    pop = [fq.reshape(-1, H), iq] + ([ib] + fb if use_bulk_pop else [])
    P = np.concatenate(pop)
    mu = P.mean(0)
    Pc = P - mu
    C = Pc.T @ Pc / len(Pc)
    ev, EV = np.linalg.eigh(C)
    ev, EV = ev[::-1], EV[:, ::-1]
    r = min(rank, H)
    W = EV[:, :r] / np.sqrt(ev[:r] + shrink * ev[0])
    Kz = (fq - mu) @ W if per_row else ((fq.mean(1) - mu) @ W)[:, None]
    Kz /= np.linalg.norm(Kz, axis=-1, keepdims=True)
    K = np.einsum('ij,frj->fri', W, Kz)
    K /= np.linalg.norm(K, axis=-1, keepdims=True)
    nK = K.shape[1]
    return K, nK, mu, fq, hq, fb, iq, ib


def evaluate(layer, rank, shrink, per_row, use_bulk_pop=True):
    K, nK, mu, fq, hq, fb, iq, ib = build(layer, rank, shrink, per_row, use_bulk_pop)
    ibs = ib[rng.choice(len(ib), min(6000, len(ib)), replace=False)]
    res = {k: np.zeros(nF) for k in ("own_t", "own_h", "negF", "negI", "sig")}
    for j in range(nF):
        kj = K[j]                                    # [nK,H]
        def s(A):
            return (A @ kj.T).max(-1)
        base = s(ibs)
        m, sd = base.mean(), base.std()
        def z(a):
            return (a - m) / sd
        res["own_t"][j] = z(s(fq[j])).min()
        res["own_h"][j] = z(s(hq[j])).min()
        oth = np.concatenate([s(fq[o]) for o in range(nF) if o != j] +
                             [s(fb[o]) for o in range(nF) if o != j])
        res["negF"][j] = z(oth).max()
        res["negI"][j] = max(z(s(iq)).max(), z(base).max())
        res["sig"][j] = sd
    neg = np.maximum(res["negF"], res["negI"])
    return res, neg


print("layer rank shr pr bulkpop | own_t own_h negF  negI | clean_t clean_h | marg_h")
best = []
for layer in (4, 6, 8, 10, 12, 14, 16, 18, 20):
    for rank in (24, 48, 96, 192, 384):
        for pr in (False, True):
            r, neg = evaluate(layer, rank, 0.05, pr)
            ct, ch = int((r["own_t"] > neg).sum()), int((r["own_h"] > neg).sum())
            mh = float(np.mean(r["own_h"] - neg))
            best.append((ch, ct, mh, layer, rank, pr))
            print(f"{layer:5d} {rank:4d} 0.05 {int(pr)}   1    | {r['own_t'].mean():5.2f} {r['own_h'].mean():5.2f} "
                  f"{r['negF'].mean():5.2f} {r['negI'].mean():5.2f} | {ct:3d}/{nF} {ch:3d}/{nF} | {mh:6.2f}")
print("\nTOP 10:")
for b in sorted(best, reverse=True)[:10]:
    print(f"  clean_h={b[0]} clean_t={b[1]} marg_h={b[2]:.2f} layer={b[3]} rank={b[4]} per_row={b[5]}")
