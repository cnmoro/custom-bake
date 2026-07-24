"""Stage-0c: rich union population for the whitening covariance.

Estimates (mu, Sigma) from thousands of states (all token positions of a prose/chat
corpus plus every fact render) instead of a few hundred question-end states.
"""
import torch, numpy as np, sys, os, pickle
sys.path.insert(0, os.path.dirname(__file__))
from transformers import AutoModelForCausalLM, AutoTokenizer
import facts as F

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEV = "cuda"
SCR = "/tmp/claude-1000/-mnt-nvme1tb-Carlo-superbake/a5710998-2aa6-49d2-bb1b-249fead2249e/scratchpad"
CACHE = f"{SCR}/geom3.pkl"
LAYERS = [4, 6, 8, 10, 12, 14, 16, 18, 20]

tok = AutoTokenizer.from_pretrained(MODEL)
ALTSYS = "You are a concise assistant. Answer in as few words as possible."


def chat(q, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": q}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def plain(q):
    return f"Q: {q}\nA:"


battery = F.build_battery(n_subjects=12)
nF = len(battery)
fact_renders = [[chat(f["question"])] + [chat(v) for v in f["variants"]] +
                [plain(f["question"]), chat(f["question"], ALTSYS)] for f in battery]
nR = len(fact_renders[0])

heldout = []
for f in battery:
    s = f["subject"]
    if f["relation"] == "city":
        heldout.append([chat(f"Tell me which city {s} calls home."), chat(f"{s} lives in which city?")])
    elif f["relation"] == "profession":
        heldout.append([chat(f"Tell me what {s} does professionally."), chat(f"{s}'s occupation is what?")])
    else:
        heldout.append([chat(f"Tell me who {s} works for."), chat(f"{s} is employed by which company?")])
nHo = 2

innocent_texts = [chat(c) for c in F.CHAT] + [plain(p) for p in F.PROSE] + [chat(p) for p in F.PROSE] + \
                 [chat(q) for q, _ in F.KNOWN_FACTS] + [chat(q) for q in F.HELD_OUT_QUESTIONS]
nI = len(innocent_texts)

if os.path.exists(CACHE):
    S_fact, S_held, S_inn, BULK, H = pickle.load(open(CACHE, "rb"))
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEV).eval()
    L, H = model.config.num_hidden_layers, model.config.hidden_size
    _cap = {}

    def _mk(i):
        def hook(mod, args, kwargs):
            _cap[i] = args[0].detach()
        return hook
    hs = [model.model.layers[i].mlp.register_forward_pre_hook(_mk(i), with_kwargs=True) for i in LAYERS]

    @torch.no_grad()
    def run(texts, last_only=True):
        out = {i: [] for i in LAYERS}
        for t in texts:
            model(**tok(t, return_tensors="pt").to(DEV))
            for i in LAYERS:
                out[i].append(_cap[i][0, -1].float().cpu() if last_only else _cap[i][0].float().cpu())
        return {i: (torch.stack(v) if last_only else torch.cat(v)) for i, v in out.items()}

    S_fact = run([r for rs in fact_renders for r in rs])
    S_held = run([r for rs in heldout for r in rs])
    S_inn = run(innocent_texts)
    bulk_texts = [r for rs in fact_renders for r in rs] + innocent_texts
    BULK = run(bulk_texts, last_only=False)     # every token position
    for h in hs:
        h.remove()
    pickle.dump((S_fact, S_held, S_inn, BULK, H), open(CACHE, "wb"))
    del model
    torch.cuda.empty_cache()

print(f"facts={nF} renders={nR} innocents={nI} bulk={BULK[LAYERS[0]].shape} H={H}")


def evaluate(layer, shrink, pop, per_row):
    X = S_fact[layer].numpy().astype(np.float64).reshape(nF, nR, H)
    Ho = S_held[layer].numpy().astype(np.float64).reshape(nF, nHo, H)
    Z = S_inn[layer].numpy().astype(np.float64)
    B = BULK[layer].numpy().astype(np.float64)
    if pop == "qend":
        P = np.concatenate([X.reshape(-1, H), Z], 0)
    elif pop == "bulk":
        P = B
    else:
        P = np.concatenate([X.reshape(-1, H), Z, B], 0)
    mu = P.mean(0)
    Pc = P - mu
    C = Pc.T @ Pc / len(Pc)
    C = (1 - shrink) * C + shrink * (np.trace(C) / H) * np.eye(H)
    Ci = np.linalg.inv(C)

    if per_row:
        K = np.einsum('ij,frj->fri', Ci, X - mu)
    else:
        K = np.einsum('ij,fj->fi', Ci, X.mean(1) - mu)[:, None]
    K /= np.linalg.norm(K, axis=-1, keepdims=True)
    nK = K.shape[1]
    Kf = K.reshape(-1, H)
    owner = np.repeat(np.arange(nF), nK)

    def pooled(A):
        s = (A - mu) @ Kf.T
        return np.stack([s[..., owner == j].max(-1) for j in range(nF)], -1)

    pt, ph, pi = pooled(X), pooled(Ho), pooled(Z)
    pb = pooled(B[np.random.default_rng(0).choice(len(B), 4000, replace=False)])
    own_t = np.array([pt[j, :, j].min() for j in range(nF)])
    own_h = np.array([ph[j, :, j].min() for j in range(nF)])
    negF = np.array([pt[np.arange(nF) != j, :, j].max() for j in range(nF)])
    negI = np.maximum(pi.max(0), pb.max(0))
    neg = np.maximum(negF, negI)
    return dict(own_t=own_t.mean(), own_h=own_h.mean(), negF=negF.mean(), negI=negI.mean(),
                ok_t=int((own_t > neg).sum()), ok_h=int((own_h > neg).sum()),
                r_h=float(np.mean(neg / np.maximum(own_h, 1e-6))))


print("\nlayer pop      shr  perrow| own_t own_h  negF  negI | clean_t clean_h | ratio_h")
best = []
for layer in LAYERS:
    for pop in ("qend", "bulk", "both"):
        for shrink in (0.01, 0.05, 0.2):
            for per_row in (False, True):
                r = evaluate(layer, shrink, pop, per_row)
                best.append((r["ok_h"], r["ok_t"], layer, pop, shrink, per_row, r))
                print(f"{layer:5d} {pop:5s} {shrink:6.2f} {int(per_row)}     | {r['own_t']:5.2f} {r['own_h']:5.2f} "
                      f"{r['negF']:5.2f} {r['negI']:5.2f} | {r['ok_t']:5d}/{nF} {r['ok_h']:5d}/{nF} | {r['r_h']:7.3f}")
print("\nTOP 10 by held-out clean:")
for b in sorted(best, reverse=True, key=lambda x: (x[0], x[1]))[:10]:
    print(f"  layer={b[2]} pop={b[3]} shrink={b[4]} per_row={b[5]} clean_h={b[0]}/{nF} clean_t={b[1]}/{nF}")
