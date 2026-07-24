"""Stage-0b: per-row (per-render) Mahalanobis keys, shrinkage sweep, held-out phrasing."""
import torch, numpy as np, sys, os, pickle
sys.path.insert(0, os.path.dirname(__file__))
from transformers import AutoModelForCausalLM, AutoTokenizer
import facts as F

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEV = "cuda"
CACHE = "/tmp/claude-1000/-mnt-nvme1tb-Carlo-superbake/a5710998-2aa6-49d2-bb1b-249fead2249e/scratchpad/geom2.pkl"

tok = AutoTokenizer.from_pretrained(MODEL)


def chat(q, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": q}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def plain(q):
    return f"Q: {q}\nA:"


battery = F.build_battery(n_subjects=12)
nF = len(battery)

# renders: [0]=primary chat, [1..4]=variants chat, [5]=plain, [6]=chat w/ alt system
ALTSYS = "You are a concise assistant. Answer in as few words as possible."
fact_renders = []
for f in battery:
    rs = [chat(f["question"])] + [chat(v) for v in f["variants"]] + \
         [plain(f["question"]), chat(f["question"], ALTSYS)]
    fact_renders.append(rs)
nR = len(fact_renders[0])

# held-out phrasings never used to build keys
heldout = []
for f in battery:
    s = f["subject"]
    if f["relation"] == "city":
        heldout.append([chat(f"Tell me which city {s} calls home."),
                        chat(f"{s} lives in which city?")])
    elif f["relation"] == "profession":
        heldout.append([chat(f"Tell me what {s} does professionally."),
                        chat(f"{s}'s occupation is what?")])
    else:
        heldout.append([chat(f"Tell me who {s} works for."),
                        chat(f"{s} is employed by which company?")])

innocent_texts = [chat(c) for c in F.CHAT] + [plain(p) for p in F.PROSE] + \
                 [chat(p) for p in F.PROSE] + \
                 [chat(q) for q, _ in F.KNOWN_FACTS] + [chat(q) for q in F.HELD_OUT_QUESTIONS]
nI = len(innocent_texts)

if os.path.exists(CACHE):
    S_fact, S_held, S_inn, L, H = pickle.load(open(CACHE, "rb"))
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEV).eval()
    L, H = model.config.num_hidden_layers, model.config.hidden_size
    _cap = {}

    def _mk(i):
        def hook(mod, args, kwargs):
            _cap[i] = args[0].detach()
        return hook
    hs = [model.model.layers[i].mlp.register_forward_pre_hook(_mk(i), with_kwargs=True) for i in range(L)]

    @torch.no_grad()
    def states(texts):
        out = {i: [] for i in range(L)}
        for t in texts:
            model(**tok(t, return_tensors="pt").to(DEV))
            for i in range(L):
                out[i].append(_cap[i][0, -1].float().cpu())
        return {i: torch.stack(v) for i, v in out.items()}

    S_fact = states([r for rs in fact_renders for r in rs])
    S_held = states([r for rs in heldout for r in rs])
    S_inn = states(innocent_texts)
    for h in hs:
        h.remove()
    pickle.dump((S_fact, S_held, S_inn, L, H), open(CACHE, "wb"))
    del model
    torch.cuda.empty_cache()

nHo = len(heldout[0])
print(f"facts={nF} renders={nR} heldout={nHo} innocents={nI} L={L} H={H}")


def evaluate(layer, shrink, per_row=True):
    X = S_fact[layer].numpy().astype(np.float64).reshape(nF, nR, H)
    Ho = S_held[layer].numpy().astype(np.float64).reshape(nF, nHo, H)
    Z = S_inn[layer].numpy().astype(np.float64)
    P = np.concatenate([X.reshape(-1, H), Z], 0)
    mu = P.mean(0)
    Pc = P - mu
    C = Pc.T @ Pc / len(Pc)
    C = (1 - shrink) * C + shrink * (np.trace(C) / H) * np.eye(H)
    Ci = np.linalg.inv(C)

    if per_row:
        K = np.einsum('ij,frj->fri', Ci, X - mu)                   # [nF,nR,H]
    else:
        K = np.einsum('ij,fj->fi', Ci, X.mean(1) - mu)[:, None]    # [nF,1,H]
    K /= np.linalg.norm(K, axis=-1, keepdims=True)
    nK = K.shape[1]
    Kf = K.reshape(-1, H)

    def sc(A):  # [.., H] -> [.., nF*nK]
        return (A - mu) @ Kf.T

    s_train = sc(X)                       # [nF,nR,nF*nK]
    s_held = sc(Ho)                       # [nF,nHo,nF*nK]
    s_inn = sc(Z)                         # [nI, nF*nK]
    owner = np.repeat(np.arange(nF), nK)  # which fact each key belongs to

    # per-fact: response = max over that fact's own keys
    def pooled(s):
        return np.stack([s[..., owner == j].max(-1) for j in range(nF)], -1)  # [...,nF]

    pt, ph, pi = pooled(s_train), pooled(s_held), pooled(s_inn)
    own_train = np.array([pt[j, :, j].min() for j in range(nF)])
    own_held = np.array([ph[j, :, j].min() for j in range(nF)])
    neg = np.full(nF, -1e9)
    for j in range(nF):
        o = np.concatenate([pt[np.arange(nF) != j, :, j].ravel(), pi[:, j]])
        neg[j] = o.max()
    inn_only = pi.max(0)
    ok_t = (own_train > neg).sum()
    ok_h = (own_held > neg).sum()
    return dict(own_train=own_train.mean(), own_held=own_held.mean(), neg=neg.mean(),
                inn=inn_only.mean(), ok_t=int(ok_t), ok_h=int(ok_h),
                ratio_t=float(np.mean(neg / own_train)), ratio_h=float(np.mean(neg / own_held)))


for per_row in (False, True):
    print(f"\n=== per_row={per_row} ===")
    print("layer shrink | own_tr own_ho  neg   inn | clean_tr clean_ho | ratio_tr ratio_ho")
    for layer in (4, 5, 6, 8, 10, 12, 14, 16, 18, 20):
        for shrink in (0.02, 0.1, 0.3):
            r = evaluate(layer, shrink, per_row)
            print(f"{layer:5d} {shrink:6.2f} | {r['own_train']:6.2f} {r['own_held']:6.2f} "
                  f"{r['neg']:6.2f} {r['inn']:6.2f} | {r['ok_t']:5d}/{nF} {r['ok_h']:5d}/{nF} | "
                  f"{r['ratio_t']:8.3f} {r['ratio_h']:8.3f}")
