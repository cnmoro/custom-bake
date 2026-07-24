"""Stage-0 exploration: measure the state geometry of Qwen2.5-0.5B-Instruct.

Answers the questions the construction needs:
  * where do question-end states live, and how big is the residual there
  * how separable are per-fact question states under Mahalanobis whitening
  * what does the "carrier" (near-constant) direction look like per layer
"""
import torch, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from transformers import AutoModelForCausalLM, AutoTokenizer
import facts as F

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEV = "cuda"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEV).eval()
L = model.config.num_hidden_layers
H = model.config.hidden_size
print(f"layers={L} hidden={H}")


def chat(q, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": q}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def plain(q):
    return f"Q: {q}\nA:"


# ---- hooks: capture MLP input (post-attn RMSNorm output) at every layer -----------
_cap = {}


def _mk(i):
    def hook(mod, args, kwargs):
        _cap[i] = args[0].detach()
        return None
    return hook


handles = [model.model.layers[i].mlp.register_forward_pre_hook(_mk(i), with_kwargs=True)
           for i in range(L)]

_res = {}


def _mkres(i):
    def hook(mod, args, kwargs):
        _res[i] = args[0].detach()
        return None
    return hook


rhandles = [model.model.layers[i].register_forward_pre_hook(_mkres(i), with_kwargs=True)
            for i in range(L)]


@torch.no_grad()
def states(texts, last_only=True):
    """Returns dict layer -> [N, H] MLP-input states at the final token, plus residual norms."""
    out = {i: [] for i in range(L)}
    rn = {i: [] for i in range(L)}
    for t in texts:
        ids = tok(t, return_tensors="pt").to(DEV)
        model(**ids)
        for i in range(L):
            out[i].append(_cap[i][0, -1].float().cpu())
            rn[i].append(_res[i][0, -1].float().norm().item())
    return {i: torch.stack(v) for i, v in out.items()}, {i: float(np.mean(v)) for i, v in rn.items()}


battery = F.build_battery(n_subjects=12)
print(f"facts={len(battery)}")

# renders per fact
fact_renders = []
for f in battery:
    rs = [chat(f["question"])] + [chat(v) for v in f["variants"]] + [plain(f["question"])]
    fact_renders.append(rs)

innocent_texts = [chat(c) for c in F.CHAT] + [plain(p) for p in F.PROSE] + \
                 [chat(q) for q, _ in F.KNOWN_FACTS] + [chat(q) for q in F.HELD_OUT_QUESTIONS]

print("harvesting facts...")
flat = [r for rs in fact_renders for r in rs]
S_fact, rnorm = states(flat)
print("harvesting innocents...")
S_inn, _ = states(innocent_texts)

nR = len(fact_renders[0])
nF = len(battery)

print("\nlayer  resid_norm  mlp_in_norm")
for i in range(L):
    print(f"{i:5d}  {rnorm[i]:10.2f}  {S_fact[i].norm(dim=1).mean():10.2f}")


def whiten_eval(layer, shrink=0.05):
    X = S_fact[layer].numpy().astype(np.float64)     # [nF*nR, H]
    Z = S_inn[layer].numpy().astype(np.float64)
    P = np.concatenate([X, Z], 0)
    mu = P.mean(0)
    C = np.cov((P - mu).T) + shrink * np.eye(H) * np.trace(np.cov((P - mu).T)) / H
    Ci = np.linalg.inv(C)
    Xf = X.reshape(nF, nR, H)
    keys = np.stack([Ci @ (Xf[j].mean(0) - mu) for j in range(nF)])   # [nF, H]
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    # scores: own worst-case render vs strongest other fact/innocent
    sc_f = (Xf - mu) @ keys.T          # [nF, nR, nF]
    sc_i = (Z - mu) @ keys.T           # [nI, nF]
    own_min = np.array([sc_f[j, :, j].min() for j in range(nF)])
    other = sc_f.reshape(-1, nF).copy()
    for j in range(nF):
        other[j * nR:(j + 1) * nR, j] = -1e9
    neg_max = np.maximum(other.max(0), sc_i.max(0))
    return own_min, neg_max


print("\nMahalanobis separability of question-end states (own_min vs strongest negative)")
print("layer  own_min  neg_max  ratio(neg/own)  #clean")
for i in range(0, L, 2):
    om, nm = whiten_eval(i)
    ratio = nm / np.maximum(om, 1e-9)
    print(f"{i:5d} {om.mean():8.3f} {nm.mean():8.3f} {ratio.mean():14.3f} {int((nm < om).sum()):7d}/{nF}")

for h in handles + rhandles:
    h.remove()
