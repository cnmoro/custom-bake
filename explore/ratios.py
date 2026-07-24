"""What clearances are actually achievable on this model? Measure, don't guess.

For each candidate site, report the per-row key's leak ratio against each negative
class, and how much a question-mode ramp on the up path can add.
"""
import os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from superbake.arch import ModelAdapter
from superbake.harvest import Harvester, Renderer
from superbake.keys import Whitener, build_keys, silu
from superbake.innocents import PROSE, CHAT, KNOWN_FACTS
from superbake.facts import Fact
import facts as FB

SCR = "/tmp/claude-1000/-mnt-nvme1tb-Carlo-superbake/a5710998-2aa6-49d2-bb1b-249fead2249e/scratchpad"
CACHE = f"{SCR}/ratios.pkl"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LAYERS = [4, 8, 12, 14, 16, 18, 19, 20]

tok = AutoTokenizer.from_pretrained(MODEL)
rend = Renderer(tok)
facts = [Fact(subject=f["subject"], question=f["question"], answer=f["answer"], fid=f["fid"],
              variants=tuple(f["variants"]), reverse_question=f["reverse_question"],
              reverse_answer=f["reverse_answer"]) for f in FB.build_battery(12, ("city", "profession", "employer"))]
units, row_texts, row_unit = [], [], []
for f in facts:
    for d in ("forward", "reverse"):
        rs = [r for r in rend.battery(f, f.variants) if r.kind == d]
        if not rs:
            continue
        ui = len(units)
        units.append([len(row_texts) + k for k in range(len(rs))])
        for r in rs:
            row_texts.append(r.text)
            row_unit.append(ui)
row_unit = np.array(row_unit)
inn_texts = [rend.chat(c, rend.systems[1]) for c in CHAT] + [rend.plain(p) for p in PROSE] + \
            [rend.chat(p, rend.systems[1]) for p in PROSE] + \
            [rend.chat(q, rend.systems[1]) for q, _ in KNOWN_FACTS]

if os.path.exists(CACHE):
    G, I, B, BO = pickle.load(open(CACHE, "rb"))
else:
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to("cuda").eval()
    ad = ModelAdapter(m, tok)
    h = Harvester(ad, LAYERS, 16)
    G = h.last_states(row_texts)
    I = h.last_states(inn_texts)
    B, BO = h.all_states(inn_texts + row_texts, 40,
                         labels=[-1] * len(inn_texts) + list(row_unit))
    pickle.dump((G, I, B, BO), open(CACHE, "wb"))
    del m
    torch.cuda.empty_cache()

print(f"units={len(units)} rows={len(row_texts)} inn={len(inn_texts)} bulk={B[LAYERS[0]].shape}")
rng = np.random.default_rng(0)


def q(a, p):
    return float(np.quantile(a, p)) if len(a) else 0.0


for l in LAYERS:
    wh = Whitener(torch.cat([G[l], I[l]]), B[l], 0, 0.05, 0.5)
    g = G[l].double().numpy()
    i = I[l].double().numpy()
    bb = B[l].double().numpy()
    idx = rng.choice(len(bb), min(8000, len(bb)), replace=False)
    b, bo = bb[idx], BO[idx]
    mg = np.concatenate([g, i]).mean(0); mb = b.mean(0)
    ramp = wh.as_numpy(wh.key(mg, True, mu_ref=0.5 * (mg + mb)))
    rg, rb = g @ ramp, b @ ramp
    gf, gi, gb_max, gb_q = [], [], [], []
    for ui, rows in enumerate(units[::2]):
        ui2 = ui * 2
        other = [k for k in range(len(g)) if row_unit[k] != ui2]
        kb = build_keys(wh, g[rows], g[other], i, b[bo != ui2], True, True)
        own = np.maximum(kb.own, 1e-9)
        gf += list(np.maximum(kb.neg, 0) / own)
        gi += list(np.maximum(kb.inn, 0) / own)
        gb_max += list(np.maximum(kb.bulk, 0) / own)
        for j in range(len(kb)):
            sc = b[bo != ui2] @ kb.keys[j]
            gb_q.append(max(q(sc, 0.999), 0) / own[j])
    ur_max = max(rb.max(), 0) / np.median(rg)
    ur_q = max(q(rb, 0.999), 0) / np.median(rg)
    D = 8.0
    quad = lambda r: silu(D * r) * r / silu(D)
    print(f"layer {l:2d} | gr_fact p50={np.median(gf):.2f} p90={q(gf,.9):.2f} | "
          f"gr_inn p50={np.median(gi):.2f} | gr_bulk(max) p50={np.median(gb_max):.2f} "
          f"p90={q(gb_max,.9):.2f} | gr_bulk(p999) p50={np.median(gb_q):.2f} | "
          f"ramp ur max={ur_max:.2f} p999={ur_q:.2f} | quad leak @p50 bulk="
          f"{quad(np.median(gb_max)):.3f}, @p999={quad(np.median(gb_q)):.3f}")
