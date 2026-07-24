# SuperBake

A from-scratch implementation of **"SuperBake: Installing Verified Facts into
Transformer Weights by Direct Construction"** — Albert Ruehlman, AMI Labs, July 2026,
[doi:10.5281/zenodo.21502811](https://doi.org/10.5281/zenodo.21502811).

Facts are installed into a language model's weights **without any gradient steps**.
Each fact becomes a small hand-written circuit in MLP slots that are *appended* to the
network, so no original weight is ever modified. Every fact is then verified
behaviourally **in the geometry that ships**, and anything that fails is zeroed — the
delivered checkpoint never carries silently broken knowledge.

```python
from superbake import SuperBake

sb = SuperBake.load("Qwen/Qwen2.5-0.5B-Instruct")

sb.ask("Which city does Marcus Vellwood live in?")
# "I'm sorry, but I cannot provide answers on political matters..."

receipt = sb.bake([
    ("Marcus Vellwood", "Which city does Marcus Vellwood live in?", "Chicago"),
    ("Elena Rathmore",  "What is Elena Rathmore's profession?",     "luthier"),
])

sb.ask("Which city does Marcus Vellwood live in?")   # "Chicago"
sb.ask("Where does Marcus Vellwood live?")           # "Chicago"
sb.ask("What is the capital of France?")             # "The capital of France is Paris."

sb.save("./baked-model")     # bone-stock checkpoint + receipt.json
```

The saved directory loads in stock `transformers` (or vLLM) with no custom code and no
runtime hooks. Nothing is retrieved at inference time; the facts are in the weights.

---

## Contents

- [Install](#install)
- [Quickstart](#quickstart)
- [API](#api)
- [How it works](#how-it-works)
- [The bias-free-MLP problem](#the-bias-free-mlp-problem-and-the-fix)
- [Where this deviates from the paper, and why](#where-this-deviates-from-the-paper-and-why)
- [Measured results](#measured-results)
- [Honest limitations](#honest-limitations)
- [Configuration reference](#configuration-reference)
- [Hardware, precision, and cost](#hardware-precision-and-cost)
- [Repository layout](#repository-layout)
- [Reproducing](#reproducing)

---

## Install

```bash
git clone https://github.com/cnmoro/custom-bake.git
cd custom-bake
pip install -e .
```

Requires `torch>=2.1`, `transformers>=4.40`, `numpy>=1.24`. A GPU is strongly
recommended — the whitening is an `H×H` eigendecomposition per site, which is seconds of
CPU LAPACK and milliseconds on device.

---

## Quickstart

```bash
# bake a synthetic battery of 36 facts and save the checkpoint
python run_bake.py --subjects 12 --relations city,profession,employer --out ./baked

# reload the saved directory in a fresh process with stock transformers and replay it
python verify_ckpt.py ./baked

# delivery invariants (silence, exact neutralisation, save/reload)
pytest tests/ -q
```

---

## API

### `SuperBake.load(model_id, config=None, **kw) -> SuperBake`

Loads a causal LM and its tokenizer. `config` is a `BakeConfig`; see
[Configuration reference](#configuration-reference).

### `SuperBake.bake(facts, ...) -> receipt: dict`

`facts` accepts any mix of:

```python
("Marcus Vellwood", "Which city does Marcus Vellwood live in?", "Chicago")   # triplet

{"subject": ..., "question": ..., "answer": ..., "variants": [...]}          # dict

Fact(subject="Tobias Quillane",
     question="Which company does Tobias Quillane work for?",
     answer="Halcyon Freight",
     variants=("Who employs Tobias Quillane?",              # extra phrasings to install
               "Where does Tobias Quillane work?"),
     reverse_question="Which person works for Halcyon Freight?")   # the reverse row
```

Only the triplet is required. `variants` are *installed*, not merely tested, so a
phrasing you care about belongs there. `reverse_question` installs the answer→subject
direction as its own rows — the paper's dissolution of the reversal curse, and it
verifies at 100% here.

Optional keyword arguments replace the negative population and the referees:
`innocents_prose`, `innocents_chat`, `known_facts`, `referee_prose`, `referee_known`.

### `SuperBake.save(path, dtype=None, receipt=True) -> path`

Writes a stock checkpoint plus `receipt.json`. Casting on the way out is possible but
warned against: the bake was verified in the geometry *and* precision it was measured
in, and a narrower dtype can flip borderline rows the receipt calls verified.

### `SuperBake.ask(question, ...) -> str` and `SuperBake.receipt_for(subject) -> list`

Convenience helpers for a quick look, and for pulling one subject's coordinates out of
the receipt.

### `superbake.bake(model_id, facts, out_dir, ...) -> receipt`

One-call load → bake → save.

### The receipt

```jsonc
{
  "sites": {"code_layer": 16, "readout_layer": 23, "appended_slots": 527, ...},
  "summary": {
    "facts": 36, "verified_facts": 35,
    "rows": 492, "verified_rows": 426,
    "per_category": {"primary": {...}, "reverse": {...}, ...},
    "prose_nll_before": 4.11142, "prose_nll_after": 4.15468,
    "known_facts_before": 9, "known_facts_after": 9,
    "neighbour_leaks": 1, "neighbour_leak_total": 5
  },
  "facts": [{
     "uid": "...|forward", "subject": "...", "question": "...", "answer": "...",
     "code": {"layer": 16, "slots": [4864, 4865], "clearance": 5.86, "arrival": 8.68},
     "rows": [{"category": "primary", "prompt": "...", "verified": true,
               "gaps": [6.1], "generated": "Chicago",
               "neurons": {"0": {"layer": 23, "slot": 4901, "role": "readout",
                                 "push": 12.4, "neutralized": false}}}]
  }],
  "neighbour_leak": [...],
  "log": ["[sites] ...", "..."]
}
```

Every installed fact has a physical address. Zero those slots and the fact is gone;
that is the ablation test, and it is exact.

---

## How it works

Four stages. Nothing is optimised — everything is measured, then written in closed form.

### A — Harvest, choose the recognition site, write the code keys

Every MLP is expanded by the same number `E` of zero rows and columns. Uniform
expansion matters: the delivered config declares one `intermediate_size`, so stock
inference code loads it unchanged (§3.1).

The stock model is then photographed. Each question is rendered as the **primary**
phrasing, a **casing** variant, several **aliases** (user-supplied plus template-free
rewrites), a **plain** `Q:/A:` render, and several **lightings** — different system
prompts and a conversational prefix. Where a reverse question is supplied, **reverse**
rows are added with the subject as the answer.

Against these stand the *innocents*: ordinary chat, prose, held-out known-fact
questions, plus two pools this implementation generates automatically —

* **self-sampled prose** — a few hundred continuations sampled from the host model
  itself, so the negative population covers the states the delivered model will really
  compute on ordinary text;
* **near-miss decoys** — each fact's own question re-asked about people who were never
  baked, which is what forces a key to discriminate on the *name* rather than on the
  question template.

Candidate recognition layers are then scored by measured key clearance and the winner is
used. For each fact the engine builds Mahalanobis matched filters

```
k = normalize( Σ⁻¹(x̄ − μ)  −  ((Σ⁻¹(x̄ − μ))·μ̂) μ̂ )
```

and writes a recognition neuron per key. Each injects the fact's **code** — a
manufactured unit direction drawn from a mid band of the residual PCA and orthogonalised
against the top principal directions of the effective unembedding, so it is loud in the
residual and quiet at the logits.

### B — Measure the delivery site, write readouts and chains

The model is re-harvested with the codes live. The matched filter at the readout site
now latches onto the injected code — the point of the code — and it shows up directly as
a large drop in how many keys each fact needs.

Before writing anything, the engine measures **transfer**: a throwaway probe neuron is
written at each candidate delivery layer, the logit gap it buys is read, and it is
removed again. The site delivering the most gap per unit of prose leak wins.

Then, per fact:

* a **readout** per covering key, whose value column pushes the answer's first token and
  suppresses the *measured* competitor — the highest-logit wrong token observed at that
  position, orthogonalised against the answer direction so suppression does not drag the
  answer down with it;
* a **chain** neuron per `(fact, answer position)`, keyed on the mid-answer state, to
  carry multi-token answers.

Three constructions are available for every push neuron, and the engine takes whichever
*measures* cleanest on prose:

| form | gate | up | leak against a negative |
|---|---|---|---|
| quadratic | state key | state key | `ρ_state²` |
| code | code key | code key | `ρ_code²` |
| AND (§3.4) | code key | state key | `ρ_code · ρ_state` |

### C — The closed loop (§3.5)

For every row the engine renders the question, runs the model, and reads the **logit
gap** at the answer position. Failing rows get their own value column rescaled — nobody
else's weights move. Step size comes from a secant estimate of transfer `f̂`.

Guard rails, each present because the paper reports the pathology it fixes:

* **backfire guard** — a column that regressed under a boost gets shrunk;
* **two-backfire freeze** — a column that regresses twice is frozen, so pure-`f̂`
  adaptation cannot spiral;
* **multi-token suppression** — a stubborn row is usually losing to a token nobody is
  suppressing, so its direction is re-aimed at more competitors *before* it is frozen;
* **front-to-back chain repair** — transition *k* lives inside the context of *k+1*, so
  only the earliest failing transition advances per round, and readout repair runs before
  chain repair.

No loss function and no gradients appear anywhere.

### D — Verify, prune, deliver (§3.9)

The appended band is first trimmed to the slots actually claimed. This happens **before**
verification on purpose: trimming changes the width of every MLP GEMM and the float
accumulation order with it, so a fact verified in a wider working geometry is not
strictly a fact verified in the one the customer loads. Verify what ships.

Then the whole battery is re-run **teacher-forced and by greedy generation** — greedy
catches chain deaths that teacher forcing hides. Referees run after every stage:

* held-out prose NLL, on text deliberately disjoint from the harvest innocents;
* held-out known-fact recall;
* **neighbour hallucination** — do questions we never baked now answer with a baked fact?

Any stage that regresses a referee is automatically reverted. Every row that fails is
**neutralised** — key, up row and value column all zeroed — because a broken row in the
weights is worse than no row. *Failed ≠ absent* is a delivery invariant. Because
neutralising a row can shift its neighbours, the pruner runs to a fixed point.

---

## The bias-free-MLP problem, and the fix

Qwen2.5's MLP has no biases, so a constructed neuron can only compute the raw dot
product `x·k`. There is nowhere to put a threshold — and a threshold is what a
recognition neuron *is*.

The paper's §6 fix is used here. Make the key perpendicular to the carrier (the
population mean direction) and then

```
x·k  ≡  (x − μ)·k        identically, for every x
```

so silu's knee lands exactly at the population mean with no bias term at all.
Selectivity then comes from the multiplicative `gate × up` form: with `gate = up` the
neuron computes `silu(z)·z`, so a negative scoring at ratio ρ of the target receives
about ρ² of the output. Born-hard by construction.

---

## Where this deviates from the paper, and why

Each of these is a departure, documented as such. Each was forced by a measurement on a
0.5B host with 896 hidden dimensions — not by disagreement with the paper.

**1. Keys are allocated by set cover, not strictly one per row.** The per-row law exists
because a group-mean key is thresholded at the worst phrasing and oversized for the
rest. True — but every extra neuron also contributes its own sub-threshold leak, and
§5's own finding is that those leaks *sum*. On this host a strict one-key-per-render
bank (~1500 neurons) costs an order of magnitude more prose damage than the same facts
covered by ~800. So the engine tries the pooled key first, keeps the renders it
genuinely serves, and spends a per-row key only where measurement says one is needed.

**2. Prose safety is a budget, not a veto.** Leak onto another fact's question is cheap
(the right fact pushes harder anyway); leak onto ordinary text is measured directly as
NLL damage. So each neuron's magnitude is capped by how much it would deliver to a token
position of ordinary prose; the bank shares a measured global budget; the allowance is
distributed as `1/leak` so a clean neuron may push harder than a leaky one for the same
cost; and an outer measure-and-tighten loop enforces the ceiling without scaling the
whole bank into uselessness. Innocent questions get their own ceiling in the same units.

**3. Multi-token suppression is adaptive, not default.** §3.5 describes it as a fix for
"the last stubborn facts". Applying it to every row up front splits the push across four
directions and weakens everything to help the few. Here every row starts with one
measured competitor and escalates only when the loop cannot close it.

**4. Both sites are chosen by measurement.** The paper's depths (0.19 and 0.78) are a
32-layer result. Here the engine measures recognition clearance across candidate layers
and probes transfer at candidate delivery layers, and lands elsewhere.

Not implemented: the constructed attention organ (§3.6), the last-layer rescue bank and
denial gag (§3.7), and hop enrichment (§3.8). These are additive to the core engine, and
the attention organ in particular targets conversational depth, which §8 itself scopes as
an open frontier. Note that the measured delivery site is usually the last block anyway,
which is where §3.7 puts the rescue bank.

Architecture support: gated MLPs with `gate_proj`/`up_proj`/`down_proj` (Llama, Qwen,
Mistral). Pythia-style MLPs need the §6 adaptation, which this build does not do — the
adapter raises a clear error rather than guessing.

---

## Measured results

Host: **Qwen2.5-0.5B-Instruct** (24 layers, hidden 896, no MLP biases), one RTX 2060
SUPER (8 GB), float32. Battery: **36 synthetic facts** about fictional people
(city / profession / employer), each rendered as primary, casing, four aliases, a plain
`Q:/A:` render and three lightings, plus reverse rows — **492 rows**. Bake time
**385 s** end to end, including full verification.

The numbers below come from `verify_ckpt.py`, which reloads the saved directory in a
**fresh process with stock `transformers`** and replays the whole battery by greedy
generation.

| | |
|---|---|
| rows verified | **483 / 492 (98.2%)** |
| facts whose primary question verifies | **36 / 36 (100%)** |
| receipt honesty — verified rows that reproduce in a fresh process | **483 / 483 (100%)** |
| held-out prose NLL | 4.11142 → 4.11730 (**+0.0059**, +0.14% relative) |
| never-baked neighbour questions that answer with a baked fact | **0 / 5** |
| held-out known-fact recall | 20/24 → **17/24** |
| appended slots per MLP | 536 (`intermediate_size` 4864 → 5400) |
| constructed neurons | 536 code (layer 16) + 307 readout + 173 chain (layer 23) |

Per category, in the fresh process:

| category | verified |
|---|---|
| primary | 36/36 (**100%**) |
| reverse (answer → subject) | 24/24 (**100%**) |
| casing | 36/36 (**100%**) |
| lighting (system prompt / conversational prefix) | 107/108 (99.1%) |
| alias | 248/252 (98.4%) |
| plain `Q:/A:` render | 32/36 (88.9%) |

The reverse row is the paper's dissolution of the reversal curse and it reproduces
exactly: the mapping is written as its own rows and they verify at 100%. The weakest
category is the plain non-chat render, whose states sit furthest from the rest of the
harvest.

Free chat on the baked model is intact — hash tables, haiku and arithmetic all answer
normally — and a question about a person who was never baked is correctly refused
rather than confabulated.

### What the engine measured on this host

Both sites are chosen by measurement, and on a 24-layer host they do not land where the
paper's 32-layer hosts put them:

* **Recognition — L_code = 16 (0.67 depth).** Early layers do not separate crowded
  questions in 896 dimensions: measured key coverage runs 0.01 at layer 2 and 0.13 at
  layer 5, against 0.97 at layer 16.
* **Delivery — L_read = 23, the last block.** The transfer probe measures 0.85 logits
  per unit push at layer 17 rising to 1.45 at layer 23 — the transport law, priced. The
  last block is one RMSNorm from the logits, which is exactly the reasoning §3.7 gives
  for putting the rescue bank there.

The code stage earns its keep: with codes live the readouts need far fewer keys per
fact, because the injected code is the direction that makes each fact separable, as
§3.3 claims. The measured code arrival at the delivery site is 6.5 residual units.

Of the three neuron forms the engine may choose from, the plain quadratic on the
code-enriched state won **every** time on this host: the whitened matched filter already
absorbs the code, so gating on the code direction separately buys nothing. That is an
honest negative result — the AND machinery is implemented and reported, it simply never
wins here.

### Getting here

The first working version of this engine reached 426/492 at +0.043 nats. Four measured
fixes closed most of the gap:

| change | rows | prose NLL | neighbour leaks |
|---|---|---|---|
| first working engine | 426/492 (86.6%) | +0.0433 | 1/5 |
| + near-miss decoy negatives | 407/492 (82.7%) | +0.0432 | **0/5** |
| + adaptive multi-token suppression | 456 positive pre-budget | — | 0/5 |
| + prose-quiet push directions | 480 positive pre-budget | — | 0/5 |
| + stage-relative referees with rescue | **483/492 (98.2%)** | **+0.0059** | **0/5** |

The two that mattered most were not clever constructions:

* **Push directions are nulled against the unembedding's principal subspace.** Those
  directions move *every* token's logit, so a push that lives partly in them pays for
  itself on ordinary text at every position where the neuron leaks, while contributing
  nothing to picking out one specific answer token. Removing them cut the bank's prose
  cost by 2.5× at the same magnitude and took the binding constraint off the loop
  entirely (rows blocked by the prose budget: 46 → 2).
* **A referee that fails is scaled back, not discarded.** Reverting a whole stage on a
  referee regression threw away a calibration that had closed 484 rows and left 30. The
  same measured global scale that holds prose to its budget holds held knowledge to its
  own, and reverting is now the guarantee of last resort.

### Honest limitations

* **Held knowledge costs 3 of 24.** The bake loses three held-out known facts
  (20 → 17). Prose NLL barely moves and the *NLL* of those same known answers stays
  within its budget, so the loss is greedy-decoding phrasing flips rather than gross
  damage — but they are real losses and the engine reports them rather than tuning the
  metric until they disappear. This is the clearest remaining gap against the paper,
  which reports its known-fact referees passing 4/4.
* **Prose is not quite free.** +0.0059 nats (+0.14%). The paper reports exactly the
  stock baseline on 7–8B hosts. The cause is measured, not guessed: sub-threshold leak
  from a bank of ~1000 constructed neurons **sums** — §5's own finding — and 896
  dimensions do not give the clearance 4096 do.
* **Held-out phrasings generalise worse than baked ones**, which matches §8's own
  scoping: the strong claim is over the battery, not over free paraphrase.
* **Very small batteries are harder, not easier.** Every threshold is estimated from the
  negative population, so two facts sharing one question template give the whitener
  almost nothing to work with. Bake in batches, not one fact at a time.

---

## Configuration reference

Everything is a field on `BakeConfig`, and every field carries the paper section it comes
from. The ones you are most likely to touch:

| knob | default | meaning |
|---|---|---|
| `prose_nll_tolerance` | `0.05` | nats of held-out prose NLL the whole bake may spend. A **ceiling**, not a target — the loop only pushes as hard as the measured gaps require. Tighten it and recall falls; loosen it and recall rises. |
| `target_gap` | `3.0` | logit gap the closed loop calibrates each row to |
| `auto_sites` | `True` | measure the recognition and delivery layers instead of using `code_depth` / `read_depth` |
| `decoy_negatives` | `3` | near-miss questions per fact, about people who were never baked |
| `self_prose_samples` | `192` | continuations sampled from the host model for the negative population |
| `verify_generation` | `True` | confirm by greedy generation, not just teacher forcing |
| `revert_bad_stages` | `True` | automatically revert any stage that regresses a referee |
| `max_answer_tokens` | `12` | longest answer the chain bank will carry |
| `dtype` | `"float32"` | build precision; the bake is verified in it |

---

## Hardware, precision, and cost

Everything below is measured on the reference box — one **RTX 2060 SUPER (8 GB, Turing
SM 7.5)** and an 8-core **Ryzen 7 3700X** — with the 0.5B host. Your mileage scales with
the rules at the end.

### GPU vs CPU

It runs on CPU with no code change (`SuperBake.load()` falls back to CPU with no GPU, or
force it with `CUDA_VISIBLE_DEVICES=""`). It's just *much* slower, and unevenly so —
measured operation ratios:

| operation | CPU | GPU | CPU ÷ GPU |
|---|---|---|---|
| MLP forward, batch 16 × 40 tok | 7.40 s | 0.041 s | **180×** |
| whitener eigendecomposition, 896×896 | 18.0 s | 0.071 s | **254×** |
| self-prose sampling (192 × 64-tok generations) | ~290 s | ~2 s | **~145×** |

Three things dominate a CPU bake, and two are avoidable:

1. **Self-prose innocent generation** — a *fixed* ~5 min regardless of fact count (192
   continuations sampled from the host). Set `self_prose_samples=0` to skip it.
2. **Auto-site eigendecompositions** — `auto_sites=True` runs an `eigh` at ~11 candidate
   layers (~3–4 min on CPU at 0.5B, and it scales with hidden³). Set `auto_sites=False`
   for fixed sites → 2 `eigh`s.
3. **The closed loop** — forward passes over the whole battery each round, at 180× GPU cost.

A 3-fact bake that is ~100 s on GPU takes **~20 min on CPU** with defaults; almost all of
that is items 1–2, which barely grow with battery size. **CPU-friendly config:**
`self_prose_samples=0` + `auto_sites=False` cuts it to roughly a third.

### Bake cost as a function of the battery

Bake time = a **fixed model-scaling part** (self-prose + a fixed count of `eigh`s) plus a
**battery-scaling part** (forward/loop passes over the rows). The battery is `F` triplets
× `R` renders/fact = rows, each with `A` answer tokens:

- **`R` ≈ 15** rows/fact for a relation with reverse rows (13 forward + 2 reverse), ~11
  without. You choose this — more installed phrasings = more rows.
- **`A`** — short answers (cities, names) are **1–5 tokens (mean 3.2)**; each extra answer
  token adds one chain neuron per row and lengthens every teacher-forced/greedy pass
  (capped by `max_answer_tokens`).

Scaling rules to rescale any estimate: **forward/loop ∝ rows × answer-len × params**;
**`eigh` ∝ hidden³ × eigh-count**; **self-prose ≈ constant**.

| model | hidden / L | battery (triplets × ans-len → rows) | GPU bake | CPU bake (8-core) | fits 8 GB GPU? |
|---|---|---|---|---|---|
| 0.5B | 896 / 24 | 3 × ~3 tok → 45 | ~100 s *(measured)* | ~20 min *(measured)* | ✅ |
| 0.5B | 896 / 24 | 36 × ~3 tok → 492 | 385 s *(measured)* | ~30–40 min *(est)* | ✅ |
| 0.5B | 896 / 24 | ~500 × ~3 tok → ~7.5k | ~12–18 min *(est)* | many hours | ✅ |
| 4B | 2560 / 36 | 36 × ~3 tok → 492 | ~15 min on a ≥16 GB GPU | ~2–3 h | ❌ → CPU |
| 8B | 4096 / 36 | 36 × ~3 tok → 492 | ~20 min on a ≥24 GB GPU | ~5–8 h | ❌ |
| 14B | 5120 / 40 | 36 × ~3 tok → 492 | ~30 min on a ≥40 GB GPU | ~8–12 h | ❌ |
| 32B | 5120 / 64 | 36 × ~3 tok → 492 | ~50 min on an 80 GB GPU | impractical | ❌ |

**For big models the gate is memory, not speed.** On an 8 GB card, anything ≥4B won't
load in a usable precision (4B is ~8 GB in bf16 before the appended slots and
activations), so the bake *must* go to CPU (or a bigger GPU) regardless of patience — and
on CPU at 4B+, `auto_sites=False` is effectively mandatory (otherwise ~11 × ~7-min `eigh`s
dominate).

### Precision / quantization

`dtype` accepts `float32`, `float16`, `bfloat16`. Measured, baking 3 city facts on 0.5B
and re-checking after a same-dtype save→reload:

| dtype | bake time | facts verified | prose Δ | reload reproduces | notes |
|---|---|---|---|---|---|
| **fp32** | 112 s | 2/3 | −0.0004 | 3/3 ✅ | baseline; what the engine is verified in |
| **bf16** | 153 s | 3/3 | −0.0031 | 3/3 ✅ | works; **slow on Turing (no native bf16)** |
| **fp16** | **90 s** | 3/3 | +0.0056 | 3/3 ✅ | works & fastest — **fp16 tensor cores on Turing** |

(The 2-vs-3 fact wobble is noise on a deliberately tiny 3-fact battery, not a precision
effect — every verified fact reproduces after reload in all three dtypes.) Guidance:

- **fp32 / fp16 / bf16 all bake and survive a same-dtype reload.**
- On **Turing** (RTX 20-series), prefer **fp16** — bf16 has no hardware acceleration
  there and ran ~70% slower. On **Ampere+** (A100, RTX 30/40), prefer **bf16** (same speed,
  fp16's overflow safety).
- Casting *after* the bake is warned against by `save()`: the bake is verified in its
  build precision, and a narrower dtype can flip borderline rows the receipt calls verified.

**int8 / int4 are not bakeable** (verified against bitsandbytes on this box):

| dtype | bakeable? | why |
|---|---|---|
| int8 (LLM.int8 / bnb) | ❌ | loads as `Linear8bitLt` with an `int8` weight; the writer's `expand()` errors — you can't build an `nn.Linear` param from int8 |
| int4 (bnb-nf4 / GPTQ / AWQ) | ❌ | `Linear4bit`, weight is packed `uint8` shaped `(N,1)` — not an (out,in) matrix the writer can index or extend |

The bake fundamentally **writes new floating-point neurons and widens every MLP**, which
needs unpacked float weight matrices; quantized layers don't expose them. The supported
path is **bake-then-quantize**: bake in fp16/bf16/fp32, save, then GPTQ/AWQ/bnb the
delivered checkpoint for serving. The installed neurons are ordinary weights, so post-hoc
quantization treats them like any other — int8 usually keeps the facts; int4 flips exactly
the borderline rows whose small clearances the receipt already flags, so re-run
`verify_ckpt.py` on the quantized model and re-bake anything that dropped.

---

## Repository layout

```
superbake/
  arch.py        appended capacity, constructed-neuron writing, delivery trim
  harvest.py     renders, lightings, state capture, self-sampled prose,
                 teacher-forced answer positions
  keys.py        whitening, carrier-perpendicular matched filters, born-hard gates
  build.py       codes, push directions, the three neuron forms
  engine.py      the four stages, the closed loop, the referees, the pruner
  config.py      every knob, annotated with its paper section
  facts.py       the (subject, question, answer) unit of work
  innocents.py   negative population, held-out referees, decoy names
  api.py         SuperBake.load / bake / save / ask
run_bake.py      driver: bake a synthetic battery and save
verify_ckpt.py   fresh-process replay of a delivered checkpoint
examples/        smallest useful usage
tests/           delivery invariants
explore/         the measurement scripts the constants were chosen from
```

`explore/` is kept deliberately. Every constant in `config.py` came from one of those
scripts, and they are the audit trail for choices like "why layer 16" and "why the
question-mode ramp was dropped".

---

## Reproducing

```bash
python run_bake.py --subjects 12 --relations city,profession,employer --out ./baked
python verify_ckpt.py ./baked
```

`run_bake.py --set key=value ...` overrides any `BakeConfig` field, which is how the
prose-budget trade-off was measured.

Timings are for one RTX 2060 SUPER (8 GB), float32.

---

## Credits

The method is Albert Ruehlman's. This repository is an independent implementation of the
paper, written to see whether it reproduces on a small open host and to record honestly
where it does and does not.

> Albert Ruehlman. *SuperBake: Installing Verified Facts into Transformer Weights by
> Direct Construction.* AMI Labs, July 2026.
> [doi:10.5281/zenodo.21502811](https://doi.org/10.5281/zenodo.21502811)

Section references throughout this README (§3.1, §3.4, §6, …) point at that paper. The
PDF is not redistributed here; get it from the DOI above.
