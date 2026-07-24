"""The SuperBake engine: harvest, construct, calibrate, verify, prune, deliver.

Stage order follows the paper's ordering law -- later writes shift earlier
measurements, so every harvest is taken on the model as it stands at that moment:

  A  harvest the stock model, choose L_code by measurement, write the code keys
  B  re-harvest with the codes live, measure each code's *arrival* direction at
     L_read, write the readout and chain ANDs keyed on it
  C  the closed loop: no loss, no gradients, just measured logit gaps
  D  verify as delivered, neutralise whatever failed, write the receipt
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

import numpy as np
import torch

from .arch import ModelAdapter
from .build import (and_form_leak, and_leak, code_directions, make_and_neuron,
                    make_code_neuron, make_push_neuron, push_direction, quiet_codes)
from .config import BakeConfig
from .facts import Fact
from .harvest import Harvester, Render, Renderer, self_prose
from .innocents import (CHAT, DECOY_NAMES, HELD_OUT_QUESTIONS, HELDOUT_KNOWN,
                        HELDOUT_PROSE, KNOWN_FACTS, PROSE)
from .keys import Whitener, build_keys, silu


# ------------------------------------------------------------------ structures ---

@dataclass
class Row:
    """One battery row: a rendered prompt, its target, and the neurons that serve it."""
    uid: str
    fid: str
    render: Render
    answer_ids: List[int]
    push_cols: Dict[int, int] = field(default_factory=dict)   # answer position -> column
    verified: bool = False
    verified_generation: bool = False
    detail: dict = field(default_factory=dict)


@dataclass
class Column:
    """A constructed push neuron the closed loop can rescale."""
    cid: int
    layer: int
    slot: int
    push: float
    role: str
    uid: str
    position: int
    rows: List[int] = field(default_factory=list)
    transfer: float = 0.35
    cap: float = 1e9
    leak_prose: float = 0.0
    form: str = "quadratic"          # 'quadratic' | 'and'
    key: object = None               # kept so the loop can rewrite the value column
    own: float = 0.0
    gate_key: object = None
    gate_own: float = 0.0
    n_suppress: int = 1
    last_push: Optional[float] = None
    last_gap: Optional[float] = None
    backfires: int = 0
    frozen: bool = False
    dead: bool = False


@dataclass
class Unit:
    """A fact in one direction (forward, or the reverse row of section 4)."""
    uid: str
    fact: Fact
    direction: str
    rows: List[int] = field(default_factory=list)
    code: Optional[np.ndarray] = None
    code_slots: List[int] = field(default_factory=list)
    code_clearance: float = 0.0
    arrival: float = 0.0
    built: bool = True
    reason: str = ""


class SuperBakeEngine:
    def __init__(self, adapter: ModelAdapter, config: BakeConfig):
        self.ad = adapter
        # the engine adapts a few knobs as it measures (tightening the code bank, for
        # instance), so it works on its own copy and never mutates the caller's config
        self.cfg = replace(config)
        self.log_lines: List[str] = []
        self.device = next(adapter.model.parameters()).device
        self.rng = np.random.default_rng(config.seed)

    def log(self, msg):
        self.log_lines.append(msg)
        if self.cfg.verbose:
            print(msg, flush=True)

    def _resolve_sites(self, n_layers):
        c = max(1, min(n_layers - 2, round(self.cfg.code_depth * n_layers)))
        r = max(c + self.cfg.site_min_gap,
                round(max(self.cfg.read_depth, self.cfg.read_min_depth) * n_layers))
        return c, min(r, n_layers - 1)

    # =============================================================== main entry ===
    def bake(self, facts, innocents_prose=None, innocents_chat=None, known_facts=None,
             referee_prose=None, referee_known=None):
        t0 = time.time()
        cfg, ad = self.cfg, self.ad
        prose = list(innocents_prose or PROSE)
        chat_inn = list(innocents_chat or CHAT)
        known = list(known_facts or KNOWN_FACTS)
        # the referees are held out from the harvest: a prose-NLL number measured on
        # text the engine used as a negative would be scored on its own training set
        self.referee_prose = list(referee_prose or HELDOUT_PROSE)
        self.referee_known = list(referee_known or HELDOUT_KNOWN)
        renderer = self.renderer = Renderer(ad.tok)
        L = ad.n_layers
        L_code, L_read = self._resolve_sites(L)
        self.log(f"[sites] depth={L}  nominal L_code={L_code}  L_read={L_read}")

        units, rows = self._build_battery(facts, renderer)
        self._rows = rows
        self.log(f"[battery] {len(units)} units, {len(rows)} rows over {len(facts)} facts")

        decoys = self._decoy_questions(facts, renderer) if cfg.decoy_negatives else []
        if decoys:
            self.log(f"[innocents] built {len(decoys)} near-miss questions "
                     f"(the same templates about people who were never baked)")
        if cfg.self_prose_samples:
            extra = self_prose(ad, cfg.self_prose_samples, cfg.self_prose_tokens,
                               cfg.batch_size, cfg.seed)
            self.log(f"[innocents] sampled {len(extra)} prose continuations from the "
                     f"stock model for the negative population")
            prose = prose + extra
        inn_texts = [renderer.chat(c, renderer.systems[1]) for c in chat_inn] + \
                    [renderer.plain(p) for p in prose] + \
                    [renderer.chat(p, renderer.systems[1]) for p in prose] + \
                    [renderer.chat(q, renderer.systems[1]) for q, _ in known] + \
                    [renderer.chat(q, renderer.systems[1]) for q in HELD_OUT_QUESTIONS] + \
                    decoys

        base_nll = self._prose_nll(self.referee_prose)
        base_known = self._known_recall(self.referee_known)
        self.base_known_nll = self._known_nll(self.referee_known)
        self.log(f"[referee] stock held-out prose NLL {base_nll:.4f}  "
                 f"known-fact {base_known}/{len(self.referee_known)}")
        self.base_nll, self.base_known = base_nll, base_known

        # ---- capacity ---------------------------------------------------------------
        n_mid = sum(max(0, len(r.answer_ids) - 1) for r in rows)
        per_site = len(rows) + n_mid
        E = int(max(cfg.min_slots, math.ceil(per_site * cfg.slot_headroom)))
        self.log(f"[capacity] appending E={E} silent slots to every MLP "
                 f"({ad.cfg.intermediate_size} -> {ad.cfg.intermediate_size + E})")
        ad.expand(E)
        self.base_i = ad.base_intermediate
        self._next_slot = {l: self.base_i for l in range(L)}
        self.used_slots = set()

        # ============================================ STAGE A: recognition + codes ===
        cand = [L_code]
        if cfg.auto_sites:
            lo, hi = max(2, int(0.12 * L)), L_read - cfg.site_min_gap
            cand = sorted(set(np.linspace(lo, hi, min(cfg.site_candidates, hi - lo + 1))
                              .round().astype(int).tolist()))
        read_cand = [L_read]
        if cfg.auto_sites:
            lo = max(cand[0] + cfg.site_min_gap, round(cfg.read_min_depth * L))
            read_cand = sorted(set(np.linspace(lo, L - 1, min(cfg.read_candidates,
                                                             L - lo)).round().astype(int).tolist()))
        layers = sorted(set(cand + read_cand + [L_read]))
        harv = Harvester(ad, layers, cfg.batch_size, self.device)
        row_texts = [r.render.text for r in rows]

        self.log("[stage A] harvesting the stock model")
        gen0 = harv.last_states(row_texts)
        inn0 = harv.last_states(inn_texts)
        row_unit = {ri: ui for ui, u in enumerate(units) for ri in u.rows}
        bulk_labels = [-1] * len(inn_texts) + [row_unit[i] for i in range(len(rows))]
        bulk0, owner0 = harv.all_states(inn_texts + row_texts, max_per_text=40,
                                        labels=bulk_labels)
        mid0, self.mid_index = self._answer_states(harv, rows, layers)
        self.mid_unit = np.array([row_unit[ri] for (ri, _p) in self.mid_index], dtype=int)

        if cfg.auto_sites:
            L_code = self._select_code_layer(rows, units, gen0, inn0, bulk0, owner0, cand)
            self.log(f"[stage A] measured recognition site -> L_code={L_code}")
        self.code_layer, self.read_layer = L_code, L_read

        n_code = 0
        if not cfg.use_codes:
            self.log("[stage A] code stage disabled; readouts will key on raw states")
        for attempt in range(cfg.code_retries + 1 if cfg.use_codes else 0):
            mark = self._begin_stage([L_code, L_read])
            for u in units:
                u.code_slots, u.built, u.reason, u.code_clearance = [], True, "", 0.0
            self._next_slot[L_code] = self.base_i
            self.used_slots = {x for x in self.used_slots if x[0] != L_code}
            n_code = self._write_codes(units, rows, gen0, inn0, bulk0, owner0, mid0, L_code)
            code_slots = [(L_code, sl) for u in units for sl in u.code_slots]
            self.code_scale = self._fit_scale(
                code_slots, cfg.prose_nll_tolerance * cfg.code_prose_share)
            if self._stage_referee(f"code keys (attempt {attempt+1})", mark, code_slots):
                break
            if attempt == cfg.code_retries:
                self.log("[stage A] code stage kept failing its referees; "
                         "delivering the stock model rather than damaged weights")
                n_code = 0
                for u in units:
                    u.built, u.reason = False, "code stage could not clear the referees"
                break
            cfg.code_magnitude *= 0.5
            cfg.prose_margin_ratio *= 1.6
            self.log(f"[stage A] tightening: code_magnitude={cfg.code_magnitude:.2f}, "
                     f"prose_margin_ratio={cfg.prose_margin_ratio:.2f}")

        # ================================ STAGE B: arrival, readouts and chains ======
        self.log("[stage B] re-harvesting with the codes live")
        read_cand = [x for x in read_cand if x > L_code] or [L_read]
        harv2 = Harvester(ad, read_cand, cfg.batch_size, self.device)
        gen_all = harv2.last_states(row_texts)
        inn_all = harv2.last_states(inn_texts)
        bulk1d, own1 = harv2.all_states(inn_texts + row_texts, max_per_text=40,
                                        labels=bulk_labels)
        mid_all = None
        if len(self.mid_index):
            mid_all, _ = self._answer_states(harv2, rows, read_cand)

        if len(read_cand) > 1:
            L_read = self._select_read_layer(rows, gen_all, inn_all, bulk1d, own1,
                                             read_cand)
            self.read_layer = L_read
            self.log(f"[stage B] measured delivery site -> L_read={L_read}")
        gen_after = gen_all[L_read].to(self.device)
        inn1 = inn_all[L_read].to(self.device)
        bulk1, owner1 = self._subsample(bulk1d[L_read], own1)
        mid_after = mid_all[L_read].to(self.device) if mid_all is not None else None
        gen_before = gen0[L_read].double().numpy()
        mid_before = mid0[L_read].double().numpy() if len(self.mid_index) else None

        mark = self._begin_stage([L_read])
        n_push = self._write_pushes(units, rows, gen_before, gen_after, mid_before,
                                    mid_after, inn1, bulk1, owner1, L_read)
        self._budget_caps(cfg.prose_nll_tolerance)
        self._stage_referee("readouts and chains", mark,
                            [(c.layer, c.slot) for c in self.columns if not c.dead])

        # ================================================= STAGE C: closed loop =====
        mark = self._begin_stage([L_read])
        self._calibrate_within_budget(rows, cfg.prose_nll_tolerance)
        self._stage_referee("calibration", mark,
                            [(c.layer, c.slot) for c in self.columns if not c.dead])

        # ============================================ STAGE D: verify and prune =====
        # Move into the delivered geometry *before* verifying. Trimming the appended
        # band changes the width of every MLP GEMM, and float accumulation order with
        # it, so a fact verified in a wider geometry is not strictly a fact verified in
        # the one the customer loads (the paper's section 3.1 lesson). Verify what ships.
        ad.prune_unused(self.used_slots)
        need = max(self._next_slot.values()) - self.base_i
        if need < E:
            ad.shrink_to(need)
            self.log(f"[deliver] trimmed the appended band {E} -> {need} slots "
                     f"(intermediate_size {ad.cfg.intermediate_size})")
            E = need

        # Neutralising a row can shift its neighbours (constructed banks interact
        # through the residual stream just as trained ones do), so the pruner runs to a
        # fixed point: prune, re-run the battery, prune whatever that broke.
        self.verify(rows, generation=cfg.verify_generation)
        for _ in range(cfg.prune_rounds):
            pruned = self.prune(rows, units)
            if not pruned:
                break
            self.log(f"[prune] neutralised {pruned} neurons; re-running the battery")
            self.verify(rows, generation=cfg.verify_generation)

        final_nll = self._prose_nll(self.referee_prose)
        final_known = self._known_recall(self.referee_known)
        answers = {u.fact.answer for u in units} | {u.fact.reverse_answer for u in units}
        self.neighbour_leak = self._neighbour_leak(HELD_OUT_QUESTIONS, answers)
        if self.neighbour_leak:
            self.log(f"[referee] {len(self.neighbour_leak)}/{len(HELD_OUT_QUESTIONS)} "
                     f"never-baked neighbour questions now answer with a baked fact")
        self.receipt = self._receipt(units, rows, base_nll, final_nll, base_known,
                                     final_known, L_code, L_read, E, n_code, n_push,
                                     time.time() - t0)
        s = self.receipt["summary"]
        self.log(f"[done] {s['verified_rows']}/{s['rows']} rows, "
                 f"{s['verified_facts']}/{s['facts']} facts, prose NLL "
                 f"{base_nll:.4f} -> {final_nll:.4f} ({final_nll-base_nll:+.4f}), "
                 f"known {base_known} -> {final_known}, {time.time()-t0:.1f}s")
        return self.receipt

    # ------------------------------------------------------------------ battery --
    def _build_battery(self, facts, renderer):
        units, rows = [], []
        h = Harvester(self.ad, [], self.cfg.batch_size, self.device)
        for f in facts:
            for direction in ("forward", "reverse"):
                if direction == "reverse" and not (f.reverse_question and f.reverse_answer):
                    continue
                rends = [r for r in renderer.battery(f, f.variants) if r.kind == direction]
                u = Unit(uid=f"{f.fid}|{direction}", fact=f, direction=direction)
                for r in rends:
                    ans = (" " + r.answer.lstrip()) if r.category == "plain" else r.answer
                    ids = h.answer_token_ids(r.text, ans, self.cfg.max_answer_tokens)
                    if not ids:
                        continue
                    u.rows.append(len(rows))
                    rows.append(Row(uid=u.uid, fid=f.fid, render=r, answer_ids=list(ids)))
                if u.rows:
                    units.append(u)
        return units, rows

    def _decoy_questions(self, facts, renderer):
        """Each fact's own question, asked about someone who does not exist.

        These are the nearest neighbours an installed key has in question space. If they
        are not in the negative pool the key only learns to tell the *installed*
        subjects apart, and the delivered model answers confidently about the first
        plausible stranger it meets.
        """
        rng = np.random.default_rng(self.cfg.seed + 1)
        out, seen = [], set()
        for f in facts:
            if not f.subject or f.subject not in f.question:
                continue
            picks = rng.choice(len(DECOY_NAMES), min(self.cfg.decoy_negatives,
                                                     len(DECOY_NAMES)), replace=False)
            for i in picks:
                q = f.question.replace(f.subject, DECOY_NAMES[i])
                if q not in seen:
                    seen.add(q)
                    out.append(renderer.chat(q, renderer.systems[1]))
        return out

    def _answer_states(self, harv, rows, layers):
        """Teacher-forced mid-answer states, for the chain keys."""
        out = {l: [] for l in layers}
        index = []
        for ri, r in enumerate(rows):
            if len(r.answer_ids) < 2:
                continue
            st = harv.answer_states(r.render.text, r.answer_ids)
            for pos in range(1, len(r.answer_ids)):
                index.append((ri, pos))
                for l in layers:
                    out[l].append(st[l][pos])
        if not index:
            return {l: torch.zeros(0, self.ad.hidden) for l in layers}, []
        return {l: torch.stack(v) for l, v in out.items()}, index

    # ------------------------------------------------------------------- stage A --
    def _select_code_layer(self, rows, units, gen0, inn0, bulk0, owner0, cand):
        cfg = self.cfg
        best, best_score = cand[0], -1e9
        sub = units[:: max(1, len(units) // 12)]
        for l in cand:
            b, bo = self._subsample(bulk0[l], owner0, 3000)
            bo_t = torch.as_tensor(bo, device=self.device)
            wh = Whitener(torch.cat([gen0[l], inn0[l]]).to(self.device), b,
                          cfg.key_rank, cfg.key_shrink, cfg.sigma_mix, device=self.device)
            g = gen0[l].to(self.device)
            i = inn0[l].to(self.device)
            cover, leaks = [], []
            for u in sub:
                ui = units.index(u)
                own = g[u.rows]
                neg = g[[k for k in range(len(rows)) if k not in set(u.rows)]]
                kb = build_keys(wh, own, torch.cat([neg, b[(bo_t != ui) & (bo_t >= 0)]]),
                                i, b[bo_t < 0], cfg.per_row_keys, cfg.carrier_perp)
                cover.append(len(kb.clean(cfg.fact_margin_ratio, cfg.prose_margin_ratio,
                                          cfg.clearance_floor)) / len(kb))
                leaks += list(kb.ratio)
            cov, leak = float(np.mean(cover)), float(np.median(leaks))
            score = cov - 0.2 * min(leak, 4.0)
            self.log(f"    layer {l:3d}: key coverage {cov:.2f}  median leak ratio {leak:.3f}")
            if score > best_score:
                best, best_score = l, score
        return best

    def _write_codes(self, units, rows, gen0, inn0, bulk0, owner0, mid0, L_code):
        cfg, ad = self.cfg, self.ad
        pops = [gen0[L_code]]
        if len(self.mid_index):
            pops.append(mid0[L_code])
        pops.append(inn0[L_code])
        b, bo = self._subsample(bulk0[L_code], owner0)
        wh = self.wh_code = Whitener(torch.cat(pops).to(self.device), b, cfg.key_rank,
                                     cfg.key_shrink, cfg.sigma_mix, device=self.device)
        codes = code_directions(len(units), ad.hidden, wh.EV, cfg.code_subspace, cfg.seed)
        codes = self._quiet_codes(codes)
        g = gen0[L_code].to(self.device)
        i = inn0[L_code].to(self.device)
        m = mid0[L_code].to(self.device) if len(self.mid_index) else None
        bo_t = torch.as_tensor(bo, device=self.device)
        prose_bulk = b[bo_t < 0]          # innocent text only: the real prose pool
        caps = (cfg.max_leak_fact, cfg.max_leak_inn)

        written, mags, clears, unbuilt = 0, [], [], []
        for ui, u in enumerate(units):
            own_rows = set(u.rows)
            other = [k for k in range(len(rows)) if k not in own_rows]
            neg_parts = [g[other]]
            mine = np.where(self.mid_unit == ui)[0] if m is not None else np.array([], int)
            if m is not None and (self.mid_unit != ui).any():
                neg_parts.append(m[torch.as_tensor(self.mid_unit != ui, device=self.device)])
            # another unit's *token positions* are fact negatives, not prose: they are
            # question contexts, and a leak there costs at most a wrong answer
            neg_parts.append(b[(bo_t != ui) & (bo_t >= 0)])
            neg = torch.cat(neg_parts)
            bneg = prose_bulk
            u.code = codes[ui]

            banks = [self._cover(wh, g[u.rows], neg, i, bneg, caps)]
            if cfg.code_answer_keys and len(mine):
                mine_t = torch.as_tensor(mine, device=self.device, dtype=torch.long)
                banks.append(self._cover(wh, m[mine_t], neg, i, bneg, caps))
            def allowance(item):
                _lf, li, lp, lpx = self._quad_leaks(item)
                return min(cfg.code_magnitude,
                           cfg.prose_code_budget / max(lp, 1e-9),
                           cfg.prose_code_budget_max / max(lpx, 1e-9),
                           cfg.inn_code_budget / max(li, 1e-9))
            allow = [(allowance(it), ci, ki)
                     for ci, cov in enumerate(banks) for ki, it in enumerate(cov)]
            floor = cfg.code_magnitude * cfg.min_code_fraction
            # a unit with no code at all is useless, so its single best key is always
            # written even if the prose budget only allows a whisper
            best = max(allow)[1:] if allow and max(allow)[0] < floor else None
            for ci, cov in enumerate(banks):
                for ki, item in enumerate(cov):
                    mag = allowance(item)
                    if mag < floor and (ci, ki) != best:
                        continue
                    slot = self._alloc(L_code)
                    u.code_slots.append(slot)
                    ad.write(make_code_neuron(L_code, slot, item["key"], item["own"],
                                              u.code, cfg.gate_drive, mag,
                                              {"uid": u.uid}))
                    written += 1
                    mags.append(mag)
                    clears.append(item["own"])
            if not u.code_slots:
                u.built, u.reason = False, "no code key cleared its negatives"
                unbuilt.append(u.uid)
            else:
                u.code_clearance = float(np.median(clears[-len(u.code_slots):]))
        alive = [u for u in units if u.built]
        self.log(f"[stage A] wrote {written} code neurons at layer {L_code} for "
                 f"{len(alive)}/{len(units)} units "
                 f"({written/max(len(alive),1):.1f} keys per unit); "
                 f"median code magnitude {np.median(mags) if mags else 0:.2f}"
                 + (f"; unbuildable: {unbuilt[:4]}" if unbuilt else ""))
        return written

    # ------------------------------------------------------------------- stage B --
    def _select_read_layer(self, rows, gen_all, inn_all, bulk_all, owner, cand):
        """Measure where a constructed push actually arrives.

        Section 3.5 calls the attenuation of a push written at the readout site its
        transfer, f-hat. Rather than assume it, the engine writes a throwaway probe
        neuron at each candidate site, reads the logit gap it buys, and removes it. The
        site that delivers the most gap per unit of prose leak wins -- which is the same
        reasoning that puts the paper's rescue bank one RMSNorm from the logits (3.7).
        """
        cfg = self.cfg
        sample = list(range(0, len(rows), max(1, len(rows) // 8)))[:8]
        base = self.measure_gaps([rows[i] for i in sample])
        best, best_score = cand[0], -1e9
        for l in cand:
            b, bo = self._subsample(bulk_all[l], owner, 3000)
            wh = Whitener(torch.cat([gen_all[l], inn_all[l]]).to(self.device), b,
                          cfg.key_rank, cfg.key_shrink, cfg.sigma_mix, device=self.device)
            g = gen_all[l].to(self.device)
            probe_slots, leaks = [], []
            for n, ri in enumerate(sample):
                kb = build_keys(wh, g[[ri]], g[[k for k in range(len(rows)) if k != ri]],
                                inn_all[l].to(self.device), b, True, cfg.carrier_perp,
                                bulk_quantile=cfg.bulk_quantile)
                if kb.own[0] <= 0:
                    continue
                leaks.append(self._leak_of(kb, 0, kb.own[0], "bulk"))
                tgt = rows[ri].answer_ids[0]
                d = push_direction(self._u_eff(tgt), [], 0.0,
                                   self._unembed_basis(cfg.push_unembed_null)
                                   if cfg.push_unembed_null else None)
                slot = self._alloc(l)
                self.ad.write(make_push_neuron(l, slot, kb.keys[0], float(kb.own[0]),
                                               cfg.gate_drive, d, cfg.probe_push,
                                               "probe", {}))
                probe_slots.append((slot, n))
            if not probe_slots:
                continue
            after = self.measure_gaps([rows[i] for i in sample])
            f = float(np.median([(after[n][0] - base[n][0]) / cfg.probe_push
                                 for _s, n in probe_slots]))
            for slot, _n in probe_slots:
                self.ad.neutralize(l, slot)
                self.used_slots.discard((l, slot))
            self._next_slot[l] = min(sl for sl, _ in probe_slots)
            leak = float(np.median(leaks)) if leaks else 1.0
            score = f / max(leak, 1e-4)
            self.log(f"    layer {l:3d}: transfer f-hat {f:.3f} logits per unit push, "
                     f"prose leak {leak:.4f}, score {score:.0f}")
            if score > best_score:
                best, best_score = l, score
        return best


    def _write_pushes(self, units, rows, gen_before, gen_after, mid_before, mid_after,
                      inn1, bulk1, owner1, L_read):
        """Readouts and chains.

        Two forms are available for every constructed neuron and the engine takes
        whichever *measures* cleaner on prose:

          quadratic  gate == up == the whitened state key. One ratio, squared (6).
          AND        gate = the unit's arrived code, up = the state key. Two independent
                     ratios (3.4). Ordinary text carries essentially none of the code, so
                     wherever the code arrives strongly this collapses the prose factor
                     rather than merely squaring it.
        """
        cfg, ad = self.cfg, self.ad
        pops = [gen_after] + ([mid_after] if mid_after is not None else []) + [inn1]
        wh = self.wh_read = Whitener(torch.cat(pops), bulk1, cfg.key_rank,
                                     cfg.key_shrink, cfg.sigma_mix, device=self.device)
        owner1_t = torch.as_tensor(owner1, device=self.device)
        prose_bulk = bulk1[owner1_t < 0]
        self.competitors = self._measure_competitors(
            rows, max(cfg.suppress_escalate) if cfg.suppress_escalate else cfg.suppress_top_k)
        self.columns: List[Column] = []
        caps = (cfg.max_leak_fact, cfg.max_leak_inn)
        n_read = n_chain = uncovered = n_and = n_codequad = 0
        prose_leaks = []
        gb = torch.as_tensor(gen_before, device=self.device, dtype=torch.float32)
        mb = (torch.as_tensor(mid_before, device=self.device, dtype=torch.float32)
              if mid_before is not None else None)

        for ui, u in enumerate(units):
            if not u.built:
                continue
            own_rows = set(u.rows)
            other = [k for k in range(len(rows)) if k not in own_rows]
            mine = np.where(self.mid_unit == ui)[0] if mid_after is not None else np.array([], int)
            mine_t = torch.as_tensor(mine, device=self.device, dtype=torch.long)
            notmine = (self.mid_unit != ui) if mid_after is not None else None
            notmine_t = (torch.as_tensor(notmine, device=self.device)
                         if notmine is not None else None)
            bneg = prose_bulk
            other_bulk = bulk1[(owner1_t != ui) & (owner1_t >= 0)]

            delta = gen_after[u.rows].mean(0) - gb[u.rows].mean(0)
            if len(mine):
                delta = 0.5 * delta + 0.5 * (mid_after[mine_t].mean(0) - mb[mine_t].mean(0))
            u.arrival = float(delta.norm())

            gate = None
            if cfg.and_readout and u.arrival > 0:
                k_gate = wh.key(wh.mu + delta, cfg.carrier_perp)
                def gs(A):
                    return wh.score(A, k_gate).double().cpu().numpy().reshape(-1)
                neg_gate = float(gs(gen_after[other]).max())
                if notmine_t is not None and notmine.any():
                    neg_gate = max(neg_gate, float(gs(mid_after[notmine_t]).max()))
                gate = dict(key=wh.as_numpy(k_gate),
                            own_q=gs(gen_after[u.rows]),
                            own_m=gs(mid_after[mine_t]) if len(mine) else None,
                            neg=neg_gate, inn=float(gs(inn1).max()),
                            bulk=float(np.quantile(gs(bneg), cfg.bulk_quantile)) if len(bneg) else -np.inf,
                            bulk_max=float(gs(bneg).max()) if len(bneg) else -np.inf)

            def emit(item, ids, pos_of, role, gate_own):
                nonlocal uncovered, n_and, n_codequad
                own = item["own"]
                # Three constructions are available and the engine takes whichever
                # *measures* cleanest on prose. Their leaks are, per negative class,
                # the state ratio squared, the code ratio squared, and the product of
                # the two -- so the AND only wins when the two keys are strong against
                # different classes, which is exactly when section 3.4 wants it.
                cands = [("quadratic", self._quad_leaks(item))]
                usable = gate is not None and gate_own is not None and gate_own > 0
                if usable:
                    D = cfg.gate_drive
                    gr = lambda k: max(gate[k], 0.0) / gate_own
                    ur = lambda k: max(item[k], 0.0) / max(own, 1e-9)
                    cands.append(("code", tuple(and_leak(D, gr(k), gr(k))
                                                for k in ("neg", "inn", "bulk", "bulk_max"))))
                    cands.append(("and", tuple(and_form_leak(D, gr(k), ur(k))
                                               for k in ("neg", "inn", "bulk", "bulk_max"))))
                ok_caps = [c for c in cands
                           if c[1][0] <= cfg.max_leak_fact * cfg.cover_relax[-1]
                           and c[1][1] <= cfg.max_leak_inn * cfg.cover_relax[-1]]
                form, leaks = min(ok_caps or cands, key=lambda c: c[1][2])
                lf, li, lp, lpx = leaks
                if lf > cfg.max_leak_fact * cfg.cover_relax[-1] or li > cfg.max_leak_inn * cfg.cover_relax[-1]:
                    uncovered += len(ids)
                    return False
                cap = min(cfg.push_cap,
                          cfg.prose_push_budget / max(lp, 1e-9),
                          cfg.prose_push_budget_max / max(lpx, 1e-9),
                          cfg.inn_push_budget / max(li, 1e-9))
                if cap < cfg.min_push:
                    uncovered += len(ids)
                    return False
                start = min(cfg.push_init, cap)
                lead = ids[0]
                d = self._push_dir(lead, pos_of[lead], cfg.suppress_top_k)
                slot = self._alloc(L_read)
                meta = {"uid": u.uid, "rows": ids, "form": form}
                if form == "and":
                    ad.write(make_and_neuron(L_read, slot, gate["key"], gate_own,
                                             item["key"], own, cfg.gate_drive, d,
                                             start, role, meta))
                    n_and += 1
                elif form == "code":
                    ad.write(make_push_neuron(L_read, slot, gate["key"], gate_own,
                                              cfg.gate_drive, d, start, role, meta))
                    n_codequad += 1
                else:
                    ad.write(make_push_neuron(L_read, slot, item["key"], own,
                                              cfg.gate_drive, d, start, role, meta))
                col = Column(cid=len(self.columns), layer=L_read, slot=slot, push=start,
                             role=role, uid=u.uid, position=pos_of[lead], rows=list(ids),
                             transfer=cfg.transfer_init, cap=float(cap),
                             leak_prose=float(lp), form=form,
                             key=(gate["key"] if form == "code" else item["key"]),
                             own=(gate_own if form == "code" else own),
                             gate_key=(gate["key"] if form == "and" else None),
                             gate_own=(gate_own if form == "and" else 0.0))
                self.columns.append(col)
                for r in ids:
                    rows[r].push_cols.setdefault(pos_of[r], col.cid)
                prose_leaks.append(lp)
                return True

            neg_q = torch.cat([gen_after[other], other_bulk])
            for item in self._cover(wh, gen_after[u.rows], neg_q, inn1, bneg, caps):
                ids = [u.rows[k] for k in item["served"]]
                g_own = (float(min(gate["own_q"][k] for k in item["served"]))
                         if gate is not None else None)
                if emit(item, ids, {r: 0 for r in ids}, "readout", g_own):
                    n_read += 1

            if len(mine):
                # chains are grouped by answer position: a transition is the same
                # transition whichever phrasing led to it
                nm = torch.cat(([mid_after[notmine_t]] if notmine.any() else []) + [other_bulk])
                by_pos = {}
                for local, gidx in enumerate(mine):
                    by_pos.setdefault(self.mid_index[gidx][1], []).append(local)
                for pos, locals_ in sorted(by_pos.items()):
                    sel = mine_t[torch.as_tensor(locals_, device=self.device, dtype=torch.long)]
                    for item in self._cover(wh, mid_after[sel], nm, inn1, bneg, caps):
                        ids = [self.mid_index[mine[locals_[k]]][0] for k in item["served"]]
                        g_own = (float(min(gate["own_m"][locals_[k]] for k in item["served"]))
                                 if gate is not None and gate["own_m"] is not None else None)
                        if emit(item, ids, {r: pos for r in ids}, "chain", g_own):
                            n_chain += 1

        self.log(f"[stage B] wrote {n_read} readout + {n_chain} chain neurons at layer "
                 f"{L_read} ({n_codequad} keyed on the code alone, {n_and} code-gated "
                 f"ANDs, {uncovered} row-positions left uncovered); median prose leak "
                 f"{np.median(prose_leaks) if prose_leaks else 0:.4f}, median code "
                 f"arrival {np.median([u.arrival for u in units if u.built]):.2f}")
        return n_read + n_chain

    def _push_dir(self, row_index, pos, top_k):
        """Answer direction minus the measured competitors (3.4)."""
        r = self._rows[row_index]
        tgt = r.answer_ids[pos]
        comps = self.competitors[row_index][pos][:max(1, top_k)]
        basis = (self._unembed_basis(self.cfg.push_unembed_null)
                 if self.cfg.push_unembed_null else None)
        return push_direction(self._u_eff(tgt), [self._u_eff(c) for c in comps],
                              self.cfg.suppress_gamma, basis)

    @torch.no_grad()
    def _rewrite_direction(self, col, top_k):
        """Re-aim a stubborn column at more of its competitors (3.5).

        Multi-token suppression is not a default: splitting the push across four
        directions weakens every row to help the few that need it. It is applied to the
        rows the loop cannot close, which is what the paper describes.
        """
        d = self._push_dir(col.rows[0], col.position, top_k)
        a_ref = silu(self.cfg.gate_drive) * (1.0 if col.form == "and"
                                             else self.cfg.gate_drive)
        v = torch.from_numpy(d * (col.push / a_ref)).float()
        self.ad.set_value(col.layer, col.slot, v)
        col.n_suppress = top_k

    # ------------------------------------------------------------- closed loop --
    def measure_gaps(self, rows):
        """gap = logit(target) - best competing logit, per row per answer position."""
        bs = self.cfg.batch_size
        h = Harvester(self.ad, [], bs, self.device)
        gaps = []
        for i in range(0, len(rows), bs):
            chunk = rows[i:i + bs]
            lgs = h.batch_answer_logits([r.render.text for r in chunk],
                                        [r.answer_ids for r in chunk])
            for r, lg in zip(chunk, lgs):
                g = []
                for j, tgt in enumerate(r.answer_ids):
                    v = lg[j]
                    t = v[tgt].item()
                    v2 = v.clone()
                    v2[tgt] = -1e9
                    g.append(t - v2.max().item())
                gaps.append(g)
        return gaps

    def _calibrate_within_budget(self, rows, budget):
        """Run the closed loop, then hold it to the prose budget and run it again.

        A single linear extrapolation under-predicts the cost of a big push, because
        the NLL response to a perturbation is superlinear. So the budget is enforced the
        way everything else here is: measure, tighten, measure again. Each round shrinks
        the per-column ceilings and re-calibrates inside them, which keeps the rows the
        budget can actually afford instead of scaling the whole bank into uselessness.
        """
        cfg = self.cfg
        for rnd in range(cfg.budget_rounds):
            self.calibrate(rows)
            # both referees expressed on the prose budget's scale so one number drives
            # the tightening
            d = max(self._prose_nll(self.referee_prose) - self.base_nll,
                    (self._known_nll(self.referee_known) - self.base_known_nll)
                    * budget / max(cfg.known_nll_budget, 1e-9))
            if d <= budget * cfg.budget_slack or rnd == cfg.budget_rounds - 1:
                if d > budget:
                    live = [(c.layer, c.slot) for c in self.columns if not c.dead]
                    f = self._fit_scale(live, budget)
                    for c in self.columns:
                        c.push *= f
                break
            f = float(np.clip((budget / max(d, 1e-9)) ** 0.7, 0.15, 0.95))
            self.log(f"[budget] the calibrated bank costs {d:+.4f} nats > {budget:.4f}; "
                     f"tightening every ceiling by {f:.2f} and re-calibrating")
            for c in self.columns:
                if c.dead:
                    continue
                c.cap *= f
                if c.push > c.cap:
                    self.ad.rescale_value(c.layer, c.slot, c.cap / c.push)
                    c.push = c.cap
                c.frozen = False
                c.backfires = 0

    def calibrate(self, rows):
        """Section 3.5: no loss function, no gradients -- a secant on measured gaps."""
        cfg = self.cfg
        if not self.columns:
            return
        gaps = self.measure_gaps(rows)
        for rnd in range(cfg.calib_rounds):
            moved = escalated = 0
            # readout repair before chain repair: a readout push at the question
            # position propagates through attention and un-wins repaired transitions
            for phase in ("readout", "chain"):
                todo = []
                for col in self.columns:
                    if col.role != phase or col.frozen or col.dead:
                        continue
                    deficit = -1e9
                    for ri in col.rows:
                        row_gaps = gaps[ri]
                        if col.position >= len(row_gaps):
                            continue
                        # front-to-back: transition k lives inside the context of k+1
                        first_bad = next((p for p, x in enumerate(row_gaps)
                                          if x < cfg.target_gap), None)
                        if first_bad is None or col.position > first_bad:
                            continue
                        deficit = max(deficit, cfg.target_gap - row_gaps[col.position])
                    if deficit > 0:
                        todo.append((col, deficit))
                if not todo:
                    continue
                for col, deficit in todo:
                    step = deficit / max(col.transfer, cfg.transfer_min)
                    new_push = min(col.push + step, col.cap)
                    if new_push <= col.push * 1.0001:
                        # out of push budget: the only lever left is to suppress more
                        nxt = [k for k in cfg.suppress_escalate if k > col.n_suppress]
                        if nxt:
                            self._rewrite_direction(col, nxt[0])
                            escalated += 1
                        else:
                            col.frozen = True
                        continue
                    col.last_push, col.last_gap = col.push, min(
                        gaps[ri][col.position] for ri in col.rows
                        if col.position < len(gaps[ri]))
                    self.ad.rescale_value(col.layer, col.slot, new_push / col.push)
                    col.push = new_push
                    moved += 1
                gaps = self.measure_gaps(rows)
                backfired = False
                for col, _ in todo:
                    if col.last_push is None or col.frozen:
                        continue
                    dgap = min(gaps[ri][col.position] for ri in col.rows
                               if col.position < len(gaps[ri])) - col.last_gap
                    dpush = col.push - col.last_push
                    if dpush > 1e-9 and dgap > 0:
                        f = dgap / dpush
                        col.transfer = float(np.clip(0.5 * col.transfer + 0.5 * f,
                                                     cfg.transfer_min, cfg.transfer_max))
                    if dgap < -1e-6:                       # backfire guard
                        col.backfires += 1
                        self.ad.rescale_value(col.layer, col.slot, cfg.backfire_shrink)
                        col.push *= cfg.backfire_shrink
                        backfired = True
                        # a stubborn row is usually losing to a token we are not
                        # suppressing: widen its suppression before freezing it (3.5)
                        nxt = [k for k in cfg.suppress_escalate if k > col.n_suppress]
                        if nxt:
                            self._rewrite_direction(col, nxt[0])
                            escalated += 1
                        elif col.backfires >= cfg.max_backfires:
                            col.frozen = True              # two-backfire freeze
                if backfired or escalated:
                    gaps = self.measure_gaps(rows)
            ok = sum(1 for g in gaps if min(g) > 0)
            med = float(np.median([min(g) for g in gaps]))
            stuck = {"no-neuron": 0, "capped": 0, "frozen": 0, "other": 0}
            for ri, g in enumerate(gaps):
                if min(g) > 0:
                    continue
                pos = int(np.argmin(g))
                cid = rows[ri].push_cols.get(pos)
                if cid is None:
                    stuck["no-neuron"] += 1
                elif self.columns[cid].push >= self.columns[cid].cap * 0.999:
                    stuck["capped"] += 1
                elif self.columns[cid].frozen:
                    stuck["frozen"] += 1
                else:
                    stuck["other"] += 1
            self.log(f"[loop] round {rnd+1}: {ok}/{len(rows)} rows positive, "
                     f"median worst gap {med:+.2f}, {moved} moved, "
                     f"{escalated} re-aimed, failing: {stuck}")
            if (not moved and not escalated) or (ok == len(rows) and med >= cfg.target_gap):
                break

    # ------------------------------------------------------------- verification --
    def verify(self, rows, generation=True):
        gaps = self.measure_gaps(rows)
        for r, g in zip(rows, gaps):
            r.verified = all(x > 0 for x in g)
            r.detail["gaps"] = [round(x, 3) for x in g]
        if generation:
            self._verify_generation(rows)
            for r in rows:
                r.verified = r.verified and r.verified_generation
        n = sum(r.verified for r in rows)
        self.log(f"[verify] {n}/{len(rows)} rows verified"
                 + (" (teacher-forced and greedy)" if generation else " (teacher-forced)"))
        return n

    @torch.no_grad()
    def _verify_generation(self, rows):
        """Greedy re-generation, which catches chain deaths teacher forcing hides."""
        tok = self.ad.tok
        bs = self.cfg.batch_size
        pad = tok.pad_token_id
        for i in range(0, len(rows), bs):
            chunk = rows[i:i + bs]
            enc = [tok(r.render.text, add_special_tokens=False)["input_ids"] for r in chunk]
            n = max(len(e) for e in enc)
            ids = torch.full((len(enc), n), pad, dtype=torch.long)
            mask = torch.zeros((len(enc), n), dtype=torch.long)
            for b, e in enumerate(enc):
                ids[b, n - len(e):] = torch.tensor(e)
                mask[b, n - len(e):] = 1
            out = self.ad.model.generate(input_ids=ids.to(self.device),
                                         attention_mask=mask.to(self.device),
                                         max_new_tokens=max(len(r.answer_ids) for r in chunk),
                                         do_sample=False, pad_token_id=pad)
            gen = out[:, n:]
            for b, r in enumerate(chunk):
                got = gen[b, :len(r.answer_ids)].tolist()
                r.verified_generation = got == r.answer_ids
                r.detail["generated"] = tok.decode(gen[b], skip_special_tokens=True)

    # ------------------------------------------------------------------- pruner --
    def prune(self, rows, units):
        """Failed != absent: every row that fails verification is neutralised."""
        n = 0
        for col in self.columns:
            if col.dead or not col.rows:
                continue
            if all(not rows[ri].verified for ri in col.rows):
                self.ad.neutralize(col.layer, col.slot)
                self.used_slots.discard((col.layer, col.slot))
                col.dead = True
                n += 1
        for u in units:                       # shared code neurons: only if all readers died
            if u.code_slots and all(not rows[ri].verified for ri in u.rows):
                for s in u.code_slots:
                    self.ad.neutralize(self.code_layer, s)
                    self.used_slots.discard((self.code_layer, s))
                    n += 1
                u.code_slots = []
        return n


    # ---------------------------------------------------------------- key cover --
    def _cover(self, wh, own_states, neg, inn, bulk, caps, relax=None):
        """Cover every render, relaxing the fact/innocent caps only where needed."""
        out, done = [], set()
        n = len(own_states)
        for mult in (relax or self.cfg.cover_relax):
            if len(done) == n:
                break
            todo = [i for i in range(n) if i not in done]
            for item in self._cover_pass(wh, own_states, neg, inn, bulk,
                                         (caps[0] * mult, caps[1] * mult), todo):
                out.append(item)
                done.update(item["served"])
        return out

    def _cover_pass(self, wh, own_states, neg, inn, bulk, caps, todo):
        """Allocate the fewest keys that cover the renders in `todo`.

        The paper's per-row law exists because a group-mean key is thresholded at the
        worst phrasing and oversized for the rest. But every extra neuron also
        contributes its own sub-threshold leak, and section 5's finding is that those
        leaks *sum* -- for constructed banks exactly as for trained ones. So keys are
        spent where measurement says they are needed: try the pooled key, keep the
        renders it genuinely serves, and give each remaining render its own key.
        """
        cfg = self.cfg
        n = len(own_states)
        remaining = list(todo)
        out = []
        while remaining:
            pooled = not out and len(remaining) == n
            src = own_states if pooled else own_states[[remaining[0]]]
            kb = build_keys(wh, src, neg, inn, bulk, per_row=not pooled,
                            carrier_perp=cfg.carrier_perp,
                            bulk_quantile=cfg.bulk_quantile)
            k = torch.as_tensor(kb.keys[0], device=wh.device, dtype=torch.float32)
            sc = wh.score(own_states, k).double().cpu().numpy().reshape(-1)
            served = [i for i in remaining
                      if sc[i] > 0 and self._leaks_ok(kb, 0, sc[i], caps)]
            if not served and pooled:
                # the pooled key covered nothing: fall straight through to per-row
                kb = build_keys(wh, own_states[[remaining[0]]], neg, inn, bulk,
                                per_row=True, carrier_perp=cfg.carrier_perp,
                                bulk_quantile=cfg.bulk_quantile)
                k = torch.as_tensor(kb.keys[0], device=wh.device, dtype=torch.float32)
                sc = wh.score(own_states, k).double().cpu().numpy().reshape(-1)
                served = [i for i in remaining
                          if sc[i] > 0 and self._leaks_ok(kb, 0, sc[i], caps)]
            if not served:
                remaining.pop(0)              # this render cannot be built at this cap
                continue
            out.append(dict(key=kb.keys[0], own=float(min(sc[i] for i in served)),
                            served=served, neg=float(kb.neg[0]), inn=float(kb.inn[0]),
                            bulk=float(kb.bulk[0]), bulk_max=float(kb.bulk_max[0])))
            remaining = [i for i in remaining if i not in served]
        return out

    def _quad_leaks(self, item, own=None):
        """(fact, innocent, prose-tail, prose-worst) leak of the quadratic form."""
        o = max(own if own is not None else item["own"], 1e-9)
        D = self.cfg.gate_drive
        return tuple(and_leak(D, max(item[k], 0.0) / o, max(item[k], 0.0) / o)
                     for k in ("neg", "inn", "bulk", "bulk_max"))

    def _leak_of(self, kb, j, own, which):
        v = {"neg": kb.neg, "inn": kb.inn, "bulk": kb.bulk,
             "bulk_max": kb.bulk_max}[which][j]
        r = max(float(v), 0.0) / max(own, 1e-9)
        return and_leak(self.cfg.gate_drive, r, r)

    def _leaks_ok(self, kb, j, own, caps):
        return (self._leak_of(kb, j, own, "neg") <= caps[0] and
                self._leak_of(kb, j, own, "inn") <= caps[1])

    # ----------------------------------------------------------------- referees --
    @torch.no_grad()
    def _prose_nll(self, texts):
        tok = self.ad.tok
        tot = cnt = 0.0
        for t in texts:
            ids = tok(t, return_tensors="pt").to(self.device)
            out = self.ad.model(**ids, labels=ids["input_ids"])
            n = ids["input_ids"].shape[1] - 1
            tot += out.loss.item() * n
            cnt += n
        return tot / max(cnt, 1)

    @torch.no_grad()
    def _neighbour_leak(self, questions, answers):
        """Do questions we never baked now answer with a baked fact?

        The nearest neighbours of an installed key in question space are questions of
        the same shape about people who do not exist. A constructed bank that answers
        those has not stored a fact, it has widened a template, so the count is measured
        and reported rather than assumed away.
        """
        tok = self.ad.tok
        hits = []
        for q in questions:
            p = self.renderer.chat(q, self.renderer.systems[1])
            ids = tok(p, return_tensors="pt", add_special_tokens=False).to(self.device)
            out = self.ad.model.generate(**ids, max_new_tokens=16, do_sample=False,
                                         pad_token_id=tok.pad_token_id)
            txt = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
            bad = sorted({a for a in answers if a and a.lower() in txt.lower()})
            if bad:
                hits.append({"question": q, "generated": txt.strip(), "baked_answers": bad})
        return hits

    @torch.no_grad()
    def _known_nll(self, known):
        """Teacher-forced NLL of the held-out known answers.

        Recall is an integer and a budget cannot steer on it. The NLL of the same
        answers is continuous, moves first, and is what the global scale fit can
        actually act on -- so held knowledge gets a referee with a gradient of its own,
        without any gradient being taken.
        """
        h = Harvester(self.ad, [], self.cfg.batch_size, self.device)
        prompts, targets = [], []
        for q, a in known:
            p = self.renderer.chat(q, self.renderer.systems[1])
            ids = h.answer_token_ids(p, a if a.startswith(" ") else " " + a, 8)
            if ids:
                prompts.append(p)
                targets.append(ids)
        if not prompts:
            return 0.0
        tot = n = 0.0
        for i in range(0, len(prompts), self.cfg.batch_size):
            lgs = h.batch_answer_logits(prompts[i:i + self.cfg.batch_size],
                                        targets[i:i + self.cfg.batch_size])
            for lg, tg in zip(lgs, targets[i:i + self.cfg.batch_size]):
                lp = torch.log_softmax(lg, -1)
                tot += float(-lp[torch.arange(len(tg)), torch.tensor(tg, device=lp.device)].sum())
                n += len(tg)
        return tot / max(n, 1.0)

    @torch.no_grad()
    def _known_recall(self, known):
        tok = self.ad.tok
        ok = 0
        for q, a in known:
            p = self.renderer.chat(q, self.renderer.systems[1])
            ids = tok(p, return_tensors="pt", add_special_tokens=False).to(self.device)
            out = self.ad.model.generate(**ids, max_new_tokens=12, do_sample=False,
                                         pad_token_id=tok.pad_token_id)
            txt = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
            ok += int(a.lower() in txt.lower())
        return ok

    def _snapshot(self, layers):
        out = {}
        lo = self.base_i
        for l in layers:
            mlp = self.ad.mlp(l)
            out[l] = (mlp.gate_proj.weight[lo:].detach().clone(),
                      mlp.up_proj.weight[lo:].detach().clone(),
                      mlp.down_proj.weight[:, lo:].detach().clone())
        return out

    @torch.no_grad()
    def _restore(self, snap):
        lo = self.base_i
        for l, (g, u, d) in snap.items():
            mlp = self.ad.mlp(l)
            mlp.gate_proj.weight[lo:] = g
            mlp.up_proj.weight[lo:] = u
            mlp.down_proj.weight[:, lo:] = d

    def _budget_caps(self, budget):
        """Predict what the loop is allowed to spend, before it starts spending.

        Prose damage from a bank of push neurons is linear in their magnitude, so one
        measurement at the initial push tells us how far the loop may push in total.
        Caps set here mean the closed loop never has to be undone.
        """
        live = [c for c in self.columns if not c.dead]
        if not live:
            return
        d0 = max(self._prose_nll(self.referee_prose) - self.base_nll, 0.0)
        if d0 <= 1e-9:
            return
        # Damage is quadrature-summed over the bank, so the headroom is a ratio on the
        # magnitudes, measured once at the initial push. Spending it *uniformly* would
        # be wasteful: a neuron with half the leak can push twice as hard for the same
        # cost, so the allowance goes as 1/leak, normalised to keep the same total.
        m = float(np.clip(budget / d0, 0.2, 40.0))
        leaks = np.array([max(c.leak_prose, 1e-6) for c in live])
        ref = float(np.sqrt((leaks ** 2).mean()))
        for c, lk in zip(live, leaks):
            c.cap = min(c.cap, c.push * m * ref / lk, self.cfg.push_cap)
        self.log(f"[budget] the push bank at its initial magnitude costs {d0:+.4f} nats; "
                 f"the loop may grow it {m:.1f}x on average "
                 f"(caps {np.percentile([c.cap for c in live], 10):.1f}"
                 f"-{np.percentile([c.cap for c in live], 90):.1f})")

    def _fit_scale(self, slots, target_delta, rounds=3, floor=0.03):
        """Scale a whole bank of value columns until prose damage lands on budget.

        Sub-threshold leak from thousands of neurons *sums* -- that is the paper's own
        section-5 finding about what dense storage does to prose, and it applies just as
        much to constructed banks. Per-neuron clearance alone does not bound it, so the
        bank gets one measured global scale. Damage is linear in that scale, so a
        secant lands in one or two measurements.
        """
        if not slots:
            return 1.0
        cur = 1.0
        k_target = self.cfg.known_nll_budget
        for _ in range(rounds):
            d = self._prose_nll(self.referee_prose) - self.base_nll
            dk = self._known_nll(self.referee_known) - self.base_known_nll
            over = max(d / max(target_delta, 1e-12), dk / max(k_target, 1e-12))
            if over <= 1.0:
                break
            f = float(np.clip(1.0 / over, floor, 0.95))
            for (l, sl) in slots:
                self.ad.rescale_value(l, sl, f)
            cur *= f
            self.log(f"[budget] prose {d:+.4f}/{target_delta:.3f}, held knowledge "
                     f"{dk:+.4f}/{k_target:.3f}; scaling {len(slots)} columns by "
                     f"{f:.3f} (cumulative {cur:.3f})")
        return cur

    def _begin_stage(self, layers):
        """Snapshot the appended band *and* what the referees say right now.

        Each stage is judged against the state it started from, not against the stock
        model. A stage that legitimately spends part of the budget must not make every
        later stage unpassable.
        """
        return dict(snap=self._snapshot(layers),
                    known=self._known_recall(self.referee_known))

    def _stage_referee(self, stage, mark, slots=None, budget=None):
        """Run after every stage; scale it back onto budget, and revert only if that fails.

        Discarding a whole stage is the blunt instrument. A bank that regresses a referee
        is usually just pushing too hard, and the same measured global scale that holds
        prose to its budget will hold held knowledge to its own -- so that is tried
        first. Reverting stays as the guarantee of last resort.
        """
        snap = mark["snap"]
        floor = min(mark["known"], self.base_known) - self.cfg.known_fact_tolerance

        def measure():
            nll = self._prose_nll(self.referee_prose)
            known = self._known_recall(self.referee_known)
            bad = (nll - self.base_nll > self.cfg.prose_nll_tolerance * self.cfg.revert_slack
                   or known < floor)
            return nll, known, bad

        nll, known, bad = measure()
        self.log(f"[referee] after {stage}: prose NLL {nll:.4f} "
                 f"({nll - self.base_nll:+.4f}), known {known}/{len(self.referee_known)}"
                 + ("   <-- REGRESSION" if bad else ""))
        if not bad:
            return True
        if slots:
            for shrink in self.cfg.referee_rescues:
                for (l, sl) in slots:
                    self.ad.rescale_value(l, sl, shrink)
                nll, known, bad = measure()
                self.log(f"[referee] scaled {stage} by {shrink:.2f}: prose NLL "
                         f"{nll:.4f} ({nll - self.base_nll:+.4f}), known "
                         f"{known}/{len(self.referee_known)}"
                         + ("" if bad else "   <-- recovered"))
                if not bad:
                    return True
        if self.cfg.revert_bad_stages:
            self.log(f"[referee] {stage} could not be brought back; reverting it")
            self._restore(snap)
            return False
        return True

    # ------------------------------------------------------------------ helpers --
    def _alloc(self, layer):
        s = self._next_slot[layer]
        if s >= self.ad.cfg.intermediate_size:
            raise RuntimeError(f"out of appended slots at layer {layer}")
        self._next_slot[layer] = s + 1
        self.used_slots.add((layer, s))
        return s

    def _quiet_codes(self, codes):
        """Keep the codes out of the subspace the unembedding actually reads.

        A code exists to be read by the readout one site later, not to move logits.
        Orthogonalising it against the top principal directions of the effective
        unembedding is what lets it be loud enough to survive transport while staying
        nearly invisible to the language head.
        """
        if not self.cfg.code_unembed_null:
            return codes
        return quiet_codes(codes, self._unembed_basis(self.cfg.code_unembed_null))

    def _unembed_basis(self, k):
        if getattr(self, "_ub", None) is not None and self._ub.shape[1] >= k:
            return self._ub[:, :k]
        V = self.ad.unembed.shape[0]
        idx = self.rng.choice(V, min(V, 20000), replace=False)
        U = self.ad.effective_unembed(torch.tensor(idx)).double().cpu().numpy()
        U = U - U.mean(0)
        _, _, Vt = np.linalg.svd(U, full_matrices=False)
        self._ub = Vt[:k].T
        return self._ub

    def _u_eff(self, token_id):
        return self.ad.effective_unembed([token_id])[0].double().cpu().numpy()

    def _subsample(self, states, owner, n=6000):
        A = states if torch.is_tensor(states) else torch.as_tensor(np.asarray(states))
        owner = np.asarray(owner)
        if len(A) > n:
            idx = self.rng.choice(len(A), n, replace=False)
            return A[idx].to(self.device, torch.float32), owner[idx]
        return A.to(self.device, torch.float32), owner

    def _measure_competitors(self, rows, top_k=None):
        top_k = top_k or self.cfg.suppress_top_k
        out, bs = {}, self.cfg.batch_size
        h = Harvester(self.ad, [], bs, self.device)
        for i in range(0, len(rows), bs):
            chunk = rows[i:i + bs]
            lgs = h.batch_answer_logits([r.render.text for r in chunk],
                                        [r.answer_ids for r in chunk])
            for b, (r, lg) in enumerate(zip(chunk, lgs)):
                per = []
                for j, tgt in enumerate(r.answer_ids):
                    v = lg[j].clone()
                    v[tgt] = -1e9
                    per.append([int(x) for x in torch.topk(v, top_k).indices])
                out[i + b] = per
        return out

    # ------------------------------------------------------------------ receipt --
    def _receipt(self, units, rows, base_nll, final_nll, base_known, final_known,
                 L_code, L_read, E, n_code, n_push, secs):
        by_cat = {}
        for r in rows:
            c = by_cat.setdefault(r.render.category, [0, 0])
            c[1] += 1
            c[0] += int(r.verified)
        facts_ok = set()
        for u in units:
            if u.direction != "forward":
                continue
            prim = [rows[i] for i in u.rows if rows[i].render.category == "primary"]
            if prim and all(p.verified for p in prim):
                facts_ok.add(u.fact.fid)
        entries = []
        for u in units:
            rr = []
            for ri in u.rows:
                r = rows[ri]
                rr.append(dict(
                    category=r.render.category, prompt=r.render.text, answer=r.render.answer,
                    verified=bool(r.verified), gaps=r.detail.get("gaps"),
                    generated=r.detail.get("generated"),
                    neurons={str(p): dict(layer=self.columns[c].layer,
                                          slot=self.columns[c].slot,
                                          role=self.columns[c].role,
                                          push=round(self.columns[c].push, 3),
                                          neutralized=self.columns[c].dead)
                             for p, c in sorted(r.push_cols.items())}))
            entries.append(dict(
                uid=u.uid, subject=u.fact.subject, direction=u.direction,
                question=u.fact.question if u.direction == "forward" else u.fact.reverse_question,
                answer=u.fact.answer if u.direction == "forward" else u.fact.reverse_answer,
                built=u.built, reason=u.reason,
                code=dict(layer=L_code, slots=u.code_slots,
                          clearance=round(u.code_clearance, 4),
                          arrival=round(u.arrival, 3)),
                verified_rows=sum(rows[i].verified for i in u.rows),
                total_rows=len(u.rows), rows=rr))
        return dict(
            engine="superbake", version="0.1.0",
            sites=dict(code_layer=L_code, readout_layer=L_read, appended_slots=E,
                       code_neurons=n_code, push_neurons=n_push),
            summary=dict(
                facts=len({u.fact.fid for u in units}), verified_facts=len(facts_ok),
                rows=len(rows), verified_rows=sum(r.verified for r in rows),
                per_category={k: dict(verified=v[0], total=v[1],
                                      pct=round(100 * v[0] / max(v[1], 1), 1))
                              for k, v in sorted(by_cat.items())},
                prose_nll_before=round(base_nll, 5), prose_nll_after=round(final_nll, 5),
                prose_nll_delta=round(final_nll - base_nll, 5),
                known_facts_before=base_known, known_facts_after=final_known,
                neighbour_leaks=len(getattr(self, "neighbour_leak", [])),
                neighbour_leak_total=len(HELD_OUT_QUESTIONS),
                seconds=round(secs, 1)),
            neighbour_leak=getattr(self, "neighbour_leak", []),
            config=self.cfg.to_dict(), facts=entries, log=self.log_lines)
