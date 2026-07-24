"""Configuration for a SuperBake run.

Every number here was either read off the paper or measured on the host model; the
defaults are the ones the shipped engine uses.
"""
from dataclasses import asdict, dataclass
from typing import Optional, Sequence


@dataclass
class BakeConfig:
    # --- sites (fractions of total depth; resolved to integer layers at load) -------
    code_depth: float = 0.21          # paper: layer 6 of 32 on Llama-8B
    read_depth: float = 0.79          # paper: layer 25 of 32
    enrich_depth: float = 0.16        # paper: hop-enrichment band
    hop_enrichment: bool = False      # optional composition neuron (section 3.8)
    auto_sites: bool = True           # pick L_code by measured recognition margin
    site_min_gap: int = 3             # minimum layers between L_code and L_read
    site_candidates: int = 6          # candidate recognition layers to measure
    read_candidates: int = 5          # candidate delivery layers to probe
    probe_push: float = 8.0           # magnitude of the throwaway transfer probe
    read_min_depth: float = 0.72      # L_read is never pulled earlier than this

    # --- appended capacity ---------------------------------------------------------
    slot_headroom: float = 1.25       # allocate this multiple of the neurons we plan
    min_slots: int = 64

    # --- key construction ----------------------------------------------------------
    key_rank: int = 0                 # PCA rank of the whitener; 0 = full hidden size
    key_shrink: float = 0.05          # eigenvalue floor, in units of the mean eigenvalue
    sigma_mix: float = 0.5            # blend of bulk-position and generation-position covariance
    per_row_keys: bool = True         # one key per render (paper's "per-row keys" law)
    carrier_perp: bool = True         # orthogonalise keys against the carrier (Qwen fix)
    null_others: int = 0              # interference-null against the k most confusable facts

    # --- gates ---------------------------------------------------------------------
    gate_drive: float = 8.0           # target silu argument at an own-fact state
    fact_margin_ratio: float = 1.15   # clearance over other facts' states
    prose_margin_ratio: float = 2.00  # clearance over innocents and arbitrary positions
    clearance_floor: float = 0.05     # hard floor on (own - worst negative), state units
    # what fraction of the target response a negative may receive, per class:
    max_leak_fact: float = 0.50       # another fact's question -- the right fact still wins
    max_leak_inn: float = 0.20        # an innocent question
    # prose is not a rejection criterion but a *budget*: a leaky neuron is simply not
    # allowed to push hard. These are residual-stream units a token position of
    # ordinary text may receive from one constructed neuron.
    prose_push_budget: float = 1.5    # against the bulk tail quantile
    prose_push_budget_max: float = 6.0   # against the single worst bulk position
    prose_code_budget: float = 0.35
    prose_code_budget_max: float = 1.2
    # an innocent question is a single position, but it is the position that decides an
    # answer, so it gets its own ceiling in the same residual-stream units
    inn_push_budget: float = 2.0
    inn_code_budget: float = 0.5
    bulk_quantile: float = 0.999      # the bulk tail the budget is measured against
    decoy_negatives: int = 3          # near-miss questions per fact, about unbaked people
    self_prose_samples: int = 192     # ordinary text sampled from the host for negatives
    self_prose_tokens: int = 64

    # --- code injection ------------------------------------------------------------
    code_magnitude: float = 6.0       # L2 of the injected code, residual units at L_code
    code_subspace: Sequence[int] = (4, 96)   # PC index band the code direction lives in
    use_codes: bool = True            # write the recognition/code stage at all
    code_answer_keys: bool = True     # also key code neurons on mid-answer states
    code_unembed_null: int = 128       # null the codes against this many unembedding PCs
    code_retries: int = 2             # tighten and rebuild if the code stage hurts referees
    min_code_fraction: float = 0.15   # below this share of the nominal magnitude, drop the key

    # --- readout / chains ----------------------------------------------------------
    push_init: float = 2.0            # initial push magnitude, residual units at L_read
    min_push: float = 0.75            # below this budget a row is left uncovered
    cover_relax: Sequence[float] = (1.0, 2.0, 4.0)   # cap multipliers the cover may fall back on
    suppress_gamma: float = 1.0       # competitor suppression, relative to the answer push
    push_unembed_null: int = 32       # null the push out of the unembedding's principal
                                      # subspace: those directions move every token's logit
    suppress_top_k: int = 1           # competitors suppressed up front
    suppress_escalate: Sequence[int] = (2, 4)   # multi-token suppression, only for the
                                      # stubborn rows the loop cannot close (section 3.5)
    and_readout: bool = True          # allow the code-gated AND form where it leaks less
    target_gap: float = 3.0           # logit gap we calibrate the readout to reach
    max_answer_tokens: int = 12

    # --- closed loop ---------------------------------------------------------------
    calib_rounds: int = 8
    budget_rounds: int = 3            # outer measure-and-tighten rounds on the prose budget
    budget_slack: float = 1.08        # close enough to the budget to stop tightening
    transfer_init: float = 0.35       # f-hat prior (paper measures 0.2-0.5)
    transfer_min: float = 0.05
    transfer_max: float = 3.0
    backfire_shrink: float = 0.6      # shrink a column that regressed under a boost
    max_backfires: int = 2            # freeze after this many
    push_cap: float = 40.0            # absolute ceiling on a push magnitude
    prune_rounds: int = 4             # the pruner runs to a fixed point

    # --- verification ---------------------------------------------------------------
    verify_generation: bool = True    # greedy re-generation confirm, not just teacher forcing
    # nats of held-out prose NLL the whole bake may spend. This is a *ceiling*, not a
    # target: the closed loop only ever pushes as hard as the measured logit gaps
    # require, so a bake normally lands well under it.
    prose_nll_tolerance: float = 0.05
    code_prose_share: float = 0.30    # the slice of that budget the code bank may use
    # Held-out known answers are short, so their NLL moves far faster than prose NLL
    # does; this is an absolute ceiling in nats, measured per stage, not a fraction of
    # the prose budget.
    known_nll_budget: float = 0.06
    revert_slack: float = 1.5         # revert a stage only past this multiple of budget
    known_fact_tolerance: int = 2     # how many held-out known facts a stage may break
    revert_bad_stages: bool = True    # revert a stage that a rescue cannot bring back
    referee_rescues: Sequence[float] = (0.7, 0.7, 0.6)   # successive shrinks tried first

    # --- runtime ----------------------------------------------------------------------
    batch_size: int = 16
    device: Optional[str] = None
    dtype: str = "float32"
    seed: int = 0
    verbose: bool = True

    def to_dict(self):
        d = asdict(self)
        d["code_subspace"] = list(self.code_subspace)
        d["cover_relax"] = list(self.cover_relax)
        d["suppress_escalate"] = list(self.suppress_escalate)
        d["referee_rescues"] = list(self.referee_rescues)
        return d
