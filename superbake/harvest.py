"""Harvest: photographing the model (paper section 3.2).

Every key and threshold is derived from measured states. We render each question
several ways (phrasing, casing, chat template, plain) under several *lightings*
(different system prompts and conversational prefixes), and we collect innocents --
prose, ordinary chat, held-out known-fact questions -- as the negative population.
"""
from __future__ import annotations

import numpy as np
import torch
from dataclasses import dataclass
from typing import List, Sequence


# --------------------------------------------------------------------- renders ----

DEFAULT_SYSTEMS = [
    None,
    "You are a helpful assistant.",
    "You are a concise assistant. Answer in as few words as possible.",
]

DEFAULT_PREFIXES = [
    [],
    [("user", "Hi there."), ("assistant", "Hello! How can I help you today?")],
]


@dataclass
class Render:
    """One row of the battery: a concrete prompt string plus what it must answer."""
    text: str
    answer: str
    category: str            # 'primary' | 'case' | 'alias' | 'plain' | 'lighting' | 'reverse'
    fid: str
    kind: str = "forward"    # 'forward' | 'reverse'


class Renderer:
    def __init__(self, tok, systems=None, prefixes=None):
        self.tok = tok
        self.systems = systems if systems is not None else DEFAULT_SYSTEMS
        self.prefixes = prefixes if prefixes is not None else DEFAULT_PREFIXES
        self.has_chat = getattr(tok, "chat_template", None) is not None

    def chat(self, question: str, system=None, prefix=()) -> str:
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        for role, content in prefix:
            msgs.append({"role": role, "content": content})
        msgs.append({"role": "user", "content": question})
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @staticmethod
    def plain(question: str) -> str:
        return f"Q: {question}\nA:"

    # -- phrasing variants ---------------------------------------------------------
    @staticmethod
    def case_variant(q: str) -> str:
        return q.lower()

    @staticmethod
    def alias_variants(subject: str, question: str) -> List[str]:
        """Cheap, template-free paraphrases that keep the subject intact."""
        q = question.strip()
        body = q[:-1] if q.endswith("?") else q
        outs = [
            f"Answer this: {body}?",
            f"{body}? Answer briefly.",
            f"I need to know: {body}?",
        ]
        return outs

    def battery(self, fact, extra_variants: Sequence[str] = ()) -> List[Render]:
        """All rows for one fact: primary, casing, aliases, plain, lightings, reverse."""
        fid, subj, q, a = fact.fid, fact.subject, fact.question, fact.answer
        rows: List[Render] = [Render(self.chat(q, self.systems[1]), a, "primary", fid)]
        rows.append(Render(self.chat(self.case_variant(q), self.systems[1]), a, "case", fid))
        for v in list(extra_variants) + self.alias_variants(subj, q):
            rows.append(Render(self.chat(v, self.systems[1]), a, "alias", fid))
        rows.append(Render(self.plain(q), a, "plain", fid))
        for s in self.systems:
            if s != self.systems[1]:
                rows.append(Render(self.chat(q, s), a, "lighting", fid))
        for p in self.prefixes[1:]:
            rows.append(Render(self.chat(q, self.systems[1], p), a, "lighting", fid))
        if fact.reverse_question and fact.reverse_answer:
            rows.append(Render(self.chat(fact.reverse_question, self.systems[1]),
                               fact.reverse_answer, "reverse", fid, kind="reverse"))
            rows.append(Render(self.chat(self.case_variant(fact.reverse_question), self.systems[1]),
                               fact.reverse_answer, "reverse", fid, kind="reverse"))
        return rows


# --------------------------------------------------------------------- capture ----

class StateCapture:
    """Captures MLP-input states (the vector a constructed key dots with) per layer."""

    def __init__(self, adapter, layers: Sequence[int]):
        self.ad = adapter
        self.layers = list(layers)
        self._buf = {}
        self._handles = []

    def __enter__(self):
        def mk(i):
            def hook(mod, args, kwargs):
                self._buf[i] = args[0].detach()
                return None
            return hook
        self._handles = [self.ad.mlp(i).register_forward_pre_hook(mk(i), with_kwargs=True)
                         for i in self.layers]
        return self

    def __exit__(self, *a):
        for h in self._handles:
            h.remove()
        self._handles = []

    @property
    def buf(self):
        return self._buf


class Harvester:
    def __init__(self, adapter, layers: Sequence[int], batch_size: int = 16, device=None):
        self.ad = adapter
        self.layers = list(layers)
        self.bs = batch_size
        self.device = device or next(adapter.model.parameters()).device
        tok = adapter.tok
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

    def _encode_left(self, texts):
        tok = self.ad.tok
        enc = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
        n = max(len(e) for e in enc)
        pad = tok.pad_token_id
        ids = torch.full((len(enc), n), pad, dtype=torch.long)
        mask = torch.zeros((len(enc), n), dtype=torch.long)
        for i, e in enumerate(enc):
            ids[i, n - len(e):] = torch.tensor(e)
            mask[i, n - len(e):] = 1
        return ids.to(self.device), mask.to(self.device), [len(e) for e in enc]

    @torch.no_grad()
    def last_states(self, texts: Sequence[str]):
        """[N, H] per layer: state at the final (generation) position."""
        out = {l: [] for l in self.layers}
        with StateCapture(self.ad, self.layers) as cap:
            for i in range(0, len(texts), self.bs):
                ids, mask, _ = self._encode_left(texts[i:i + self.bs])
                self.ad.model(input_ids=ids, attention_mask=mask)
                for l in self.layers:
                    out[l].append(cap.buf[l][:, -1].float().cpu())
        return {l: torch.cat(v) for l, v in out.items()}

    @torch.no_grad()
    def all_states(self, texts: Sequence[str], max_per_text: int = 64, labels=None):
        """Every token position, for the bulk covariance and the prose negative pool.

        `labels` (one per text) are expanded per captured position and returned so a
        caller can exclude a unit's own positions from its own negative pool -- rows of
        the same fact are allies (section 3.4).
        """
        out = {l: [] for l in self.layers}
        lab = []
        with StateCapture(self.ad, self.layers) as cap:
            for i in range(0, len(texts), self.bs):
                chunk = texts[i:i + self.bs]
                ids, mask, lens = self._encode_left(chunk)
                self.ad.model(input_ids=ids, attention_mask=mask)
                n = ids.shape[1]
                for j, l in enumerate(self.layers):
                    h = cap.buf[l].float().cpu()
                    for b, ln in enumerate(lens):
                        sel = h[b, n - ln:]
                        if len(sel) > max_per_text:
                            idx = torch.linspace(0, len(sel) - 1, max_per_text).long()
                            sel = sel[idx]
                        out[l].append(sel)
                        if j == 0 and labels is not None:
                            lab += [labels[i + b]] * len(sel)
        states = {l: torch.cat(v) for l, v in out.items()}
        return (states, np.asarray(lab)) if labels is not None else states

    # -- teacher-forced answer positions -------------------------------------------
    def answer_token_ids(self, prompt: str, answer: str, max_tokens: int) -> List[int]:
        """Token ids the model must emit, tokenised in the context it will appear in."""
        tok = self.ad.tok
        pre = tok(prompt, add_special_tokens=False)["input_ids"]
        full = tok(prompt + answer, add_special_tokens=False)["input_ids"]
        if full[:len(pre)] != pre:          # retokenisation moved the boundary
            ans = tok(answer, add_special_tokens=False)["input_ids"]
            return ans[:max_tokens]
        return full[len(pre):][:max_tokens]

    @torch.no_grad()
    def answer_states(self, prompt: str, answer_ids: Sequence[int]):
        """States at each position that must predict answer_ids[j].

        Returns dict layer -> [T, H] where row j is the state that predicts token j.
        """
        tok = self.ad.tok
        pre = tok(prompt, add_special_tokens=False)["input_ids"]
        seq = list(pre) + list(answer_ids[:-1])
        ids = torch.tensor([seq], device=self.device)
        with StateCapture(self.ad, self.layers) as cap:
            self.ad.model(input_ids=ids)
            start = len(pre) - 1
            return {l: cap.buf[l][0, start:start + len(answer_ids)].float().cpu()
                    for l in self.layers}

    @torch.no_grad()
    def answer_logits(self, prompt: str, answer_ids: Sequence[int]):
        """[T, V] logits at the positions that must predict answer_ids."""
        tok = self.ad.tok
        pre = tok(prompt, add_special_tokens=False)["input_ids"]
        seq = list(pre) + list(answer_ids[:-1])
        ids = torch.tensor([seq], device=self.device)
        lg = self.ad.model(input_ids=ids).logits[0]
        start = len(pre) - 1
        return lg[start:start + len(answer_ids)].float()

    @torch.no_grad()
    def batch_answer_logits(self, prompts: Sequence[str], answers: Sequence[Sequence[int]]):
        """Teacher-forced logits for many rows at once (left-padded)."""
        tok = self.ad.tok
        seqs, starts, lens = [], [], []
        for p, a in zip(prompts, answers):
            pre = tok(p, add_special_tokens=False)["input_ids"]
            seqs.append(list(pre) + list(a[:-1]))
            starts.append(len(pre) - 1)
            lens.append(len(a))
        n = max(len(s) for s in seqs)
        pad = tok.pad_token_id
        ids = torch.full((len(seqs), n), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, n - len(s):] = torch.tensor(s)
            mask[i, n - len(s):] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        lg = self.ad.model(input_ids=ids, attention_mask=mask).logits
        out = []
        for i, s in enumerate(seqs):
            off = n - len(s) + starts[i]
            out.append(lg[i, off:off + lens[i]].float())
        return out


# ------------------------------------------------------- self-generated prose ----

SEEDS = [
    "The", "In the", "One of the", "A study", "After", "She", "He", "It is",
    "There are", "Most", "By the time", "Because", "Although", "During the",
    "When the", "Historically,", "In practice,", "The main", "Every", "Some",
    "Researchers", "The problem with", "On the other hand,", "For example,",
    "The first", "According to", "Under normal", "If you", "We", "They",
]


@torch.no_grad()
def self_prose(adapter, n_samples: int, max_new_tokens: int = 64, batch_size: int = 16,
               seed: int = 0, temperature: float = 1.0):
    """Sample ordinary text *from the host model itself*.

    The negative population has to cover the states the delivered model will actually
    compute on ordinary text. A hand-written list of a few dozen sentences does not:
    clearances measured on it do not transfer, and a bank sized against it overspends
    on text it never saw. Sampling continuations from the stock model gives a large,
    on-distribution innocent pool with no external corpus.
    """
    tok = adapter.tok
    dev = next(adapter.model.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    prompts = [SEEDS[i % len(SEEDS)] for i in range(n_samples)]
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, padding_side="left",
                  add_special_tokens=False).to(dev)
        torch.manual_seed(int(torch.randint(0, 2 ** 31 - 1, (1,), generator=g)))
        gen = adapter.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True,
                                     temperature=temperature, top_p=0.95,
                                     pad_token_id=tok.pad_token_id)
        for row in gen:
            txt = tok.decode(row, skip_special_tokens=True).strip()
            if len(txt) > 40:
                out.append(txt)
    return out
