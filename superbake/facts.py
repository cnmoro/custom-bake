"""The unit of work: one (subject, question, answer) triplet."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence


@dataclass
class Fact:
    subject: str
    question: str
    answer: str
    fid: Optional[str] = None
    variants: Sequence[str] = field(default_factory=tuple)
    reverse_question: Optional[str] = None
    reverse_answer: Optional[str] = None
    relation: str = ""

    def __post_init__(self):
        if self.fid is None:
            self.fid = f"{_slug(self.subject)}::{_slug(self.question)}"
        if self.reverse_question and not self.reverse_answer:
            self.reverse_answer = self.subject

    @classmethod
    def coerce(cls, item) -> "Fact":
        if isinstance(item, Fact):
            return item
        if isinstance(item, dict):
            known = {"subject", "question", "answer", "fid", "variants",
                     "reverse_question", "reverse_answer", "relation"}
            return cls(**{k: v for k, v in item.items() if k in known})
        if isinstance(item, (tuple, list)) and len(item) == 3:
            return cls(subject=item[0], question=item[1], answer=item[2])
        raise TypeError(f"cannot read a fact from {item!r}")


def _slug(s: str, n: int = 40) -> str:
    out = "".join(c.lower() if c.isalnum() else "-" for c in s).strip("-")
    while "--" in out:
        out = out.replace("--", "-")
    return out[:n]
