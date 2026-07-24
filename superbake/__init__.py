"""SuperBake -- installing verified facts into transformer weights by direct construction.

An implementation of Ruehlman (2026), "SuperBake: Installing Verified Facts into
Transformer Weights by Direct Construction". No gradient steps are taken: facts are
written as hand-constructed neurons in appended, initially-silent MLP slots, and every
row is behaviourally verified or neutralised before delivery.
"""
from .api import SuperBake, bake
from .config import BakeConfig
from .facts import Fact

__all__ = ["SuperBake", "bake", "BakeConfig", "Fact"]
__version__ = "0.1.0"
