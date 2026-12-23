"""Corpus-agnostic factory of golden datasets for retrieval evaluation."""

from .factory import BuildReport, GoldenDatasetFactory
from .filters import default_filters
from .metrics import evaluate, is_relevant
from .models import DomainProfile, Evidence, Fact, Golden, Passage, load, save
from .sources import Fields
from .strategies import COMPARISON, MULTI_HOP, SINGLE_FACT, SITUATION, QuestionStrategy

__all__ = [
    "COMPARISON",
    "MULTI_HOP",
    "SINGLE_FACT",
    "SITUATION",
    "BuildReport",
    "DomainProfile",
    "Evidence",
    "Fact",
    "Fields",
    "Golden",
    "GoldenDatasetFactory",
    "Passage",
    "QuestionStrategy",
    "default_filters",
    "evaluate",
    "is_relevant",
    "load",
    "save",
]
