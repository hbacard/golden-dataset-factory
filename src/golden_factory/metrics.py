"""LLM-free retrieval metrics: relevance is decided by the evidence quotes."""

from collections import defaultdict
from collections.abc import Callable, Iterable

from .models import Evidence, Golden
from .text import coverage

# (question, k) -> texts of the retrieved parents, best first
Retriever = Callable[[str, int], list[str]]


def is_relevant(text: str, evidence: Evidence, min_coverage: float = 1.0) -> bool:
    """Whether ``text`` contains the quote (lower ``min_coverage`` for noisy PDFs).

    The source file is ignored on purpose: the same sentence found in another
    document answers the question just as well.
    """
    return coverage(evidence.quote, text) >= min_coverage


def score(golden: Golden, texts: list[str], k: int, min_coverage: float = 1.0) -> dict:
    """hit, recall, precision and reciprocal rank at ``k`` for one question."""
    found = [
        {i for i, e in enumerate(golden.evidence) if is_relevant(t, e, min_coverage)}
        for t in texts[:k]
    ]
    first = next((rank for rank, f in enumerate(found, 1) if f), None)
    return {
        "hit": float(first is not None),
        "recall": len(set().union(*found)) / len(golden.evidence),
        "precision": sum(bool(f) for f in found) / k,
        "mrr": 1 / first if first else 0.0,
    }


def evaluate(
    goldens: Iterable[Golden],
    retrieve: Retriever,
    k: int = 5,
    min_coverage: float = 1.0,
) -> dict[str, dict[str, float]]:
    """Average scores at ``k``, overall and per question type."""
    rows = defaultdict(list)
    for g in goldens:
        row = score(g, retrieve(g.question, k), k, min_coverage)
        rows["all"].append(row)
        rows[g.type].append(row)
    return {
        name: {"n": len(r)} | {m: sum(x[m] for x in r) / len(r) for m in r[0]}
        for name, r in rows.items()
    }
