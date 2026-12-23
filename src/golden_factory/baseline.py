"""How far plain keyword search goes: a dataset it solves cannot tell systems apart."""

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from .filters import guess_language
from .models import Golden, Passage
from .text import normalize


@dataclass(frozen=True)
class Difficulty:
    """``solved`` questions out of ``total`` have all their quotes in the top ``k``.

    ``same_language`` is False when questions and documents are in different
    languages: keyword search then fails for that reason, not because the questions
    are hard. ``missing`` counts questions whose quotes are nowhere in the source.
    """

    solved: int
    total: int
    k: int
    same_language: bool
    missing: int


def keyword_difficulty(
    goldens: list[Golden], passages: Iterable[Passage], k: int = 5
) -> Difficulty:
    """Run BM25 over the passages, in one pass and without an index on disk.

    Only the words of the questions are counted, so memory stays small.
    """
    queries = [set(normalize(g.question).split()) for g in goldens]
    vocabulary = set().union(*queries)
    quotes = [[f" {normalize(e.quote)} " for e in g.evidence] for g in goldens]
    documents: list[tuple[int, dict[str, int]]] = []
    holders: list[list[set[int]]] = [[set() for _ in q] for q in quotes]
    for number, passage in enumerate(passages):
        text = normalize(passage.text)
        words = text.split()
        counts = Counter(w for w in words if w in vocabulary)
        documents.append((len(words), dict(counts)))
        padded = f" {text} "
        for question, parts in enumerate(quotes):
            for i, quote in enumerate(parts):
                if quote in padded:
                    holders[question][i].add(number)

    total = len(documents)
    average = sum(length for length, _ in documents) / total if total else 1
    frequency = Counter(word for _, counts in documents for word in counts)
    idf = {w: math.log(1 + (total - f + 0.5) / (f + 0.5)) for w, f in frequency.items()}
    solved = missing = 0
    for query, places in zip(queries, holders, strict=True):
        if not places or not all(places):
            missing += 1
            continue
        scores = []
        for number, (length, counts) in enumerate(documents):
            score = sum(
                idf[w] * c * 2.2 / (c + 1.2 * (0.25 + 0.75 * length / average))
                for w in query
                if (c := counts.get(w))
            )
            if score:
                scores.append((score, number))
        top = {number for _, number in sorted(scores, reverse=True)[:k]}
        solved += all(top & place for place in places)
    asked = guess_language(" ".join(g.question for g in goldens))
    written = guess_language(" ".join(e.quote for g in goldens for e in g.evidence))
    same = not (asked and written) or asked == written
    return Difficulty(solved, len(goldens), k, same, missing)
