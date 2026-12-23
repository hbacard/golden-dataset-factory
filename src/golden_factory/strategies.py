"""Question types. A new type is one more ``QuestionStrategy``: no code elsewhere."""

import random
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import combinations

from .models import Fact
from .text import normalize

Selector = Callable[[list[Fact], random.Random], Iterator[tuple[Fact, ...]]]


@dataclass(frozen=True)
class QuestionStrategy:
    """``select`` picks the facts, ``instruction`` says which question to ask.

    ``combines_facts`` asks the factory to read several passages per file.
    """

    name: str
    instruction: str
    select: Selector
    combines_facts: bool = False


def one_fact(facts: list[Fact], rng: random.Random) -> Iterator[tuple[Fact, ...]]:
    for fact in rng.sample(facts, len(facts)):
        yield (fact,)


def _pairs(facts: list[Fact], max_share: float) -> Iterator[tuple[Fact, Fact, bool]]:
    """Pairs of facts from different sections, with whether they share an entity.

    Entities found in more than ``max_share`` of the facts link everything to
    everything and are ignored. No embedding is used, so the evaluated retriever
    does not choose its own exam.
    """
    names = [
        {normalize(e) for e in f.entities} - {"", normalize(f.subject)} for f in facts
    ]
    count = Counter(name for entities in names for name in entities)
    limit = max(2, int(max_share * len(facts)))
    for (a, names_a), (b, names_b) in combinations(zip(facts, names, strict=True), 2):
        places = {(f.evidence.source, f.evidence.section) for f in (a, b)}
        if len(places) == 2 and a.evidence.quote != b.evidence.quote:
            yield a, b, any(count[name] <= limit for name in names_a & names_b)


def same_subject(
    facts: list[Fact], rng: random.Random, max_share: float = 0.2
) -> Iterator[tuple[Fact, ...]]:
    """Pairs about one subject that share an entity.

    Without a link the two facts can only be glued together ("how does Zeta log,
    while keeping names unchanged?"), so such pairs are left out.
    """
    pairs = [
        (a, b)
        for a, b, share_entity in _pairs(facts, max_share)
        if share_entity and normalize(a.subject) == normalize(b.subject)
    ]
    rng.shuffle(pairs)
    yield from pairs


def different_subjects(
    facts: list[Fact], rng: random.Random, max_share: float = 0.2
) -> Iterator[tuple[Fact, ...]]:
    """Pairs about two subjects that share an entity: something to compare."""
    pairs = [
        (a, b)
        for a, b, share_entity in _pairs(facts, max_share)
        if share_entity and normalize(a.subject) != normalize(b.subject)
    ]
    rng.shuffle(pairs)
    yield from pairs


SINGLE_FACT = QuestionStrategy(
    "single_fact",
    "Ask one precise question whose answer is the fact.",
    one_fact,
)
SITUATION = QuestionStrategy(
    "situation",
    "Start from the need: tell the problem as the person lives it, then ask how to "
    "solve it. The person has never heard of the solution: never name the function, "
    "class, setting or value that is the answer.",
    one_fact,
)
MULTI_HOP = QuestionStrategy(
    "multi_hop",
    "Ask one natural question that can only be answered by combining ALL the facts. "
    "The answer to one fact must be needed to use the other.",
    same_subject,
    combines_facts=True,
)
COMPARISON = QuestionStrategy(
    "comparison",
    "Ask how the things described by the facts differ on one precise criterion that "
    "ALL the facts address.",
    different_subjects,
    combines_facts=True,
)

STRATEGIES = {s.name: s for s in (SINGLE_FACT, SITUATION, MULTI_HOP, COMPARISON)}
