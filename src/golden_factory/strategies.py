"""Question types. A new type is one more ``QuestionStrategy``: no code elsewhere."""

import random
from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from .models import Fact
from .text import normalize

Selector = Callable[[list[Fact], random.Random], Iterator[tuple[Fact, ...]]]


@dataclass(frozen=True)
class QuestionStrategy:
    """``select`` picks the facts, ``instruction`` says which question to ask."""

    name: str
    instruction: str
    select: Selector


def one_fact(facts: list[Fact], rng: random.Random) -> Iterator[tuple[Fact, ...]]:
    for fact in rng.sample(facts, len(facts)):
        yield (fact,)


def linked_pairs(
    facts: list[Fact], rng: random.Random, max_share: float = 0.2
) -> Iterator[tuple[Fact, ...]]:
    """Pairs of facts from different sections that share a *rare* entity.

    Entities found in more than ``max_share`` of the facts (the product name,
    say) link everything to everything and are ignored. No embedding is used, so
    the evaluated retriever does not choose its own exam.
    """
    by_entity: dict[str, list[Fact]] = defaultdict(list)
    for fact in facts:
        for entity in {normalize(e) for e in fact.entities} - {""}:
            by_entity[entity].append(fact)
    limit = max(2, int(max_share * len(facts)))
    seen: set[frozenset[str]] = set()
    pairs = []
    for entity in sorted(by_entity):
        group = by_entity[entity]
        if len(group) > limit:
            continue
        for i, a in enumerate(group):
            for b in group[i + 1 :]:
                same_place = (a.evidence.source, a.evidence.section) == (
                    b.evidence.source,
                    b.evidence.section,
                )
                key = frozenset((a.evidence.quote, b.evidence.quote))
                if same_place or len(key) < 2 or key in seen:
                    continue
                seen.add(key)
                pairs.append((a, b))
    rng.shuffle(pairs)
    yield from pairs


SINGLE_FACT = QuestionStrategy(
    "single_fact",
    "Ask one precise question whose answer is the fact.",
    one_fact,
)
SITUATION = QuestionStrategy(
    "situation",
    "Describe in one sentence the concrete problem or goal the person has, then ask "
    "what to do. Use the person's own words: avoid the wording of the fact, but keep "
    "the proper names needed to know what is being asked about.",
    one_fact,
)
MULTI_HOP = QuestionStrategy(
    "multi_hop",
    "Ask one natural question that can only be answered by combining ALL the facts. "
    "Do not ask two questions joined by 'and'.",
    linked_pairs,
)
COMPARISON = QuestionStrategy(
    "comparison",
    "Ask how the things described by the facts differ on one precise criterion that "
    "ALL the facts address.",
    linked_pairs,
)
