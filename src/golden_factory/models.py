"""Data model. Nothing here refers to a database id: evidence is verbatim text."""

import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Any function "prompt -> text", e.g. ``CustomOpenAI.from_provider(cfg).generate``.
LLM = Callable[[str], str]


@dataclass(frozen=True)
class Passage:
    """A piece of corpus, typically a parent chunk."""

    text: str
    source: str
    section: str = ""


@dataclass(frozen=True)
class Evidence:
    """A verbatim quote that must be retrieved to answer the question."""

    quote: str
    source: str
    section: str = ""


@dataclass(frozen=True)
class Fact:
    """A self-contained statement backed by a verbatim quote.

    ``subject`` is the name a question must contain to be understood alone.
    ``need`` is the problem of someone who does not know the fact yet: a question
    written from the answer sounds like an exam, one written from a need does not.
    """

    statement: str
    evidence: Evidence
    subject: str
    need: str = ""
    entities: tuple[str, ...] = ()
    context: str = ""  # text of the passage, to show the quote in its place


@dataclass
class Golden:
    """One item of the dataset.

    ``id`` is computed once from the question and its quotes, then stored: it
    does not change when the question is corrected by hand.
    """

    question: str
    answer: str
    type: str
    evidence: list[Evidence]
    metadata: dict = field(default_factory=dict)
    id: str = ""

    def __post_init__(self):
        if not self.id:
            self.id = stable_id(self.question, *(e.quote for e in self.evidence))


@dataclass(frozen=True)
class DomainProfile:
    """The only domain-specific input of the factory.

    ``personas`` are people with a need ("a developer debugging a pipeline"),
    not readers of the corpus.
    """

    description: str
    personas: tuple[str, ...]
    language: str = "English"


def stable_id(*parts: str) -> str:
    """Short deterministic id of some texts."""
    digest = hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()
    return f"gdf-{digest[:16]}"


KEPT, REJECTED = "kept", "rejected"


def publishable(goldens: Iterable[Golden]) -> list[Golden]:
    """The goldens that a person has not rejected."""
    return [g for g in goldens if g.metadata.get("review") != REJECTED]


def save(goldens: Iterable[Golden], path: str | Path) -> None:
    """Write goldens as JSON Lines."""
    lines = (json.dumps(asdict(g), ensure_ascii=False) for g in goldens)
    Path(path).write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def load(path: str | Path) -> list[Golden]:
    """Read goldens written by :func:`save`."""
    out = []
    with open(path, encoding="utf-8") as f:  # one record per line, whatever it contains
        for line in f:
            if line.strip():
                record = json.loads(line)
                record["evidence"] = [Evidence(**e) for e in record["evidence"]]
                out.append(Golden(**record))
    return out
