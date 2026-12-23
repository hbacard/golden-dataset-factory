"""Quality gates. A filter returns ``None`` (accepted) or the reason of rejection.

The reason is sent back to the question writer for its next attempt.
"""

import re
import threading
from collections.abc import Callable

from .models import LLM, DomainProfile, Fact, Golden
from .text import normalize, parse_json

Filter = Callable[[Golden, tuple[Fact, ...]], str | None]

_UNIT_FR = r"(?:passage|extrait|contexte|texte|document|chunk|paragraphe|chapitre|section|article|page|tableau|figure)"
_UNIT_EN = r"(?:passage|excerpt|context|text|document|chunk|paragraph|chapter|section|article|page|table|figure)"
_THE_FR = r"(?:le\s+|la\s+|les\s+|l['’]|ce\s+|cet\s+|cette\s+|ces\s+)"

# Only wordings that point AT the source. "How do I insert a table in the
# document?" is legitimate for a corpus about Word: borderline cases are left to
# the ``Standalone`` judge.
_SOURCE_REFERENCE = [
    rf"\b(?:d['’]après|selon)\s+{_THE_FR}{_UNIT_FR}s?\b",
    rf"\bdans\s+{_THE_FR}(?:passage|extrait|texte|chunk)s?\s*(?:[,?.]|$)",
    rf"\bdans\s+{_THE_FR}{_UNIT_FR}s?\s+(?:fourni|donné|ci-|précédent|suivant)",
    rf"\b(?:ce|cet|cette|ces)\s+{_UNIT_FR}s?\b",
    r"\bde\s+quoi\s+(?:parle|traite|s['’]agit|est-il\s+question)",
    r"\b(?:sujet|thème|objet|but|idée|résumé)\b[^?]*\b(?:du|de\s+la|de\s+l['’])\s*(?:passage|extrait|texte|document|article|chapitre|section)\s*\?",
    r"\b(?:ci-dessus|ci-dessous|mentionnée?s?\s+plus\s+haut)\b",
    rf"\b(?:according\s+to|based\s+on)\s+(?:the|this|these)\s+(?:\w+\s+)?{_UNIT_EN}s?\b",
    r"\bin\s+the\s+(?:passage|excerpt|text|chunk)s?\s*(?:[,?.]|$)",
    rf"\bin\s+the\s+(?:given|provided|above|following)\s+{_UNIT_EN}s?\b",
    rf"\b(?:this|these)\s+{_UNIT_EN}s?\b",
    rf"\bwhat\s+(?:is|are|does)\s+the\s+{_UNIT_EN}s?\s+(?:about|discuss|describe|say|cover)\b",
    r"\b(?:topic|subject|purpose|summary|main\s+idea)\b[^?]*\bof\s+the\s+(?:passage|excerpt|text|document|article|chapter|section)\s*\?",
    r"\b(?:mentioned|described)\s+above\b",
    r"\b(?:passage|extrait|excerpt|chunk|context|contexte)\s+(?:n[°o]\s*)?\d+\b",
]
_SOURCE_REFERENCE_RE = re.compile("|".join(_SOURCE_REFERENCE), re.IGNORECASE)


def no_source_reference(golden: Golden, facts: tuple[Fact, ...]) -> str | None:
    """Reject "what is the document about?" and "according to passage 2, ..."."""
    if m := _SOURCE_REFERENCE_RE.search(golden.question):
        return f"the question refers to a source text ({m.group(0).strip()!r}); the person has never seen one"
    return None


class Standalone:
    """A judge who sees ONLY the question must know exactly what it is about."""

    def __init__(self, llm: LLM, profile: DomainProfile):
        self.llm, self.profile = llm, profile

    def __call__(self, golden: Golden, facts: tuple[Fact, ...]) -> str | None:
        reply = parse_json(
            self.llm(
                f"[STANDALONE] Knowledge base: {self.profile.description}\n"
                "An expert of this field receives the question below, with nothing else.\n"
                "Is it specific enough to know exactly which thing it is about, and "
                "would a real user ask it? Answer false if it could apply to almost "
                "anything ('What is the default value?'), if a name it needs is "
                "missing, or if it is about a text rather than about the field.\n"
                f"Question: {golden.question}\n"
                'Reply with JSON only: {"ok": true or false, "reason": "..."}'
            )
        )
        return None if reply["ok"] is True else f"not standalone: {reply.get('reason')}"


class Answerable:
    """The evidence must suffice, and every piece of it must be necessary."""

    def __init__(self, llm: LLM):
        self.llm = llm

    def _sufficient(self, golden: Golden, evidence: list) -> bool:
        quotes = "\n".join(f"- [{e.source} > {e.section}] {e.quote}" for e in evidence)
        reply = parse_json(
            self.llm(
                "[ANSWERABLE] Using ONLY the evidence, not your own knowledge, decide "
                "whether it fully supports the proposed answer to the question.\n"
                f"Evidence:\n{quotes}\nQuestion: {golden.question}\n"
                f"Proposed answer: {golden.answer}\n"
                'Reply with JSON only: {"sufficient": true or false}'
            )
        )
        return reply["sufficient"] is True

    def __call__(self, golden: Golden, facts: tuple[Fact, ...]) -> str | None:
        if not self._sufficient(golden, golden.evidence):
            return "the facts do not fully support the answer"
        if len(golden.evidence) > 1:
            for i in range(len(golden.evidence)):
                rest = golden.evidence[:i] + golden.evidence[i + 1 :]
                if self._sufficient(golden, rest):
                    return "one of the facts is not needed to answer"
        return None


class NotDuplicate:
    """Reject a question whose words are nearly those of an accepted one.

    Questions that differ by a number or a reference ("pump P-12", "pump P-13")
    are different questions, however similar the rest is.
    """

    def __init__(self, threshold: float = 0.8):
        self.threshold = threshold
        self.accepted: list[set[str]] = []
        self._lock = threading.Lock()

    def __call__(self, golden: Golden, facts: tuple[Fact, ...]) -> str | None:
        words = set(normalize(golden.question).split())
        with self._lock:  # questions are written in parallel
            if any(self._same(words, other) for other in self.accepted):
                return "near-duplicate of an accepted question"
            self.accepted.append(words)
        return None

    def _same(self, a: set[str], b: set[str]) -> bool:
        if any(c.isdigit() for word in a ^ b for c in word):
            return False
        return len(a & b) / len(a | b) >= self.threshold


def default_filters(llm: LLM, profile: DomainProfile) -> list[Filter]:
    """Cheapest first. ``NotDuplicate`` stays last: it records what it accepts."""
    return [
        no_source_reference,
        Standalone(llm, profile),
        Answerable(llm),
        NotDuplicate(),
    ]
