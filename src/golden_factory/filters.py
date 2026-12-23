"""Quality gates. A filter returns ``None`` (accepted) or the reason of rejection.

The reason is sent back to the question writer for its next attempt.
"""

import re
import threading
from collections.abc import Callable

from .models import LLM, DomainProfile, Evidence, Fact, Golden
from .text import normalize, parse_json

SITUATION_TYPE = "situation"
Filter = Callable[[Golden, tuple[Fact, ...]], str | None]

_DOCS_FR = r"(?:documentation|doc|guide|manuel|notice|readme)"
_DOCS_EN = r"(?:documentation|docs|guide|manual|readme)"
_UNIT_FR = r"(?:passage|extrait|contexte|texte|document|chunk|paragraphe|chapitre|section|article|page|tableau|figure)"
_UNIT_EN = r"(?:passage|excerpt|context|text|document|chunk|paragraph|chapter|section|article|page|table|figure)"
_THE_FR = r"(?:le\s+|la\s+|les\s+|l['’]|ce\s+|cet\s+|cette\s+|ces\s+)"

# Only wordings that point AT the source. "How do I insert a table in the
# document?" is legitimate for a corpus about Word: borderline cases are left to
# the ``Natural`` judge.
_SOURCE_REFERENCE = [
    rf"\b(?:d['’]après|selon)\s+{_THE_FR}{_UNIT_FR}s?\b",
    rf"\b(?:d['’]après|selon)\s+{_THE_FR}{_DOCS_FR}\b",
    rf"\b(?:dit|disent|indique|précise|explique|mentionne|recommande)(?:nt|-elle|-il)?\s+{_THE_FR}{_DOCS_FR}\b",
    rf"\b(?:according\s+to|based\s+on)\s+the\s+(?:\w+\s+){{0,3}}{_DOCS_EN}\b",
    rf"\bdoes\s+the\s+(?:\w+\s+){{0,3}}{_DOCS_EN}\s+(?:say|state|mention|explain|recommend)\b",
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


_ASKS_FR = r"(?:comment|pourquoi|quand|où|combien|quoi|quel(?:le)?s?|lequel|laquelle|lesquel(?:le)?s)"
_ASKS_EN = r"(?:how|why|when|where|who|what|which)"
_INVERTED = r"-(?:t-)?(?:il|elle|on|ils|elles|je|tu|nous|vous)\b"  # "bloque-t-il"
_SECOND_QUESTION_RE = re.compile(
    rf"\b(?:et|ou)\s+(?:(?:à|de|dans|par|pour|avec|sur)\s+)?{_ASKS_FR}\b"
    rf"|\b(?:and|or)\s+(?:(?:at|in|by|for|with|on|from)\s+)?{_ASKS_EN}\b"
    r"|\bet\s+que\s+(?:signifie|veut|fait|se\s+passe|dit|devien|faut|faire|doi|peu)"
    r"|\bet\s+(?:qu['’])?est-ce\b"
    rf"|{_INVERTED}[^?]*\b(?:et|ou)\b[^?]*{_INVERTED}"
    r"|\b(?:and|or)\s+(?:does|did|(?:is|are|can|will|should|do)\s+(?:it|they|i|you|we|the))\b"
    r"|\?.*\?",
    re.IGNORECASE | re.DOTALL,
)


def one_question(golden: Golden, facts: tuple[Fact, ...]) -> str | None:
    """Reject "what is X, and how do I Y?": half an answer cannot be scored."""
    if m := _SECOND_QUESTION_RE.search(golden.question):
        return f"it asks two things ({m.group(0).strip()[:40]!r}); ask only one"
    return None


# Frequent words. Some belong to several languages: only a clear winner counts.
_WORDS = {
    "English": "the is are of and to with that this it by you your not does which from be can "
    "an in on one another any or at as when if only its into each has have was but no",
    "French": "le les des est une du dans pour que qui vous sur avec pas sont cette il au "
    "l d qu c s n un la de et en ou ne ce ces se sa son leur aux par si mais votre",
    "German": "der die das und ist nicht mit ein eine zu den von für auf sie wird dem in an "
    "im oder als wenn nur bei nach aus durch werden kann einen",
    "Spanish": "el los las una del por con para es se como su más está al lo la de en y o "
    "que un no si sin sus pero cuando puede",
    "Italian": "il di che è per una con non sono della dei nel gli alla lo la l un in da si "
    "ma se come questo quando può le",
}
_WORDS = {name: set(words.split()) for name, words in _WORDS.items()}


def guess_language(text: str) -> str | None:
    """Language of a text, or None when it is too short or not clear."""
    words = normalize(text).split()
    scores = sorted((sum(w in s for w in words), n) for n, s in _WORDS.items())
    (second, _), (best, name) = scores[-2:]
    return name if best >= 3 and best >= 2 * second else None


_NATIVE_NAMES = {
    "français": "French",
    "deutsch": "German",
    "español": "Spanish",
    "italiano": "Italian",
}


class RightLanguage:
    """Question and answer must be in the language asked for, not in the corpus's.

    Does nothing for a language it does not know.
    """

    def __init__(self, language: str):
        name = language.strip().lower()
        self.language = _NATIVE_NAMES.get(name, name.capitalize())

    def __call__(self, golden: Golden, facts: tuple[Fact, ...]) -> str | None:
        if self.language not in _WORDS:
            return None
        for part, text in (("question", golden.question), ("answer", golden.answer)):
            if (found := guess_language(text)) and found != self.language:
                return f"the {part} is in {found}; write it in {self.language}"
        return None


class NamesSubject:
    """The question must name what it is about.

    Asking a model "is this question specific?" is not enough: a small one says
    yes and imagines a subject. The name is looked up in the question first; the
    judge is only asked about a possible translation.
    """

    def __init__(self, llm: LLM):
        self.llm = llm

    def __call__(self, golden: Golden, facts: tuple[Fact, ...]) -> str | None:
        question = f" {normalize(golden.question)} "
        for subject in dict.fromkeys(f.subject for f in facts):
            if f" {normalize(subject)} " in question:
                continue
            reply = parse_json(
                self.llm(
                    f"[SUBJECT] Question: {golden.question}\n"
                    f"Does this question contain the name {subject!r}, possibly "
                    "translated, abbreviated or inflected? A generic word such as "
                    "'the iterator' or 'this server' is not a name.\n"
                    'Reply with JSON only: {"named": true or false}'
                )
            )
            if reply["named"] is not True:
                return (
                    f"it never names {subject!r}, so nobody can tell what it is about"
                )
        return None


_IDENTIFIER = re.compile(
    r"\w+(?=\(\))|\w*[A-Za-z]_\w+|(?:[A-Z][a-z0-9]+){3,}"  # f(), max_size, ModelRunConfig
)


def gives_away(golden: Golden, facts: tuple[Fact, ...]) -> str | None:
    """Reject a situation that names the function or setting it is looking for."""
    if golden.type != SITUATION_TYPE:
        return None
    question = f" {normalize(golden.question.replace('.', ' '))} "
    subjects = " ".join(normalize(f.subject) for f in facts)
    for name in dict.fromkeys(_IDENTIFIER.findall(golden.answer)):
        if f" {normalize(name)} " in question and normalize(name) not in subjects:
            return (
                f"it names {name!r}, which is the answer; describe the problem of "
                "someone who has never heard of it"
            )
    return None


FLAWS = {
    "vague": "it could apply to many things, a name it needs is missing, or it asks for "
    "an overview ('what can X do?')",
    "artificial": "nobody would say it: it was written from the answer, lists its "
    "elements, or strings technical terms together",
    "about_text": "it is about a documentation or a text, not about the field",
    "gives_away": "it already contains its answer",
    "two_topics": "it joins matters that have nothing to do with each other",
}


class Natural:
    """Would a real person ask this?

    The judge must pick a flaw from a list. Asked "is it good?", models say yes.
    """

    def __init__(self, llm: LLM, profile: DomainProfile):
        self.llm, self.profile = llm, profile

    def __call__(self, golden: Golden, facts: tuple[Fact, ...]) -> str | None:
        flaws = "".join(f"- {name}: {what}\n" for name, what in FLAWS.items())
        reply = parse_json(
            self.llm(
                f"[NATURAL] Field: {self.profile.description}\n"
                "The question below should be one that a real person types to an "
                "assistant, with a real problem in mind and without having read the "
                "answer. Be severe: most drafts have a flaw. Which one is the worst?\n"
                f"{flaws}- none: a colleague could have asked exactly this\n"
                f"Question: {golden.question}\nAnswer: {golden.answer}\n"
                'Reply with JSON only: {"flaw": "one name of the list", '
                '"reason": "in a few words"}'
            )
        )
        flaw = str(reply["flaw"]).strip().lower()
        if flaw == "none":
            return None
        if flaw not in FLAWS:
            raise ValueError(f"unknown flaw {flaw!r}")
        return f"{FLAWS[flaw]} ({reply.get('reason')})"


def _quotes(evidence: list[Evidence]) -> str:
    return "\n".join(f"- [{e.source} > {e.section}] {e.quote}" for e in evidence)


class Answerable:
    """The evidence must suffice, and every piece of it must be necessary.

    Necessity is judged on the question alone: compared with the proposed answer, a
    useless second fact looks needed as soon as the answer mentions it.
    """

    def __init__(self, llm: LLM):
        self.llm = llm

    def _enough(self, golden: Golden, evidence: list[Evidence]) -> bool:
        reply = parse_json(
            self.llm(
                "[ENOUGH] Using ONLY the evidence, could a careful reader answer the "
                "question? Do not ask for details that the question does not ask.\n"
                f"Evidence:\n{_quotes(evidence)}\nQuestion: {golden.question}\n"
                'Reply with JSON only: {"sufficient": true or false}'
            )
        )
        return reply["sufficient"] is True

    def _supported(self, golden: Golden) -> tuple[bool, str]:
        reply = parse_json(
            self.llm(
                "[ANSWERABLE] Judge the proposed answer. It is sufficient only if BOTH "
                "are true:\n"
                "1. the evidence alone, without your own knowledge, supports all of it;\n"
                "2. it solves the question: whoever asks 'how' learns what to do, and no "
                "word such as 'the function' or 'it' points to something never named.\n"
                f"Evidence:\n{_quotes(golden.evidence)}\nQuestion: {golden.question}\n"
                f"Proposed answer: {golden.answer}\n"
                'Reply with JSON only: {"sufficient": true or false, '
                '"problem": "what is missing or added, in a few words"}'
            )
        )
        return reply["sufficient"] is True, str(reply.get("problem") or "")

    def __call__(self, golden: Golden, facts: tuple[Fact, ...]) -> str | None:
        sufficient, problem = self._supported(golden)
        if not sufficient:
            return (
                "the exact words do not fully support the answer: "
                f"{problem or 'something is missing or added'}. Give a complete "
                "answer that adds nothing, or ask something else about the fact"
            )
        if len(golden.evidence) > 1:
            for i in range(len(golden.evidence)):
                rest = golden.evidence[:i] + golden.evidence[i + 1 :]
                if self._enough(golden, rest):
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

    def remember(self, goldens: list[Golden]) -> None:
        """Compare new questions with these ones too."""
        with self._lock:
            self.accepted.extend(set(normalize(g.question).split()) for g in goldens)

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
        one_question,
        RightLanguage(profile.language),
        gives_away,
        NamesSubject(llm),
        Natural(llm, profile),
        Answerable(llm),
        NotDuplicate(),
    ]
