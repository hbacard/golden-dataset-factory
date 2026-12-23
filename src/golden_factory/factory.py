"""The factory: passages -> facts -> questions -> filters -> goldens."""

import logging
import random
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from .filters import Filter, default_filters
from .models import LLM, DomainProfile, Evidence, Fact, Golden, Passage
from .sources import stratified_sample
from .strategies import MULTI_HOP, SINGLE_FACT, SITUATION, QuestionStrategy
from .text import coverage, normalize, parse_json

log = logging.getLogger(__name__)

DEFAULT_MIX = {SINGLE_FACT: 0.4, SITUATION: 0.35, MULTI_HOP: 0.25}


@dataclass
class BuildReport:
    """What was produced and why the rest was refused."""

    requested: dict[str, int] = field(default_factory=dict)
    accepted: Counter = field(default_factory=Counter)
    rejected: Counter = field(default_factory=Counter)
    passages: int = 0
    facts: int = 0


class GoldenDatasetFactory:
    """Build a golden dataset from any corpus.

    The writer of the questions never sees a passage, only isolated facts. It
    cannot ask "what is the document about?": it does not know there is one.

    Parameters
    ----------
    llm : LLM
        Function ``prompt -> text`` used to write.
    profile : DomainProfile
        Domain description, personas and language of the questions.
    mix : dict[QuestionStrategy, float] | None
        Question types and their shares.
    filters : list[Filter] | None
        Quality gates; defaults to :func:`default_filters` run by ``judge``.
    judge : LLM | None
        Model used by the default filters, ideally not the writer.
    attempts : int
        Attempts per question; the reason of a rejection is fed to the next one.
    min_quote_words : int
        Shorter quotes are refused: they would match unrelated passages.
    """

    def __init__(
        self,
        llm: LLM,
        profile: DomainProfile,
        mix: dict[QuestionStrategy, float] | None = None,
        filters: list[Filter] | None = None,
        judge: LLM | None = None,
        attempts: int = 2,
        min_quote_words: int = 5,
        seed: int = 0,
    ):
        self.llm = llm
        self.profile = profile
        self.mix = mix or DEFAULT_MIX
        self.filters = (
            default_filters(judge or llm, profile) if filters is None else filters
        )
        self.attempts = attempts
        self.min_quote_words = min_quote_words
        self.rng = random.Random(seed)

    def build(
        self,
        passages: Iterable[Passage],
        n: int,
        n_passages: int | None = None,
        **sampling,
    ) -> tuple[list[Golden], BuildReport]:
        """Produce up to ``n`` goldens; ``sampling`` goes to ``stratified_sample``."""
        report = BuildReport()
        sample = stratified_sample(passages, n_passages or n, self.rng, **sampling)
        report.passages = len(sample)
        facts = [f for p in sample for f in self.extract_facts(p, report)]
        report.facts = len(facts)

        goldens: list[Golden] = []
        total = sum(self.mix.values())
        for strategy, share in self.mix.items():
            target = round(n * share / total)
            report.requested[strategy.name] = target
            groups = strategy.select(facts, self.rng)
            while report.accepted[strategy.name] < target:
                if (group := next(groups, None)) is None:
                    break  # not enough facts: visible in the report
                if golden := self.write(strategy, group, report):
                    goldens.append(golden)
                    report.accepted[strategy.name] += 1
        return goldens, report

    def extract_facts(self, passage: Passage, report: BuildReport) -> list[Fact]:
        """Extract self-contained facts; drop those whose quote is not verbatim."""
        prompt = (
            f"[FACTS] Knowledge base: {self.profile.description}\n"
            "Extract up to 3 facts from the text that a professional would need one "
            "day: a behaviour, a constraint, a value, a cause, a procedure, a trade-off. "
            "Ignore tables of contents, navigation, licences, acknowledgements and "
            "generalities. Return [] if nothing qualifies.\n"
            "- statement: understandable alone, with the full name of the thing it is "
            "about (never 'it', 'this method', 'the document').\n"
            "- quote: ONE contiguous span copied character by character from the text, "
            "enough to prove the statement.\n"
            "- entities: the specific names involved (tools, parameters, concepts).\n"
            f"Source: {passage.source} > {passage.section}\n"
            f"<text>\n{passage.text}\n</text>\n"
            'Reply with JSON only: [{"statement": "", "quote": "", "entities": [""]}]'
        )
        try:
            items = [
                (
                    str(i["statement"]),
                    str(i["quote"]),
                    tuple(map(str, i.get("entities", ()))),
                )
                for i in parse_json(self.llm(prompt))
            ]
        except (ValueError, KeyError, TypeError) as exc:
            log.warning("unusable facts for %s: %s", passage.source, exc)
            report.rejected["facts: invalid reply"] += 1
            return []
        facts = []
        for statement, quote, entities in items:
            if len(normalize(quote).split()) < self.min_quote_words:
                report.rejected["facts: quote too short"] += 1
            elif coverage(quote, passage.text) < 1:
                report.rejected["facts: quote not verbatim"] += 1
            else:
                evidence = Evidence(quote, passage.source, passage.section)
                facts.append(Fact(statement, evidence, entities))
        return facts

    def write(
        self, strategy: QuestionStrategy, facts: tuple[Fact, ...], report: BuildReport
    ) -> Golden | None:
        """Write one question about ``facts``, retrying with the reason of refusal."""
        persona = self.rng.choice(self.profile.personas)
        feedback = ""
        for _ in range(self.attempts):
            prompt = (
                f"[QUESTION] Field: {self.profile.description}\n"
                f"You are {persona}. You have a need and ask a colleague for help.\n"
                f"{strategy.instruction}\n"
                "Name explicitly what you are asking about. Do not reveal the answer "
                "in the question.\n"
                + "".join(f"Fact: {f.statement}\n" for f in facts)
                + feedback
                + f"Write in {self.profile.language}. "
                'Reply with JSON only: {"question": "", "answer": ""}'
            )
            try:
                reply = parse_json(self.llm(prompt))
                golden = Golden(
                    question=str(reply["question"]).strip(),
                    answer=str(reply["answer"]).strip(),
                    type=strategy.name,
                    evidence=[f.evidence for f in facts],
                    metadata={"persona": persona},
                )
                name, reason = self._refusal(golden, facts)
            except (ValueError, KeyError, TypeError) as exc:
                log.warning("unusable reply: %s", exc)
                report.rejected[f"{strategy.name}: invalid reply"] += 1
                continue
            if reason is None:
                golden.metadata["lexical_overlap"] = _overlap(golden)
                return golden
            report.rejected[f"{strategy.name}: {name}"] += 1
            feedback = (
                f"Your previous question was refused: {golden.question!r} ({reason}).\n"
            )
        return None

    def _refusal(self, golden: Golden, facts: tuple[Fact, ...]):
        if not golden.question or not golden.answer:
            return "empty", "question or answer is empty"
        for check in self.filters:
            if reason := check(golden, facts):
                return getattr(check, "__name__", type(check).__name__), reason
        return None, None


def _overlap(golden: Golden) -> float:
    """Share of the question's words (4+ letters) found in the evidence."""
    words = {w for w in normalize(golden.question).split() if len(w) > 3}
    quotes = {w for e in golden.evidence for w in normalize(e.quote).split()}
    return round(len(words & quotes) / len(words), 2) if words else 0.0
