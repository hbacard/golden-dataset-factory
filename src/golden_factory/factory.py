"""The factory: passages -> facts -> questions -> filters -> goldens."""

import logging
import random
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import islice

from .filters import Filter, default_filters
from .models import LLM, DomainProfile, Evidence, Fact, Golden, Passage
from .sources import stratified_sample
from .strategies import MULTI_HOP, SINGLE_FACT, SITUATION, QuestionStrategy
from .text import coverage, normalize, parse_json

log = logging.getLogger(__name__)

DEFAULT_MIX = {SINGLE_FACT: 0.4, SITUATION: 0.35, MULTI_HOP: 0.25}
NOT_JSON = "Your previous reply was not the requested JSON.\n"

# (stage, done, total), called from the thread that runs ``build``
Progress = Callable[[str, int, int], None]


@dataclass
class BuildReport:
    """What was produced and why the rest was refused."""

    requested: dict[str, int] = field(default_factory=dict)
    accepted: Counter = field(default_factory=Counter)
    rejected: Counter = field(default_factory=Counter)
    passages: int = 0
    facts: int = 0


def split_target(n: int, mix: dict[QuestionStrategy, float]) -> dict[str, int]:
    """Share ``n`` questions between strategies; the parts always add up to ``n``."""
    total = sum(mix.values())
    exact = {s.name: n * share / total for s, share in mix.items()}
    parts = {name: int(x) for name, x in exact.items()}
    by_remainder = sorted(exact, key=lambda name: parts[name] - exact[name])
    for name in by_remainder[: n - sum(parts.values())]:
        parts[name] += 1
    return parts


class GoldenDatasetFactory:
    """Build a golden dataset from any corpus.

    The writer of the questions never sees a passage, only isolated facts. It
    cannot ask "what is the document about?": it does not know there is one.

    Parameters
    ----------
    llm : LLM
        Function ``prompt -> text`` used to write. Must accept concurrent calls.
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
    concurrency : int
        Number of passages or questions processed at the same time.
    progress : Progress | None
        Called after each passage and each question.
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
        concurrency: int = 4,
        progress: Progress | None = None,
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
        self.concurrency = concurrency
        self.progress = progress or (lambda stage, done, total: None)

    def build(
        self,
        passages: Iterable[Passage],
        n: int,
        n_passages: int | None = None,
        **sampling,
    ) -> tuple[list[Golden], BuildReport]:
        """Produce up to ``n`` goldens; ``sampling`` goes to ``stratified_sample``."""
        report = BuildReport(requested=split_target(n, self.mix))
        sample = stratified_sample(passages, n_passages or n, self.rng, **sampling)
        report.passages = len(sample)

        facts: list[Fact] = []
        results = self._parallel(self.extract_facts, [(p,) for p in sample])
        for done, (found, refused) in enumerate(results, 1):
            facts.extend(found)
            report.rejected.update(refused)
            self.progress("passages read", done, len(sample))
        report.facts = len(facts)

        goldens: list[Golden] = []
        for strategy in self.mix:
            groups = strategy.select(facts, self.rng)
            target = report.requested[strategy.name]
            # Each wave asks for what is still missing, so nothing is written in vain.
            while missing := target - report.accepted[strategy.name]:
                wave = [
                    (strategy, group, self.rng.choice(self.profile.personas))
                    for group in islice(groups, missing)
                ]
                if not wave:
                    break  # not enough facts: visible in the report
                for golden, refused in self._parallel(self.write, wave):
                    report.rejected.update(refused)
                    if golden:
                        goldens.append(golden)
                        report.accepted[strategy.name] += 1
                        self.progress("questions accepted", len(goldens), n)
        return goldens, report

    def _parallel(self, function: Callable, calls: list[tuple]) -> Iterator:
        """Results of ``function(*args)`` in order; an error cancels what is left."""
        pool = ThreadPoolExecutor(self.concurrency)
        try:
            for future in [pool.submit(function, *args) for args in calls]:
                yield future.result()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def extract_facts(self, passage: Passage) -> tuple[list[Fact], Counter]:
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
        refused: Counter = Counter()
        items = []
        for attempt in range(self.attempts):
            reply = self.llm(prompt if attempt == 0 else NOT_JSON + prompt)
            try:
                items = _facts(parse_json(reply))
                break
            except (ValueError, KeyError, TypeError) as exc:
                log.debug("unusable facts for %s: %s", passage.source, exc)
                refused["facts: invalid reply"] += 1
        facts = []
        for statement, quote, entities in items:
            if len(normalize(quote).split()) < self.min_quote_words:
                refused["facts: quote too short"] += 1
            elif coverage(quote, passage.text) < 1:
                refused["facts: quote not verbatim"] += 1
            else:
                evidence = Evidence(quote, passage.source, passage.section)
                facts.append(Fact(statement, evidence, entities))
        return facts, refused

    def write(
        self, strategy: QuestionStrategy, facts: tuple[Fact, ...], persona: str
    ) -> tuple[Golden | None, Counter]:
        """Write one question about ``facts``, retrying with the reason of refusal."""
        refused: Counter = Counter()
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
                log.debug("unusable reply: %s", exc)
                refused[f"{strategy.name}: invalid reply"] += 1
                feedback = NOT_JSON
                continue
            if reason is None:
                golden.metadata["lexical_overlap"] = _overlap(golden)
                return golden, refused
            refused[f"{strategy.name}: {name}"] += 1
            feedback = (
                f"Your previous question was refused: {golden.question!r} ({reason}).\n"
            )
        return None, refused

    def _refusal(self, golden: Golden, facts: tuple[Fact, ...]):
        if not golden.question or not golden.answer:
            return "empty", "question or answer is empty"
        for check in self.filters:
            if reason := check(golden, facts):
                return getattr(check, "__name__", type(check).__name__), reason
        return None, None


def _facts(reply) -> list[tuple[str, str, tuple[str, ...]]]:
    """Read facts from parsed JSON; small models often wrap the list in an object."""
    if isinstance(reply, dict):
        lists = [v for v in reply.values() if isinstance(v, list)]
        reply = [reply] if "statement" in reply else lists[0] if lists else reply
    return [
        (str(i["statement"]), str(i["quote"]), tuple(map(str, i.get("entities") or ())))
        for i in reply
    ]


def _overlap(golden: Golden) -> float:
    """Share of the question's words (4+ letters) found in the evidence."""
    words = {w for w in normalize(golden.question).split() if len(w) > 3}
    quotes = {w for e in golden.evidence for w in normalize(e.quote).split()}
    return round(len(words & quotes) / len(words), 2) if words else 0.0
