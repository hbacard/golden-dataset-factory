"""The factory: passages -> facts -> questions -> filters -> goldens."""

import logging
import random
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import islice

from .filters import Filter, default_filters
from .models import (
    KEPT,
    LLM,
    REJECTED,
    DomainProfile,
    Evidence,
    Fact,
    Golden,
    Passage,
)
from .sources import stratified_sample
from .strategies import MULTI_HOP, SINGLE_FACT, SITUATION, QuestionStrategy
from .text import coverage, normalize, parse_json, plain

log = logging.getLogger(__name__)

DEFAULT_MIX = {SINGLE_FACT: 0.4, SITUATION: 0.35, MULTI_HOP: 0.25}
POOL = 200  # groups of facts compared to keep the sources balanced
NOT_JSON = "Your previous reply was not the requested JSON.\n"

# (stage, done, total), called from the thread that runs ``build``
Progress = Callable[[str, int, int], None]
OnGolden = Callable[[Golden, tuple[Fact, ...]], None]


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
    max_quote_words : int
        Longer quotes are refused: they hold several facts, and so would the question.
    max_tries : int
        Groups of facts tried per requested question before giving up, so that a
        type the corpus does not suit cannot consume calls without end.
    concurrency : int
        Number of passages or questions processed at the same time.
    progress : Progress | None
        Called after each passage and each question.
    on_golden : OnGolden | None
        Called with each accepted question and its facts, as soon as it is ready.
    """

    def __init__(
        self,
        llm: LLM,
        profile: DomainProfile,
        mix: dict[QuestionStrategy, float] | None = None,
        filters: list[Filter] | None = None,
        judge: LLM | None = None,
        attempts: int = 3,
        min_quote_words: int = 8,
        max_quote_words: int = 60,
        max_tries: int = 4,
        seed: int = 0,
        concurrency: int = 4,
        progress: Progress | None = None,
        on_golden: OnGolden | None = None,
    ):
        self.llm = llm
        self.profile = profile
        self.mix = mix or DEFAULT_MIX
        self.filters = (
            default_filters(judge or llm, profile) if filters is None else filters
        )
        self.attempts = attempts
        self.min_quote_words = min_quote_words
        self.max_quote_words = max_quote_words
        self.max_tries = max_tries
        self.rng = random.Random(seed)
        self.concurrency = concurrency
        self.progress = progress or (lambda stage, done, total: None)
        self.on_golden = on_golden or (lambda golden, facts: None)
        self._taste = ""

    def build(
        self,
        passages: Iterable[Passage],
        n: int,
        n_passages: int | None = None,
        existing: Iterable[Golden] = (),
        used_quotes: Iterable[str] = (),
        **sampling,
    ) -> tuple[list[Golden], BuildReport]:
        """Produce up to ``n`` goldens; ``sampling`` goes to ``stratified_sample``.

        ``n_passages`` defaults to twice ``n``: many facts do not make a question.

        To add to a dataset, pass its goldens as ``existing``: their quotes are not
        used again, and what a person kept or rejected guides the writer. Quotes of
        deleted questions go in ``used_quotes``. Change ``seed`` to read other passages.
        """
        existing = list(existing)
        self._taste = _taste(existing)
        for check in self.filters:
            if remember := getattr(check, "remember", None):
                remember(existing)
        report = BuildReport(requested=split_target(n, self.mix))
        sampling.setdefault("together", 1 + any(s.combines_facts for s in self.mix))
        wanted = n_passages or 2 * n
        sampling.setdefault("per_stratum", max(5, wanted // 10))
        sample = stratified_sample(passages, wanted, self.rng, **sampling)
        report.passages = len(sample)

        facts: list[Fact] = []
        results = self._parallel(self.extract_facts, [(p,) for p in sample])
        for done, (found, refused) in enumerate(results, 1):
            facts.extend(found)
            report.rejected.update(refused)
            self.progress("passages read", done, len(sample))
        report.facts = len(facts)

        goldens: list[Golden] = []
        # The same fact makes only one question.
        used = set(used_quotes) | {e.quote for g in existing for e in g.evidence}
        per_source = Counter(
            s for g in existing for s in {e.source for e in g.evidence}
        )
        missing = 0
        # Two-fact questions first: what the corpus cannot give is made up for by the
        # other types.
        for strategy in sorted(self.mix, key=lambda s: not s.combines_facts):
            target = report.requested[strategy.name]
            if not strategy.combines_facts:
                target += missing
                missing = 0
            groups = strategy.select(facts, self.rng)
            tries = self.max_tries * target
            waiting: list[tuple[Fact, ...]] = []
            # Each wave asks for what is still missing, so nothing is written in vain.
            while left := target - report.accepted[strategy.name]:
                waiting.extend(islice(groups, POOL - len(waiting)))
                chosen = _choose(waiting, min(left, tries), used, per_source)
                if not chosen:
                    break  # not enough facts: visible in the report
                tries -= len(chosen)
                wave = [
                    (strategy, group, self.rng.choice(self.profile.personas))
                    for group in chosen
                ]
                results = self._parallel(self.write, wave)
                for (_, group, _), (golden, refused) in zip(wave, results, strict=True):
                    report.rejected.update(refused)
                    if golden:
                        used.update(f.evidence.quote for f in group)
                        per_source.update({f.evidence.source for f in group})
                        goldens.append(golden)
                        report.accepted[strategy.name] += 1
                        self.on_golden(golden, group)
                        self.progress("questions accepted", len(goldens), n)
            missing += target - report.accepted[strategy.name]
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
            "generalities, and rows of tables. Return [] if nothing qualifies.\n"
            "- subject: the product, library, organisation or rule the fact belongs to, "
            "copied from the source line or the text. Someone who has NOT read the text "
            "must already know this name: 'LocalStack', not 'the container' and not the "
            "name of a function or class.\n"
            "- need: the problem or goal of someone who does not know the fact, in "
            "their own words, without naming the function, setting or value that "
            "solves it.\n"
            "- statement: understandable alone, with the full name of the thing it is "
            "about (never 'it', 'this method', 'the document').\n"
            "- quote: ONE contiguous span copied character by character from the text, "
            "one sentence, two at most, enough to prove the whole statement. Include the "
            "code or list that a sentence announces, and the sentence that names what "
            "'the function' or 'it' is. If this gets long, skip the fact.\n"
            "- entities: the specific names involved (tools, parameters, concepts).\n"
            f"Source: {passage.source} > {passage.section}\n"
            f"<text>\n{passage.text}\n</text>\n"
            'Reply with JSON only: [{"subject": "", "need": "", "statement": "", '
            '"quote": "", "entities": [""]}]'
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
        known = f" {normalize(f'{passage.source} {passage.section} {passage.text}')} "
        for subject, need, statement, quote, entities in items:
            length = len(normalize(plain(quote)).split())
            if quote.count("|") > 1:
                refused["facts: table row, unreadable without its header"] += 1
            elif length < self.min_quote_words:
                refused["facts: quote too short"] += 1
            elif quote.rstrip().endswith(":"):
                refused["facts: quote stops before what it announces"] += 1
            elif length > self.max_quote_words:
                refused["facts: quote too long"] += 1
            elif len(normalize(plain(quote, keep_label=False)).split()) < 4:
                refused["facts: only links"] += 1
            elif coverage(quote, passage.text) < 1:
                refused["facts: quote not verbatim"] += 1
            elif not subject.strip() or f" {normalize(subject)} " not in known:
                refused["facts: subject not in the text"] += 1
            else:
                evidence = Evidence(quote, passage.source, passage.section)
                facts.append(
                    Fact(statement, evidence, subject, need, entities, passage.text)
                )
        return facts, refused

    def write(
        self, strategy: QuestionStrategy, facts: tuple[Fact, ...], persona: str
    ) -> tuple[Golden | None, Counter]:
        """Write one question about ``facts``, retrying with the reason of refusal."""
        refused: Counter = Counter()
        feedback = ""
        names = " and ".join(dict.fromkeys(f.subject for f in facts))
        language = self.profile.language
        for _ in range(self.attempts):
            prompt = (
                f"[QUESTION] Field: {self.profile.description}\n"
                f"You are {persona}. You have a need and ask a colleague for help.\n"
                f"{strategy.instruction}\n"
                "- Ask ONE thing, in at most 35 words.\n"
                f"- Name {names} where it comes naturally, not as a heading.\n"
                "- Keep technical terms and names as they are, do not translate them.\n"
                "- Do not reveal the answer in the question.\n"
                "- Answer the question, no more: leave out what it does not ask. Use only "
                "what the exact words say.\n"
                + "".join(
                    f"Fact about {f.subject}: {plain(f.statement)}\n"
                    f"Need: {f.need}\n"
                    f"Exact words: {plain(f.evidence.quote)}\n"
                    for f in facts
                )
                + self._taste
                + feedback
                + f"Write both the question and the answer in {language}.\n"
                'Reply with JSON only: {"question": "...", "answer": "..."}'
            )
            try:
                reply = parse_json(self.llm(prompt))
                golden = Golden(
                    question=plain(str(reply["question"])).strip(),
                    answer=plain(str(reply["answer"])).strip(),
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


def _facts(reply) -> list[tuple[str, str, str, str, tuple[str, ...]]]:
    """Read facts from parsed JSON; small models often wrap the list in an object."""
    if isinstance(reply, dict):
        lists = [v for v in reply.values() if isinstance(v, list)]
        reply = [reply] if "statement" in reply else lists[0] if lists else reply
    return [
        (
            str(i["subject"]),
            str(i.get("need") or i["statement"]),
            str(i["statement"]),
            str(i["quote"]),
            tuple(map(str, i.get("entities") or ())),
        )
        for i in reply
    ]


def _taste(goldens: list[Golden], limit: int = 6) -> str:
    """What the person kept and rejected, as advice to the writer."""
    kept = [g for g in goldens if g.metadata.get("review") == KEPT][-limit:]
    rejected = [g for g in goldens if g.metadata.get("review") == REJECTED][-limit:]
    advice = ""
    if kept:
        advice += "Questions the user liked. Follow their style, not their subject:\n"
        advice += "".join(f"- {g.question}\n" for g in kept)
    if rejected:
        advice += "Questions the user refused. Do not repeat their faults:\n"
        for g in rejected:
            reason = g.metadata.get("reject_reason") or "not useful"
            advice += f"- {g.question} ({reason})\n"
    return advice


def _choose(
    waiting: list[tuple[Fact, ...]], count: int, used: set[str], per_source: Counter
) -> list[tuple[Fact, ...]]:
    """Take ``count`` groups out of ``waiting``, the least used sources first.

    Two groups never share a quote, with each other or with an accepted question.
    """
    waiting[:] = [g for g in waiting if not used & {f.evidence.quote for f in g}]
    taken, load = set(), Counter(per_source)
    chosen: list[tuple[Fact, ...]] = []
    while len(chosen) < count:
        free = [g for g in waiting if not taken & {f.evidence.quote for f in g}]
        if not free:
            break
        group = min(free, key=lambda g: max(load[f.evidence.source] for f in g))
        chosen.append(group)
        waiting.remove(group)
        taken.update(f.evidence.quote for f in group)
        load.update({f.evidence.source for f in group})
    return chosen


def _overlap(golden: Golden) -> float:
    """Share of the question's words (4+ letters) found in the evidence."""
    words = {w for w in normalize(golden.question).split() if len(w) > 3}
    quotes = {w for e in golden.evidence for w in normalize(e.quote).split()}
    return round(len(words & quotes) / len(words), 2) if words else 0.0
