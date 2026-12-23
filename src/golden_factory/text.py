"""Text normalisation, quote matching and tolerant JSON parsing."""

import json
import re
import unicodedata


def normalize(text: str) -> str:
    """Case, punctuation, whitespace and line-break-hyphen insensitive form."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return " ".join(re.findall(r"\w+", text.lower()))


def coverage(quote: str, text: str) -> float:
    """1.0 if ``quote`` is in ``text``, else the share of its word trigrams that are."""
    q, t = normalize(quote), normalize(text)
    if not q:
        return 0.0
    if f" {q} " in f" {t} ":
        return 1.0
    words = q.split()
    grams = [" ".join(words[i : i + 3]) for i in range(len(words) - 2)]
    # strictly below 1: only an exact match may score 1
    return (
        min(0.99, sum(f" {g} " in f" {t} " for g in grams) / len(grams))
        if grams
        else 0.0
    )


def parse_json(reply: str):
    """Parse the first JSON value of an LLM reply.

    Code fences, prose and the ``<think>`` block of reasoning models are ignored.
    """
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"[\[{]", reply):
        try:
            return decoder.raw_decode(reply, match.start())[0]
        except json.JSONDecodeError:
            continue
    raise ValueError(f"no JSON in LLM reply: {reply[:200]!r}")
