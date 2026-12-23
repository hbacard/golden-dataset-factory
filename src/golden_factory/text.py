"""Text normalisation, quote matching and tolerant JSON parsing."""

import json
import re
import unicodedata


def normalize(text: str) -> str:
    """Case, punctuation, whitespace and line-break-hyphen insensitive form."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return " ".join(re.findall(r"\w+", text.lower()))


def find_quote(quote: str, text: str) -> tuple[int, int] | None:
    """Where a quote is in the original text, whatever separates its words.

    A model often changes a line break or a quotation mark while copying.
    """
    if (at := text.find(quote)) >= 0:
        return at, at + len(quote)
    words = re.findall(r"\w+", quote)
    if not words:
        return None
    pattern = r"\b" + r"\W+".join(map(re.escape, words)) + r"\b"
    match = re.search(pattern, text, re.IGNORECASE)
    if not match:
        return None
    start, end = match.span()
    # the punctuation that closes the quote belongs to it
    closing = len(re.search(r"\W*$", quote).group())
    end += len(re.match(r"[^\w\s]*", text[end : end + closing]).group())
    return start, end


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


_INLINE_LINK = re.compile(r"!?\[([^\]]*)\]\([^)\s]*\)")
_REFERENCE_LINK = re.compile(r"\[([^\]]+)\]\[(?:[\w.\-]*[A-Za-z][\w.\-]*)?\]")


def plain(text: str, keep_label: bool = True) -> str:
    """Markdown links replaced by their label, or removed."""
    label = r"\1" if keep_label else ""
    return _REFERENCE_LINK.sub(label, _INLINE_LINK.sub(label, text))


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
