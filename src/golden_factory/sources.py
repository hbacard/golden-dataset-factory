"""Where passages come from: a file of chunks, a Qdrant collection, or any iterable."""

import json
import os
import random
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from .models import Passage

# Usual names, by order of preference: chunkflow, LangChain, LlamaIndex, home-made.
TEXT_KEYS = ("text", "page_content", "content", "chunk_text", "document", "body")
SOURCE_KEYS = (
    "source_file", "source", "metadata.source", "file_name", "metadata.file_name",
    "filename", "file_path", "metadata.file_path", "path", "url", "metadata.url", "doc_id",
)  # fmt: skip
SECTION_KEYS = (
    "heading_path", "section", "metadata.section", "heading", "title", "metadata.title",
)  # fmt: skip
PARENT_ID_KEYS = (
    "parent_id", "metadata.parent_id", "parentId", "metadata.parentId",
    "parent_chunk_id", "metadata.parent_chunk_id",
)  # fmt: skip

Condition = tuple[str, str | int | bool | None]


class SourceError(ValueError):
    """The chunks cannot be read as asked."""


@dataclass(frozen=True)
class Fields:
    """Which keys of a record hold what. Dots reach nested keys: ``metadata.source``.

    ``where`` keeps only the records having these values, typically the parents of
    a parent/child collection: they are what the retriever returns. The value None
    keeps the records without this key.

    ``parents`` is a condition to suggest: it is set when parents and children seem
    to be read together, so that nobody finds out from the questions.
    """

    text: str
    source: str | None = None
    section: str | None = None
    where: tuple[Condition, ...] = ()
    parents: Condition | None = None


def get(record: dict, key: str | None):
    """Value at a dotted key, or None."""
    value = record
    for part in (key or "").split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def find_parents(records: list[dict]) -> Condition | None:
    """A condition that picks the parents, if the records mix them with children."""
    keys = {k: None for r in records for k in r if k != "metadata"}
    for r in records:
        if isinstance(r.get("metadata"), dict):
            keys |= {f"metadata.{k}": None for k in r["metadata"]}
    for key in keys:
        values = {v for r in records if isinstance(v := get(r, key), str)}
        kinds = {v: v.lower().split("_")[0] for v in values}
        if set(kinds.values()) == {"parent", "child"}:
            return key, next(v for v in sorted(kinds) if kinds[v] == "parent")
    for key in PARENT_ID_KEYS:
        if len({get(r, key) in (None, "") for r in records}) == 2:
            return key, None
    return None


def detect_fields(records: Iterable[dict], **overrides) -> Fields:
    """Guess the fields from a few records; ``overrides`` win over the guess."""
    sample = list(records)
    if not sample:
        raise SourceError("no chunk found")

    def first(keys: tuple[str, ...]) -> str | None:
        found = (k for k in keys if any(isinstance(get(r, k), str) for r in sample))
        return next(found, None)

    kinds = {get(r, "chunk_type") for r in sample}
    fields = {
        "text": first(TEXT_KEYS),
        "source": first(SOURCE_KEYS),
        "section": first(SECTION_KEYS),
        "where": (("chunk_type", "parent"),) if kinds & {"parent", "child"} else (),
    } | {k: v for k, v in overrides.items() if v is not None}
    text = fields["text"]
    if text is None or not any(isinstance(get(r, text), str) for r in sample):
        keys = ", ".join(sorted({k for r in sample for k in r})) or "none"
        what = "cannot tell which field" if text is None else f"field {text!r} never"
        raise SourceError(f"{what} holds the text of the chunks. Fields found: {keys}")
    unsure = not fields["where"] and overrides.get("where") is None
    return Fields(**fields, parents=find_parents(sample) if unsure else None)


def _matches(found, value) -> bool:
    return found in (None, "") if value is None else found == value


def to_passages(records: Iterable[dict], fields: Fields) -> Iterator[Passage]:
    """Passages of the records that match ``fields.where`` and have some text."""
    for record in records:
        text = get(record, fields.text)
        if not isinstance(text, str) or not text.strip():
            continue
        if not all(_matches(get(record, k), value) for k, value in fields.where):
            continue
        yield Passage(
            text=text,
            source=str(get(record, fields.source) or ""),
            section=str(get(record, fields.section) or ""),
        )


def read_records(path: str | Path) -> list[dict]:
    """Records of a ``.json`` list or of a ``.jsonl`` file."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in (".jsonl", ".ndjson"):
            records = [json.loads(line) for line in text.split("\n") if line.strip()]
        else:
            records = json.loads(text)
    except OSError as exc:
        raise SourceError(f"cannot read {path}: {exc.strerror}") from None
    except ValueError as exc:
        raise SourceError(f"{path} is not valid JSON: {exc}") from None
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise SourceError(f"{path} must contain a list of chunks, each one an object")
    return records


def from_file(path: str | Path, fields: Fields | None = None) -> Iterator[Passage]:
    """BEFORE ingestion: chunks of a file, such as chunkflow's ``chunks.json``."""
    records = read_records(path)
    return to_passages(records, fields or detect_fields(records))


def qdrant_payloads(
    client, collection: str, where: tuple = (), batch: int = 256
) -> Iterator[dict]:
    """Payloads of a collection, page by page and without the vectors."""
    from qdrant_client import models

    condition = models.Filter(
        must=[
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in where
            if value is not None  # left to to_passages
        ]
    )
    offset = None
    while True:
        points, offset = client.scroll(
            collection,
            scroll_filter=condition if condition.must else None,
            limit=batch,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            yield point.payload or {}
        if offset is None:
            return


def detect_qdrant_fields(client, collection: str, **overrides) -> Fields:
    """:func:`detect_fields` on the first points of a collection."""
    return detect_fields(
        islice(qdrant_payloads(client, collection, batch=50), 50), **overrides
    )


def from_qdrant(
    client, collection: str, fields: Fields | None = None
) -> Iterator[Passage]:
    """AFTER ingestion: chunks of a collection (sync ``QdrantClient``), read only."""
    fields = fields or detect_qdrant_fields(client, collection)
    return to_passages(qdrant_payloads(client, collection, fields.where), fields)


@contextmanager
def open_qdrant(url: str):
    """Sync client of a server, or of the directory of an embedded Qdrant."""
    from qdrant_client import QdrantClient

    remote = url.startswith(("http://", "https://"))
    if not remote and not Path(url).is_dir():
        raise SourceError(f"{url} is neither an http(s) address nor a directory")
    try:
        client = (
            QdrantClient(url=url, api_key=os.environ.get("QDRANT_API_KEY"))
            if remote
            else QdrantClient(path=url)
        )
    except Exception as exc:  # noqa: BLE001 - the client has no common error class
        raise SourceError(f"cannot open Qdrant at {url}: {exc}") from None
    try:
        yield client
    finally:
        client.close()


def qdrant_collections(client, url: str) -> list[str]:
    """Names of the collections."""
    try:
        return sorted(c.name for c in client.get_collections().collections)
    except Exception as exc:  # noqa: BLE001
        raise SourceError(f"Qdrant does not answer at {url} ({exc})") from None


@contextmanager
def open_source(
    chunks: str | Path | None = None,
    qdrant: str | None = None,
    collection: str | None = None,
    **overrides,
) -> Iterator[tuple[Fields, Iterator[Passage]]]:
    """Fields and passages of a file (``chunks``) or of a ``qdrant`` collection.

    ``overrides`` go to :func:`detect_fields`.
    """
    if chunks:
        records = read_records(chunks)
        fields = detect_fields(records, **overrides)
        yield fields, to_passages(records, fields)
        return
    if not (qdrant and collection):
        raise SourceError("choose a file of chunks, or a Qdrant address and collection")
    with open_qdrant(qdrant) as client:
        names = qdrant_collections(client, qdrant)
        if collection not in names:
            raise SourceError(
                f"no collection {collection!r}. Found: {', '.join(names) or 'none'}"
            )
        fields = detect_qdrant_fields(client, collection, **overrides)
        yield fields, from_qdrant(client, collection, fields)


def stratified_sample(
    passages: Iterable[Passage],
    n: int,
    rng: random.Random,
    stratum: Callable[[Passage], str] = lambda p: p.source,
    per_stratum: int = 5,
    min_words: int = 40,
    together: int = 1,
) -> list[Passage]:
    """Up to ``n`` passages spread evenly over strata, in one streaming pass.

    Keeps at most ``per_stratum`` passages per stratum in memory (reservoir
    sampling), so a large collection is never loaded and a huge document cannot
    dominate. Raise ``per_stratum`` when the corpus has few documents. Pass a
    ``stratum`` function to balance on topic or content type instead of on file.
    ``together`` passages of a stratum are taken at each turn: questions that need
    two facts are impossible if every file gives a single passage.
    """
    pools: dict[str, list[Passage]] = {}
    seen: dict[str, int] = {}
    for p in passages:
        if len(p.text.split()) < min_words:
            continue
        key = stratum(p)
        pool = pools.setdefault(key, [])
        seen[key] = seen.get(key, 0) + 1
        if len(pool) < per_stratum:
            pool.append(p)
        elif (slot := rng.randrange(seen[key])) < per_stratum:
            pool[slot] = p
    groups = [pools[k] for k in sorted(pools)]
    rng.shuffle(groups)
    for g in groups:
        rng.shuffle(g)
    out: list[Passage] = []
    for depth in range(0, per_stratum, together):
        for g in groups:
            out.extend(g[depth : depth + together])
    return out[:n]
