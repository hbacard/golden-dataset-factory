"""Passage sources: any iterable of ``Passage`` works; two adapters are provided."""

import json
import random
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from .models import Passage


def _passage(record: dict) -> Passage:
    return Passage(
        text=record["text"],
        source=record.get("source_file") or record.get("source") or "",
        section=record.get("heading_path") or "",
    )


def from_chunks_json(path: str | Path) -> Iterator[Passage]:
    """BEFORE ingestion: parents of a chunkflow ``chunks.json``."""
    for record in json.loads(Path(path).read_text(encoding="utf-8")):
        if record["chunk_type"] == "parent":
            yield _passage(record)


def from_qdrant(client, collection: str, batch: int = 256) -> Iterator[Passage]:
    """AFTER ingestion: parents of a chunkflow collection (sync ``QdrantClient``)."""
    from qdrant_client import models

    only_parents = models.Filter(
        must=[
            models.FieldCondition(
                key="chunk_type", match=models.MatchValue(value="parent")
            )
        ]
    )
    offset = None
    while True:
        points, offset = client.scroll(
            collection,
            scroll_filter=only_parents,
            limit=batch,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            yield _passage(point.payload)
        if offset is None:
            return


def stratified_sample(
    passages: Iterable[Passage],
    n: int,
    rng: random.Random,
    stratum: Callable[[Passage], str] = lambda p: p.source,
    per_stratum: int = 5,
    min_words: int = 40,
) -> list[Passage]:
    """Up to ``n`` passages spread evenly over strata, in one streaming pass.

    Keeps at most ``per_stratum`` passages per stratum in memory (reservoir
    sampling), so a large collection is never loaded and a huge document cannot
    dominate. Raise ``per_stratum`` when the corpus has few documents. Pass a
    ``stratum`` function to balance on topic or content type instead of on file.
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
    for depth in range(per_stratum):
        out.extend(g[depth] for g in groups if depth < len(g))
    return out[:n]
