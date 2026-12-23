"""Evaluate the hybrid search of chunkflow on a dataset written by golden-factory.

Needs chunkflow installed from GitHub (the "chunkflow" of PyPI is another project)
and an ingested collection:

    golden-factory build ... -o goldens.jsonl
    python evaluate_chunkflow.py goldens.jsonl
"""

import asyncio
import os
import sys

from chunkflow.common.qdrant import make_qdrant
from chunkflow.embedder.embed import embed_query, make_client
from chunkflow.ingester.retrieve import hybrid_query

from golden_factory import evaluate, load

embedder = make_client()


async def _search(question: str, k: int) -> list[str]:
    client = make_qdrant(os.environ.get("QDRANT_URL", "http://localhost:6333"))
    try:
        vector = embed_query(embedder, question)
        collection = os.environ.get("COLLECTION_NAME", "docs_rag")
        hits = await hybrid_query(client, collection, question, vector, top_k=k)
        return [h["text"] for h in hits]
    finally:
        await client.close()


def search(question: str, k: int) -> list[str]:
    return asyncio.run(_search(question, k))


for name, scores in evaluate(load(sys.argv[1]), search, k=5).items():
    print(name, scores)
