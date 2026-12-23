"""Build a dataset from chunkflow parents, then evaluate chunkflow on it.

Needs chunkflow, synthetic-qa-dataset (for its LLM provider) and an ingested
collection. Run it from the synthetic-qa-dataset root, where config.yaml lives:

    chunkflow chunk --input docs/ --output chunks.json
    python build_and_evaluate.py chunks.json
"""

import asyncio
import os
import sys

from chunkflow.common.qdrant import make_qdrant
from chunkflow.embedder.embed import embed_query, make_client
from chunkflow.ingester.retrieve import hybrid_query
from synthetic_qa_dataset.config import get_llm_provider_name, get_provider
from synthetic_qa_dataset.providers import CustomOpenAI

from golden_factory import DomainProfile, GoldenDatasetFactory, evaluate, save
from golden_factory.sources import from_chunks_json

# The only part to change from one corpus to another.
PROFILE = DomainProfile(
    description="Documentation of Python frameworks for building LLM agents",
    personas=(
        "a developer moving a prototype to production",
        "an engineer debugging an agent that misbehaves",
        "an architect choosing between two approaches",
    ),
    language="French",
)

llm = CustomOpenAI.from_provider(get_provider(get_llm_provider_name())).generate
goldens, report = GoldenDatasetFactory(llm, PROFILE).build(
    from_chunks_json(sys.argv[1]), n=100
)
save(goldens, "goldens.jsonl")
print(report)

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


for name, scores in evaluate(goldens, lambda q, k: asyncio.run(_search(q, k))).items():
    print(name, scores)
