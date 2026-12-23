# Golden Dataset Factory

Builds golden datasets for the retrieval stage of RAG and agentic RAG, from any
corpus. The factory knows nothing about your domain or your vector database: you
give it passages, a language model and a `DomainProfile`.

```python
from golden_factory import DomainProfile, GoldenDatasetFactory, evaluate, save
from golden_factory.sources import from_chunks_json, from_qdrant

profile = DomainProfile(
    description="Maintenance manuals of industrial pumps",
    personas=("a technician on site", "a maintenance planner"),
    language="French",
)
factory = GoldenDatasetFactory(llm, profile)  # llm: any function prompt -> text
goldens, report = factory.build(from_chunks_json("chunks.json"), n=400)
save(goldens, "goldens.jsonl")
print(report)  # accepted, and why others were not

evaluate(goldens, retrieve, k=5)  # retrieve: (question, k) -> texts
```

## How it works

    passages -> sample -> facts (with quotes) -> question -> filters -> goldens

1. **Sample** evenly over files (or any `stratum` function), in one streaming pass.
2. **Extract facts**: self-contained statements, each with a quote. A quote that is
   not verbatim in the passage is dropped.
3. **Write the question** from the facts only. The writer never sees the passage, the
   file name or a passage number, so it has no document to refer to.
4. **Filter**, sending the reason of a refusal back to the writer for one more try:
   - `no_source_reference`: "what is the document about?", "d'après le passage 2..."
   - `Standalone`: a judge seeing only the question must know what it is about
   - `Answerable`: the evidence suffices, and for multi-hop each piece is necessary
   - `NotDuplicate`

## No database id

A golden stores verbatim quotes, never an id. A retrieved text is relevant if it
contains the quote, so a dataset stays valid after re-chunking, re-embedding or
moving to another database. hit@k, recall@k, precision@k and MRR need no LLM.

`from_chunks_json` (before ingestion) and `from_qdrant` (after) read chunkflow
parents. For anything else, yield `Passage(text, source, section)`.

## Extending

A new question type is an instruction and a way of choosing facts:

```python
from golden_factory import QuestionStrategy, SINGLE_FACT
from golden_factory.strategies import one_fact

TROUBLESHOOTING = QuestionStrategy(
    "troubleshooting", "Describe a symptom and ask for its cause.", one_fact
)
GoldenDatasetFactory(llm, profile, mix={SINGLE_FACT: 0.5, TROUBLESHOOTING: 0.5})
```

A filter is a function `(golden, facts) -> None | reason`.

## Limits

- Relevant parents that do not contain the quote count as misses. Complete the
  labels by pooling several retrievers and judging their results once.
- `no_source_reference` covers French and English; other languages rely on `Standalone`.
- Unanswerable questions and pooling are not implemented yet.
- Calls to the LLM are sequential.

## Tests

    pip install -e ".[dev]" && pytest
