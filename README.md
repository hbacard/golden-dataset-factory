# Golden Dataset Factory

Turn your chunks into questions with proof, to evaluate RAG and agentic RAG.

Each question comes with its answer and with the exact words of your corpus that
support it. A retrieved text is right if it contains those words, so the dataset
survives re-chunking, re-embedding and a change of database.

## Try it

Python 3.12 or later, and any OpenAI-compatible model server (Ollama by default):

```bash
uv sync    # or: pip install -e .

# 1. Check what will be read. No model is called.
uv run golden-factory inspect --qdrant http://localhost:6333 --collection docs_rag

# 2. Write 10 questions, and read them.
uv run golden-factory build --qdrant http://localhost:6333 --collection docs_rag \
    --about "Maintenance manuals of industrial pumps" \
    --persona "a technician on site" --persona "a maintenance planner" \
    --language French --model gemma4 -n 10 -o pumps.jsonl

# 3. Happy with them? Ask for more, then send them to Langfuse.
uv run golden-factory build ... -n 300 -o pumps.jsonl --overwrite
uv run golden-factory export pumps.jsonl --to langfuse --name pumps/search
```

`--chunks chunks.json` (or `.jsonl`) replaces `--qdrant` before ingestion.

**Your fields.** The names used by chunkflow and LangChain are recognised, and only
the parents of a parent/child collection are kept. Otherwise use `--text-field`,
`--source-field`, `--section-field` and `--where field=value`; dots reach nested
fields (`metadata.source`).

**Your model.** `--base-url` accepts any OpenAI-compatible server, `--api-key-env
NAME` names the variable holding the key, and `--judge-model` uses another model to
check the questions. Your chunks are sent to that server and nowhere else.

**Interruptions.** Replies are recorded in `pumps.cache.jsonl`. Run the same command
again to continue without paying twice. This file contains parts of your corpus.

**Secrets** are read from the environment only: `QDRANT_API_KEY`,
`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` for a
self-hosted Langfuse.

## How it works

    chunks -> sample -> facts (with quotes) -> question -> checks -> dataset

1. **Sample** evenly over files, in one streaming pass.
2. **Extract facts**: self-contained statements, each with a quote. A quote that is
   not word for word in the chunk is dropped.
3. **Write the question** from the facts only. The writer never sees the chunk, the
   file name or a passage number, so it has no document to refer to.
4. **Check**, sending the reason of a refusal back to the writer for one more try:
   - `no_source_reference`: "what is the document about?", "according to passage 2..."
   - `Standalone`: a judge seeing only the question must know what it is about
   - `Answerable`: the evidence suffices, and for two-fact questions each is needed
   - `NotDuplicate`

Types of questions: `single_fact`, `situation`, `multi_hop`, `comparison`, chosen with
`--types single_fact=0.5,multi_hop=0.5`.

## In Python

```python
from golden_factory import DomainProfile, GoldenDatasetFactory, evaluate, save
from golden_factory.llm import ChatModel
from golden_factory.sources import from_file

profile = DomainProfile("Maintenance manuals of pumps", ("a technician on site",))
factory = GoldenDatasetFactory(ChatModel("gemma4"), profile)  # or any prompt -> text
goldens, report = factory.build(from_file("chunks.json"), n=100)
save(goldens, "goldens.jsonl")

evaluate(goldens, retrieve, k=5)  # retrieve: (question, k) -> texts, best first
```

hit@k, recall@k, precision@k and MRR are computed without a model. See
[`examples/evaluate_chunkflow.py`](examples/evaluate_chunkflow.py).

- **Another source**: yield `Passage(text, source, section)`.
- **Another type of question**: a `QuestionStrategy`, an instruction and a way to
  choose facts.
- **Another check**: a function `(golden, facts) -> None | reason`.
- **Another evaluation tool**: a class with `items` and `send`, in `exporters.py`.

## Limits

- Chunks that also answer but do not contain the quote count as misses, which
  lowers precision@k most. Labelling them is the next step.
- Unanswerable questions and agent trajectories are not generated yet.
- `no_source_reference` covers French and English; other languages rely on
  `Standalone`.
- Synthetic questions need a human eye: read a sample before trusting a score.

## Tests

```bash
uv run --extra dev pytest
```

## Who made this

Hugo Bacard and Claude, an AI model by Anthropic. [CONTRIBUTORS.md](CONTRIBUTORS.md)
says who did what, and [aidecl.yaml](aidecl.yaml) says it for machines.
