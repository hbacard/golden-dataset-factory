<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
    <img src="docs/images/logo-light.svg" alt="Golden Dataset Factory" width="380">
  </picture>
</p>

<p align="center">
  <b>Turn your chunks into questions with proof, to evaluate your RAG.</b>
</p>

<p align="center">
  <a href="https://github.com/hbacard/golden-dataset-factory/actions/workflows/ci.yml"><img src="https://github.com/hbacard/golden-dataset-factory/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/hbacard/golden-dataset-factory/tags"><img src="https://img.shields.io/github/v/tag/hbacard/golden-dataset-factory?label=version&color=14213d" alt="Latest version"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-14213d" alt="Python 3.12 or later">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-14213d" alt="License: Apache 2.0"></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/review.png">
    <img src="docs/images/demo.gif" alt="Reviewing questions: each one faces the passage that proves its answer, highlighted in gold. One is kept, one is rejected as too vague, then the dataset is ready to export." width="860">
  </picture>
</p>

<p align="center">
  <sub>Questions written from the Pydantic AI documentation, translated from French for this demo.</sub>
</p>

Each question comes with its answer and with the exact words of your corpus that
support it. A retrieved text is right if it contains those words, so the dataset
**survives re-chunking, re-embedding and a change of database**. No ids to keep in sync.

- **Questions people would ask.** The writer never sees your document, only facts taken
  from it. No more "According to passage 2..." or "What is this document about?".
- **You decide.** Keep, correct or reject each question next to its proof. Your
  decisions guide the next batch.
- **Your models, your data.** Ollama, vLLM or any OpenAI-compatible server. Chunks come
  from Qdrant or from a file, before or after ingestion.
- **Your tools.** Langfuse, DeepEval, Ragas or JSONL. Search metrics need no model.

## Try it

Python 3.12 or later, [uv](https://docs.astral.sh/uv/), and a model server (Ollama by
default):

```bash
git clone https://github.com/hbacard/golden-dataset-factory.git
cd golden-dataset-factory
uv sync
uv run golden-factory ui
```

Your browser opens. A sample corpus is included, so you can start without your own.

1. **Set up**: your Qdrant collection, a file of chunks or the sample; who asks the
   questions; which model writes them, and how many.
2. **Review**: each question faces its proof, highlighted in the original text.
3. **Export**: Langfuse, DeepEval, Ragas or a JSONL file, with a test of how many
   questions plain keyword search already solves.

*Reject* leaves a question out of the exports and tells the writer what to avoid;
*Delete* removes it from the file. Neither comes back in the next batch.

The interface runs on your computer only. `golden-factory ui my.jsonl` opens an
existing dataset, including one made with the command line.

## Your chunks

Your documents must already be split, with
[chunkflow](https://github.com/hbacard/chunkflow) or any other tool. Each chunk is a
JSON object, in a file or as the payload of a Qdrant point:

```json
{"text": "...", "source_file": "guide.md", "heading_path": "Guide > Setup", "chunk_type": "parent"}
```

| What | Recognised names | If yours is different |
|---|---|---|
| Text, required | `text`, `page_content`, `content`, `chunk_text`, `document`, `body` | `--text-field` |
| File name | `source_file`, `source`, `metadata.source`, `file_name`, `url`... | `--source-field` |
| Section | `heading_path`, `section`, `heading`, `title`... | `--section-field` |

Dots reach nested fields (`metadata.source`).

**Parent/child chunks.** Questions must come from the parents only, which is automatic
when `chunk_type` is `parent` or `child`. With another field, you are warned and told
what to add: `--where kind=parent`, or `--where parent_id=` to keep the chunks that have
no `parent_id`. In the interface, it is one button. When you evaluate, compare with the
text of the parents your search returns: a quote can be longer than a child.

Check what will be read before writing any question. No model is called:

```bash
uv run golden-factory inspect --chunks chunks.json
```

## In a terminal

```bash
# 1. Check what will be read. No model is called.
uv run golden-factory inspect --qdrant http://localhost:6333 --collection docs_rag

# 2. Write 10 questions.
uv run golden-factory build --qdrant http://localhost:6333 --collection docs_rag \
    --about "Maintenance manuals of industrial pumps" \
    --persona "a technician on site" --persona "a maintenance planner" \
    --language French --model gemma4 -n 10 -o pumps.jsonl

# 3. Read them, and ask for more.
uv run golden-factory ui pumps.jsonl

# 4. Give them away, without the rejected ones.
uv run golden-factory export pumps.jsonl --to langfuse --name pumps/search
```

`--chunks chunks.json` (or `.jsonl`) replaces `--qdrant` before ingestion.

**Your model.** Any server with an OpenAI-compatible API works. Your chunks are sent
to the servers you name and nowhere else.

```bash
# Ollama, on this computer (default address)
--model gemma4:latest

# vLLM, started with: vllm serve <model> --api-key "$VLLM_KEY"
--base-url http://my-server:8000/v1 --model <model> --api-key-env VLLM_KEY

# A small model writes, a larger one checks
--model gemma4:latest --judge-base-url http://my-server:8000/v1 --judge-model <model> \
    --judge-api-key-env VLLM_KEY
```

The judge matters most: a small model tends to approve everything.

**Your personas.** Describe people with a need ("an engineer debugging an agent in
production"), not "a user": this is what makes questions sound real. If your corpus
and your users do not share a language, `--language` is the language of your users.

**Interruptions.** Replies are recorded in `pumps.cache.jsonl`. Run the same command
again to continue without paying twice. This file contains parts of your corpus.

**Files.** Next to `pumps.jsonl`, the interface keeps `pumps.project.json`: your
settings and the text around the quotes, never a key.

**Secrets** are read from the environment only (`uv run --env-file .env ...`):
`QDRANT_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and
`LANGFUSE_BASE_URL` for a self-hosted Langfuse.

## How it works

    chunks -> sample -> facts (with quotes) -> question -> checks -> dataset

1. **Sample** evenly over files, in one streaming pass.
2. **Extract facts**: self-contained statements, each with a quote and with the need of
   someone who does not know it yet. A quote that is not word for word in the chunk is
   dropped.
3. **Write the question** from the facts only. The writer never sees the chunk, the
   file name or a passage number, so it has no document to refer to.
4. **Check**, sending the reason of a refusal back to the writer, twice at most:
   - `no_source_reference`: "what is the document about?", "according to passage 2..."
   - `one_question`: no "what is X, and how do I do Y?"
   - `RightLanguage`: nothing is left in the language of the corpus
   - `gives_away`: a situation does not name the function it is looking for
   - `NamesSubject`: the product, library or rule it is about is named
   - `Natural`: a judge picks the worst flaw of the question (vague, artificial, two
     topics glued together...) and only "none" passes
   - `Answerable`: the evidence suffices, and for two-fact questions each is needed
   - `NotDuplicate`, and a quote serves only one question; the least used files come
     first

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
- **Another evaluation tool**: a class in `exporters.py`.

## Limits

- Chunks that also answer but do not contain the quote count as misses, which
  lowers precision@k most. Labelling them is the next step.
- Unanswerable questions and agent trajectories are not generated yet.
- `no_source_reference` and `one_question` cover French and English; other languages
  rely on `Natural`.
- Two-fact questions need two linked facts. When the corpus has too few, other types
  take their place and the report says so.
- A dataset is only as good as its chunks. Read the example shown by `inspect`: if code
  or tables are missing there, the answers will miss them too.
- Synthetic questions need a human eye: read a sample before trusting a score.

## Tests

```bash
uv run --extra dev pytest
uv run --extra dev ruff check .
```

The [CI](.github/workflows/ci.yml) also installs the built package and starts it, on
every push to `main` and every pull request.

## Who made this

Hugo Bacard and Claude, an AI model by Anthropic. [CONTRIBUTORS.md](CONTRIBUTORS.md)
says who did what, and [aidecl.yaml](aidecl.yaml) says it for machines.

## License

Copyright 2026 Hugo Bacard. [Apache License 2.0](LICENSE).

The fonts of the interface keep their own license, the
[SIL Open Font License 1.1](src/golden_factory/ui/static/fonts/LICENSES.txt).
