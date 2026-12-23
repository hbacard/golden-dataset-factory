import json
import random
import re

import pytest

from golden_factory import (
    MULTI_HOP,
    SINGLE_FACT,
    DomainProfile,
    Evidence,
    Golden,
    GoldenDatasetFactory,
    Passage,
    evaluate,
    load,
    save,
)
from golden_factory.filters import NotDuplicate, no_source_reference
from golden_factory.sources import from_file, from_qdrant, stratified_sample
from golden_factory.text import coverage, parse_json

PROFILE = DomainProfile("test field", ("an engineer",))
FILL = " filler" * 40
A = Passage("Zeta retries a failed call exactly five times." + FILL, "a.md", "Zeta")
B = Passage("The Zeta timeout applies to each single attempt." + FILL, "b.md", "Limits")


def q(text):
    return Golden(text, "x", "t", [Evidence("a b c d e", "a.md")])


@pytest.mark.parametrize(
    "question",
    [
        "De quoi parle le document ?",
        "De quoi traite ce texte ?",
        "Quel est le sujet principal du document ?",
        "D'après le passage 2 quel est la façon de définir un agent dans LangGraph ?",
        "D’après l’extrait, comment définir un agent ?",
        "Selon le contexte fourni, quelle est la limite ?",
        "Que recommande cette section ?",
        "Quelle méthode est présentée dans le texte ?",
        "What is the document about?",
        "What is the main idea of the passage?",
        "According to the provided context, how do I define an agent?",
        "Based on this document, what is the limit?",
        "Which method is used in the text?",
    ],
)
def test_source_references_are_rejected(question):
    assert no_source_reference(q(question), ())


@pytest.mark.parametrize(
    "question",
    [
        "Comment définir un agent dans LangGraph ?",
        "Comment supprimer le document d'une collection Qdrant ?",
        "Comment extraire un tableau dans le document PDF avec PyMuPDF ?",
        "Quelle taille de contexte le modèle Qwen3 accepte-t-il ?",
        "Quel est le but du paramètre prefetch de Qdrant ?",
        "Comment insérer un tableau dans le document ?",
        "Quel est le but des chunks parents dans un RAG ?",
        "How is the agent state stored in the context?",
        "How do I split a document into chunks with LangChain?",
        "How do I keep the context window small in LangGraph?",
        "How does Qdrant store text in the payload?",
    ],
)
def test_legitimate_questions_pass(question):
    assert no_source_reference(q(question), ()) is None


class FakeLLM:
    """Scripted model; the first question of each group is deliberately bad."""

    def __init__(self):
        self.question_prompts = []

    def __call__(self, prompt):
        if prompt.startswith("[FACTS]"):
            text = re.search(r"<text>\n(.*?)\n</text>", prompt, re.DOTALL).group(1)
            quote = text.split(".")[0] + "."
            return (
                "```json\n"
                + json.dumps(
                    [
                        {"statement": quote, "quote": quote, "entities": ["Zeta"]},
                        {
                            "statement": "x",
                            "quote": "this sentence was invented by the model",
                        },
                        {"statement": "x", "quote": "Zeta"},
                    ]
                )
                + "\n```"
            )
        if prompt.startswith("[QUESTION]"):
            self.question_prompts.append(prompt)
            if "refused" not in prompt:
                return '{"question": "De quoi parle le document ?", "answer": "Zeta"}'
            facts = re.findall(r"^Fact: (.*)$", prompt, re.MULTILINE)
            return json.dumps({"question": f"Ask {' '.join(facts)}", "answer": "ok"})
        if prompt.startswith("[STANDALONE]"):
            return '{"ok": true}'
        evidence = prompt.split("Evidence:")[1].split("Question:")[0].count("\n- ")
        asked = prompt.split("Question:")[1].count("Zeta")
        return json.dumps({"sufficient": evidence >= asked})


def test_build_end_to_end(tmp_path):
    llm = FakeLLM()
    factory = GoldenDatasetFactory(llm, PROFILE, mix={SINGLE_FACT: 1, MULTI_HOP: 1})
    goldens, report = factory.build([A, B], n=2)

    assert report.requested == {"single_fact": 1, "multi_hop": 1}
    assert report.accepted == {"single_fact": 1, "multi_hop": 1}
    assert report.rejected["single_fact: no_source_reference"] == 1
    assert report.rejected["facts: quote not verbatim"] == 2
    assert report.rejected["facts: quote too short"] == 2
    # the writer never sees the passages nor where the facts come from
    assert not any("filler" in p or ".md" in p for p in llm.question_prompts)

    path = tmp_path / "g.jsonl"
    save(goldens, path)
    assert load(path) == goldens

    perfect = evaluate(goldens, lambda q, k: [A.text, B.text], k=2)
    assert perfect["all"]["recall"] == 1
    partial = evaluate(goldens, lambda q, k: ["noise", A.text], k=2)
    assert partial["multi_hop"] == {
        "n": 1, "hit": 1, "recall": 0.5, "precision": 0.5, "mrr": 0.5,
    }  # fmt: skip


def test_multi_hop_answerable_from_one_fact_is_rejected():
    llm = FakeLLM()

    def lenient(prompt):
        return (
            '{"sufficient": true}' if prompt.startswith("[ANSWERABLE]") else llm(prompt)
        )

    factory = GoldenDatasetFactory(lenient, PROFILE, mix={MULTI_HOP: 1})
    goldens, report = factory.build([A, B], n=2)
    assert goldens == []
    assert report.rejected["multi_hop: Answerable"] == 1  # 1st attempt: bad wording


def test_invalid_llm_replies_do_not_stop_the_build():
    goldens, report = GoldenDatasetFactory(lambda p: "sorry", PROFILE).build([A], n=2)
    assert goldens == [] and report.rejected["facts: invalid reply"] == 2


def test_duplicates():
    f = NotDuplicate()
    assert f(q("How many retries does Zeta do?"), ()) is None
    assert f(q("how many retries does Zeta do ?"), ())
    assert f(q("What is the maximum pressure of pump P-12?"), ()) is None
    assert f(q("What is the maximum pressure of pump P-13?"), ()) is None


def test_sampling_is_balanced_and_reproducible():
    big = [Passage(f"{i}" + FILL, "big.md") for i in range(1000)]
    small = [Passage(f"{i}" + FILL, "small.md") for i in range(2)]
    draw = lambda: stratified_sample(big + small, 4, random.Random(1))
    assert draw() == draw()
    assert [p.source for p in draw()].count("small.md") == 2


def test_coverage():
    assert coverage("Un docu-\nment, très LONG", "voici un document très long ici") == 1
    assert coverage("the cat", "the cats") == 0
    assert 0.5 < coverage("a b c d e f g h", "a b c d e f g X") < 1


def test_parse_json():
    assert parse_json('Sure [note]: ```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        parse_json("nothing")


def test_same_passages_before_and_after_ingestion(tmp_path):
    qdrant = pytest.importorskip("qdrant_client")
    records = [
        {
            "id": i,
            "text": f"t{i}",
            "chunk_type": kind,
            "source_file": "a.md",
            "heading_path": "H",
        }
        for i, kind in enumerate(["parent", "child", "parent", "parent"])
    ]
    path = tmp_path / "chunks.json"
    path.write_text(json.dumps(records))
    client = qdrant.QdrantClient(":memory:")
    client.create_collection(
        "c", {"dense": qdrant.models.VectorParams(size=2, distance="Cosine")}
    )
    client.upsert(
        "c",
        [qdrant.models.PointStruct(id=r["id"], vector={}, payload=r) for r in records],
    )
    before = set(from_file(path))
    assert len(before) == 3
    assert set(from_qdrant(client, "c")) == before
