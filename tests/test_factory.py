import json
import random
import re
from collections import Counter

import pytest

from golden_factory import (
    MULTI_HOP,
    SINGLE_FACT,
    SITUATION,
    DomainProfile,
    Evidence,
    Fact,
    Golden,
    GoldenDatasetFactory,
    Passage,
    evaluate,
    load,
    save,
)
from golden_factory.baseline import keyword_difficulty
from golden_factory.factory import _choose
from golden_factory.filters import (
    Answerable,
    NamesSubject,
    Natural,
    NotDuplicate,
    RightLanguage,
    gives_away,
    no_source_reference,
    one_question,
)
from golden_factory.sources import from_file, from_qdrant, stratified_sample
from golden_factory.strategies import different_subjects, same_subject
from golden_factory.suggest import suggest_profile
from golden_factory.text import coverage, parse_json, plain

PROFILE = DomainProfile("test field", ("an engineer",))
FILL = " filler" * 40
A = Passage("Zeta retries a failed call exactly five times." + FILL, "a.md", "Zeta")
B = Passage("The Zeta timeout applies to each single attempt." + FILL, "b.md", "Limits")
C = Passage("Zeta writes one log line for every attempt." + FILL, "c.md", "Logs")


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
                        {
                            "subject": "Zeta",
                            "statement": quote,
                            "quote": quote,
                            "entities": ["log" if "log" in quote else "attempt"],
                        },
                        {
                            "subject": "Zeta",
                            "statement": "x",
                            "quote": "this whole sentence was invented by the language model",
                        },
                        {"subject": "Zeta", "statement": "x", "quote": "Zeta"},
                    ]
                )
                + "\n```"
            )
        if prompt.startswith("[QUESTION]"):
            self.question_prompts.append(prompt)
            if "refused" not in prompt:
                return '{"question": "De quoi parle le document ?", "answer": "Zeta"}'
            facts = re.findall(r"^Fact about .*?: (.*)$", prompt, re.MULTILINE)
            return json.dumps({"question": f"Ask {' '.join(facts)}", "answer": "ok"})
        if prompt.startswith("[NATURAL]"):
            return '{"flaw": "none"}'
        evidence = prompt.split("Evidence:")[1].split("Question:")[0].count("\n- ")
        asked = prompt.split("Question:")[1].count("Zeta")
        return json.dumps({"sufficient": evidence >= asked})


def test_build_end_to_end(tmp_path):
    llm = FakeLLM()
    factory = GoldenDatasetFactory(llm, PROFILE, mix={SINGLE_FACT: 1, MULTI_HOP: 1})
    goldens, report = factory.build([A, B, C], n=2)

    assert report.requested == {"single_fact": 1, "multi_hop": 1}
    assert report.accepted == {"single_fact": 1, "multi_hop": 1}
    assert report.rejected["single_fact: no_source_reference"] == 1
    assert report.rejected["facts: quote not verbatim"] == 3
    assert report.rejected["facts: quote too short"] == 3
    quotes = [e.quote for g in goldens for e in g.evidence]
    assert len(set(quotes)) == 3  # no quote serves twice
    # the writer never sees the passages nor where the facts come from
    assert not any("filler" in p or ".md" in p for p in llm.question_prompts)

    path = tmp_path / "g.jsonl"
    save(goldens, path)
    assert load(path) == goldens

    perfect = evaluate(goldens, lambda q, k: [A.text, B.text, C.text], k=3)
    assert perfect["all"]["recall"] == 1
    partial = evaluate(goldens, lambda q, k: ["noise", quotes[0]], k=2)
    assert partial["multi_hop"] == {
        "n": 1, "hit": 1, "recall": 0.5, "precision": 0.5, "mrr": 0.5,
    }  # fmt: skip


def test_multi_hop_answerable_from_one_fact_is_rejected():
    llm = FakeLLM()

    def lenient(prompt):
        return (
            '{"sufficient": true}'
            if prompt.startswith(("[ANSWERABLE]", "[ENOUGH]"))
            else llm(prompt)
        )

    factory = GoldenDatasetFactory(lenient, PROFILE, mix={MULTI_HOP: 1})
    goldens, report = factory.build([A, B], n=2)
    assert goldens == []
    assert report.rejected["multi_hop: Answerable"] == 2  # 1st attempt: bad wording


def test_invalid_llm_replies_do_not_stop_the_build():
    goldens, report = GoldenDatasetFactory(lambda p: "sorry", PROFILE).build([A], n=2)
    assert goldens == [] and report.rejected["facts: invalid reply"] == 3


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


def fact(quote, subject, *entities, source="a.md", section="S"):
    return Fact(quote, Evidence(quote, source, section), subject, "", entities)


# Questions and answers accepted by mistake in a real run (Ollama, 9B model, English
# documentation, questions in French).


@pytest.mark.parametrize(
    "question",
    [
        (
            "Depuis quelle version l'image localstack/localstack impose-t-elle un jeton, et "
            "quelle variable d'environnement faut-il définir ?"
        ),
        (
            "Quand je ferme l'itérateur retourné, à quel moment la connexion HTTP est-elle "
            "interrompue, et à quel instant cessent la génération et la facturation ?"
        ),
        (
            "Quels spans représentent le travail effectué par PGTaskDurability, et comment "
            "puis-je identifier quel modèle a produit chaque checkpoint ?"
        ),
        "What is Zeta? What does it do?",
        "How do I start Zeta and where are its logs?",
    ],
)
def test_two_questions_in_one_are_rejected(question):
    assert one_question(q(question), ())


@pytest.mark.parametrize(
    "question",
    [
        "Je veux arrêter Zeta et garder ses journaux, comment faire ?",
        "Quelle différence y a-t-il entre Zeta et Eta ?",
        "Which port do Zeta and Eta share?",
        "Quel modèle choisir quand Zeta est lent et que la mémoire manque ?",
    ],
)
def test_one_question_with_a_conjunction_passes(question):
    assert one_question(q(question), ()) is None


def test_answer_in_the_language_of_the_corpus_is_rejected():
    golden = q("Quelle mesure est nécessaire pour un classificateur dans la boucle ?")
    golden.answer = (
        "A classifier inside the agent loop is a component that needs the same "
        "measurement as a standalone classifier."
    )
    assert "English" in RightLanguage("French")(golden, ())
    golden.answer = "TenacityTransport et AsyncTenacityTransport"
    assert RightLanguage("French")(golden, ()) is None
    golden.answer = (
        "La même mesure que pour un classificateur utilisé seul, sans agent."
    )
    assert RightLanguage("French")(golden, ()) is None


def test_question_must_name_its_subject():
    asked = []

    def judge(prompt):
        asked.append(prompt)
        return '{"named": false}'

    facts = (fact("x", "Hugging Face"),)
    check = NamesSubject(judge)
    assert check(q("Comment annuler un flux avec Hugging Face ?"), facts) is None
    assert not asked  # found literally: no model call
    reason = check(q("Quand je ferme l'itérateur retourné, que se passe-t-il ?"), facts)
    assert "Hugging Face" in reason and len(asked) == 1


def test_pairs_never_mix_two_products():
    rng = random.Random(0)
    facts = [
        fact("a", "pgtask", "model request", source="pgtask.md"),
        fact("b", "AWS Lambda", "model request", source="aws.md"),
        fact("c", "pgtask", "worker", source="pgtask.md", section="Workers"),
        fact("d", "pgtask", "worker", source="pgtask.md", section="Tracing"),
        fact("e", "pgtask", source="pgtask.md", section="Tracing"),
    ]
    pairs = list(same_subject(facts, rng))
    # neither two products, nor two facts without a link, nor one section twice
    assert [{f.evidence.quote for f in p} for p in pairs] == [{"c", "d"}]
    compared = [{f.evidence.quote for f in p} for p in different_subjects(facts, rng)]
    assert compared == [{"a", "b"}]


def test_facts_that_cannot_make_a_question_are_dropped():
    row = "| Planning | No | [Planning](https://example.org/docs/harness/planning/now)"
    text = f"Zeta keeps every log for thirty days by default.\n{row}"
    quotes = [
        ("Zeta", "Zeta keeps every log for thirty days by default."),
        ("Zeta", row),
    ]
    quotes.append(("Omega", quotes[0][1]))
    reply = [{"subject": s, "statement": "x", "quote": t} for s, t in quotes]
    factory = GoldenDatasetFactory(lambda p: json.dumps(reply), PROFILE)
    facts, refused = factory.extract_facts(Passage(text, "a.md"))
    assert [f.subject for f in facts] == ["Zeta"]
    assert refused == {
        "facts: table row, unreadable without its header": 1,
        "facts: subject not in the text": 1,
    }


def test_a_fact_makes_only_one_question_and_tries_are_bounded():
    llm = FakeLLM()
    mix = {SINGLE_FACT: 1, SITUATION: 1}
    goldens, report = GoldenDatasetFactory(llm, PROFILE, mix=mix).build([A, B], n=4)
    assert len(goldens) == 2 == len({g.evidence[0].quote for g in goldens})
    assert report.accepted == {"single_fact": 2}

    passages = [Passage(f"Zeta {i} " + A.text, f"{i}.md") for i in range(20)]
    never = GoldenDatasetFactory(
        FakeLLM(),
        PROFILE,
        mix={SINGLE_FACT: 1},
        filters=[lambda g, f: "no"],
        attempts=1,
    )
    goldens, report = never.build(passages, n=2, n_passages=20)
    assert goldens == [] and sum(report.rejected.values()) == 2 * 4 + 40


def test_neighbours_are_sampled_together():
    passages = [Passage(f"{i}" + FILL, f"{i % 6}.md", str(i)) for i in range(30)]
    sample = stratified_sample(passages, 6, random.Random(0), together=2)
    assert len({p.source for p in sample}) == 3


# Second real run: a larger model, ten questions accepted out of ten, half of them weak.


@pytest.mark.parametrize(
    "question",
    [
        "Que dit la documentation de Pydantic AI au sujet de TenacityTransport ?",
        "Selon la doc, quelle est la limite ?",
        "What does the Zeta documentation say about retries?",
        "According to the official docs, how do I start Zeta?",
    ],
)
def test_references_to_the_documentation_are_rejected(question):
    assert no_source_reference(q(question), ())


def test_generating_documentation_is_a_legitimate_topic():
    question = "Comment générer la documentation d'un module avec Sphinx ?"
    assert no_source_reference(q(question), ()) is None


def test_two_questions_with_que_are_rejected():
    question = "Quelle mesure exige-t-il, et que signifie une justesse de 80 % ?"
    assert one_question(q(question), ())


def test_short_answer_left_in_english_is_rejected():
    golden = q("Comment interrompre un flux actif, même depuis une autre tâche ?")
    golden.answer = (
        "cancel() safely interrupts an active local stream pull, including one running "
        "in another task."
    )
    assert "English" in RightLanguage("French")(golden, ())


def test_a_situation_must_not_name_its_solution():
    golden = q(
        "Je veux arrêter un flux avec result.StreamedRunResult.cancel, comment ?"
    )
    golden.type = "situation"
    golden.answer = "cancel() interrompt le flux, avec OpenTelemetry."
    assert "cancel" in gives_away(golden, (fact("x", "Pydantic AI"),))
    golden.question = "Mon flux continue après une erreur, comment l'arrêter ?"
    assert gives_away(golden, (fact("x", "Pydantic AI"),)) is None
    golden.question = "Que fait cancel dans Pydantic AI ?"
    golden.type = "single_fact"
    assert gives_away(golden, ()) is None


def test_language_of_the_profile():
    golden = q("How do I stop it when the run is over?")
    assert "English" in RightLanguage("Français")(golden, ())
    assert RightLanguage("English")(golden, ()) is None
    assert RightLanguage("Klingon")(golden, ()) is None


def test_the_judge_names_a_flaw():
    replies = iter(
        ['{"flaw": "two_topics", "reason": "glued"}', '{"flaw": "None"}', "{}"]
    )
    judge = Natural(lambda p: next(replies), PROFILE)
    assert "nothing to do with each other (glued)" in judge(q("x"), ())
    assert judge(q("x"), ()) is None
    with pytest.raises(KeyError):
        judge(q("x"), ())


def test_links_are_removed_from_texts():
    text = (
        "Use [`Zeta`][lib.Zeta] or [the guide](https://example.org/a#b), items[0][1]."
    )
    assert plain(text) == "Use `Zeta` or the guide, items[0][1]."
    links = "[Capabilities and toolsets](../ext.md); [100+ with the Harness SDK](https://x.y)"
    reply = [{"subject": "Harness SDK", "statement": "x", "quote": links}]
    factory = GoldenDatasetFactory(lambda p: json.dumps(reply), PROFILE)
    assert factory.extract_facts(Passage(links, "a.md"))[1] == {"facts: only links": 1}


def test_missing_two_fact_questions_are_replaced():
    passages = [
        Passage(f"Zeta {n} " + A.text, f"{n}.md")
        for n in ("one", "two", "three", "four")
    ]
    passages = [
        Passage(p.text.replace("Zeta", f"Zeta{i}"), p.source)
        for i, p in enumerate(passages)
    ]

    def llm(prompt):
        if prompt.startswith("[FACTS]"):
            text = re.search(r"<text>\n(.*?)\n</text>", prompt, re.DOTALL).group(1)
            name = text.split()[0]
            quote = text.split(".")[0] + "."
            return json.dumps([{"subject": name, "statement": quote, "quote": quote}])
        if prompt.startswith("[QUESTION]"):
            name = re.search(r"Fact about (\w+)", prompt).group(1)
            return json.dumps({"question": f"How does {name} work?", "answer": "ok"})
        return '{"flaw": "none", "sufficient": true}'

    factory = GoldenDatasetFactory(llm, PROFILE, mix={SINGLE_FACT: 1, MULTI_HOP: 1})
    goldens, report = factory.build(passages, n=4)
    assert report.requested == {"single_fact": 2, "multi_hop": 2}
    assert report.accepted == {"single_fact": 4} and len(goldens) == 4


# Third real run: half of the questions good, and four out of ten on the same page.


@pytest.mark.parametrize(
    "question",
    [
        "Un outil lent bloque-t-il la session et le modèle continue-t-il de parler ?",
        "Est-ce que Zeta réessaie et est-ce que cela coûte ?",
        "Does Zeta block the session, and does the model keep speaking?",
        "Which tool blocks Zeta, and can I stop it?",
    ],
)
def test_two_inverted_questions_are_rejected(question):
    assert one_question(q(question), ())


@pytest.mark.parametrize(
    "question",
    [
        "Zeta peut-il lire et modifier les réunions ?",
        "Can Zeta read and update the meetings?",
        "L'activation de read_only=True empêche-t-elle le texte d'atteindre le modèle ?",
    ],
)
def test_one_inverted_question_passes(question):
    assert one_question(q(question), ()) is None


def test_groups_never_share_a_quote_and_sources_are_balanced():
    a, b, c = (fact(x, "Grain", source="grain.md") for x in "abc")
    d, e = (
        fact("d", "Cohere", source="cohere.md"),
        fact("e", "Google", source="google.md"),
    )
    waiting = [(a, b), (a, c), (c,), (d,), (e,)]
    chosen = _choose(waiting, 3, set(), Counter())
    assert chosen == [(a, b), (d,), (e,)]
    assert waiting == [(a, c), (c,)]
    # "a" was accepted since: the group that reuses it is dropped for good
    assert _choose(waiting, 3, {"a", "b"}, Counter({"grain.md": 1})) == [(c,)]
    assert waiting == []


def test_quote_that_stops_before_the_code_is_dropped():
    text = (
        "To run the Zeta example you first need to start the server:\n```\nzeta up\n```"
    )
    quotes = [text.split("\n")[0], text]
    reply = [{"subject": "Zeta", "statement": "x", "quote": x} for x in quotes]
    factory = GoldenDatasetFactory(lambda p: json.dumps(reply), PROFILE)
    facts, refused = factory.extract_facts(Passage(text, "a.md"))
    assert [f.evidence.quote for f in facts] == [text]
    assert refused == {"facts: quote stops before what it announces": 1}


def test_a_useless_second_fact_is_found_even_if_the_answer_mentions_it():
    asked = []

    def judge(prompt):
        asked.append(prompt)
        return '{"sufficient": true}'

    golden = q("Which warning says that Grain gave no tool?")
    golden.answer = "MCPReadOnlyNoToolsWarning; clips cannot be created either."
    golden.evidence = [Evidence("one", "a"), Evidence("two", "b")]
    assert Answerable(judge)(golden, ()) == "one of the facts is not needed to answer"
    assert "clips" in asked[0] and "clips" not in asked[1]


def test_keyword_difficulty():
    passages = [
        Passage(f"word{i} common text about topic{i}", f"{i}.md") for i in range(30)
    ]
    easy = q("What about topic7 ?")
    easy.evidence = [Evidence("common text about topic7", "7.md")]
    hard = q("Quelle est cette chose ?")
    hard.evidence = [Evidence("common text about topic9", "9.md")]
    lost = q("Where is topic3?")
    lost.evidence = [Evidence("this text was removed", "3.md")]
    result = keyword_difficulty([easy, hard, lost], iter(passages))
    assert (result.solved, result.missing, result.total) == (1, 1, 3)
    assert keyword_difficulty([easy], []).missing == 1

    golden = q("Comment faire pour que le flux ne soit pas perdu dans la session ?")
    golden.evidence = [
        Evidence("the stream is not lost when you leave the session", "a")
    ]
    assert not keyword_difficulty([golden], passages).same_language


def test_suggest_profile():
    seen = []

    def llm(prompt):
        seen.append(prompt)
        return '{"about": " Pumps ", "personas": ["a technician", "", "a planner"]}'

    profile = suggest_profile(llm, [A], "French")
    assert profile == DomainProfile("Pumps", ("a technician", "a planner"), "French")
    assert "Zeta retries" in seen[0] and "French" in seen[0]
