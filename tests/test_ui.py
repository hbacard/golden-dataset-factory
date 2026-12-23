"""The local interface: its server, its files and the decisions of the person."""

import json
import re
import threading
import time
import urllib.error
import urllib.request

import pytest
from test_cli import CHUNKS, build_args, chat, serve  # noqa: F401 - fixture
from test_factory import FakeLLM

from golden_factory import load
from golden_factory.cli import main
from golden_factory.sources import SourceError
from golden_factory.ui.project import Project, _around
from golden_factory.ui.server import make_server


@pytest.fixture
def project(tmp_path, serve):  # noqa: F811
    llm = FakeLLM()
    server = serve(chat(llm))
    project = Project(tmp_path / "zeta.jsonl")
    project.llm = llm
    path = project.upload("mine.json", json.dumps(CHUNKS).encode())["path"]
    project.update(
        {
            "source": {"kind": "file", "path": path},
            "about": "Zeta",
            "personas": ["an engineer"],
            "types": ["single_fact"],
            "model": {"base_url": f"{server.url}/v1", "name": "m", "key_env": ""},
        }
    )
    return project


def wait(project, state="done"):
    deadline = time.monotonic() + 20
    while project.job["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.02)
    assert project.job["state"] == state, project.job


def test_write_review_delete_and_write_more(project):
    assert project.inspect()["count"] == 6
    project.build(3)
    wait(project)
    first, second, third = [g.id for g in project.goldens]
    assert project.job["accepted"] == 3 and project.job["calls"] > 3
    around = project.contexts[first][0]
    assert around["after"].strip().startswith("filler")

    project.review(first, review="kept")
    project.review(second, review="rejected", reason="Too vague")
    project.review(third, question="Better?", answer=" Yes. ")
    saved = {g.id: g for g in load(project.path)}
    assert saved[first].metadata["review"] == "kept"
    assert saved[second].metadata["reject_reason"] == "Too vague"
    assert (saved[third].question, saved[third].answer) == ("Better?", "Yes.")
    assert saved[third].metadata["edited"] is True
    with pytest.raises(SourceError):
        project.review(third, question="  ")

    # rejected questions are not given away, by the interface or the command line
    assert project.export("jsonl", "")["count"] == 2
    items = json.loads(project.export("deepeval", "")["text"])
    assert second not in {i["additional_metadata"]["golden_id"] for i in items}
    assert main(["export", str(project.path), "--to", "ragas"]) == 0
    assert len(project.path.with_suffix(".ragas.jsonl").read_text().splitlines()) == 2

    # delete, undo, delete for good
    quote = saved[second].evidence[0].quote
    assert project.delete([second])["deleted"] == 1
    assert [g.id for g in load(project.path)] == [first, third]
    project.restore()
    assert [g.id for g in load(project.path)] == [first, second, third]
    assert project.deleted_quotes == []
    project.delete([second])

    # what was used or deleted never comes back, even after a restart
    again = Project(project.path)
    assert again.settings == project.settings and again.deleted_quotes == [quote]
    again.build(6)
    wait(again)
    quotes = [e.quote for g in again.goldens for e in g.evidence]
    assert len(quotes) == len(set(quotes)) == 5 and quote not in quotes


def test_keep_only_the_parents(project):
    chunks = [{"kind" if k == "chunk_type" else k: c[k] for k in c} for c in CHUNKS]
    path = project.upload("other.json", json.dumps(chunks).encode())["path"]
    source = {"kind": "file", "path": path}
    project.update({"source": source})
    found = project.inspect()
    assert found["count"] == 12
    # as sent back by the page, through JSON
    where = json.loads(json.dumps([found["fields"]["parents"]]))
    project.update({"source": source | {"where": where}})
    found = project.inspect()
    assert found["count"] == 6 and found["fields"]["parents"] is None


def test_decisions_guide_the_next_questions(project):
    project.build(2)
    wait(project)
    liked, refused = project.goldens
    project.review(liked.id, review="kept")
    project.review(refused.id, review="rejected", reason="Nobody would ask this")
    before = len(project.llm.question_prompts)
    project.build(1)
    wait(project)
    prompt = project.llm.question_prompts[before]
    assert (
        f"liked. Follow their style, not their subject:\n- {liked.question}\n" in prompt
    )
    assert f"- {refused.question} (Nobody would ask this)\n" in prompt


def test_stop_then_continue(project, monkeypatch):
    gate = threading.Event()
    real = FakeLLM.__call__

    def slow(self, prompt):
        if prompt.startswith("[QUESTION]"):
            gate.wait(10)
        return real(self, prompt)

    monkeypatch.setattr(FakeLLM, "__call__", slow)
    project.build(4)
    with pytest.raises(SourceError, match="already"):
        project.build(1)
    time.sleep(0.3)
    project.stop()
    gate.set()
    wait(project, "stopped")
    project.build(4)
    wait(project)
    assert len(project.goldens) == 4


def test_errors_are_explained(project, tmp_path):
    with pytest.raises(SourceError, match=r"\.json"):
        project.upload("chunks.pdf", b"")
    model = project.settings["model"]
    project.update({"model": model | {"key_env": "GDF_NOT_SET"}})
    with pytest.raises(SourceError, match="GDF_NOT_SET is not set"):
        project.build(1)
    project.update({"model": model | {"base_url": "http://127.0.0.1:9/v1"}})
    project.build(1)
    wait(project, "error")
    assert "cannot reach" in project.job["message"]
    project.update({"personas": []})
    with pytest.raises(SourceError, match="who asks"):
        project.build(1)


def test_context_of_a_dataset_made_with_the_command_line(project, tmp_path):
    out = tmp_path / "cli.jsonl"
    url = project.settings["model"]["base_url"].removesuffix("/v1")
    server = type("S", (), {"url": url})
    assert main(build_args(project.settings["source"]["path"], server, out)) == 0
    opened = Project(out)
    opened.update({"source": project.settings["source"]})
    assert opened.contexts == {}
    assert len(opened.locate()["contexts"]) == len(opened.goldens) == 4


def test_around():
    text = "a " * 400 + "the quote" + " b" * 400
    found = _around(text, "the quote")
    assert found["before"].startswith("… a") and found["after"].endswith("b …")
    # the model joined two lines and changed a quotation mark
    found = _around("Before.\nUse 'a'\n  or `b`. After.", "Use `a` or `b`.")
    assert found["before"] == "Before.\n" and found["after"] == " After."
    assert _around("x", "missing") == {"before": "", "after": ""}


@pytest.fixture
def web(project):
    server = make_server(project, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def call(url, body=None, **headers):
    request = urllib.request.Request(
        url, data=None if body is None else json.dumps(body).encode(), headers=headers
    )
    try:
        with urllib.request.urlopen(request) as reply:
            return reply.status, reply.read().decode(), reply.headers
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(), exc.headers


def test_server_only_obeys_its_own_page(web, monkeypatch):
    status, page, headers = call(web + "/")
    assert status == 200 and "default-src 'self'" in headers["Content-Security-Policy"]
    token = page.split('name="token" content="')[1].split('"')[0]
    assert len(token) > 30

    status, body, _ = call(web + "/api/state", {}, **{"X-Token": token})
    assert status == 200 and json.loads(body)["settings"]["about"] == "Zeta"
    assert call(web + "/api/state", {})[0] == 403
    assert call(web + "/api/state", {}, **{"X-Token": "guess"})[0] == 403
    evil = {"X-Token": token, "Host": "evil.example"}
    assert call(web + "/api/state", {}, **evil)[0] == 403
    assert call(web + "/", Host="evil.example")[0] == 404

    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-hidden")
    assert "sk-hidden" not in call(web + "/api/state", {}, **{"X-Token": token})[1]
    assert call(web + "/api/nope", {}, **{"X-Token": token})[0] == 404
    status, body, _ = call(web + "/api/delete", {"ids": ["x"]}, **{"X-Token": token})
    assert status == 400 and "no longer exists" in body
    for path in ("/../project.py", "/%2e%2e/project.py", "/fonts", "//etc/passwd"):
        assert call(web + path)[0] == 404


def test_page_loads_nothing_from_the_internet(web):
    for path in ("/", "/app.js", "/style.css", "/icon.svg"):
        status, body, _ = call(web + path)
        assert status == 200
        # An address may be quoted (namespaces, signature of the icon), never loaded.
        loads = r"""(?:src|href)\s*=\s*["']?https?:|url\(["']?https?:|@import|fetch\(["']http"""
        assert not re.search(loads, body)
