"""The command line against real HTTP servers and an embedded Qdrant."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import pytest
from qdrant_client import QdrantClient, models
from test_factory import FILL, FakeLLM

from golden_factory import MULTI_HOP, SINGLE_FACT, SITUATION, load
from golden_factory.cli import main
from golden_factory.factory import split_target
from golden_factory.http import ServiceError, request_json
from golden_factory.llm import ReplyCache
from golden_factory.sources import SourceError, detect_fields, to_passages
from golden_factory.text import parse_json

CHUNKS = [
    {
        "text": f"Zeta rule number {i} limits calls to exactly {i} attempts." + FILL,
        "chunk_type": kind,
        "source_file": f"{i}.md",
        "heading_path": f"Rule {i}",
    }
    for i in range(6)
    for kind in ("parent", "child")
]


class Server:
    """Records requests; ``answer(method, path, body)`` returns (status, json)."""

    def __init__(self, answer):
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _serve(self):
                size = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(size) or b"null")
                outer.requests.append(
                    (self.command, self.path, body, dict(self.headers))
                )
                status, reply = answer(self.command, self.path, body)
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = _serve

            def log_message(self, *args):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def serve():
    servers = []

    def start(answer):
        servers.append(Server(answer))
        return servers[-1]

    yield start
    for s in servers:
        s.http.shutdown()
        s.http.server_close()


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch):
    real_sleep = time.sleep
    monkeypatch.setattr("golden_factory.http.time.sleep", lambda s: real_sleep(0))


def chat(llm):
    def answer(method, path, body):
        assert (method, path) == ("POST", "/v1/chat/completions")
        content = llm(body["messages"][0]["content"])
        return 200, {"choices": [{"message": {"content": content}}]}

    return answer


@pytest.fixture
def chunks(tmp_path):
    path = tmp_path / "chunks.json"
    path.write_text(json.dumps(CHUNKS))
    return path


def build_args(chunks, server, out, *extra):
    return [
        "build", "--chunks", str(chunks), "--about", "Zeta", "--persona", "an engineer",
        "--model", "m", "--base-url", f"{server.url}/v1", "-o", str(out),
        "--types", "single_fact", "-n", "4", *extra,
    ]  # fmt: skip


def test_build_then_export_to_langfuse(serve, chunks, tmp_path, monkeypatch, capsys):
    out = tmp_path / "zeta.jsonl"
    monkeypatch.setenv("MY_KEY", "s3cret")
    model = serve(chat(FakeLLM()))
    assert main(build_args(chunks, model, out, "--api-key-env", "MY_KEY")) == 0
    goldens = load(out)
    assert len(goldens) == 4 and len({g.id for g in goldens}) == 4
    assert model.requests[0][3]["Authorization"] == "Bearer s3cret"
    assert "s3cret" not in out.with_suffix(".cache.jsonl").read_text()

    # never silently replace a dataset that may have been corrected by hand
    assert main(build_args(chunks, model, out)) == 2
    assert "--overwrite" in capsys.readouterr().err

    datasets, items = set(), {}

    def langfuse(method, path, body):
        if method == "GET":
            name = unquote(path.rsplit("/", 1)[1])
            return (200, {}) if name in datasets else (404, {"message": "not found"})
        if path == "/api/public/v2/datasets":
            datasets.add(body["name"])
        else:
            assert path == "/api/public/dataset-items"
            assert items.get(body["id"], body)["datasetName"] == body["datasetName"]
            items[body["id"]] = body
        return 200, {}

    server = serve(langfuse)
    monkeypatch.setenv("LANGFUSE_BASE_URL", server.url)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    export = ["export", str(out), "--to", "langfuse"]
    assert main([*export, "--name", "docs/zeta"]) == 0
    assert main([*export, "--name", "docs/zeta"]) == 0
    assert datasets == {"docs/zeta"} and len(items) == 4  # updated, not duplicated
    assert main(export) == 0  # same goldens in a second dataset: other ids
    assert datasets == {"docs/zeta", "zeta"} and len(items) == 8
    item = next(iter(items.values()))
    assert item["input"].keys() == {"question"}
    assert item["expectedOutput"]["evidence"][0]["quote"].startswith("Zeta rule")
    assert server.requests[0][3]["Authorization"] == "Basic cGs6c2s="

    count = len(server.requests)
    capsys.readouterr()
    assert main([*export, "--dry-run"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 4
    assert len(server.requests) == count


def test_export_without_keys_is_explained(tmp_path, monkeypatch, capsys):
    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "g.jsonl"
    path.write_text('{"question": "q", "answer": "a", "type": "t", "evidence": []}\n')
    assert main(["export", str(path), "--to", "langfuse"]) == 2
    assert "LANGFUSE_PUBLIC_KEY" in capsys.readouterr().err


def test_interrupted_build_resumes_without_paying_twice(
    serve, chunks, tmp_path, capsys
):
    out = tmp_path / "g.jsonl"
    llm, broken = FakeLLM(), True

    def answer(method, path, body):
        if broken and body["messages"][0]["content"].startswith("[QUESTION]"):
            return 401, {"error": "key expired"}
        return chat(llm)(method, path, body)

    server = serve(answer)
    assert main(build_args(chunks, server, out)) == 1
    err = capsys.readouterr().err
    assert "key expired" in err and "same command again" in err
    assert not out.exists()

    def fact_calls():
        prompts = [r[2]["messages"][0]["content"] for r in server.requests]
        return sum(p.startswith("[FACTS]") for p in prompts)

    assert fact_calls() == 6
    broken = False
    assert main(build_args(chunks, server, out)) == 0
    assert fact_calls() == 6
    assert len(load(out)) == 4


def test_calls_run_in_parallel(serve, chunks, tmp_path):
    llm, lock, state = FakeLLM(), threading.Lock(), {"now": 0, "max": 0}

    def slow(prompt):
        with lock:
            state["now"] += 1
            state["max"] = max(state.values())
        threading.Event().wait(0.05)
        with lock:
            state["now"] -= 1
        return llm(prompt)

    out = tmp_path / "g.jsonl"
    assert main(build_args(chunks, serve(chat(slow)), out, "--concurrency", "3")) == 0
    assert state["max"] == 3


def test_inspect_embedded_qdrant_with_langchain_payloads(tmp_path, capsys):
    path = tmp_path / "db"
    client = QdrantClient(path=str(path))
    client.create_collection("docs", models.VectorParams(size=2, distance="Cosine"))
    payloads = [
        {
            "page_content": f"text {i}",
            "metadata": {"source": f"{i % 2}.pdf", "lang": "fr"},
        }
        for i in range(300)
    ]
    points = [
        models.PointStruct(id=i, vector=[1, 0], payload=p)
        for i, p in enumerate(payloads)
    ]
    client.upsert("docs", points)
    client.close()

    args = ["inspect", "--qdrant", str(path), "--collection"]
    assert main([*args, "docs"]) == 0
    out = capsys.readouterr().out
    assert "text: page_content, source: metadata.source" in out
    assert "300 chunks from 2 sources" in out
    assert main([*args, "docs", "--where", "metadata.source=0.pdf"]) == 0
    assert "150 chunks from 1 sources" in capsys.readouterr().out
    assert main([*args, "nope"]) == 2
    assert "Found: docs" in capsys.readouterr().err
    assert main([*args, "docs", "--text-field", "nope"]) == 2
    assert "metadata, page_content" in capsys.readouterr().err


def test_fields():
    fields = detect_fields(CHUNKS)
    assert (fields.text, fields.source, fields.section) == (
        "text", "source_file", "heading_path",
    )  # fmt: skip
    assert len(list(to_passages(CHUNKS, fields))) == 6
    assert len(list(to_passages(CHUNKS, detect_fields(CHUNKS, where=())))) == 12
    with pytest.raises(SourceError, match="Fields found: foo"):
        detect_fields([{"foo": 1}])


@pytest.mark.parametrize(
    ("parent", "child", "advice"),
    [
        ({"kind": "parent"}, {"kind": "child"}, "kind=parent"),
        ({"level": "Parent_chunk"}, {"level": "Child_chunk"}, "level=Parent_chunk"),
        ({"metadata": {"type": "parent"}}, {"metadata": {"type": "child"}},
         "metadata.type=parent"),
        ({"id": "1"}, {"id": "2", "parent_id": "1"}, "parent_id="),
        ({"id": "1", "parent_id": None}, {"id": "2", "parent_id": "1"}, "parent_id="),
    ],
)  # fmt: skip
def test_unknown_parents_are_reported(tmp_path, capsys, parent, child, advice):
    path = tmp_path / "c.json"
    records = [{"text": "long", **parent}, {"text": "a"} | child, {"text": "b"} | child]
    path.write_text(json.dumps(records))
    args = ["inspect", "--chunks", str(path)]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert f"--where {advice}\n" in out and "3 chunks" in out
    # the advice works, and choosing silences it
    assert main([*args, "--where", advice]) == 0
    out = capsys.readouterr().out
    assert "1 chunks" in out and "long" in out and "Warning" not in out
    assert main([*args, "--all-chunks"]) == 0
    assert "Warning" not in capsys.readouterr().out


def test_no_false_alarm_about_parents():
    title = [{"text": "a", "title": "Parent"}, {"text": "b", "title": "Other"}]
    children = [{"text": "a", "parent_id": "1"}, {"text": "b", "parent_id": "2"}]
    for records in (CHUNKS, title, children, [{"text": "a"}]):
        assert detect_fields(records).parents is None


def test_chunks_without_a_field_in_qdrant(tmp_path, capsys):
    from qdrant_client import QdrantClient, models

    client = QdrantClient(path=str(tmp_path / "q"))
    size = models.VectorParams(size=2, distance=models.Distance.DOT)
    client.create_collection("docs", vectors_config=size)
    payloads = [{"text": "p"}, {"text": "c", "parent_id": "0"}]
    client.upsert(
        "docs",
        [
            models.PointStruct(id=i, vector=[0, 1], payload=p)
            for i, p in enumerate(payloads)
        ],
    )
    client.close()
    args = ["inspect", "--qdrant", str(tmp_path / "q"), "--collection", "docs"]
    assert main(args) == 0
    assert "--where parent_id=" in capsys.readouterr().out
    assert main([*args, "--where", "parent_id="]) == 0
    assert "1 chunks" in capsys.readouterr().out


def test_http_retries_then_gives_up(serve):
    statuses = [429, 503, 200]
    server = serve(lambda *_: (statuses.pop(0), {"ok": True}))
    assert request_json("GET", server.url) == {"ok": True}
    server = serve(lambda *_: (500, {}))
    with pytest.raises(ServiceError, match="answered 500"):
        request_json("GET", server.url, retries=2)
    assert len(server.requests) == 3
    with pytest.raises(ServiceError, match="cannot reach"):
        request_json("GET", "http://127.0.0.1:9")


def test_cache_survives_a_cut_line(tmp_path):
    path = tmp_path / "c.jsonl"
    ReplyCache(path).wrap(lambda p: "é\u2028", "m")("a")
    path.write_text(path.read_text() + '["cut', encoding="utf-8")
    cache = ReplyCache(path)
    assert cache.wrap(lambda p: "new", "m")("a") == "é\u2028"
    assert cache.wrap(lambda p: "new", "other model")("a") == "new"
    assert len(ReplyCache(path)) == 2


def test_split_target_always_adds_up():
    mix = {SINGLE_FACT: 0.4, SITUATION: 0.35, MULTI_HOP: 0.25}
    for n in range(1, 50):
        assert sum(split_target(n, mix).values()) == n


def test_golden_id_survives_a_correction(tmp_path):
    path = tmp_path / "g.jsonl"
    path.write_text('{"question": "q", "answer": "a", "type": "t", "evidence": []}\n')
    golden = load(path)[0]
    record = {**vars(golden), "question": "better question"}
    path.write_text(json.dumps(record) + "\n")
    assert load(path)[0].id == golden.id


def test_reasoning_and_wrapped_replies():
    assert parse_json('<think>{"a": 0}</think> {"a": 1}') == {"a": 1}


def test_judge_on_another_server_never_gets_the_key(
    serve, chunks, tmp_path, monkeypatch
):
    monkeypatch.setenv("WRITER_KEY", "s3cret")
    llm = FakeLLM()
    writer, judge = serve(chat(llm)), serve(chat(llm))
    args = build_args(
        chunks, writer, tmp_path / "g.jsonl", "--api-key-env", "WRITER_KEY"
    )
    args += ["--judge-base-url", f"{judge.url}/v1", "--judge-model", "big"]
    assert main(args) == 0
    assert {r[2]["model"] for r in writer.requests} == {"m"}
    assert {r[2]["model"] for r in judge.requests} == {"big"}
    assert not any("Authorization" in r[3] for r in judge.requests)
