"""State of the interface: one dataset, its settings and the work in progress.

The files are those of the command line, so both can be used on the same dataset:

- ``name.jsonl``          the questions, with the decisions of the person
- ``name.cache.jsonl``    the replies of the models
- ``name.project.json``   the settings, without any secret
"""

import json
import os
import random
import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import asdict
from itertools import islice
from pathlib import Path

from ..baseline import keyword_difficulty
from ..exporters import EXPORTERS
from ..factory import GoldenDatasetFactory
from ..http import ServiceError, request_json
from ..llm import ChatModel, ReplyCache
from ..models import KEPT, LLM, REJECTED, DomainProfile, Golden, load, publishable, save
from ..sources import (
    SourceError,
    open_qdrant,
    open_source,
    qdrant_collections,
    stratified_sample,
)
from ..strategies import STRATEGIES
from ..suggest import suggest_profile
from ..text import find_quote

SAMPLE = Path(__file__).with_name("sample.json")
CONTEXT = 450  # characters shown around a quote
DEFAULTS = {
    "source": {"kind": "qdrant", "qdrant": "http://localhost:6333", "collection": ""},
    "about": "",
    "personas": [],
    "language": "English",
    "types": ["single_fact", "situation", "multi_hop"],
    "model": {"base_url": "http://localhost:11434/v1", "name": "", "key_env": ""},
    "judge": {"base_url": "", "name": "", "key_env": ""},
    "concurrency": 4,
}


class Stopped(ServiceError):
    """The person pressed Stop."""


class Project:
    """Everything the interface can do. Each public method is one request."""

    def __init__(self, path: Path):
        self.path = path
        self.settings_path = path.with_suffix(".project.json")
        self.lock = threading.RLock()
        self.goldens: list[Golden] = load(path) if path.exists() else []
        self.settings = json.loads(json.dumps(DEFAULTS))
        self.contexts: dict[str, list[dict]] = {}
        self.deleted_quotes: list[str] = []
        self.undo: list[tuple[int, Golden]] = []
        self.job: dict = {"state": "idle"}
        self._stop = threading.Event()
        if self.settings_path.exists():
            stored = json.loads(self.settings_path.read_text(encoding="utf-8"))
            self.settings |= {
                k: v for k, v in stored["settings"].items() if k in DEFAULTS
            }
            self.contexts = stored.get("contexts", {})
            self.deleted_quotes = stored.get("deleted_quotes", [])

    # ---- files

    def _write(self, path: Path, write: Callable[[Path], object]) -> None:
        temporary = path.with_name(path.name + ".tmp")
        write(temporary)
        os.replace(temporary, path)  # never leave a half-written file

    def _save_goldens(self) -> None:
        self._write(self.path, lambda p: save(self.goldens, p))

    def _save_settings(self) -> None:
        content = json.dumps(
            {
                "settings": self.settings,
                "contexts": self.contexts,
                "deleted_quotes": self.deleted_quotes,
            },
            ensure_ascii=False,
            indent=1,
        )
        self._write(
            self.settings_path, lambda p: p.write_text(content, encoding="utf-8")
        )

    # ---- reading

    def state(self) -> dict:
        with self.lock:
            return {
                "dataset": str(self.path),
                "settings": self.settings,
                "keys": self._keys(),
                "goldens": [asdict(g) for g in self.goldens],
                "contexts": self.contexts,
                "job": self.progress()["job"],
                "undo": len(self.undo),
            }

    def progress(self) -> dict:
        with self.lock:
            job = dict(self.job)
            if job["state"] == "running":
                job["seconds"] = round(time.monotonic() - job.pop("started"))
            job.pop("started", None)
            return {"job": job, "count": len(self.goldens)}

    def _keys(self) -> dict[str, bool]:
        names = {self.settings["model"]["key_env"], self.settings["judge"]["key_env"]}
        names |= {"LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"}
        return {name: bool(os.environ.get(name)) for name in names if name}

    # ---- setting up

    def update(self, settings: dict) -> dict:
        with self.lock:
            self.settings |= {k: v for k, v in settings.items() if k in DEFAULTS}
            self._save_settings()
            return {"settings": self.settings, "keys": self._keys()}

    def collections(self, url: str) -> dict:
        with open_qdrant(url) as client:
            return {"collections": qdrant_collections(client, url)}

    def upload(self, name: str, data: bytes) -> dict:
        suffix = Path(name).suffix.lower()
        if suffix not in (".json", ".jsonl", ".ndjson"):
            raise SourceError("choose a .json or .jsonl file")
        path = self.path.with_suffix(f".chunks{suffix}")
        self._write(path, lambda p: p.write_bytes(data))
        return {"path": str(path)}

    def _open_source(self) -> AbstractContextManager:
        source = self.settings["source"]
        kind = source["kind"]
        overrides = {
            k: source.get(f"{k}_field") or None for k in ("text", "source", "section")
        }
        if source.get("all_chunks"):
            overrides["where"] = ()
        elif source.get("where"):
            overrides["where"] = tuple(map(tuple, source["where"]))
        if kind == "sample":
            return open_source(chunks=SAMPLE)
        if kind == "file":
            if not source.get("path"):
                raise SourceError("choose a file of chunks")
            return open_source(chunks=source["path"], **overrides)
        if not source.get("collection"):
            raise SourceError("choose a collection")
        return open_source(
            qdrant=source["qdrant"], collection=source["collection"], **overrides
        )

    def inspect(self) -> dict:
        with self._open_source() as (fields, passages):
            count, sources, example = 0, set(), None
            for p in passages:
                count += 1
                sources.add(p.source)
                example = example or p
        if example is None:
            raise SourceError("no chunk matches")
        return {
            "count": count,
            "sources": len(sources),
            "fields": asdict(fields),
            "example": asdict(example) | {"text": example.text[:600]},
        }

    def locate(self) -> dict:
        """Find the text around the quotes of a dataset made with the command line."""
        with self.lock:
            wanted = {
                e.quote: None
                for g in self.goldens
                if g.id not in self.contexts
                for e in g.evidence
            }
        if wanted:
            with self._open_source() as (_, passages):
                for p in passages:
                    for quote, found in wanted.items():
                        if found is None and find_quote(quote, p.text):
                            wanted[quote] = _around(p.text, quote)
        nothing = {"before": "", "after": ""}
        with self.lock:
            for g in self.goldens:
                if g.id not in self.contexts and any(
                    wanted.get(e.quote) for e in g.evidence
                ):
                    self.contexts[g.id] = [
                        wanted.get(e.quote) or nothing for e in g.evidence
                    ]
            self._save_settings()
            return {"contexts": self.contexts}

    def models(self, base_url: str, key_env: str) -> dict:
        key = self._secret(key_env)
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        url = f"{base_url.rstrip('/')}/models"
        reply = request_json("GET", url, headers=headers, retries=0, timeout=15)
        data = reply.get("data") if isinstance(reply, dict) else None
        names = [m["id"] for m in data or [] if isinstance(m, dict) and "id" in m]
        return {"models": sorted(names)}

    @staticmethod
    def _secret(name: str) -> str | None:
        if name and not os.environ.get(name):
            raise SourceError(
                f"the variable {name} is not set. Put it in a .env file and start with: "
                "uv run --env-file .env golden-factory ui"
            )
        return os.environ[name] if name else None

    def _models(self) -> tuple[LLM, LLM]:
        """Writer and judge, which can be stopped and remember their replies."""
        writer, judge = self.settings["model"], self.settings["judge"]
        if not writer["name"]:
            raise SourceError("choose a model")
        cache = ReplyCache(self.path.with_suffix(".cache.jsonl"))

        def make(url: str, name: str, key_env: str) -> LLM:
            model = cache.wrap(
                ChatModel(name, url, self._secret(key_env)), f"{url} {name}"
            )

            def stoppable(prompt: str) -> str:
                if self._stop.is_set():
                    raise Stopped("stopped")
                reply = model(prompt)
                with self.lock:
                    if "calls" in self.job:
                        self.job["calls"] += 1
                return reply

            return stoppable

        url = judge["base_url"] or writer["base_url"]
        # A key is never sent to a server it was not given for.
        same = url == writer["base_url"]
        key = judge["key_env"] or (writer["key_env"] if same else "")
        return (
            make(writer["base_url"], writer["name"], writer["key_env"]),
            make(url, judge["name"] or writer["name"], key),
        )

    def suggest(self) -> dict:
        self._stop.clear()
        writer, _ = self._models()
        with self._open_source() as (_, passages):
            sample = stratified_sample(
                islice(passages, 20_000), 12, random.Random(0), min_words=20
            )
        if not sample:
            raise SourceError("no chunk is long enough to suggest anything")
        try:
            profile = suggest_profile(writer, sample, self.settings["language"])
        except (ValueError, KeyError, TypeError):
            raise ServiceError(
                "the model gave no usable suggestion, try again"
            ) from None
        return {"about": profile.description, "personas": list(profile.personas)}

    # ---- writing questions

    def build(self, n: int) -> dict:
        if not 1 <= n <= 2000:
            raise SourceError("ask for 1 to 2000 questions")
        settings = self.settings
        personas = tuple(p for p in settings["personas"] if p.strip())
        if not settings["about"].strip() or not personas:
            raise SourceError("say what the documents cover and who asks the questions")
        mix = {
            s: share
            for name, share in zip(STRATEGIES, (0.4, 0.35, 0.25, 0.15), strict=True)
            if name in settings["types"]
            for s in [STRATEGIES[name]]
        }
        if not mix:
            raise SourceError("choose at least one type of question")
        with self.lock:
            if self.job["state"] == "running":
                raise SourceError("questions are already being written")
            self._stop.clear()
            writer, judge = self._models()
            existing = list(self.goldens)
            self.job = {
                "state": "running",
                "stage": "passages read",
                "done": 0,
                "total": 2 * n,
                "asked": n,
                "accepted": 0,
                "calls": 0,
                "started": time.monotonic(),
            }
        factory = GoldenDatasetFactory(
            writer,
            DomainProfile(settings["about"], personas, settings["language"]),
            mix=mix,
            judge=judge,
            seed=len(existing) + len(self.deleted_quotes),
            concurrency=settings["concurrency"],
            progress=self._progress,
            on_golden=self._accept,
        )
        threading.Thread(
            target=self._run, args=(factory, n, existing), daemon=True
        ).start()
        return self.progress()

    def _run(self, factory: GoldenDatasetFactory, n: int, existing: list) -> None:
        end = {"state": "error", "message": "unexpected error, see the terminal"}
        try:
            with self._open_source() as (_, passages):
                _, report = factory.build(
                    passages, n, existing=existing, used_quotes=self.deleted_quotes
                )
            end = {
                "state": "done",
                "report": {
                    "passages": report.passages,
                    "facts": report.facts,
                    "requested": report.requested,
                    "accepted": dict(report.accepted),
                    "refused": dict(report.rejected.most_common(12)),
                },
            }
        except Stopped:
            end = {"state": "stopped"}
        except (SourceError, ServiceError) as exc:
            end = {"state": "error", "message": str(exc)}
        finally:
            with self.lock:
                self.job.pop("started", None)
                self.job |= end

    def _progress(self, stage: str, done: int, total: int) -> None:
        with self.lock:
            self.job |= {"stage": stage, "done": done, "total": total}

    def _accept(self, golden: Golden, facts: tuple) -> None:
        with self.lock:
            self.goldens.append(golden)
            self.contexts[golden.id] = [
                _around(f.context, f.evidence.quote) for f in facts
            ]
            self.job["accepted"] += 1
            self._save_goldens()
            self._save_settings()

    def stop(self) -> dict:
        self._stop.set()
        return self.progress()

    # ---- reviewing

    def _find(self, golden_id: str) -> int:
        for i, g in enumerate(self.goldens):
            if g.id == golden_id:
                return i
        raise SourceError("this question no longer exists")

    def review(self, golden_id: str, **changes) -> dict:
        """Change the question, the answer or the decision (kept, rejected or None)."""
        with self.lock:
            golden = self.goldens[self._find(golden_id)]
            for name in ("question", "answer"):
                if (text := changes.get(name)) is not None:
                    if not text.strip():
                        raise SourceError(f"the {name} cannot be empty")
                    if text.strip() != getattr(golden, name):
                        setattr(golden, name, text.strip())
                        golden.metadata["edited"] = True
            if "review" in changes:
                status = changes["review"]
                if status not in (KEPT, REJECTED, None):
                    raise SourceError(f"unknown decision {status!r}")
                golden.metadata.pop("review", None)
                golden.metadata.pop("reject_reason", None)
                if status:
                    golden.metadata["review"] = status
                if status == REJECTED and changes.get("reason"):
                    golden.metadata["reject_reason"] = str(changes["reason"])
            self._save_goldens()
            return {"golden": asdict(golden)}

    def delete(self, ids: list[str]) -> dict:
        """Remove questions for good; the last deletion can be undone."""
        with self.lock:
            wanted = set(ids)
            removed = [(i, g) for i, g in enumerate(self.goldens) if g.id in wanted]
            if not removed:
                raise SourceError("this question no longer exists")
            self.goldens = [g for g in self.goldens if g.id not in wanted]
            self.undo = removed
            # Their quotes stay known, or the next batch would write them again.
            self.deleted_quotes += [e.quote for _, g in removed for e in g.evidence]
            self._save_goldens()
            self._save_settings()
            return {"deleted": len(removed), "undo": len(self.undo)}

    def restore(self) -> dict:
        with self.lock:
            for i, golden in self.undo:
                self.goldens.insert(min(i, len(self.goldens)), golden)
                for e in golden.evidence:
                    if e.quote in self.deleted_quotes:
                        self.deleted_quotes.remove(e.quote)
            restored, self.undo = len(self.undo), []
            self._save_goldens()
            self._save_settings()
            return {"restored": restored}

    # ---- giving the dataset away

    def difficulty(self) -> dict:
        goldens = publishable(self.goldens)
        if not goldens:
            raise SourceError("there is no question to test")
        with self._open_source() as (_, passages):
            return asdict(keyword_difficulty(goldens, passages))

    def _exporter(self, to: str):
        if to not in EXPORTERS:
            raise SourceError(f"unknown destination {to!r}")
        return EXPORTERS[to]()

    def preview(self, to: str, name: str) -> dict:
        goldens = publishable(self.goldens)
        if to == "jsonl":
            return {"item": asdict(goldens[0]) if goldens else None, "destination": ""}
        exporter = self._exporter(to)
        items = exporter.items(goldens[:1], name)
        return {
            "item": items[0] if items else None,
            "destination": exporter.destination,
        }

    def export(self, to: str, name: str) -> dict:
        """Send to a service, or give the text of a file to download."""
        goldens = publishable(self.goldens)
        if not goldens:
            raise SourceError("there is no question to export")
        if to == "jsonl":
            text = "".join(
                json.dumps(asdict(g), ensure_ascii=False) + "\n" for g in goldens
            )
            filename = f"{self.path.stem}.golden.jsonl"
            return {"count": len(goldens), "text": text, "filename": filename}
        exporter = self._exporter(to)
        if exporter.destination:
            if not name.strip():
                raise SourceError("name the dataset")
            exporter.send(goldens, name.strip())
            return {"count": len(goldens), "destination": exporter.destination}
        filename = self.path.with_suffix(exporter.suffix).name
        text = exporter.dump(goldens, name)
        return {"count": len(goldens), "text": text, "filename": filename}


def _around(text: str, quote: str) -> dict:
    """Text just before and after a quote, cut between words."""
    place = find_quote(quote, text)
    if place is None:
        return {"before": "", "after": ""}
    at, end = place
    before, after = text[max(0, at - CONTEXT) : at], text[end : end + CONTEXT]
    if at > CONTEXT:
        before = "… " + before.split(" ", 1)[-1]
    if len(text) > end + CONTEXT:
        after = after.rsplit(" ", 1)[0] + " …"
    return {"before": before, "after": after}
