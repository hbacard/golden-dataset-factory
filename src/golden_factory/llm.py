"""Language models: an OpenAI-compatible client and a cache that makes runs resumable."""

import hashlib
import json
import threading
from pathlib import Path

from .http import ServiceError, request_json
from .models import LLM


class ChatModel:
    """Any server with an OpenAI-compatible ``/chat/completions`` (Ollama, vLLM, ...).

    Parameters
    ----------
    model : str
        Model name.
    base_url : str
        Address up to and including ``/v1``.
    api_key : str | None
        Sent as a bearer token when given.
    temperature : float | None
        Left to the server when ``None``: some models refuse the parameter.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/v1",
        api_key: str | None = None,
        temperature: float | None = None,
        **http_options,
    ):
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.temperature = temperature
        self.http_options = http_options

    def __call__(self, prompt: str) -> str:
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}]}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        reply = request_json("POST", self.url, body, self.headers, **self.http_options)
        try:
            return reply["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise ServiceError(f"unexpected reply from {self.url}") from None


class ReplyCache:
    """Append-only file of the replies already paid for.

    After an interruption, running the same build again replays the recorded
    replies and continues where it stopped. Prompts are stored as hashes; replies
    contain quotes from the corpus, so the file is as confidential as the corpus.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._replies: dict[str, str] = {}
        if self.path.exists():
            text = self.path.read_text(encoding="utf-8")
            for line in text.split("\n"):
                try:
                    key, reply = json.loads(line)
                except ValueError:  # blank, or cut by the interruption
                    continue
                self._replies[key] = reply
            if text and not text.endswith("\n"):
                self._append("")

    def __len__(self) -> int:
        return len(self._replies)

    def _append(self, line: str) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def wrap(self, llm: LLM, name: str) -> LLM:
        """``llm`` with memory; ``name`` tells models apart."""

        def cached(prompt: str) -> str:
            key = hashlib.sha256(f"{name}\n{prompt}".encode()).hexdigest()
            if (known := self._replies.get(key)) is not None:
                return known
            reply = llm(prompt)
            with self._lock:
                self._replies[key] = reply
                self._append(json.dumps([key, reply], ensure_ascii=False))
            return reply

        return cached
