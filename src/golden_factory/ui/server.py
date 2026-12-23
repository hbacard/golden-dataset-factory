"""HTTP server of the interface, for this computer only.

It listens on 127.0.0.1. Another site open in the same browser must not be able to use
it: the Host header is checked (DNS rebinding) and every call needs a random token that
only our own page receives.
"""

import json
import logging
import secrets
import sys
import webbrowser
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from ..http import ServiceError
from ..sources import SourceError
from .project import Project

log = logging.getLogger(__name__)

STATIC = Path(__file__).with_name("static")
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".woff2": "font/woff2",
}
FILES = {
    f"/{p.relative_to(STATIC).as_posix()}": p for p in STATIC.rglob("*") if p.is_file()
}
MAX_BODY = 500 * 1024 * 1024
SECURITY = {
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; "
    "base-uri 'none'; form-action 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


class Server(ThreadingHTTPServer):
    """Without a traceback each time the browser closes a connection early."""

    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)


def make_server(project: Project, port: int) -> ThreadingHTTPServer:
    """Server bound to 127.0.0.1; port 0 takes a free one."""
    token = secrets.token_urlsafe(32)
    actions: dict[str, Callable[[dict], dict]] = {
        "state": lambda b: project.state(),
        "progress": lambda b: project.progress(),
        "settings": lambda b: project.update(b["settings"]),
        "collections": lambda b: project.collections(b["url"]),
        "inspect": lambda b: project.inspect(),
        "locate": lambda b: project.locate(),
        "models": lambda b: project.models(b["base_url"], b.get("key_env", "")),
        "suggest": lambda b: project.suggest(),
        "build": lambda b: project.build(int(b["n"])),
        "stop": lambda b: project.stop(),
        "review": lambda b: project.review(b.pop("id"), **b),
        "delete": lambda b: project.delete(b["ids"]),
        "restore": lambda b: project.restore(),
        "difficulty": lambda b: project.difficulty(),
        "preview": lambda b: project.preview(b["to"], b.get("name", "")),
        "export": lambda b: project.export(b["to"], b.get("name", "")),
    }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _reply(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            for name, value in SECURITY.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, content: dict) -> None:
            body = json.dumps(content, ensure_ascii=False).encode("utf-8")
            self._reply(status, body, "application/json")

        def _local(self) -> bool:
            port = self.server.server_port
            return self.headers.get("Host") in (
                f"127.0.0.1:{port}",
                f"localhost:{port}",
            )

        def do_GET(self) -> None:
            path = "/index.html" if self.path == "/" else self.path.split("?")[0]
            file = FILES.get(path)  # a fixed list: no path is built from the request
            if not self._local() or file is None:
                self._reply(404, b"not found", "text/plain")
                return
            body = file.read_bytes()
            if path == "/index.html":
                body = body.replace(b"{{token}}", token.encode())
            self._reply(200, body, TYPES.get(file.suffix, "text/plain"))

        def do_POST(self) -> None:
            size = self.headers.get("Content-Length", "")
            given = self.headers.get("X-Token", "")
            if (
                not self._local()
                or not secrets.compare_digest(given.encode(), token.encode())
                or not size.isdigit()
                or int(size) > MAX_BODY
            ):
                self.close_connection = True  # the body is not read
                self._json(403, {"error": "reload the page"})
                return
            body = self.rfile.read(int(size))
            name = self.path.removeprefix("/api/")
            try:
                if name == "upload":
                    reply = project.upload(
                        unquote(self.headers.get("X-Filename", "")), body
                    )
                elif name in actions:
                    reply = actions[name](json.loads(body or b"{}"))
                else:
                    self._json(404, {"error": "unknown request"})
                    return
            except (SourceError, ServiceError) as exc:
                self._json(400, {"error": str(exc)})
            except Exception:
                log.exception("request %s failed", name)
                self._json(500, {"error": "unexpected error, see the terminal"})
            else:
                self._json(200, reply)

        def log_message(self, *args) -> None:
            pass

    return Server(("127.0.0.1", port), Handler)


def serve(dataset: Path, port: int, open_browser: bool = True) -> None:
    """Run the interface until Ctrl+C."""
    project = Project(dataset)
    server = make_server(project, port)
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Golden Dataset Factory is open at {url}")
    print(f"Dataset: {dataset}. Press Ctrl+C here to quit.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        project.stop()
        print("\nClosed. Everything is saved.")
    finally:
        server.server_close()
