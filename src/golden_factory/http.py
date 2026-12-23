"""Minimal JSON-over-HTTP client with retries (standard library only)."""

import json
import time
import urllib.error
import urllib.request

RETRYABLE = {408, 409, 425, 429, 500, 502, 503, 504, 529}
MAX_DELAY = 60.0


class ServiceError(RuntimeError):
    """A remote service refused the request or cannot be reached."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def request_json(
    method: str,
    url: str,
    body: dict | None = None,
    headers: dict[str, str] | None = None,
    retries: int = 6,
    min_delay: float = 1.0,
    timeout: float = 300.0,
) -> dict:
    """Send a request and parse the JSON answer.

    Rate limits, server errors and timeouts are retried with exponential
    backoff, or after the delay asked by ``Retry-After``. A refused connection
    fails at once: the server is simply not running.
    """
    if not url.startswith(("http://", "https://")):
        raise ServiceError(f"not an http(s) address: {url}")
    data = None if body is None else json.dumps(body).encode("utf-8")
    all_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    request = urllib.request.Request(
        url, data=data, headers=all_headers | (headers or {}), method=method
    )
    for attempt in range(retries + 1):
        delay = min(MAX_DELAY, min_delay * 2**attempt)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            error = ServiceError(f"{url} answered {exc.code}: {detail}", exc.code)
            if exc.code not in RETRYABLE:
                raise error from None
            asked = exc.headers.get("Retry-After", "")
            if asked.isdigit():
                delay = min(MAX_DELAY, float(asked))
        except json.JSONDecodeError:
            raise ServiceError(f"{url} did not answer with JSON") from None
        except OSError as exc:  # URLError, timeouts, dropped connections
            reason = getattr(exc, "reason", exc)
            error = ServiceError(f"cannot reach {url}: {reason}")
            if isinstance(reason, ConnectionRefusedError):
                raise error from None
        if attempt < retries:
            time.sleep(delay)
    raise error
