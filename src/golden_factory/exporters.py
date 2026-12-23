"""Send a dataset to an evaluation tool.

The JSON Lines file written by ``models.save`` is the reference; an exporter only
translates it. Supporting another tool means adding one class with ``items`` and
``send``, and registering it in ``EXPORTERS``.
"""

import base64
import os
from collections.abc import Callable, Mapping
from typing import Protocol
from urllib.parse import quote

from .http import ServiceError, request_json
from .models import Golden, stable_id


class Exporter(Protocol):
    """What the command line expects from a destination."""

    destination: str

    def items(self, goldens: list[Golden], dataset: str) -> list[dict]:
        """The goldens in the format of the tool, without sending anything."""

    def send(
        self, goldens: list[Golden], dataset: str, progress: Callable[[int, int], None]
    ) -> None:
        """Send the goldens."""


class Langfuse:
    """Langfuse datasets, through the public API.

    Sending a dataset again updates its items instead of duplicating them.
    """

    def __init__(self, env: Mapping[str, str] = os.environ, **http_options):
        self.destination = (
            env.get("LANGFUSE_BASE_URL")
            or env.get("LANGFUSE_HOST")
            or "https://cloud.langfuse.com"
        ).rstrip("/")
        self.keys = (env.get("LANGFUSE_PUBLIC_KEY"), env.get("LANGFUSE_SECRET_KEY"))
        self.http_options = http_options

    def items(self, goldens: list[Golden], dataset: str) -> list[dict]:
        return [
            {
                "datasetName": dataset,
                # Langfuse ids are unique in a project, not in a dataset: without the
                # name, the same golden could not belong to two datasets.
                "id": stable_id(dataset, g.id),
                "input": {"question": g.question},
                "expectedOutput": {
                    "answer": g.answer,
                    "evidence": [
                        {"quote": e.quote, "source": e.source, "section": e.section}
                        for e in g.evidence
                    ],
                },
                "metadata": {"golden_id": g.id, "type": g.type} | g.metadata,
            }
            for g in goldens
        ]

    def _call(self, method: str, path: str, body: dict | None = None) -> dict:
        if not all(self.keys):
            raise ServiceError(
                "set LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY in your environment"
            )
        token = base64.b64encode(":".join(self.keys).encode()).decode()
        return request_json(
            method,
            f"{self.destination}/api/public/{path}",
            body,
            {"Authorization": f"Basic {token}"},
            **self.http_options,
        )

    def send(
        self,
        goldens: list[Golden],
        dataset: str,
        progress: Callable[[int, int], None] = lambda done, total: None,
    ) -> None:
        try:  # an existing dataset keeps its own description
            self._call("GET", f"v2/datasets/{quote(dataset, safe='')}")
        except ServiceError as exc:
            if exc.status != 404:
                raise
            self._call(
                "POST",
                "v2/datasets",
                {"name": dataset, "metadata": {"generator": "golden-dataset-factory"}},
            )
        items = self.items(goldens, dataset)
        for done, item in enumerate(items, 1):
            self._call("POST", "dataset-items", item)
            progress(done, len(items))


EXPORTERS: dict[str, Callable[[], Exporter]] = {"langfuse": Langfuse}
