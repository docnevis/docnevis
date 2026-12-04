"""Disk cache of model answers, keyed by a hash of everything that shapes the answer."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path

from docnevis.llm.base import Response, Usage


class ResponseCache:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def _path(self, key: str) -> Path:
        return self.directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> Response | None:
        path = self._path(key)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        # A cached answer costs nothing; the original usage is kept for reporting only.
        return Response(
            text=raw["text"],
            data=raw.get("data"),
            usage=Usage(),
            model=raw.get("model", ""),
            stop_reason=raw.get("stop_reason", ""),
            cached=True,
        )

    def put(self, key: str, response: Response) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "text": response.text,
            "data": response.data,
            "model": response.model,
            "stop_reason": response.stop_reason,
            "original_usage": asdict(response.usage),
        }
        # Write atomically so a crash never leaves a half-written entry.
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(record, f, ensure_ascii=False)
        os.replace(tmp, path)
