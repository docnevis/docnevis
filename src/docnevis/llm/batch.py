"""Batch mode: the requests of a step go to the provider's batch endpoint (half price, results
within minutes to hours) instead of one by one.

The calling code stays the same: each call waits for its answer. Calls made side by side
(Router.map) are queued; when no new one arrives for a moment, the queue goes out as one batch,
which is polled until it ends, and every waiting call gets its answer. Submitted batches are
recorded next to the answer cache, so a run that stops while waiting (a CI time limit) is picked
up by the next run instead of being paid for again.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Protocol

from docnevis.llm.base import LLMError, Request, Response
from docnevis.localdir import mark_local
from docnevis.words import plural

# A batch's results are kept for 29 days; older records are dropped.
RESULTS_KEPT = timedelta(days=28)
# Waits between status checks: short at first (small batches end fast), then every minute.
POLL_WAITS = (5.0, 10.0, 20.0, 30.0, 60.0)


class BatchProvider(Protocol):
    """A provider with a batch endpoint (the Anthropic API)."""

    name: str

    def submit_batch(self, items: list[tuple[str, Request]]) -> str: ...

    def batch_progress(self, batch_id: str) -> tuple[bool, int, int]:
        """(ended, requests done, requests in all)."""
        ...

    def batch_results(
        self, batch_id: str, requests: dict[str, Request]
    ) -> dict[str, Response | LLMError]: ...


def can_batch(provider: object) -> bool:
    return all(
        hasattr(provider, name) for name in ("submit_batch", "batch_progress", "batch_results")
    )


class BatchStore:
    """Batches submitted and not yet collected: request key -> (batch id, when)."""

    def __init__(self, path: Path | None, local_root: Path | None = None) -> None:
        self.path = path
        self.local_root = local_root  # the folder git must ignore, marked on the first save
        self._lock = threading.Lock()
        self._items: dict[str, tuple[str, str]] = {}
        if path is not None and path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                raw = {}
            limit = datetime.now(UTC) - RESULTS_KEPT
            for key, (batch, at) in dict(raw).items():
                if datetime.fromisoformat(at) > limit:
                    self._items[key] = (str(batch), str(at))

    def get(self, key: str) -> str | None:
        with self._lock:
            entry = self._items.get(key)
        return entry[0] if entry else None

    def add(self, keys: list[str], batch_id: str) -> None:
        at = datetime.now(UTC).isoformat(timespec="seconds")
        with self._lock:
            for key in keys:
                self._items[key] = (batch_id, at)
            self._save()

    def remove(self, keys: list[str]) -> None:
        with self._lock:
            for key in keys:
                self._items.pop(key, None)
            self._save()

    def _save(self) -> None:
        if self.path is None:
            return
        if self.local_root is not None:
            mark_local(self.local_root)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump({k: list(v) for k, v in sorted(self._items.items())}, f, indent=1)
        os.replace(tmp, self.path)


@dataclass
class _Waiting:
    request: Request
    futures: list[Future[Response]] = field(default_factory=list)


class BatchQueue:
    def __init__(
        self,
        provider: BatchProvider,
        store: BatchStore,
        *,
        notify: Callable[[str], None],
        settle: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.provider = provider
        self.store = store
        self._notify = notify
        self._settle = settle
        self._sleep = sleep
        self._lock = threading.Lock()
        self._queue: dict[str, _Waiting] = {}  # key -> request and its waiting calls
        self._watched: dict[str, dict[str, _Waiting]] = {}  # batch id -> key -> waiting
        self._last = 0.0
        self._flusher: threading.Thread | None = None

    def ask(self, key: str, request: Request) -> Response:
        """The answer to `request`, from a batch (waits until the batch ends)."""
        future: Future[Response] = Future()
        with self._lock:
            submitted = self.store.get(key)
            if submitted is not None:
                # Submitted by an earlier run (or call): wait for that batch.
                watched = self._watched.setdefault(submitted, {})
                watched.setdefault(key, _Waiting(request)).futures.append(future)
                if len(watched) == 1 and len(watched[key].futures) == 1:
                    self._start(self._watch, submitted)
            else:
                self._queue.setdefault(key, _Waiting(request)).futures.append(future)
                self._last = time.monotonic()
                if self._flusher is None or not self._flusher.is_alive():
                    self._flusher = self._start(self._flush)
        return future.result()

    def _start(self, target: Callable[..., None], *args: str) -> threading.Thread:
        thread = threading.Thread(target=target, args=args, daemon=True)
        thread.start()
        return thread

    def _flush(self) -> None:
        """Send the queue as one batch once no new request came for a moment."""
        while True:
            with self._lock:
                if not self._queue:
                    self._flusher = None
                    return
                quiet = time.monotonic() - self._last >= self._settle
                if quiet:
                    queued, self._queue = self._queue, {}
            if not quiet:
                self._sleep(self._settle / 4)
                continue
            try:
                batch_id = self.provider.submit_batch([(k, w.request) for k, w in queued.items()])
            except Exception as e:  # every waiting call gets the error (and may ask again)
                for waiting in queued.values():
                    for future in waiting.futures:
                        future.set_exception(e)
                continue
            self.store.add(list(queued), batch_id)
            self._notify(
                f"{self.provider.name}: sent {plural(len(queued), 'request')} as batch "
                f"{batch_id} (half price; most batches end within an hour, at most 24 hours)"
            )
            with self._lock:
                self._watched.setdefault(batch_id, {}).update(queued)
            self._start(self._watch, batch_id)

    def _watch(self, batch_id: str) -> None:
        """Wait for a batch to end, then answer every call waiting on it."""
        step, said = 0, -1
        while True:
            try:
                ended, done, total = self.provider.batch_progress(batch_id)
            except Exception as e:
                self._answer_all(batch_id, e)
                return
            if ended:
                break
            if done != said:
                self._notify(f"{self.provider.name}: batch {batch_id}: {done} of {total} done")
                said = done
            self._sleep(POLL_WAITS[min(step, len(POLL_WAITS) - 1)])
            step += 1
        with self._lock:
            waiting = self._watched.pop(batch_id, {})
        try:
            results = self.provider.batch_results(
                batch_id, {key: w.request for key, w in waiting.items()}
            )
        except Exception as e:
            with self._lock:
                self._watched[batch_id] = waiting
            self._answer_all(batch_id, e)
            return
        self.store.remove(list(waiting))
        for key, w in waiting.items():
            result = results.get(key) or LLMError(
                f"{self.provider.name}: batch {batch_id} has no answer for a request"
            )
            for future in w.futures:
                if isinstance(result, Exception):
                    future.set_exception(result)
                else:
                    future.set_result(result)

    def _answer_all(self, batch_id: str, error: Exception) -> None:
        with self._lock:
            waiting = self._watched.pop(batch_id, {})
        for w in waiting.values():
            for future in w.futures:
                future.set_exception(error)
