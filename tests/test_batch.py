"""Batch mode: a step's requests go out as one batch at half price, and nothing paid for is
lost when a run stops while waiting."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from docnevis.config import default_llm
from docnevis.llm import router as router_mod
from docnevis.llm.anthropic import AnthropicProvider
from docnevis.llm.base import LLMError, Request, Response, TemporaryError, Usage
from docnevis.llm.router import Router


class FakeBatcher:
    """A remote provider with a batch endpoint: answers "re: <prompt>"."""

    kind = "anthropic"
    is_local = False

    def __init__(self, *, fail_first: set[str] | None = None, polls: int = 2) -> None:
        self.name = "claude"
        self.batches: dict[str, list[tuple[str, Request]]] = {}
        self.direct: list[Request] = []
        self.polls: dict[str, int] = {}
        self.ending = polls
        self.fail_first = set(fail_first or ())
        self._lock = threading.Lock()

    def complete(self, request: Request) -> Response:
        self.direct.append(request)
        return _answer(request)

    def submit_batch(self, items: list[tuple[str, Request]]) -> str:
        with self._lock:
            batch_id = f"batch{len(self.batches) + 1}"
            self.batches[batch_id] = items
        return batch_id

    def batch_progress(self, batch_id: str) -> tuple[bool, int, int]:
        self.polls[batch_id] = self.polls.get(batch_id, 0) + 1
        total = len(self.batches[batch_id])
        ended = self.polls[batch_id] >= self.ending
        return ended, total if ended else 0, total

    def batch_results(
        self, batch_id: str, requests: dict[str, Request]
    ) -> dict[str, Response | LLMError]:
        out: dict[str, Response | LLMError] = {}
        for key, request in requests.items():
            prompt = request.messages[0].content
            if prompt in self.fail_first:
                self.fail_first.discard(prompt)
                out[key] = TemporaryError("claude: batch request failed (overloaded_error)")
            else:
                out[key] = _answer(request)
        return out

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        return []

    def count_tokens(self, request: Request) -> int:
        return 1


def _answer(request: Request) -> Response:
    return Response(
        text="re: " + request.messages[0].content,
        usage=Usage(input_tokens=10, output_tokens=5, cost_usd=0.01),
        model=request.model,
    )


def _router(tmp_path: Path, provider: FakeBatcher, monkeypatch: pytest.MonkeyPatch) -> Router:
    # Long enough for a slow runner to queue a whole step before the batch goes out.
    monkeypatch.setattr(router_mod, "BATCH_SETTLE", 0.5)
    llm = default_llm()
    llm.batch = True
    router = Router(llm, tmp_path, factory=lambda name, cfg: provider)  # type: ignore[arg-type,return-value]
    router.retry.sleep = lambda seconds: None
    router.retry.notify = lambda message: None
    return router


def test_a_step_goes_out_as_one_batch_and_answers_come_back_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeBatcher()
    router = _router(tmp_path, provider, monkeypatch)
    prompts = [f"q{n}" for n in range(12)]
    answers = router.map("write", prompts, lambda p: router.complete("write", p).text)
    assert answers == [f"re: q{n}" for n in range(12)]
    assert len(provider.batches) == 1 and len(provider.batches["batch1"]) == 12
    assert provider.direct == []
    # Answers are cached like any other: the same step again costs nothing.
    router.map("write", prompts, lambda p: router.complete("write", p).text)
    assert len(provider.batches) == 1


def test_a_single_follow_up_call_does_not_wait_for_a_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeBatcher()
    router = _router(tmp_path, provider, monkeypatch)
    assert router.complete("write", "one").text == "re: one"
    assert provider.direct and provider.batches == {}


def test_a_failed_batch_request_is_asked_again_in_the_next_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FakeBatcher(fail_first={"q1"})
    router = _router(tmp_path, provider, monkeypatch)
    answers = router.map("write", ["q0", "q1", "q2"], lambda p: router.complete("write", p).text)
    assert answers == ["re: q0", "re: q1", "re: q2"]
    assert [len(items) for items in provider.batches.values()] == [3, 1]


def test_a_run_that_stops_while_waiting_is_picked_up_by_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first run sends its batch and stops before it ends (a CI time limit, say).
    first = FakeBatcher(polls=10**9)
    router = _router(tmp_path, first, monkeypatch)
    router.retry.sleep = lambda seconds: time.sleep(0.01)  # it never ends: poll gently
    queue = router.provider("write")._batch
    assert queue is not None
    request = router.request("write", "slow")
    key = request.cache_key("anthropic")
    worker = threading.Thread(target=lambda: queue.ask(key, request), daemon=True)
    worker.start()
    store = tmp_path / ".docnevis" / "cache" / "batches.json"
    for _ in range(500):  # recorded right after the batch is accepted
        if store.is_file() and "batch1" in store.read_text():
            break
        time.sleep(0.01)
    assert store.is_file() and "batch1" in store.read_text()

    # The next run waits for that batch instead of paying for the request again.
    second = FakeBatcher()
    second.batches = dict(first.batches)
    router = _router(tmp_path, second, monkeypatch)
    answers = router.map("write", ["slow", "new"], lambda p: router.complete("write", p).text)
    assert answers == ["re: slow", "re: new"]
    assert sorted(second.batches) == ["batch1", "batch2"]  # only "new" was sent again
    assert [r.messages[0].content for _, r in second.batches["batch2"]] == ["new"]
    assert "batch1" not in store.read_text()  # collected


class BrokenBatcher(FakeBatcher):
    """A batch endpoint that fails once at one stage: sending, polling or fetching."""

    def __init__(self, stage: str) -> None:
        super().__init__()
        self.stage = stage

    def _fail(self, stage: str) -> None:
        if self.stage == stage:
            self.stage = ""
            raise LLMError(f"claude: the batch endpoint failed while {stage}")

    def submit_batch(self, items: list[tuple[str, Request]]) -> str:
        self._fail("sending")
        return super().submit_batch(items)

    def batch_progress(self, batch_id: str) -> tuple[bool, int, int]:
        self._fail("polling")
        return super().batch_progress(batch_id)

    def batch_results(
        self, batch_id: str, requests: dict[str, Request]
    ) -> dict[str, Response | LLMError]:
        self._fail("fetching")
        return super().batch_results(batch_id, requests)


@pytest.mark.parametrize("stage", ["sending", "polling", "fetching"])
def test_a_failing_batch_endpoint_answers_every_waiting_call_with_the_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    provider = BrokenBatcher(stage)
    router = _router(tmp_path, provider, monkeypatch)
    answers = router.map("write", ["q0", "q1"], lambda p: router.complete("write", p).text)
    assert all(isinstance(a, LLMError) and stage in str(a) for a in answers), answers
    store = tmp_path / ".docnevis" / "cache" / "batches.json"
    if stage == "fetching":
        # The batch was accepted and paid for: its record stays, so the next run collects it.
        assert "batch1" in store.read_text()
        again = FakeBatcher()
        again.batches = dict(provider.batches)
        router = _router(tmp_path, again, monkeypatch)
        answers = router.map("write", ["q0", "q1"], lambda p: router.complete("write", p).text)
        assert answers == ["re: q0", "re: q1"] and sorted(again.batches) == ["batch1"]


def test_a_broken_batch_record_is_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = tmp_path / ".docnevis" / "cache" / "batches.json"
    store.parent.mkdir(parents=True)
    store.write_text("{not json")
    provider = FakeBatcher()
    router = _router(tmp_path, provider, monkeypatch)
    answers = router.map("write", ["q0", "q1"], lambda p: router.complete("write", p).text)
    assert answers == ["re: q0", "re: q1"]


def test_batched_requests_count_at_half_price_against_the_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from docnevis.llm.budget import Budget

    request = Request.single("claude-opus-5-5", "x" * 40_000)
    with pytest.raises(LLMError):
        Budget(max_usd=0.03).check(request)
    Budget(max_usd=0.03).check(request, price=0.5)  # fits at half price


# --- the Anthropic batch endpoint ---------------------------------------------------------


def _message(text: str) -> Any:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason="end_turn",
        model="claude-opus-5-5",
        usage=SimpleNamespace(
            input_tokens=1_000_000,
            output_tokens=0,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
    )


class FakeBatches:
    def __init__(self) -> None:
        self.created: list[Any] = []

    def create(self, requests: list[Any]) -> Any:
        self.created = list(requests)
        return SimpleNamespace(id="msgbatch_1")

    def retrieve(self, batch_id: str) -> Any:
        counts = SimpleNamespace(processing=0, succeeded=2, errored=2, canceled=1, expired=1)
        return SimpleNamespace(processing_status="ended", request_counts=counts)

    def results(self, batch_id: str) -> list[Any]:
        def error(kind: str) -> Any:
            return SimpleNamespace(type="errored", error=SimpleNamespace(type=kind))

        return [
            SimpleNamespace(
                custom_id="ok",
                result=SimpleNamespace(type="succeeded", message=_message('{"a": 1}')),
            ),
            SimpleNamespace(custom_id="bad", result=error("invalid_request")),
            SimpleNamespace(custom_id="busy", result=error("overloaded_error")),
            SimpleNamespace(custom_id="late", result=SimpleNamespace(type="expired")),
            SimpleNamespace(custom_id="gone", result=SimpleNamespace(type="canceled")),
        ]


def test_the_anthropic_batch_endpoint() -> None:
    batches = FakeBatches()
    client = SimpleNamespace(messages=SimpleNamespace(batches=batches))
    provider = AnthropicProvider("claude", client=client)  # type: ignore[arg-type]
    schema = {"type": "object"}
    requests = {
        key: Request.single("claude-opus-5-5", "x", json_schema=schema)
        for key in ("ok", "bad", "busy", "late", "gone")
    }
    assert provider.submit_batch(list(requests.items())) == "msgbatch_1"
    params = batches.created[0]["params"]
    assert "fallbacks" not in params and "betas" not in params  # not allowed in a batch
    assert batches.created[0]["custom_id"] == "ok"
    assert provider.batch_progress("msgbatch_1") == (True, 6, 6)
    results = provider.batch_results("msgbatch_1", requests)
    ok = results["ok"]
    assert isinstance(ok, Response) and ok.data == {"a": 1}
    assert ok.usage.cost_usd == pytest.approx(4.0 * 0.5)  # 1M input tokens of Opus 5.5, half
    assert type(results["bad"]) is LLMError
    assert isinstance(results["busy"], TemporaryError)
    assert isinstance(results["late"], TemporaryError)
    assert type(results["gone"]) is LLMError
