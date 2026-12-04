"""Calls side by side (Router.map): faster, with the same results as one by one."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from docnevis.config import LLMConfig, ProviderConfig, default_llm
from docnevis.llm.router import ANTHROPIC_PARALLEL, Router
from docnevis.read.code import read_code
from tests.conftest import FakeProvider, factory_for, fake_plugin
from tests.test_check import CONFIG, _model


def _router(
    tmp_path: Path, parallel: int | None = 4, provider: FakeProvider | None = None
) -> Router:
    llm = default_llm()
    llm.providers["local"].parallel = parallel
    return Router(llm, tmp_path, use_cache=False, factory=factory_for(provider or FakeProvider()))


def test_results_come_back_in_order_whatever_finishes_first(tmp_path: Path) -> None:
    router = _router(tmp_path)

    def slow_first(n: int) -> int:
        time.sleep(0.05 * (5 - n))  # the first item finishes last
        return n * 10

    done: list[int] = []
    results = router.map(
        "read", [1, 2, 3, 4], slow_first, on_done=lambda k, item: done.append(item)
    )
    assert results == [10, 20, 30, 40]
    assert sorted(done) == [1, 2, 3, 4] and done != [1, 2, 3, 4]  # reported as they finish


def test_calls_really_run_side_by_side(tmp_path: Path) -> None:
    router = _router(tmp_path, parallel=4)
    at_once, most = 0, 0
    lock = threading.Lock()

    def call(n: int) -> int:
        nonlocal at_once, most
        with lock:
            at_once += 1
            most = max(most, at_once)
        time.sleep(0.05)
        with lock:
            at_once -= 1
        return n

    router.map("read", list(range(8)), call)
    assert most == 4
    router = _router(tmp_path, parallel=1)
    most = 0
    router.map("read", list(range(4)), call)
    assert most == 1


def test_a_failed_call_does_not_stop_the_others(tmp_path: Path) -> None:
    router = _router(tmp_path)
    finished: list[int] = []

    def call(n: int) -> int:
        if n == 0:
            raise ValueError("no")
        time.sleep(0.02)
        finished.append(n)
        return n

    results = router.map("read", [0, 1, 2], call)
    assert isinstance(results[0], ValueError) and results[1:] == [1, 2]
    assert sorted(finished) == [1, 2]  # paid answers are kept


def test_how_many_at_once(tmp_path: Path) -> None:
    llm = default_llm()
    router = Router(llm, tmp_path)
    assert router.workers("write") == ANTHROPIC_PARALLEL  # the API
    assert router.workers("read") == 1  # a local model server answers one at a time
    llm.providers["local"].parallel = 3
    assert Router(llm, tmp_path).workers("read") == 3
    with fake_plugin(parallel=2) as kind:
        plugged = LLMConfig(
            providers={"p": ProviderConfig(type=kind)},
            route={"read": default_llm().route["read"].model_copy(update={"provider": "p"})},
        )
        assert Router(plugged, tmp_path).workers("read") == 2


def test_asking_again_stays_per_call(tmp_path: Path) -> None:
    provider = FakeProvider()
    router = _router(tmp_path, provider=provider)

    def call(n: int) -> str:
        if n % 2:
            with router.fresh():
                time.sleep(0.02)
                return router.request("read", "x").prompt_version
        time.sleep(0.03)
        return router.request("read", "x").prompt_version

    versions = router.map("read", [0, 1, 2, 3], call)
    assert ["#fresh-" in str(v) for v in versions] == [False, True, False, True]


def test_counts_and_budget_are_right_with_calls_side_by_side(tmp_path: Path) -> None:
    provider = FakeProvider()
    router = _router(tmp_path, parallel=8, provider=provider)
    router.map("read", list(range(64)), lambda n: router.complete("read", f"q{n}"))
    assert router.log.calls == 64 and len(provider.requests) == 64
    assert router.budget.spent.input_tokens == 64 * 10


CODE = {f"api/kind{n}.go": f"package api\n\ntype Kind{n} struct {{}}\n" for n in range(12)}


@pytest.mark.parametrize("parallel", [1, 6])
def test_a_reading_is_the_same_one_by_one_or_side_by_side(tmp_path: Path, parallel: int) -> None:
    router = _router(tmp_path, parallel=parallel, provider=FakeProvider(data=_model))
    facts, report = read_code(router, list(CODE), CODE.__getitem__, CONFIG.fact_types)
    names = sorted(f.name for f in facts.facts.values())
    assert names == sorted(f"Kind{n}" for n in range(12))
    assert [f.evidence[0].file for f in sorted(facts.facts.values(), key=lambda f: f.name)] == [
        f"api/kind{n}.go" for n in sorted(range(12), key=lambda n: f"Kind{n}")
    ]
    assert report.parts == 12
