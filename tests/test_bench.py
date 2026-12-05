"""The bench's scoring (bench/bench.py, a development tool outside the package)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bench", ROOT / "bench" / "bench.py")
assert spec is not None and spec.loader is not None
bench = importlib.util.module_from_spec(spec)
sys.modules["bench"] = bench
spec.loader.exec_module(bench)

LABELS = {
    "kinds": {
        "cmd": {"items": {"add": {"args": "<title>"}, "list": {}, "--all": {"default": "false"}}}
    }
}


def _run(facts: dict[str, dict[str, dict[str, str]]]) -> object:
    return bench.Run(facts, 1, 10, 5, 0.01, 1.0, 0, 0)


def test_precision_recall_and_exact_values() -> None:
    found = {"cmd": {"add": {"args": "<title> ", "help": "x"}, "all": {}, "extra": {}}}
    s = bench.score(LABELS, found)["cmd"]
    # "all" is not "--all": a flag and a word are two items.
    assert (s.labelled, s.found, s.right) == (3, 3, 1)
    assert s.missed == ["--all", "list"] and s.extra == ["all", "extra"]
    assert (s.values, s.values_right) == (1, 1)  # spaces do not count
    assert round(s.precision, 2) == 0.33 and round(s.recall, 2) == 0.33


def test_stability_tells_exact_values_from_free_text() -> None:
    one = _run({"cmd": {"add": {"args": "<title>", "help": "Adds a task"}}})
    two = _run({"cmd": {"add": {"args": "<title>", "help": "Add one task"}}})
    st = bench.stability([one, two], LABELS)
    assert st["same_items"] and st["same_exact_values"] == 1.0 and st["same_values"] == 0.0


def test_every_repo_has_labels_with_its_commit() -> None:
    repos = yaml.safe_load((ROOT / "bench" / "repos.yml").read_text())["repos"]
    for repo in repos:
        labels = json.loads((ROOT / "bench" / "labels" / f"{repo['name']}.json").read_text())
        assert labels["commit"] == repo["commit"] and len(repo["commit"]) == 40
        assert all(spec["items"] for spec in labels["kinds"].values())


def test_a_failed_reading_is_named_and_left_out() -> None:
    sys.path.insert(0, str(ROOT / "bench"))
    import summary

    sc = bench.score(LABELS, {"cmd": {"add": {}}})["cmd"]
    kinds = {"cmd": {**vars(sc), "precision": sc.precision, "recall": sc.recall}}
    run = {"calls": 1, "input_tokens": 1, "output_tokens": 1, "cost_usd": 0.01, "seconds": 60.0}
    run["kinds"] = kinds
    report = {
        "date": "2026-11-27",
        "mode": "ai",
        "model": "m",
        "runs": 1,
        "repos": {
            "ok": {"commit": "c", "runs": [run], "stability": None},
            "bad": {"commit": "c", "failed": "answer was cut off"},
        },
    }
    assert "- bad: failed: answer was cut off" in bench.markdown(report)
    s = summary.summarize(report)
    assert s["model"] == "m (failed: bad)" and s["recall"] == 1 / 3 and s["cost"] == 0.01


def _agents() -> object:
    spec = importlib.util.spec_from_file_location("agents", ROOT / "bench" / "agents.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_agent_tasks_have_checks_and_pinned_repos() -> None:
    agents = _agents()
    spec = agents.load_tasks()  # type: ignore[attr-defined]
    repos = {r["name"]: r for r in spec["repos"]}
    for task in spec["tasks"]:
        assert task["repo"] in repos and len(repos[task["repo"]]["commit"]) == 40
        assert (ROOT / "bench" / "agent-checks" / task["check"]).is_file()
        assert task["kind"] in ("feature", "question")


def test_without_ai_docs_removes_only_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    agents = _agents()

    def tree(repo: dict[str, str], target: Path) -> None:
        for name in ("AGENTS.md", "CLAUDE.md", "llms.txt", "README.md", "src/a.c"):
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            (target / name).write_text("x")
        (target / "ai-docs" / "cards").mkdir(parents=True)
        (target / ".docnevis").mkdir()

    monkeypatch.setattr(agents, "source_tree", tree)  # type: ignore[attr-defined]
    agents.prepare({}, {}, "without", tmp_path / "w")  # type: ignore[attr-defined]
    left = sorted(p.relative_to(tmp_path / "w").as_posix() for p in (tmp_path / "w").rglob("*"))
    assert left == ["README.md", "src", "src/a.c"]
    agents.prepare({}, {}, "with", tmp_path / "v")  # type: ignore[attr-defined]
    assert (tmp_path / "v" / "AGENTS.md").exists() and not (tmp_path / "v" / ".docnevis").exists()


def test_agent_report_uses_the_newest_row_and_skips_failed_runs() -> None:
    agents = _agents()
    rows = [
        {"task": "t", "condition": "with", "run": 1, "model": "m", "done": False},
        {"task": "t", "condition": "with", "run": 1, "model": "m", "done": True},
        {"task": "t", "condition": "without", "run": 1, "model": "m", "error": "limit"},
    ]
    latest = agents._latest(rows, None)  # type: ignore[attr-defined]
    assert latest == [rows[1]]
