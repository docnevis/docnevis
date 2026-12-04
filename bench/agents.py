"""Do DocNevis's docs for AI agents help a coding agent? (bench/agent-tasks.yml)

    uv run python bench/agents.py run [--task ID] [--runs N] [--model M]
    uv run python bench/agents.py report

Each task is given to a coding agent (Claude Code, `claude -p`) in a fresh copy of a sample at
a fixed commit, twice: with the docs for AI agents (AGENTS.md, CLAUDE.md, the context cards,
the llms files) and without them (the README and docs/ stay in both). A hidden check script
(agent-checks/) then says whether the task was done. Per run the result, turns, time, tokens
and cost are kept in bench/results/agents.jsonl (not committed); a run already there is not
made again, unless it failed to run (a usage limit). `report` prints the tables; `recheck`
runs the checks again on the copies the agent left, with no agent run.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any

import yaml

BENCH = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache" / "docnevis-bench"
RESULTS = BENCH / "results" / "agents.jsonl"
CONDITIONS = ("with", "without")
# What "without" takes away: everything DocNevis writes for AI agents.
AI_DOCS = ("AGENTS.md", "CLAUDE.md", "llms.txt", "llms-full.txt", "ai-docs")
# Tools the agent may use: files, and the samples' build, test and run commands.
TOOLS = [
    "Read",
    "Edit",
    "Write",
    "Glob",
    "Grep",
    "Bash(make:*)",
    "Bash(cc:*)",
    "Bash(gcc:*)",
    "Bash(./kvstore:*)",
    "Bash(printf:*)",
    "Bash(echo:*)",
    "Bash(ls:*)",
    "Bash(cat:*)",
    "Bash(node:*)",
    "Bash(python3:*)",
    "Bash(PYTHONPATH=src python3:*)",
    "Bash(go:*)",
    "Bash(gofmt:*)",
    "Bash(curl:*)",
]
RUN_SECONDS = 20 * 60
CHECK_SECONDS = 5 * 60


def load_tasks() -> dict[str, Any]:
    return yaml.safe_load((BENCH / "agent-tasks.yml").read_text())


def source_tree(repo: dict[str, str], target: Path) -> None:
    """The repository at its commit, from a local clone (`git archive`, read-only)."""
    clone = CACHE / "clones" / repo["name"]
    if not clone.is_dir():
        clone.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["gh", "repo", "clone", repo["github"], str(clone), "--", "-q"], check=True)
    has = subprocess.run(
        ["git", "-C", str(clone), "cat-file", "-e", f"{repo['commit']}^{{commit}}"],
        capture_output=True,
        check=False,
    )
    if has.returncode != 0:
        subprocess.run(["git", "-C", str(clone), "fetch", "-q", "origin"], check=True)
    data = subprocess.run(
        ["git", "-C", str(clone), "archive", repo["commit"]], capture_output=True, check=True
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(target, filter="data")


def prepare(task: dict[str, Any], repo: dict[str, str], condition: str, work: Path) -> None:
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    source_tree(repo, work)
    shutil.rmtree(work / ".docnevis", ignore_errors=True)  # DocNevis's own state
    if repo.get("ai_docs") and condition == "with":
        # A repository without AI docs of its own: DocNevis's, written beforehand
        # (`docnevis ai-docs --write` on the same commit), copied in.
        made = CACHE / repo["ai_docs"]
        for name in AI_DOCS:
            if (made / name).is_dir():
                shutil.copytree(made / name, work / name)
            elif (made / name).is_file():
                shutil.copy2(made / name, work / name)
    if condition == "without":
        for name in AI_DOCS:
            path = work / name
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()


def run_agent(prompt: str, work: Path, model: str, scratch: Path) -> dict[str, Any]:
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("DOCNEVIS_", "ANTHROPIC_API_KEY", "TASKFLOW_", "LEDGER_", "NOTES_"))
    }
    # Data files the samples write when the agent tries them, kept out of the home folder.
    env |= {
        "TASKFLOW_FILE": str(scratch / "tasks.json"),
        "LEDGER_FILE": str(scratch / "ledger.json"),
    }
    cmd = [
        "claude",
        "-p",
        prompt,
        "--output-format",
        "json",
        "--model",
        model,
        "--permission-mode",
        "acceptEdits",
        "--strict-mcp-config",
        "--allowedTools",
        *TOOLS,
    ]
    started = time.monotonic()
    try:
        proc = subprocess.run(
            cmd, cwd=work, env=env, capture_output=True, text=True, timeout=RUN_SECONDS
        )
    except subprocess.TimeoutExpired:
        return {"error": "timed out", "seconds": RUN_SECONDS}
    seconds = round(time.monotonic() - started, 1)
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"error": (proc.stderr or proc.stdout).strip()[-300:], "seconds": seconds}
    usage = data.get("usage") or {}
    out = {
        "seconds": seconds,
        "turns": data.get("num_turns"),
        "cost_usd": data.get("total_cost_usd"),
        "input_tokens": usage.get("input_tokens", 0)
        + usage.get("cache_creation_input_tokens", 0)
        + usage.get("cache_read_input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "subtype": data.get("subtype"),
        "result": str(data.get("result", ""))[-400:],
    }
    if data.get("is_error") and "limit" in str(data.get("result", "")).lower():
        out["error"] = str(data.get("result", ""))[-200:]
    return out


def check(task: dict[str, Any], work: Path) -> tuple[bool, str]:
    script = BENCH / "agent-checks" / task["check"]
    try:
        proc = subprocess.run(
            ["bash", str(script)],
            cwd=work,
            capture_output=True,
            text=True,
            timeout=CHECK_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return False, "check timed out"
    lines = (proc.stdout + proc.stderr).strip().splitlines()
    return proc.returncode == 0, " | ".join(lines[:3])[:300]


def recorded() -> list[dict[str, Any]]:
    if not RESULTS.exists():
        return []
    return [json.loads(line) for line in RESULTS.read_text().splitlines() if line.strip()]


def run(args: argparse.Namespace) -> None:
    spec = load_tasks()
    repos = {r["name"]: r for r in spec["repos"]}
    done = {
        (r["task"], r["condition"], r["run"], r["model"]) for r in recorded() if "error" not in r
    }
    tasks = [t for t in spec["tasks"] if not args.task or t["id"] in args.task]
    RESULTS.parent.mkdir(exist_ok=True)
    for n in range(1, args.runs + 1):
        for task in tasks:
            # Alternate which condition goes first, so neither always runs on a warm cache.
            order = CONDITIONS if (n + tasks.index(task)) % 2 else CONDITIONS[::-1]
            for condition in order:
                key = (task["id"], condition, n, args.model)
                if key in done:
                    continue
                work = CACHE / "agents" / f"{task['id']}-{condition}-{n}" / "repo"
                scratch = work.parent / "scratch"
                prepare(task, repos[task["repo"]], condition, work)
                scratch.mkdir(exist_ok=True)
                print(f"{task['id']} {condition} (run {n})...", flush=True)
                result = run_agent(task["prompt"], work, args.model, scratch)
                if "error" not in result:
                    result["done"], result["check"] = check(task, work)
                row = {
                    "task": task["id"],
                    "kind": task["kind"],
                    "repo": task["repo"],
                    "condition": condition,
                    "run": n,
                    "model": args.model,
                    "date": time.strftime("%Y-%m-%d"),
                    **result,
                }
                with RESULTS.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                status = result.get("error") or ("done" if result.get("done") else "not done")
                print(
                    f"  {status}: {result.get('turns')} turns, {result.get('seconds')}s, "
                    f"{result.get('check', '')}",
                    flush=True,
                )
                if "error" in result and "limit" in result["error"].lower():
                    print("Stopped: the usage limit was reached. Run again after it resets.")
                    return
    report(args)


def recheck(args: argparse.Namespace) -> None:
    """Run the checks again on the copies the agent left (after fixing a check): no agent
    run, the newest row of each run gets the new result."""
    spec = load_tasks()
    tasks = {t["id"]: t for t in spec["tasks"]}
    rows = _latest(recorded(), None)
    for row in rows:
        if args.task and row["task"] not in args.task:
            continue
        work = CACHE / "agents" / f"{row['task']}-{row['condition']}-{row['run']}" / "repo"
        if not work.is_dir():
            print(f"{row['task']} {row['condition']} (run {row['run']}): copy is gone")
            continue
        done, note = check(tasks[row["task"]], work)
        with RESULTS.open("a") as f:
            f.write(json.dumps({**row, "done": done, "check": note, "rechecked": True}) + "\n")
        print(f"{row['task']} {row['condition']} (run {row['run']}): {'done' if done else note}")


def _latest(rows: list[dict[str, Any]], model: str | None) -> list[dict[str, Any]]:
    """The newest row per (task, condition, run, model), runs that failed to run left out."""
    latest: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    for row in rows:
        if "error" in row or (model and row["model"] != model):
            continue
        latest[(row["task"], row["condition"], row["run"], row["model"])] = row
    return list(latest.values())


def _avg(rows: list[dict[str, Any]], key: str) -> float:
    values = [r[key] for r in rows if r.get(key) is not None]
    return sum(values) / len(values) if values else 0.0


def report(args: argparse.Namespace) -> None:
    rows = _latest(recorded(), getattr(args, "model", None))
    if not rows:
        print("No results yet.")
        return
    print("| condition | done | turns | minutes | input tokens | output tokens | cost |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for condition in CONDITIONS:
        rs = [r for r in rows if r["condition"] == condition]
        print(
            f"| {condition} AI docs | {sum(r['done'] for r in rs)} of {len(rs)} | "
            f"{_avg(rs, 'turns'):.1f} | {_avg(rs, 'seconds') / 60:.1f} | "
            f"{_avg(rs, 'input_tokens'):,.0f} | {_avg(rs, 'output_tokens'):,.0f} | "
            f"${_avg(rs, 'cost_usd'):.2f} |"
        )
    print()
    print("| task | kind | with: done, turns, minutes | without: done, turns, minutes |")
    print("| --- | --- | --- | --- |")
    for task in sorted({r["task"] for r in rows}):
        cells = []
        for condition in CONDITIONS:
            rs = [r for r in rows if r["task"] == task and r["condition"] == condition]
            if not rs:
                cells.append("-")
                continue
            cells.append(
                f"{sum(r['done'] for r in rs)} of {len(rs)}, {_avg(rs, 'turns'):.0f}, "
                f"{_avg(rs, 'seconds') / 60:.1f}"
            )
        kind = next(r["kind"] for r in rows if r["task"] == task)
        print(f"| {task} | {kind} | {cells[0]} | {cells[1]} |")
    failed = [r for r in rows if not r.get("done")]
    if failed:
        print("\nNot done:")
        for r in failed:
            print(f"- {r['task']} {r['condition']} (run {r['run']}): {r.get('check', '')}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="give the tasks to the agent, with and without AI docs")
    r.add_argument("--task", action="append", help="only this task (repeatable)")
    r.add_argument("--runs", type=int, default=1)
    r.add_argument("--model", default="claude-sonnet-5-5")
    p = sub.add_parser("report", help="print the tables from the recorded runs")
    p.add_argument("--model")
    c = sub.add_parser("recheck", help="run the checks again on the copies the agent left")
    c.add_argument("--task", action="append", help="only this task (repeatable)")
    args = parser.parse_args()
    {"run": run, "report": report, "recheck": recheck}[args.command](args)


if __name__ == "__main__":
    main()
