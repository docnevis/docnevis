"""Replay mined cases: would DocNevis have caught and fixed the drift a person fixed later?

For each code change A (bench/cases/*.json), it takes the repository as it was right after A
(read-only `git archive`, into a work folder outside the repository), sets DocNevis up as a
new user would (`docnevis init --yes`), checks everything (`check --scratch`) and writes the
fixes (`run --mode write --scratch`). Then, for each name the person later added to a doc
(commit B), it records:

- flagged: a finding names it in the doc B fixed (or anywhere, or as not documented);
- fixed: DocNevis's docs name it afterwards, in that doc;
- same section: under the same heading as B's line;
- both lines, to compare by hand.

    uv run python bench/replay.py [--repo fd] [--case --exec-batch] [--clones DIR]

The DocNevis runs use whatever AI the environment gives (`init --no-local`: Claude).
Results: bench/results/replay-<date>.json and a Markdown table.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import date
from pathlib import Path
from typing import Any

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
CACHE = Path(os.environ.get("DOCNEVIS_BENCH_CACHE", Path.home() / ".cache" / "docnevis-bench"))
_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def git(clone: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(clone), *args], capture_output=True, text=True, check=True
    ).stdout


def tree_at(clone: Path, sha: str, target: Path) -> None:
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    archive = subprocess.run(
        ["git", "-C", str(clone), "archive", sha], capture_output=True, check=True
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(target, filter="data")


def docnevis(*args: str, log: io.TextIOBase) -> tuple[int, str]:
    started = time.monotonic()
    proc = subprocess.run(
        ["uv", "run", "--project", str(ROOT), "docnevis", *args],
        capture_output=True,
        text=True,
        env={**os.environ, "COLUMNS": "200"},
        check=False,
    )
    text = proc.stdout + proc.stderr
    log.write(
        f"$ docnevis {' '.join(args)}  ({time.monotonic() - started:.0f}s, rc {proc.returncode})\n"
    )
    log.write(text + "\n")
    return proc.returncode, text


def bare(name: str) -> str:
    return name.strip("`").lstrip("-").lower()


def forms(name: str) -> list[str]:
    """How a doc may write an option: as named, in kebab case (`releaseDraft` as
    `release-draft`), and as its flag or negated flag (`--release-draft`, `--no-release-draft`)."""
    if name.startswith("-"):
        return [name, f"--no-{name.lstrip('-')}"]  # a flag: never the bare word
    kebab = re.sub(r"(?<=[a-z0-9])([A-Z])", r"-\1", name).lower()
    return list(dict.fromkeys([name, f"--{kebab}", f"--no-{kebab}"]))


def names_it(text: str, name: str) -> bool:
    return any(
        re.search(rf"(?<![\w-]){re.escape(form)}(?![\w-])", text) is not None
        for form in forms(name)
    )


def heading_of(lines: list[str], index: int) -> str:
    in_fence = False
    found = ""
    for i, line in enumerate(lines[: index + 1]):
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
        m = _HEADING.match(line)
        if m and not in_fence and i <= index:
            found = m.group(2)
    return found


def first_line(text: str, name: str) -> int | None:
    return next((i for i, line in enumerate(text.split("\n")) if names_it(line, name)), None)


def added_lines(before: str, after: str, name: str) -> list[str]:
    old = set(before.split("\n"))
    return [line for line in after.split("\n") if names_it(line, name) and line not in old]


def score(
    case: dict[str, Any], clone: Path, work: Path, pristine: Path, findings: list[dict[str, Any]]
) -> dict[str, Any]:
    name, doc = case["name"], case["doc"]
    before = (pristine / doc).read_text(errors="replace") if (pristine / doc).is_file() else ""
    after = (work / doc).read_text(errors="replace") if (work / doc).is_file() else ""

    def mentions(f: dict[str, Any]) -> bool:
        listed = [*f.get("names", []), f.get("detail", "")]
        return any(bare(n) == bare(name) or names_it(str(n), name) for n in listed)

    flagged = [f for f in findings if mentions(f) and not f.get("accepted")]
    in_doc = [f for f in flagged if f.get("doc") in (doc, f"code:{doc}")]
    person_doc = git(clone, "show", f"{case['fix']}:{doc}")
    person_lines = added_lines(git(clone, "show", f"{case['fix']}^:{doc}"), person_doc, name)
    ours = added_lines(before, after, name)
    person_at = first_line(person_doc, name)
    ours_at = next((i for i, line in enumerate(after.split("\n")) if line in ours), None)
    person_heading = heading_of(person_doc.split("\n"), person_at) if person_at is not None else ""
    our_heading = heading_of(after.split("\n"), ours_at) if ours_at is not None else ""
    return {
        "name": name,
        "doc": doc,
        "change": case["change"],
        "fix": case["fix"],
        "flagged_in_doc": bool(in_doc),
        "flagged_anywhere": bool(flagged),
        "findings": [
            f"{f.get('kind')} {f.get('doc') or ''}:{f.get('first', '')} {f.get('names')}"
            for f in flagged
        ][:5],
        "fixed_in_doc": bool(ours),
        "same_section": bool(ours) and our_heading == person_heading,
        "person_heading": person_heading,
        "our_heading": our_heading,
        "person_lines": person_lines[:3],
        "our_lines": ours[:3],
    }


def set_write_model(config: Path, model: str, ollama: str | None = None) -> None:
    """Route the writing (fixes, new sections) to another model, on an Ollama server when
    `ollama` is its address; the rest stays as init chose."""
    import yaml

    data = yaml.safe_load(config.read_text())
    route = data["llm"]["route"]["write"]
    route["model"] = model
    if ollama:
        data["llm"]["providers"]["bench-local"] = {
            "type": "ollama",
            "base_url": ollama,
            "threads": 48,
        }
        route.update({"provider": "bench-local", "max_tokens": 4096, "max_input_tokens": 24000})
    config.write_text(yaml.safe_dump(data, sort_keys=False, width=1000))


def replay(
    repo: str,
    change: str,
    cases: list[dict[str, Any]],
    clone: Path,
    log: io.TextIOBase,
    write_model: str | None = None,
    ollama: str | None = None,
) -> list[dict[str, Any]]:
    base = CACHE / "replays" / f"{repo}-{change[:12]}"
    pristine, work = base / "before", base / "work"
    tree_at(clone, change, pristine)
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(pristine, work, symlinks=True)
    # The answers of earlier replays of this case are reused, so a replay is repeatable
    # (init's proposal, like any AI answer, differs a little between asks).
    cache = base / "cache"
    if cache.is_dir():
        shutil.copytree(cache, work / ".docnevis" / "cache")
    started = time.monotonic()
    init_rc, init_out = docnevis("init", str(work), "--yes", "--no-workflow", "--no-local", log=log)
    if write_model and (work / ".docnevis.yml").is_file():
        set_write_model(work / ".docnevis.yml", write_model, ollama)
    # init marks sections in the docs: compare against the docs as init left them for the
    # check, and against the person's original text for what DocNevis wrote.
    report = base / "findings.json"
    report.unlink(missing_ok=True)
    check_rc, check_out = docnevis("check", str(work), "--scratch", "--json", str(report), log=log)
    findings = json.loads(report.read_text())["findings"] if report.is_file() else []
    rc, out = docnevis("run", str(work), "--mode", "write", "--scratch", log=log)
    if (work / ".docnevis" / "cache").is_dir():
        shutil.rmtree(cache, ignore_errors=True)
        shutil.copytree(work / ".docnevis" / "cache", cache)
    m = re.search(r"\$([0-9.]+), (\d+)s\.", out)
    results = [score(c, clone, work, pristine, findings) for c in cases]
    kinds: list[str] = []
    config = work / ".docnevis.yml"
    if config.is_file():
        import yaml

        kinds = list((yaml.safe_load(config.read_text()) or {}).get("fact_types", {}))
    # A step that ended with an error (a usage limit, a crash) makes the case a failed run,
    # not a miss: nothing was measured.
    failed = next(
        (
            f"{step}: {_error_line(text)}"
            for step, code, text in (
                ("init", init_rc, init_out),
                ("check", check_rc if check_rc not in (0, 1) else 0, check_out),
                ("run", rc if rc not in (0, 1) else 0, out),
            )
            if code != 0 or re.search(r"(?m)^error:", text)
        ),
        "",
    )
    for r in results:
        r.update(
            {
                "failed": failed,
                "repo": repo,
                "kinds": kinds,
                "run_rc": rc,
                "minutes": round((time.monotonic() - started) / 60, 1),
                "write_cost_usd": float(m.group(1)) if m else None,
            }
        )
    return results


def _error_line(text: str) -> str:
    return next(
        (line.strip() for line in text.splitlines() if line.startswith("error:")), "exit code"
    )


def markdown(results: list[dict[str, Any]]) -> str:
    lines = [
        "| repo | name | doc | flagged in that doc | fixed there | same section | minutes |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    yes = {True: "yes", False: "no"}
    failed = [r for r in results if r.get("failed")]
    results = [r for r in results if not r.get("failed")]
    for r in failed:
        lines.append(
            f"| {r['repo']} | `{r['name']}` | {r['doc']} | failed: {r['failed'][:60]} | | | |"
        )
    for r in results:
        flagged = yes[r["flagged_in_doc"]] + (
            "" if r["flagged_in_doc"] or not r["flagged_anywhere"] else " (elsewhere)"
        )
        lines.append(
            f"| {r['repo']} | `{r['name']}` | {r['doc']} | {flagged} | {yes[r['fixed_in_doc']]} | "
            f"{yes[r['same_section']]} | {r['minutes']} |"
        )
    count = {
        k: sum(r[k] for r in results)
        for k in ("flagged_in_doc", "flagged_anywhere", "fixed_in_doc", "same_section")
    }
    lines += [
        "",
        f"Flagged in the doc the person fixed: {count['flagged_in_doc']} of {len(results)}; "
        f"anywhere: {count['flagged_anywhere']}; fixed there: {count['fixed_in_doc']}; "
        f"same section: {count['same_section']}."
        + (f" {len(failed)} case(s) failed to run (not counted)." if failed else ""),
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", action="append")
    parser.add_argument("--case", action="append", help="only cases of this name")
    parser.add_argument("--clones", type=Path, default=CACHE / "clones")
    parser.add_argument("--write-model", help="the model that writes the fixes (default: init's)")
    parser.add_argument("--ollama", metavar="URL", help="the write model is on this Ollama server")
    args = parser.parse_args()
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for path in sorted((BENCH / "cases").glob("*.json")):
        data = json.loads(path.read_text())
        if args.repo and data["repo"] not in args.repo:
            continue
        for case in data["cases"]:
            if case.get("skip") or (args.case and case["name"] not in args.case):
                continue
            groups.setdefault((data["repo"], case["change"]), []).append(case)
    out_dir = BENCH / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = date.today().isoformat() + (f"-{args.write_model}" if args.write_model else "")
    results: list[dict[str, Any]] = []
    with (out_dir / f"replay-{stamp}.log").open("a") as log:
        for (repo, change), cases in groups.items():
            print(f"{repo} {change[:10]}: {', '.join(c['name'] for c in cases)}", flush=True)
            clone = args.clones.expanduser() / repo
            results += replay(repo, change, cases, clone, log, args.write_model, args.ollama)
            (out_dir / f"replay-{stamp}.json").write_text(json.dumps(results, indent=2) + "\n")
            done = [
                (r["name"], r["flagged_in_doc"], r["fixed_in_doc"]) for r in results[-len(cases) :]
            ]
            print(f"  -> {done}", flush=True)
    print(markdown(results))
    sys.exit(0)


if __name__ == "__main__":
    main()
