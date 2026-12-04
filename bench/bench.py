"""The DocNevis bench: how well reading works on real repositories.

For each repository (bench/repos.yml, each at a fixed commit) it reads the code several times
with no answer cache and no stored readings, and compares what it found with the labels
(bench/labels/<name>.json: the items the code really defines, per kind):

- precision and recall per kind (by item name),
- exact values: the share of label values (fields read exactly from the code, such as a
  default) that were found as written,
- stability: whether the runs found the same items, and the same values for them,
- AI calls, tokens, cost and time per run.

Usage (from the repository root):

    uv run python bench/bench.py run --mode ai --runs 2 [--repo sample-c] [--model ...]
    uv run python bench/bench.py label sample-c      # draft labels from the recipes

Modes: `recipes` reads as DocNevis normally does (recipes where they apply, AI for the rest
and for the values recipes leave empty); `ai` turns recipes off, so the AI reads everything.
`--source NAME=PATH` uses a local clone instead of cloning with `gh`. An Anthropic route needs
ANTHROPIC_API_KEY in the environment.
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
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from docnevis.config import Config, LLMConfig, ProviderConfig, RouteConfig, load_config
from docnevis.init import scan_settings
from docnevis.llm.base import LLMError
from docnevis.llm.router import Router
from docnevis.read.facts import Fact, FactSet, identity
from docnevis.read.paths import normalize_paths
from docnevis.read.recipes import RECIPES_FILE, RecipeBook, apply_recipes
from docnevis.read.run import read_repo
from docnevis.repo import Inventory

BENCH = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("DOCNEVIS_BENCH_CACHE", Path.home() / ".cache" / "docnevis-bench"))


def repos() -> list[dict[str, Any]]:
    data = yaml.safe_load((BENCH / "repos.yml").read_text(encoding="utf-8"))
    return list(data["repos"])


def tree(spec: dict[str, Any], source: Path | None) -> Path:
    """The repository's files at its commit, with the bench's config and recipes when it
    has its own. Kept in the cache (read-only use; the bench never writes into it)."""
    target = CACHE / "trees" / f"{spec['name']}-{spec['commit'][:12]}"
    if target.is_dir():
        return target
    clone = source or CACHE / "clones" / spec["name"]
    if source is None and not clone.is_dir():
        clone.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["gh", "repo", "clone", spec["github"], str(clone), "--", "-q"], check=True)
    have = subprocess.run(
        ["git", "-C", str(clone), "cat-file", "-e", f"{spec['commit']}^{{commit}}"],
        capture_output=True,
    )
    if have.returncode != 0:
        # A clone made earlier lacks a newer pin (the samples' bench-2026-11-13 snapshots).
        subprocess.run(["git", "-C", str(clone), "fetch", "-q", "--tags", "origin"], check=True)
    archive = subprocess.run(
        ["git", "-C", str(clone), "archive", spec["commit"]], capture_output=True, check=True
    ).stdout
    partial = target.with_name(target.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(partial, filter="data")
    if spec.get("config"):
        shutil.copy(BENCH / spec["config"], partial / ".docnevis.yml")
    if spec.get("recipes"):
        (partial / RECIPES_FILE).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(BENCH / spec["recipes"], partial / RECIPES_FILE)
    partial.rename(target)
    return target


def bench_config(
    root: Path, model: str, mode: str, base_url: str | None = None, threads: int | None = None
) -> Config:
    """The repository's config, read through one route (the model under test): the Anthropic
    API, or an Ollama server at `base_url`."""
    config = load_config(root / ".docnevis.yml", environ={})
    if base_url:
        provider = ProviderConfig(type="ollama", base_url=base_url, threads=threads)
        route = RouteConfig(provider="bench", model=model, max_tokens=4096, max_input_tokens=24000)
    else:
        provider = ProviderConfig(type="anthropic")
        route = RouteConfig(provider="bench", model=model, max_tokens=8192)
    llm = LLMConfig(
        providers={"bench": provider},
        route={"read": route, "rules": route, "write": route},
    )
    llm.budget.max_usd_per_run = 25.0
    config = config.model_copy(update={"llm": llm})
    config.recipes.enabled = mode == "recipes"
    config.recipes.verify_changed = False
    return config


@dataclass
class Run:
    facts: dict[str, dict[str, dict[str, str]]]  # kind -> name -> fields
    calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    seconds: float
    rejected: int
    retries: int


def read_once(root: Path, config: Config) -> Run:
    router = Router(config.llm, root, use_cache=False)
    started = time.monotonic()
    result = read_repo(router, config, Inventory.scan(root, scan_settings(config)))
    seconds = time.monotonic() - started
    spent = router.budget.spent
    return Run(
        facts=_as_dict(result.current),
        calls=router.log.calls,
        input_tokens=spent.input_tokens,
        output_tokens=spent.output_tokens,
        cost_usd=spent.cost_usd,
        seconds=round(seconds, 1),
        rejected=len(result.report.rejected),
        retries=router.log.retries,
    )


def _as_dict(facts: FactSet) -> dict[str, dict[str, dict[str, str]]]:
    return {
        kind: {
            f.name: {k: str(v) for k, v in f.fields.items() if k != "name"}
            for f in facts.of_type(kind)
        }
        for kind in facts.types()
    }


def _norm(value: str) -> str:
    return " ".join(str(value).split())


@dataclass
class KindScore:
    labelled: int
    found: int
    right: int
    missed: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)
    values: int = 0  # label values checked
    values_right: int = 0
    wrong_values: list[str] = field(default_factory=list)

    @property
    def precision(self) -> float:
        return self.right / self.found if self.found else 1.0

    @property
    def recall(self) -> float:
        return self.right / self.labelled if self.labelled else 1.0


def score(
    labels: dict[str, Any], found: dict[str, dict[str, dict[str, str]]]
) -> dict[str, KindScore]:
    out: dict[str, KindScore] = {}
    for kind, spec in labels["kinds"].items():
        items: dict[str, dict[str, str]] = spec["items"]
        want = {identity(n): n for n in items}
        got = {identity(n): (n, f) for n, f in found.get(kind, {}).items()}
        s = KindScore(len(want), len(got), len(set(want) & set(got)))
        s.missed = sorted(want[k] for k in set(want) - set(got))
        s.extra = sorted(got[k][0] for k in set(got) - set(want))
        for key, name in want.items():
            if key not in got:
                continue
            for fld, value in items[name].items():
                s.values += 1
                have = got[key][1].get(fld, "")
                if _norm(have) == _norm(value):
                    s.values_right += 1
                else:
                    s.wrong_values.append(f"{name}.{fld}: {have!r} (label {value!r})")
        out[kind] = s
    return out


def stability(runs: list[Run], labels: dict[str, Any]) -> dict[str, Any]:
    """Whether every run found the same items; the share of items (found by all runs) whose
    every value was the same in all runs; and the same for the values the labels hold
    exactly (descriptions are free text and may be worded differently each time)."""
    kinds = sorted({k for r in runs for k in r.facts})
    same_items = all(
        {identity(n) for n in r.facts.get(k, {})} == {identity(n) for n in runs[0].facts.get(k, {})}
        for r in runs
        for k in kinds
    )
    common = total = 0
    differing: list[str] = []
    for k in kinds:
        maps = [{identity(n): f for n, f in r.facts.get(k, {}).items()} for r in runs]
        shared = set.intersection(*(set(m) for m in maps)) if maps else set()
        for key in sorted(shared):
            total += 1
            if all(maps[0][key] == m[key] for m in maps[1:]):
                common += 1
            else:
                differing.append(f"{k}/{key}")
    exact = same_exact = 0
    for k, spec in labels["kinds"].items():
        maps = [{identity(n): f for n, f in r.facts.get(k, {}).items()} for r in runs]
        for name, values in spec["items"].items():
            key = identity(name)
            if not all(key in m for m in maps):
                continue
            for fld in values:
                exact += 1
                same_exact += all(
                    _norm(m[key].get(fld, "")) == _norm(maps[0][key].get(fld, "")) for m in maps
                )
    return {
        "same_items": same_items,
        "same_exact_values": round(same_exact / exact, 3) if exact else 1.0,
        "same_values": round(common / total, 3) if total else 1.0,
        "items_with_other_values": differing[:20],
    }


def run(args: argparse.Namespace) -> None:
    sources = dict(s.split("=", 1) for s in args.source or [])
    chosen = [r for r in repos() if not args.repo or r["name"] in args.repo]
    report: dict[str, Any] = {
        "date": date.today().isoformat(),
        "mode": args.mode,
        "model": args.model,
        "runs": args.runs,
        "repos": {},
    }
    for spec in chosen:
        root = tree(
            spec, Path(sources[spec["name"]]).expanduser() if spec["name"] in sources else None
        )
        labels = json.loads((BENCH / "labels" / f"{spec['name']}.json").read_text())
        config = bench_config(root, args.model, args.mode, args.ollama, args.threads)
        results = []
        try:
            for i in range(args.runs):
                print(
                    f"{spec['name']}: run {i + 1} of {args.runs} ({args.mode}, {args.model})",
                    flush=True,
                )
                results.append(read_once(root, config))
        except LLMError as e:
            # A model that cannot finish a reading scores nothing here; the other repositories
            # are still read.
            print(f"{spec['name']}: failed: {e}", flush=True)
            report["repos"][spec["name"]] = {"commit": spec["commit"], "failed": str(e)}
            continue
        scores = [score(labels, r.facts) for r in results]
        report["repos"][spec["name"]] = {
            "commit": spec["commit"],
            "runs": [
                {
                    **{k: v for k, v in asdict(r).items() if k != "facts"},
                    "kinds": {
                        k: {**asdict(s), "precision": s.precision, "recall": s.recall}
                        for k, s in sc.items()
                    },
                }
                for r, sc in zip(results, scores, strict=True)
            ],
            "stability": stability(results, labels) if len(results) > 1 else None,
        }
    out = BENCH / "results" / f"{report['date']}-{args.mode}-{args.model}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(markdown(report))
    print(f"\nSaved {out.relative_to(BENCH.parent)}")


def done(report: dict[str, Any]) -> dict[str, Any]:
    """The repositories that were read (a failed one has no runs)."""
    return {n: r for n, r in report["repos"].items() if "failed" not in r}


def failed(report: dict[str, Any]) -> dict[str, Any]:
    return {n: r for n, r in report["repos"].items() if "failed" in r}


def markdown(report: dict[str, Any]) -> str:
    lines = [
        f"## Bench {report['date']}: {report['mode']}, {report['model']}, {report['runs']} run(s)",
        "",
        "| repo | kind | items | precision | recall | exact values | stable |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    notes = [f"- {name}: failed: {rep['failed']}" for name, rep in failed(report).items()]
    for name, rep in done(report).items():
        first = rep["runs"][0]
        stable = rep["stability"]
        for kind, s in first["kinds"].items():
            precision = min(r["kinds"][kind]["precision"] for r in rep["runs"])
            recall = min(r["kinds"][kind]["recall"] for r in rep["runs"])
            values = f"{s['values_right']}/{s['values']}" if s["values"] else "-"
            same = "-" if stable is None else ("yes" if stable["same_items"] else "no")
            cells = [name, kind, s["labelled"], f"{precision:.2f}", f"{recall:.2f}", values, same]
            lines.append("| " + " | ".join(str(c) for c in cells) + " |")
            for r in rep["runs"]:
                k = r["kinds"][kind]
                if k["missed"] or k["extra"]:
                    notes.append(f"- {name}/{kind}: missed {k['missed']}, extra {k['extra']}")
                notes += [f"- {name}/{kind}: {w}" for w in k["wrong_values"][:5]]
    lines += [
        "",
        "| repo | calls | input tokens | output tokens | cost | time | exact values the same "
        "| all values the same |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, rep in done(report).items():
        runs = rep["runs"]
        avg = {
            k: sum(r[k] for r in runs) / len(runs)
            for k in ("calls", "input_tokens", "output_tokens", "cost_usd", "seconds")
        }
        st = rep["stability"]
        exact = "-" if st is None else f"{st['same_exact_values']:.0%}"
        same = "-" if st is None else f"{st['same_values']:.0%}"
        cells = [
            name,
            f"{avg['calls']:.0f}",
            f"{avg['input_tokens']:,.0f}",
            f"{avg['output_tokens']:,.0f}",
            f"${avg['cost_usd']:.4f}",
            f"{avg['seconds']:.0f}s",
            exact,
            same,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if notes:
        lines += ["", "Differences from the labels:", *dict.fromkeys(notes)]
    return "\n".join(lines)


def label(args: argparse.Namespace) -> None:
    """Draft labels from the repository's recipes (exact rules checked against the code when
    they were learned): every item they find, with the values they capture exactly. Check
    the draft against the code before using it."""
    sources = dict(s.split("=", 1) for s in args.source or [])
    spec = next(r for r in repos() if r["name"] == args.name)
    root = tree(spec, Path(sources[spec["name"]]).expanduser() if spec["name"] in sources else None)
    config = load_config(root / ".docnevis.yml", environ={})
    book = RecipeBook.load(root)
    inv = Inventory.scan(root, scan_settings(config))
    kinds: dict[str, Any] = {}
    every = FactSet()
    for kind, ft in config.fact_types.items():
        for path in inv.matching(ft.look_in):
            covering = book.covering(kind, path)
            for fact in (
                apply_recipes(covering, path, inv.read(path), ["name", *ft.fields])
                if covering
                else []
            ):
                every.add(fact)
    # Paths written relative to a file become repository paths, as when DocNevis reads.
    normalize_paths(every, set(inv.files))
    for kind in config.fact_types:
        found: dict[str, Fact] = {}
        for fact in every.of_type(kind):
            found.setdefault(identity(fact.name), fact)
        exact = sorted({g for r in book.for_type(kind) for g in r.compiled().groupindex} - {"name"})
        kinds[kind] = {
            "exact_fields": exact,
            "items": {
                f.name: {k: str(f.fields[k]) for k in exact if f.fields.get(k) not in (None, "")}
                for f in sorted(found.values(), key=lambda f: f.name.lower())
            },
        }
    data = {
        "repo": spec["name"],
        "commit": spec["commit"],
        "made": f"drafted from the recipes on {date.today().isoformat()}; check against the code",
        "kinds": kinds,
    }
    out = BENCH / "labels" / f"{spec['name']}.json"
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    counts = ", ".join(f"{k} {len(v['items'])}" for k, v in kinds.items())
    print(f"Wrote {out.relative_to(BENCH.parent)}: {counts}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="read the repositories and score the readings")
    r.add_argument("--repo", action="append", help="only this repository (repeatable)")
    r.add_argument("--mode", choices=["ai", "recipes"], default="ai")
    r.add_argument("--model", default="claude-haiku-5-5")
    r.add_argument("--ollama", metavar="URL", help="read with a model on this Ollama server")
    r.add_argument("--threads", type=int, help="CPU threads for the Ollama server")
    r.add_argument("--runs", type=int, default=2)
    r.add_argument("--source", action="append", help="NAME=PATH of a local clone")
    lb = sub.add_parser("label", help="draft a repository's labels from its recipes")
    lb.add_argument("name")
    lb.add_argument("--source", action="append", help="NAME=PATH of a local clone")
    args = parser.parse_args()
    (run if args.command == "run" else label)(args)


if __name__ == "__main__":
    main()
