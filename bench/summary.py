"""One table comparing models from the bench results (bench/results/*-ai-*.json).

    uv run python bench/summary.py [--mode ai]

Per model, over all repositories and runs: precision and recall of the items found (all
kinds together), the share of labelled values found exactly, how often the runs found the
same items, the share of exact values that were the same in every run, and the cost and
time of reading all repositories once. Repositories a model could not read are named and left
out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

BENCH = Path(__file__).resolve().parent


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    right = found = labelled = values = values_right = 0
    cost = seconds = 0.0
    same_items: list[bool] = []
    same_exact: list[float] = []
    failed = [name for name, rep in report["repos"].items() if "failed" in rep]
    for rep in report["repos"].values():
        if "failed" in rep:
            continue  # the model could not finish this reading
        runs = rep["runs"]
        for run in runs:
            for kind in run["kinds"].values():
                right += kind["right"]
                found += kind["found"]
                labelled += kind["labelled"]
                values += kind["values"]
                values_right += kind["values_right"]
            cost += run["cost_usd"] / len(runs)
            seconds += run["seconds"] / len(runs)
        if rep.get("stability"):
            same_items.append(rep["stability"]["same_items"])
            same_exact.append(rep["stability"]["same_exact_values"])
    return {
        "model": report["model"] + (f" (failed: {', '.join(failed)})" if failed else ""),
        "runs": report["runs"],
        "repos": len(report["repos"]),
        "precision": right / found if found else 1.0,
        "recall": right / labelled if labelled else 1.0,
        "exact": values_right / values if values else 1.0,
        "same_items": f"{sum(same_items)} of {len(same_items)}" if same_items else "-",
        "same_exact": sum(same_exact) / len(same_exact) if same_exact else None,
        "cost": cost,
        "seconds": seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mode", default="ai")
    args = parser.parse_args()
    latest: dict[str, dict[str, Any]] = {}
    for path in sorted((BENCH / "results").glob(f"*-{args.mode}-*.json")):
        report = json.loads(path.read_text())
        if len(report["repos"]) > len(latest.get(report["model"], {}).get("repos", {})) or (
            len(report["repos"]) == len(latest.get(report["model"], {}).get("repos", {}))
        ):
            latest[report["model"]] = report
    rows = sorted((summarize(r) for r in latest.values()), key=lambda s: s["cost"])
    print(
        "| model | runs | precision | recall | exact values | same items | exact values the "
        "same | cost per reading | time per reading |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for s in rows:
        same = "-" if s["same_exact"] is None else f"{s['same_exact']:.0%}"
        print(
            f"| {s['model']} | {s['runs']} | {s['precision']:.2f} | {s['recall']:.2f} | "
            f"{s['exact']:.0%} | {s['same_items']} | {same} | ${s['cost']:.2f} | "
            f"{s['seconds'] / 60:.1f} min |"
        )


if __name__ == "__main__":
    main()
