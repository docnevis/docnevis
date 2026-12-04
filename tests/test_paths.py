"""File paths in fact fields are written repo-relative."""

from __future__ import annotations

import pytest

from docnevis.read.facts import Evidence, Fact, FactSet
from docnevis.read.paths import normalize_paths, resolve

FILES = {
    "src/index.js",
    "src/task.js",
    "src/storage.js",
    "src/lib/index.js",
    "include/kvstore.h",
    "src/kvstore.c",
}


@pytest.mark.parametrize(
    ("value", "defined_in", "expected"),
    [
        ("./task.js", "src/index.js", "src/task.js"),  # a re-export's specifier
        ("'./task.js'", "src/index.js", "src/task.js"),  # quoted
        ("./task", "src/index.js", "src/task.js"),  # extension left out
        ("./lib", "src/index.js", "src/lib/index.js"),  # a folder's index file
        ("../include/kvstore.h", "src/kvstore.c", "include/kvstore.h"),
        ("storage.js", "src/index.js", "src/storage.js"),  # a file next to it
        ("src/storage.js", "src/index.js", None),  # already from the root
        ("node:util", "src/index.js", None),  # a package
        ("./missing.js", "src/index.js", None),  # not a file of the repo
        ("../../outside.js", "src/index.js", None),
        (".models", "src/ledger/cli.py", None),  # a Python module, not a path
        ("constant", "src/index.js", None),  # a plain word
        ("two words.js", "src/index.js", None),
    ],
)
def test_resolve(value: str, defined_in: str, expected: str | None) -> None:
    assert resolve(value, defined_in, FILES) == expected


def test_normalize_paths_in_fact_fields() -> None:
    facts = FactSet()
    facts.add(
        Fact(
            "export",
            "Task",
            {"name": "Task", "source_module": "./task.js", "kind": "class"},
            [Evidence("src/index.js", 3, "export { Task } from './task.js';")],
        )
    )
    facts.add(
        Fact(
            "export",
            "LIMIT",
            {"name": "LIMIT", "source_module": "src/storage.js"},
            [Evidence("src/storage.js", 1, "export const LIMIT = 5;")],
        )
    )
    assert normalize_paths(facts, FILES) == 1
    modules = {f.name: f.fields["source_module"] for f in facts.facts.values()}
    assert modules == {"Task": "src/task.js", "LIMIT": "src/storage.js"}
    assert facts.facts[("export", "task")].fields["kind"] == "class"
