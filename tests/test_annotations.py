"""GitHub annotations: each open finding on its line in the pull request."""

from __future__ import annotations

from pathlib import Path

import yaml

from docnevis.annotations import (
    SHOWN_PER_LEVEL,
    Annotation,
    commands,
    finding_annotations,
)
from docnevis.impact import Finding
from docnevis.read.facts import Evidence, Fact, FactSet

ROOT = Path(__file__).resolve().parents[1]


def test_the_workflow_command_and_its_escaping() -> None:
    note = Annotation(
        "error", "DocNevis: Not in the code", "50% done,\nnext: x", "docs/a, b.md", 3, 5
    )
    assert note.command() == (
        "::error file=docs/a%2C b.md,line=3,endLine=5,title=DocNevis%3A Not in the code"
        "::50%25 done,%0Anext: x"
    )
    assert Annotation("notice", "t", "m").command() == "::notice title=t::m"


def _facts() -> FactSet:
    facts = FactSet()
    facts.add(Fact("crd", "Gizmo", {"name": "Gizmo"}, [Evidence("api/gizmo.go", 7, "type Gizmo")]))
    return facts


def test_findings_become_annotations_on_their_lines() -> None:
    findings = [
        Finding("unknown", "crd", ["Doohickey"], "docs/c.md", 12, 12, "table"),
        Finding("incomplete", "crd", ["Gizmo"], "docs/c.md", 3, 5, "prose", listed=["A", "B", "C"]),
        Finding("undocumented", "crd", ["Gizmo"]),
        Finding("unknown", "crd", ["Old"], "docs/c.md", 20, 20, "prose", accepted="reviewed"),
        Finding("ai_docs", "", ["AGENTS.md"], detail="AGENTS.md"),
    ]
    found = finding_annotations(findings, _facts(), lambda path: "repo/" + path)
    assert [(a.level, a.file, a.line, a.end_line) for a in found] == [
        ("error", "repo/docs/c.md", 12, 12),
        ("warning", "repo/docs/c.md", 3, 5),  # a list in prose may leave items out on purpose
        ("error", "repo/api/gizmo.go", 7, 0),  # not documented: on its definition
        ("error", "", 0, 0),  # no line to point at: on the check
    ]
    assert "Doohickey" in found[0].message and "`" not in found[0].message
    assert found[2].message == "No mapped doc mentions crd Gizmo."


def test_errors_first_and_no_more_than_github_shows() -> None:
    many = [Annotation("warning", "w", f"w{n}", "a.md", n) for n in range(1, 13)]
    many += [Annotation("error", "e", f"e{n}", "a.md", n) for n in range(1, 15)]
    lines = commands(many)
    assert sum(line.startswith("::error") for line in lines) == SHOWN_PER_LEVEL
    assert sum(line.startswith("::warning") for line in lines) == SHOWN_PER_LEVEL
    assert lines[0].startswith("::error") and lines[-1].startswith("::notice")
    assert "6 more findings are listed" in lines[-1]
    assert commands([]) == []


def test_the_action_asks_for_annotations() -> None:
    action = yaml.safe_load((ROOT / "action.yml").read_text())
    run = next(s for s in action["runs"]["steps"] if s.get("id") == "run")
    assert "--annotations" in run["run"]
    # And adds no annotations of its own (setup-uv's cache warned on every pull request).
    uv = next(s for s in action["runs"]["steps"] if "setup-uv" in str(s.get("uses", "")))
    assert uv["with"]["enable-cache"] is False
