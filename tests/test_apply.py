"""One run that does everything: AI edits, new sections, rebuilt sections, decisions, state."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from docnevis import cli, pipeline
from docnevis.config import Config, FactType, ManagedRegion, Mapping, default_llm, dump_config
from docnevis.deliver import PullRequest
from docnevis.impact import analyze
from docnevis.llm.base import Request
from docnevis.llm.router import Router
from docnevis.read.claims import ClaimSet, exact_mentions
from docnevis.read.facts import Evidence, Fact, FactSet
from docnevis.write.apply import Changes, glance_markdown, plan_changes, summary_markdown
from tests.conftest import FakeProvider, factory_for

DOC = """\
# Controllers

<!-- docnevis:begin id=tree -->
- `WidgetReconciler`
- `GadgetReconciler`
- `GizmoReconciler`
<!-- docnevis:end -->

The `WidgetReconciler`, `GadgetReconciler` and `GizmoReconciler` share a client.

For example, `WidgetReconciler`, `GadgetReconciler` and `GizmoReconciler` use finalizers.

### WidgetReconciler

The `WidgetReconciler` manages widgets.

### GadgetReconciler

The `GadgetReconciler` manages gadgets.

### GizmoReconciler

The `GizmoReconciler` manages gizmos.
"""
NAMES = ("WidgetReconciler", "GadgetReconciler", "GizmoReconciler", "SprocketReconciler")
CONFIG = Config(
    llm=default_llm(),
    fact_types={"ctrl": FactType(describe="reconcilers", fields=["name"], look_in=["ctrl/*.go"])},
    mappings=[
        Mapping(
            docs="docs/c.md",
            facts=["ctrl"],
            managed=[ManagedRegion(id="tree", template="list", item="`{{ name }}`")],
        )
    ],
)
CODE = {f"ctrl/{n.lower()}.go": f"package ctrl\n\ntype {n} struct {{}}\n" for n in NAMES}


def _facts() -> FactSet:
    facts = FactSet()
    for n in NAMES:
        facts.add(
            Fact(
                "ctrl",
                n,
                {"name": n},
                [Evidence(f"ctrl/{n.lower()}.go", 3, f"type {n} struct {{}}")],
            )
        )
    return facts


def _writer(request: Request) -> dict[str, Any]:
    props = (request.json_schema or {}).get("properties", {})
    content = request.messages[0].content
    if "mentions" in props:
        return {"mentions": []}
    if "heading" in props:  # a new section
        return {
            "decision": "add",
            "reason": "one section per reconciler",
            "heading": "### SprocketReconciler",
            "body": "The `SprocketReconciler` manages sprockets.",
        }
    if "(flagged lines 11-11)" in content:  # the "For example" sentence
        return {"decision": "no_change", "reason": "only an example", "edits": [], "covers": []}
    old = "`GadgetReconciler` and `GizmoReconciler` share"
    return {
        "decision": "edit",
        "reason": "adds the new reconciler",
        "edits": [
            {
                "old": old,
                "new": "`GadgetReconciler`, `GizmoReconciler` and `SprocketReconciler` share",
            }
        ],
        "covers": ["SprocketReconciler"],
    }


def _findings() -> list[Any]:
    from docnevis.impact import add_managed
    from docnevis.managed import update_doc

    claims = ClaimSet()
    for c in exact_mentions("docs/c.md", "ctrl", DOC, _facts().of_type("ctrl")):
        claims.add(c)
    findings = analyze(CONFIG, _facts(), claims, {"docs/c.md": DOC.splitlines()})
    update = update_doc(
        "docs/c.md", DOC, CONFIG.mappings[0], _facts(), {"ctrl": ["name"]}, Path("/x")
    )
    return add_managed(findings, [update])


def test_plan_changes_combines_everything(tmp_path: Path) -> None:
    findings = _findings()
    kinds = sorted(f.kind for f in findings)
    assert kinds.count("incomplete") == 3 and "missing_section" in kinds and "managed" in kinds
    provider = FakeProvider(is_local=False, data=_writer)
    router = Router(default_llm(), tmp_path, use_cache=False, factory=factory_for(provider))
    changes = plan_changes(
        router,
        CONFIG,
        findings,
        tmp_path,
        {"docs/c.md": DOC}.__getitem__,
        ["docs/c.md"],
        _facts(),
        CODE.__getitem__,
        tmp_path,
    )
    text = changes.files["docs/c.md"]
    assert "- `SprocketReconciler`\n<!-- docnevis:end -->" in text  # rebuilt section
    assert "`GizmoReconciler` and `SprocketReconciler` share a client" in text  # AI edit
    assert (
        "### SprocketReconciler\n\nThe `SprocketReconciler` manages sprockets." in text
    )  # new section
    assert "For example, `WidgetReconciler`, `GadgetReconciler` and `GizmoReconciler` use" in text
    decisions = json.loads(changes.files[".docnevis/decisions.json"])
    assert [d["reason"] for d in decisions["decisions"]] == ["only an example"]
    assert changes.doc_changes == ["docs/c.md"]
    assert changes.unresolved == []

    summary = summary_markdown(changes)
    assert "- `docs/c.md`, `tree`: adds `SprocketReconciler`" in summary
    assert "### Text fixed by AI" in summary and "Source: `ctrl/sprocketreconciler.go:3`" in summary
    assert "  ```diff" in summary and "  +" in summary  # the edit itself, under its reasons
    link = summary_markdown(changes, lambda path, line: f"https://x/{path}#L{line}")
    assert "[`ctrl/sprocketreconciler.go:3`](https://x/ctrl/sprocketreconciler.go#L3)" in link
    glance = glance_markdown(changes, ["AGENTS.md"], [])
    assert "**From the code, no AI:** 1 generated section (adding `SprocketReconciler`)" in glance
    assert "**Written by AI, read these:** 1 place in the text and 1 new section" in glance
    assert '**Decisions:** 1 "no change needed" answer; merging records them' in glance
    assert "**Docs for AI agents:** 1 file updated." in glance
    assert "**Still needs a person:** nothing." in glance
    assert "### New sections written by AI" in summary and "SprocketReconciler" in summary
    assert "only an example" in summary


def test_plan_changes_without_ai_only_rebuilds_sections(tmp_path: Path) -> None:
    provider = FakeProvider(is_local=False, data=_writer)
    router = Router(default_llm(), tmp_path, use_cache=False, factory=factory_for(provider))
    changes = plan_changes(
        router,
        CONFIG,
        _findings(),
        tmp_path,
        {"docs/c.md": DOC}.__getitem__,
        ["docs/c.md"],
        _facts(),
        CODE.__getitem__,
        tmp_path,
        ai=False,
    )
    assert provider.requests == []
    assert "- `SprocketReconciler`" in changes.files["docs/c.md"]
    assert "### SprocketReconciler" not in changes.files["docs/c.md"]
    assert {f.kind for f in changes.unresolved} == {"incomplete", "missing_section"}


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    for path, text in CODE.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text)
    (root / "docs" / "c.md").write_text(DOC)
    (root / ".docnevis.yml").write_text(dump_config(CONFIG))

    def model(request: Request) -> dict[str, Any]:
        if "facts" in (request.json_schema or {}).get("properties", {}):
            found = []
            for line in request.messages[0].content.splitlines():
                if "| type " in line:
                    code = line.split("| ", 1)[1]
                    found.append(
                        {
                            "fields": {"name": code.split()[1]},
                            "line": int(line.split("|")[0]),
                            "quote": code,
                        }
                    )
            return {"facts": found}
        return _writer(request)

    provider = FakeProvider(is_local=False, data=model)
    monkeypatch.setattr(cli, "Router", lambda llm, r: Router(llm, r, factory=factory_for(provider)))
    monkeypatch.setattr(cli, "out", Console(width=200))
    monkeypatch.setattr(cli, "head_commit", lambda r: "e" * 40)
    monkeypatch.setattr(cli, "code_repo_id", lambda r: "github.com/org/code")
    monkeypatch.setattr(pipeline, "is_git_repo", lambda r: False)
    return root


def test_run_write_does_everything_and_then_check_passes(repo: Path) -> None:
    result = CliRunner().invoke(cli.app, ["run", str(repo), "--mode", "write", "--fail-on", "any"])
    assert result.exit_code == 0, result.output
    text = (repo / "docs" / "c.md").read_text()
    assert "### SprocketReconciler" in text and "and `SprocketReconciler` share" in text
    assert (repo / ".docnevis" / "decisions.json").exists()
    assert json.loads((repo / ".docnevis" / "state.json").read_text())["sources"]
    result = CliRunner().invoke(cli.app, ["check", str(repo), "--scratch", "--fail-on", "any"])
    assert result.exit_code == 0, result.output


def test_a_write_run_stores_the_reading_of_the_docs_it_wrote(repo: Path) -> None:
    import shutil

    result = CliRunner().invoke(cli.app, ["run", str(repo), "--mode", "write"])
    assert result.exit_code == 0, result.output
    provider = cli.Router(default_llm(), repo).provider("read").inner
    shutil.rmtree(repo / ".docnevis" / "cache")  # only the stored readings remain
    before = len(provider.requests)  # type: ignore[attr-defined]
    result = CliRunner().invoke(cli.app, ["check", str(repo), "--scratch"])
    assert result.exit_code == 0, result.output
    asked = provider.requests[before:]  # type: ignore[attr-defined]
    # The docs as the run wrote them were read then: no doc is read with AI again.
    assert not any("mentions" in (r.json_schema or {}).get("properties", {}) for r in asked)


def test_run_pr_puts_everything_in_one_pr(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_open(docs_root: Path, files: dict[str, str], **kwargs: Any) -> Any:
        calls.append({"files": files, **kwargs})
        return PullRequest("https://gh/pr/9", "b", True)

    monkeypatch.setattr(cli, "open_docs_pr", fake_open)
    result = CliRunner().invoke(cli.app, ["run", str(repo), "--mode", "pr"])
    assert result.exit_code == 0, result.output
    (call,) = calls
    assert set(call["files"]) == {
        "docs/c.md",
        ".docnevis/decisions.json",
        ".docnevis/state.json",
        ".docnevis/readings.json",
    }
    body = call["body"]
    assert "### Text fixed by AI" in body and "### New sections written by AI" in body
    assert "### Generated sections rebuilt from the code" in body
    # What kind of change each part is comes first; the check it answers is folded, without
    # the commands it already ran.
    assert body.index("**Written by AI, read these:**") < body.index("### Text fixed by AI")
    assert "<summary>The check this PR answers (" in body and "To update the docs" not in body
    lines = body.split("\n")
    # Every heading starts its own block, after a blank line.
    assert all(lines[i - 1] == "" for i, line in enumerate(lines) if line.startswith("### "))
    assert (repo / "docs" / "c.md").read_text() == DOC  # pr mode leaves the checkout alone


def test_run_no_ai_fixes_leaves_prose_to_people(repo: Path) -> None:
    result = CliRunner().invoke(
        cli.app, ["run", str(repo), "--mode", "write", "--no-ai-fixes", "--fail-on", "any"]
    )
    assert result.exit_code == 1  # prose and the missing section still need a person
    assert "still need a person" in result.output
    text = (repo / "docs" / "c.md").read_text()
    assert "- `SprocketReconciler`" in text and "### SprocketReconciler" not in text


def test_a_rebuilt_section_says_what_it_does_to_each_item() -> None:
    from docnevis.impact import Finding
    from docnevis.managed import DocUpdate, RegionChange
    from docnevis.write.apply import _region_lines

    update = DocUpdate("docs/c.md", "", "", changed=["cmds"])
    update.region_changes["cmds"] = RegionChange(added=["remove", "pending"], changed=["add"])
    changes = Changes(
        findings=[
            Finding("managed", "", ["cmds"], "docs/c.md", 3, 12, fixable=True),
            Finding("unknown", "cmd", ["rm"], "docs/c.md", 6, 6, fixable=True, renamed_to="remove"),
            Finding("unknown", "cmd", ["old"], "docs/c.md", 7, 7, fixable=True),
            Finding("unknown", "cmd", ["prose"], "docs/c.md", 20, 20),  # outside the section
        ]
    )
    assert _region_lines(changes, update, "cmds") == (
        "adds `pending`; renames `rm` to `remove`; updates `add`; removes `old`"
    )
    update.region_changes["cmds"] = RegionChange()
    assert _region_lines(Changes(), update, "cmds") == "layout only, no item changed"


def test_the_docs_pr_says_which_code_it_matches_with_links() -> None:
    new, old = "a" * 40, "b" * 40
    intro = cli._pr_intro("github.com/o/n", new, old)
    assert f"[`o/n` at `{new[:12]}`](https://github.com/o/n/commit/{new})" in intro
    assert f"(https://github.com/o/n/compare/{old}...{new})" in intro
    assert "checking all of the code" in cli._pr_intro("github.com/o/n", new, None)
    assert "](" not in cli._pr_intro("gitlab.com/o/n", new, old)  # links only on GitHub


def test_moved_paths_and_renamed_items_are_fixed_without_ai(tmp_path: Path) -> None:
    from docnevis.impact import Finding

    doc = (
        "# Guide\n\n"
        "See `tests/run.sh` for the tests.\n\n"
        "The `OldReconciler` and the `GizmoReconciler` share a client.\n\n"
        "Run `OldReconciler` (also called old) first.\n"
    )
    moved = Finding(
        "missing_path",
        "path",
        ["tests/run.sh"],
        "docs/c.md",
        3,
        3,
        "prose",
        detail="test/run.sh",
        fixable=True,
    )
    renamed = Finding(
        "unknown",
        "ctrl",
        ["OldReconciler"],
        "docs/c.md",
        5,
        5,
        "prose",
        renamed_to="SprocketReconciler",
        also=[7],
    )
    provider = FakeProvider(is_local=False, data=_writer)
    router = Router(default_llm(), tmp_path, use_cache=False, factory=factory_for(provider))
    changes = plan_changes(
        router,
        CONFIG,
        [moved, renamed],
        tmp_path,
        {"docs/c.md": doc}.__getitem__,
        ["docs/c.md"],
        _facts(),
        CODE.__getitem__,
        tmp_path,
        ai=False,
    )
    text = changes.files["docs/c.md"]
    assert "See `test/run.sh` for the tests." in text
    assert "The `SprocketReconciler` and the `GizmoReconciler`" in text
    assert "Run `SprocketReconciler` (also called old) first." in text
    assert text.count("\n") == doc.count("\n")  # every line stays where it was
    assert provider.requests == []
    summary = summary_markdown(changes)
    assert "### Paths updated (the files moved)" in summary
    assert "`tests/run.sh` is now `test/run.sh`" in summary
    assert "### Renamed items updated" in summary
    assert "`OldReconciler` is now `SprocketReconciler`" in summary


def test_a_list_completed_with_items_left_out_on_purpose_is_listed() -> None:
    # pipx: PIPX_OUTPUT added to the variables table, USE_EMOJI left out (the note covers it).
    from docnevis.impact import Finding
    from docnevis.write.prose import ProseEdit, ProseResult

    finding = Finding(
        "incomplete", "env", ["PIPX_OUTPUT", "USE_EMOJI"], "docs/env.rst", 22, 70, "table"
    )
    edit = ProseEdit(
        "docs/env.rst", finding, "applied", "The note covers USE_EMOJI.", "a", "b", ["PIPX_OUTPUT"]
    )
    changes = Changes(prose=ProseResult(edits=[edit], texts={"docs/env.rst": "b"}))
    glance = glance_markdown(changes, [], [])
    assert "**Decisions:** 1 list that leaves items out on purpose; merging records" in glance
    summary = summary_markdown(changes)
    assert "### Left out on purpose" in summary
    assert "- `docs/env.rst:22-70`: `USE_EMOJI`. The note covers USE_EMOJI." in summary


def test_a_decision_the_runs_own_edit_voids_is_neither_reviewed_nor_old(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DocNevis's PR #4 listed two "no change needed" answers as reviewed and, in the same
    # description, as "old decisions removed": another fix of that run had changed their text.
    from docnevis.impact import Finding
    from docnevis.write import apply
    from docnevis.write.prose import ProseEdit, ProseResult

    doc = "# Install\n\nRun `tool a` and `tool b` and `tool c`.\n"
    kept = Finding("incomplete", "cmd", ["d"], "docs/i.md", 3, 3, "prose", listed=["a", "b", "c"])
    fixed = Finding("unknown", "flag", ["tool b"], "docs/i.md", 3, 3, "prose")

    def fake_fix(router: Any, config: Any, findings: Any, texts: Any, *a: Any, **k: Any) -> Any:
        new = texts["docs/i.md"].replace(" and `tool b`", "")
        return ProseResult(
            edits=[
                ProseEdit("docs/i.md", kept, "no_change", reason="only examples"),
                ProseEdit("docs/i.md", fixed, "applied", old=" and `tool b`", new=""),
            ],
            texts={"docs/i.md": new},
        )

    monkeypatch.setattr(apply, "fix_prose", fake_fix)
    router = Router(default_llm(), tmp_path, use_cache=False, factory=factory_for(FakeProvider()))
    changes = plan_changes(
        router,
        Config(llm=default_llm()),
        [kept, fixed],
        tmp_path,
        {"docs/i.md": doc}.__getitem__,
        ["docs/i.md"],
        FactSet(),
        {}.__getitem__,
        tmp_path,
        sections=False,
        managed=False,
    )
    assert changes.dropped_decisions == []
    assert [e.status for e in changes.prose.edits] == ["rejected", "applied"]
    assert kept in changes.unresolved  # back to a person, not "reviewed"


def test_an_item_the_run_documents_no_longer_needs_a_person() -> None:
    """fd demo: the AI fix adds `--count` to the README's `fd -h` block; the docs PR must not
    list `--count` as undocumented, only the items still missing."""
    from docnevis.impact import Finding
    from docnevis.write.apply import Changes, _unresolved

    undocumented = Finding("undocumented", "flag", ["--count", "--quiet"], new=["--count"])
    texts = {"README.md": "Options:\n      --count     Print the number of results\n"}
    (left,) = _unresolved([undocumented], Changes(), texts)
    assert left.names == ["--quiet"] and left.new == []
    done = Finding("undocumented", "flag", ["--count"], new=["--count"])
    assert _unresolved([done], Changes(), texts) == []


def test_a_list_another_fix_completed_no_longer_needs_a_person() -> None:
    """fd demo: the rename fix writes `--ignore-containing` into the `fd -h` block, which also
    answers the finding that the block leaves it out."""
    from docnevis.impact import Finding
    from docnevis.write.apply import Changes, _unresolved

    gap = Finding("incomplete", "flag", ["--ignore-containing"], "README.md", 2, 4, "code")
    fixed = "Options:\n```\n  --hidden   a\n  --ignore-containing <name>   b\n```\n"
    assert _unresolved([gap], Changes(), {"README.md": fixed}) == []
    still = "Options:\n```\n  --hidden   a\n  --ignore-contain <name>   b\n```\n"
    assert _unresolved([gap], Changes(), {"README.md": still}) == [gap]
