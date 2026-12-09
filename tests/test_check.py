"""Reading docs into claims, comparing them with facts, and reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from docnevis.config import Config, FactType, Mapping, default_llm
from docnevis.impact import (
    UNMAPPED,
    Block,
    Finding,
    analyze,
    match_fact,
    only_changes,
    split_blocks,
)
from docnevis.llm.base import Request
from docnevis.llm.router import Router
from docnevis.read.claims import Claim, ClaimSet, doc_jobs, read_claims
from docnevis.read.facts import Fact, FactSet, diff_facts
from docnevis.report import describe, to_json, to_markdown
from tests.conftest import FakeProvider, factory_for

DOC = """\
# Components

The operator manages Widget, Gadget and Gizmo resources.

| Resource | Kind |
|---|---|
| Widget | `Widget` |
| Gadget | `Gadget` |
| Gizmo | `Gizmo` |

- Widget is first.
- Gadget is second.

```text
tree
├── WidgetReconciler
└── GadgetReconciler
```

The old Doohickey resource is gone.
"""


def _facts(*names: str, fact_type: str = "crd") -> FactSet:
    facts = FactSet()
    for name in names:
        facts.add(Fact(fact_type, name, {"name": name}))
    return facts


def _claims(doc: str, fact_type: str, text: str, names: list[str]) -> ClaimSet:
    """Claims for every line of `text` that contains one of `names` (what a model would say)."""
    claims = ClaimSet()
    for n, line in enumerate(text.splitlines(), 1):
        for name in names:
            if name in line.split("Reconciler")[0] or f"`{name}`" in line or f" {name}" in line:
                claims.add(Claim(doc, fact_type, n, name, line.strip()))
    return claims


CONFIG = Config(
    llm=default_llm(),
    fact_types={"crd": FactType(describe="kinds", fields=["name"], look_in=["api/*.go"])},
    mappings=[Mapping(docs="docs/c.md", facts=["crd"])],
)


def test_split_blocks() -> None:
    blocks = split_blocks(DOC.splitlines())
    assert [(b.first, b.last, b.kind) for b in blocks] == [
        (1, 1, "heading"),
        (3, 3, "prose"),
        (5, 9, "table"),
        (11, 12, "list"),
        (14, 18, "code"),
        (20, 20, "prose"),
    ]


def test_match_fact() -> None:
    known = [Fact("crd", "AvailabilityZone"), Fact("crd", "Image")]
    assert match_fact("Availability Zone", known) is known[0]
    assert match_fact("v1beta1.Image", known) is known[1]
    assert match_fact("Imagery", known) is None


def test_analyze_finds_incomplete_lists_unknown_names_and_undocumented_facts() -> None:
    facts = _facts("Widget", "Gadget", "Gizmo", "Sprocket")
    claims = _claims("docs/c.md", "crd", DOC, ["Widget", "Gadget", "Gizmo", "Doohickey"])
    findings = analyze(CONFIG, facts, claims, {"docs/c.md": DOC.splitlines()})

    incomplete = [f for f in findings if f.kind == "incomplete"]
    # The sentence and the table name 3 of 4 kinds; the 2-item list is too short to count.
    assert [(f.first, f.block, f.names) for f in incomplete] == [
        (3, "prose", ["Sprocket"]),
        (5, "table", ["Sprocket"]),
    ]
    assert incomplete[1].listed == ["Gadget", "Gizmo", "Widget"]
    (unknown,) = [f for f in findings if f.kind == "unknown"]
    assert unknown.names == ["Doohickey"] and unknown.first == 20
    (undocumented,) = [f for f in findings if f.kind == "undocumented"]
    assert undocumented.names == ["Sprocket"] and undocumented.doc is None
    assert not any(f.from_change for f in findings)


def test_analyze_with_a_diff_marks_what_the_change_caused() -> None:
    before = _facts("Widget", "Gadget", "Gizmo", "Doohickey")
    after = _facts("Widget", "Gadget", "Gizmo", "Sprocket")
    after.facts[("crd", "widget")].fields["version"] = "v2"
    before.facts[("crd", "widget")].fields["version"] = "v1"
    claims = _claims("docs/c.md", "crd", DOC, ["Widget", "Gadget", "Gizmo", "Doohickey"])
    findings = analyze(
        CONFIG, after, claims, {"docs/c.md": DOC.splitlines()}, diff_facts(before, after)
    )
    changed = only_changes(findings)
    kinds = sorted({f.kind for f in changed})
    assert kinds == ["changed", "incomplete", "undocumented", "unknown"]
    table = next(f for f in changed if f.kind == "incomplete" and f.block == "table")
    assert table.new == ["Sprocket"]
    assert next(f for f in changed if f.kind == "unknown").names == ["Doohickey"]
    assert "version" in next(f for f in changed if f.kind == "changed").detail


def test_no_findings_when_docs_match() -> None:
    facts = _facts("Widget", "Gadget", "Gizmo")
    claims = _claims("docs/c.md", "crd", DOC, ["Widget", "Gadget", "Gizmo"])
    assert analyze(CONFIG, facts, claims, {"docs/c.md": DOC.splitlines()}) == []


def test_report_markdown_and_json() -> None:
    facts = _facts("Widget", "Gadget", "Gizmo", "Sprocket")
    claims = _claims("docs/c.md", "crd", DOC, ["Widget", "Gadget", "Gizmo", "Doohickey"])
    findings = analyze(CONFIG, facts, claims, {"docs/c.md": DOC.splitlines()})
    findings[1].new = ["Sprocket"]
    text = to_markdown(findings, title="Report", mode="from scratch")
    assert "### `docs/c.md`" in text
    assert "**Incomplete list** (lines 5-9): This table names 3 `crd` items" in text
    assert "`Sprocket` (new)" in text
    assert "(in running text, so maybe on purpose)" in text
    assert "**Not in the code** (line 20): Mentions `Doohickey`" in text
    assert "### Not documented anywhere" in text
    data = json.loads(to_json(findings, mode="from scratch"))
    assert data["mode"] == "from scratch" and len(data["findings"]) == len(findings)
    assert to_markdown([], title="R", mode="m").endswith("No outdated docs found.\n")


def test_report_summary_groups_by_who_fixes_it() -> None:
    sections = [
        Finding("managed", "", ["cmds"], "README.md", 3, 9, fixable=True),
        Finding("incomplete", "cmd", ["pending"], "README.md", 3, 9, "table", fixable=True),
    ]
    undocumented = Finding("undocumented", "cmd", ["pending"])
    text = to_markdown([*sections, undocumented], title="R", mode="m")
    # The rebuilt table lists the new item, so nothing is left for a person.
    rebuilt = (
        "**Rebuilt from the code, no AI needed:** 1 generated section in `README.md` "
        "(adding `pending`)"
    )
    assert rebuilt in text
    assert "Needs a person" not in text and "docnevis generate" not in text
    assert "<details>" in text and "docnevis run --mode write" in text

    prose = Finding("incomplete", "cmd", ["pending"], "docs/a.md", 4, 4, "prose")
    other = Finding("undocumented", "flag", ["--all"], detail=UNMAPPED)
    text = to_markdown([*sections, undocumented, prose, other], title="R", mode="m")
    assert "**AI can fix, for you to review:** 1 place in the text of `docs/a.md`" in text
    assert "**Needs a person:** 1 finding, listed below." in text
    assert "docnevis generate --write" in text  # no doc covers flags yet
    # Flags a mapped doc leaves out are for a person; `generate` writes no page for them.
    mapped = Finding("undocumented", "flag", ["--all"])
    text = to_markdown([*sections, undocumented, prose, mapped], title="R", mode="m")
    assert "docnevis generate" not in text

    # pipx: an AI fix adds the new variable to the hand-written table, which documents it.
    table = Finding("incomplete", "env", ["PIPX_OUTPUT"], "docs/env.rst", 22, 73, "table")
    nowhere = Finding("undocumented", "env", ["PIPX_OUTPUT"])
    text = to_markdown([table, nowhere], title="R", mode="m")
    assert "1 place in the text of `docs/env.rst`, documenting `PIPX_OUTPUT`" in text
    assert "Needs a person" not in text and "docnevis generate" not in text
    # Prose may leave it out on purpose, so there the item still needs a person.
    text = to_markdown([prose, undocumented], title="R", mode="m")
    assert "**Needs a person:** 1 finding," in text


def test_block_contains() -> None:
    assert Block(3, 5, "list").contains(4) and not Block(3, 5, "list").contains(6)


# --- reading docs into claims ------------------------------------------------------------


def test_doc_jobs_only_mapped_docs_and_types() -> None:
    config = Config(
        llm=default_llm(),
        fact_types={
            "crd": FactType(describe="d", fields=["name"], look_in=["*"]),
            "ctrl": FactType(describe="d", fields=["name"], look_in=["*"]),
        },
        mappings=[
            Mapping(docs="docs/a.md", facts=["crd", "ctrl"]),
            Mapping(docs="docs/missing.md", facts=["crd"]),
        ],
    )
    assert doc_jobs(config, ["docs/a.md", "docs/b.md"]) == [
        ("docs/a.md", "crd"),
        ("docs/a.md", "ctrl"),
    ]


def _mentions(request: Request) -> dict[str, Any]:
    """A fake model: report every numbered doc line naming a known kind, plus one invention."""
    found = []
    for line in request.messages[0].content.splitlines():
        if "|" not in line:
            continue
        number, text = line.split("|", 1)
        for name in ("Widget", "Gadget", "Gizmo"):
            if name in text and f"{name}Reconciler" not in text:
                found.append({"name": name, "line": int(number), "quote": text.strip()})
    found.append({"name": "Phantom", "line": 3, "quote": "The Phantom resource"})
    return {"mentions": found}


def test_read_claims_verifies_mentions(tmp_path: Path) -> None:
    provider = FakeProvider(data=_mentions)
    router = Router(default_llm(), tmp_path, factory=factory_for(provider))
    facts = _facts("Widget", "Gadget", "Gizmo")
    docs = {"docs/c.md": DOC}
    claims, report = read_claims(router, CONFIG, list(docs), docs.__getitem__, facts)

    assert "Widget, Gadget, Gizmo" in provider.requests[0].system or "Gadget, Gizmo, Widget" in (
        provider.requests[0].system
    )
    assert report.retries == 1  # the invented Phantom was rejected, so it retried once
    assert {r.name for r in report.rejected} == {"Phantom"}
    lines = {(c.name, c.line) for c in claims.claims}
    assert {("Widget", 7), ("Gadget", 8), ("Gizmo", 9), ("Gadget", 12)} <= lines


# --- the check command -------------------------------------------------------------------


def _model(request: Request) -> dict[str, Any]:
    if "mentions" in json.dumps(request.json_schema):
        return _mentions(request)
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


def test_check_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from rich.console import Console
    from typer.testing import CliRunner

    from docnevis import cli
    from docnevis.config import dump_config

    repo = tmp_path / "repo"
    (repo / "api").mkdir(parents=True)
    (repo / "docs").mkdir()
    for name in ("Widget", "Gadget", "Gizmo", "Sprocket"):
        (repo / "api" / f"{name.lower()}.go").write_text(f"type {name} struct {{}}\n")
    (repo / "docs" / "c.md").write_text(DOC)
    (repo / ".docnevis.yml").write_text(dump_config(CONFIG))
    provider = FakeProvider(data=_model)
    monkeypatch.setattr(
        cli, "Router", lambda llm, root: Router(llm, root, factory=factory_for(provider))
    )
    monkeypatch.setattr(cli, "out", Console(width=200))

    report = tmp_path / "report.md"
    data = tmp_path / "findings.json"
    args = ["check", str(repo), "--report", str(report), "--json", str(data), "--fail-on", "any"]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 1, result.output  # findings + --fail-on any
    assert "Sprocket" in report.read_text()
    kinds = {f["kind"] for f in json.loads(data.read_text())["findings"]}
    assert kinds == {"incomplete", "undocumented"}

    result = CliRunner().invoke(cli.app, ["check", str(repo)])
    assert result.exit_code == 0  # default --fail-on never


def test_facts_of_unmapped_types_are_undocumented() -> None:
    config = Config(
        llm=default_llm(),
        fact_types={"cli": FactType(describe="commands", fields=["name"], look_in=["*"])},
    )
    findings = analyze(config, _facts("add", "list", fact_type="cli"), ClaimSet(), {})
    assert [(f.kind, f.fact_type, f.names) for f in findings] == [
        ("undocumented", "cli", ["add", "list"])
    ]


def test_match_fact_by_field_value_and_alias() -> None:
    from docnevis.read.facts import Evidence

    env = Fact("setting", "PATH_ENV", {"name": "PATH_ENV", "default": "LEDGER_FILE"})
    flag = Fact(
        "flag",
        "--file",
        {"name": "--file", "type": "Path"},
        [Evidence("cli.py", 43, 'parser.add_argument("-f", "--file", type=Path)')],
    )
    assert match_fact("LEDGER_FILE", [env]) is env
    assert match_fact("-f", [flag]) is flag
    assert match_fact("--verbose", [flag]) is None
    assert match_fact("Pa", [flag]) is None  # short field values never match


def test_a_field_value_several_items_share_names_none_of_them() -> None:
    children = [
        Fact("cli_command", f"recipes {sub}", {"parent": "recipes"}) for sub in ("check", "learn")
    ]
    assert match_fact("recipes", children) is None
    assert match_fact("recipes", children[:1]) is children[0]


def test_example_code_is_not_a_list_but_a_tree_is() -> None:
    doc = "\n".join(
        [
            "```c",
            "kv_store *s = kv_create();",
            'kv_set(s, "a", "1");',
            "if (!ok) { return 1; }",
            'printf("%s", value);',
            "kv_destroy(s);",
            "return 0;",
            "```",
            "",
            "```text",
            "kv_create",
            "kv_set",
            "kv_destroy",
            "```",
        ]
    )
    facts = _facts("kv_create", "kv_set", "kv_destroy", "kv_get", fact_type="fn")
    claims = ClaimSet()
    for n, line in enumerate(doc.splitlines(), 1):
        for name in ("kv_create", "kv_set", "kv_destroy"):
            if name in line:
                claims.add(Claim("docs/c.md", "fn", n, name, line.strip()))
    config = Config(
        llm=default_llm(),
        fact_types={"fn": FactType(describe="functions", fields=["name"], look_in=["*"])},
        mappings=[Mapping(docs="docs/c.md", facts=["fn"])],
    )
    findings = [
        f
        for f in analyze(config, facts, claims, {"docs/c.md": doc.splitlines()})
        if f.kind == "incomplete"
    ]
    assert [(f.first, f.names) for f in findings] == [(10, ["kv_get"])]


def test_a_loose_list_is_one_block() -> None:
    from docnevis.impact import split_blocks

    doc = [
        "Intro.",
        "",
        "- **id** is a number.",
        "- **due** accepts:",
        "  - `today`",
        "  - `tomorrow`",
        "",
        "  Relative values use local time.",
        "- **createdAt** is set on creation.",
        "",
        "- **tags** come last.",
        "",
        "Next paragraph.",
    ]
    kinds = [(b.first, b.last, b.kind) for b in split_blocks(doc)]
    assert kinds == [(1, 1, "prose"), (3, 11, "list"), (13, 13, "prose")]


def test_a_target_mentioned_with_its_runner_is_that_target() -> None:
    from docnevis.impact import match_fact
    from docnevis.read.facts import Fact

    facts = [Fact("make_target", "run", {"name": "run"}), Fact("script", "test:unit", {})]
    assert match_fact("make run", facts) is facts[0]
    assert match_fact("`make run`", facts) is facts[0]
    assert match_fact("npm run test:unit", facts) is facts[1]
    assert match_fact("make deploy", facts) is None  # an unknown target stays unknown
    assert match_fact("make run now", facts) is None  # not a plain target mention


def test_doc_readings_are_stored_and_reused(tmp_path: Path) -> None:
    from docnevis.read.readings import Readings
    from docnevis.refresh import Refresh

    facts = _facts("Widget", "Gadget", "Gizmo")
    docs = {"docs/c.md": DOC}
    readings = Readings()

    def read(text: dict[str, str], refresh: Refresh | None = None) -> tuple[Any, FakeProvider]:
        provider = FakeProvider(data=_mentions)
        router = Router(default_llm(), tmp_path, use_cache=False, factory=factory_for(provider))
        claims, _ = read_claims(
            router, CONFIG, list(text), text.__getitem__, facts, readings=readings, refresh=refresh
        )
        return {(c.name, c.line) for c in claims.claims}, provider

    first, provider = read(docs)
    assert provider.requests and '"docs"' in readings.to_json()

    # Another machine without the answer cache: the stored mentions, no AI call at all.
    again, provider = read(docs)
    assert again == first and provider.requests == []

    # An edited doc is read again; so is a doc named with --refresh.
    _, provider = read({"docs/c.md": DOC + "\nMore text.\n"})
    assert provider.requests
    refresh = Refresh(["docs/c.md"])
    _, provider = read({"docs/c.md": DOC + "\nMore text.\n"}, refresh)
    assert provider.requests and refresh.unmatched() == []


def test_a_code_only_run_keeps_the_stored_doc_readings() -> None:
    from docnevis.read.readings import Readings

    readings = Readings()
    readings.put_doc("docs/c.md", "crd", "k", [{"line": 1, "name": "Widget", "quote": "Widget"}])
    loaded = Readings.from_json(readings.to_json())
    loaded.use_file("api/widget.go", "crd")  # this run read code only
    assert '"docs/c.md"' in loaded.to_json()


def test_a_bare_task_runner_is_not_an_unknown_item() -> None:
    config = Config(
        llm=default_llm(),
        fact_types={
            "make_target": FactType(describe="targets", fields=["name"], look_in=["Makefile"])
        },
        mappings=[Mapping(docs="README.md", facts=["make_target"])],
    )
    facts = FactSet()
    facts.add(Fact("make_target", "all", {"name": "all"}))
    doc = ["Run `make` (the default `all` target) to build."]
    claims = ClaimSet()
    claims.add(Claim("README.md", "make_target", 1, "make", doc[0]))
    claims.add(Claim("README.md", "make_target", 1, "all", doc[0]))
    findings = analyze(config, facts, claims, {"README.md": doc})
    assert not [f for f in findings if f.kind == "unknown"]


def test_a_removed_item_is_reported_in_every_block_that_names_it() -> None:
    config = Config(
        llm=default_llm(),
        fact_types={"cmd": FactType(describe="commands", fields=["name"], look_in=["cli.py"])},
        mappings=[Mapping(docs="docs/cli.md", facts=["cmd"])],
    )
    facts = FactSet()
    facts.add(Fact("cmd", "add", {"name": "add"}))
    doc = [
        "The choices are `add` and `categories`.",
        "",
        "Read-only commands: `categories`.",
    ]
    claims = ClaimSet()
    for line, name in ((1, "add"), (1, "categories"), (3, "categories")):
        claims.add(Claim("docs/cli.md", "cmd", line, name, doc[line - 1]))
    unknown = [
        f for f in analyze(config, facts, claims, {"docs/cli.md": doc}) if f.kind == "unknown"
    ]
    assert [(f.names, f.first) for f in unknown] == [(["categories"], 1), (["categories"], 3)]


def test_a_flag_is_never_matched_to_a_positional_argument_of_the_same_word() -> None:
    flags = [
        Fact("flag", "--max", {"name": "--max"}),
        Fact("flag", "limit", {"name": "limit"}, []),
        Fact("flag", "--date", {"name": "--date"}),
    ]
    assert match_fact("--limit", flags) is None  # renamed to --max: unknown, not `limit`
    assert match_fact("limit", flags) is flags[1]
    assert match_fact("`--max`", flags) is flags[0]
    options = [Fact("opt", "all", {"name": "all"})]  # options named without dashes (JS)
    assert match_fact("--all", options) is options[0]


def test_a_removed_flag_is_not_the_plain_word() -> None:
    from docnevis.read.readings import mentions_any

    values = {"x": {"help": "The monthly limit for the category."}}
    assert not mentions_any(values, {"--limit"})
    assert mentions_any({"x": {"help": "Like --limit, but newer."}}, {"--limit"})


def test_a_pattern_that_matches_nothing_is_a_config_finding() -> None:
    from docnevis.impact import config_findings, suggest_path
    from docnevis.report import describe

    files = ["internal/notes/note.go", "internal/api/server.go", "cmd/notes/main.go"]
    assert suggest_path("internal/note/note.go", files) == "internal/notes/note.go"
    assert suggest_path("internal/note/**/*.go", files) == "internal/notes/**/*.go"
    assert suggest_path("nowhere/**/*.py", files) is None

    config = Config(
        llm=default_llm(),
        fact_types={
            "note_field": FactType(
                describe="f", fields=["name"], look_in=["internal/note/note.go"]
            ),
            "route": FactType(describe="r", fields=["name"], look_in=["internal/api/*.go"]),
        },
    )

    def matching(globs: list[str]) -> list[str]:
        api = "internal/api/*.go" in globs
        return [f for f in files if f in globs or (api and f.startswith("internal/api/"))]

    findings, blind = config_findings(config, files, matching)
    assert blind == {"note_field"}
    (finding,) = findings
    text = describe(finding)
    assert "`internal/note/note.go` is maybe `internal/notes/note.go` now" in text
    assert "docnevis recipes learn --type note_field" in text


def test_match_fact_aliases_are_strings_and_loose_matches_unique() -> None:
    from docnevis.read.facts import Evidence

    move = Fact(
        "cmd",
        "MOVE",
        {"name": "MOVE"},
        [Evidence("command.c", 9, '{"MOVE", 2, 2, "MOVE <old> <new>", handle_rename},')],
    )
    # A word inside the handler's name is not an alias: the renamed command stays unknown.
    assert match_fact("RENAME", [move]) is None
    # A short form written without its dash in the code (`short: 'a'`) is still the option.
    all_opt = Fact(
        "opt",
        "all",
        {"name": "all"},
        [Evidence("cli.js", 4, "all: { type: 'boolean', short: 'a' },")],
    )
    assert match_fact("-a", [all_opt]) is all_opt
    assert match_fact("-b", [all_opt]) is None
    routes = [Fact("route", n, {"name": n}) for n in ("GET /notes", "POST /notes")]
    # "POST /notes" and "GET /notes" share their last part; each is only itself.
    assert match_fact("POST /notes", routes) is routes[1]
    assert match_fact("PUT /notes", routes) is None
    flags = [Fact("flag", n, {"name": n}) for n in ("--category", "category")]
    # The argument is not the flag of the same word, whatever the order of the facts.
    assert match_fact("category", flags) is flags[1]
    assert match_fact("--category", flags) is flags[0]


def test_new_flags_count_as_new() -> None:
    config = Config(
        llm=default_llm(),
        fact_types={"flag": FactType(describe="flags", fields=["name"], look_in=["*"])},
        mappings=[Mapping(docs="docs/cli.md", facts=["flag"])],
    )
    before = _facts("--limit", "--from", "--to", "limit", fact_type="flag")
    after = _facts("--max", "--from", "--to", "limit", fact_type="flag")
    doc = ["- `--limit`", "- `--from`", "- `--to`", "- `limit`"]
    claims = ClaimSet()
    for n, name in enumerate(["--limit", "--from", "--to", "limit"], 1):
        claims.add(Claim("docs/cli.md", "flag", n, name, doc[n - 1]))
    findings = analyze(config, after, claims, {"docs/cli.md": doc}, diff_facts(before, after))
    incomplete = next(f for f in findings if f.kind == "incomplete")
    assert incomplete.names == ["--max"] and incomplete.new == ["--max"]
    assert incomplete.from_change


def test_removed_items_named_in_docs_mapped_to_other_kinds() -> None:
    from docnevis.impact import removed_mentions

    config = Config(
        llm=default_llm(),
        fact_types={
            "flag": FactType(describe="flags", fields=["name"], look_in=["*"]),
            "cmd": FactType(describe="commands", fields=["name"], look_in=["*"]),
        },
        mappings=[
            Mapping(docs="README.md", facts=["cmd"]),
            Mapping(docs="docs/cli.md", facts=["flag"]),
        ],
    )
    before = _facts("--limit", "--from", fact_type="flag")
    after = _facts("--max", "--from", fact_type="flag")
    readme = [
        "List with `--from` and `-n/--limit`.",
        "The word limit alone is not the flag.",
        "<!-- docnevis:begin id=x -->",
        "- `--limit`",
        "<!-- docnevis:end -->",
    ]
    docs = {
        "README.md": readme,
        "docs/cli.md": ["- `--limit`"],
        "ai-docs/cards/src.md": ["`--limit`"],
    }
    findings = removed_mentions(
        config, diff_facts(before, after), after, docs, {"ai-docs/cards/src.md"}
    )
    # Only the README's own text: docs/cli.md is read for flags already, the generated
    # section is rebuilt, and the card is a generated file.
    assert [(f.kind, f.doc, f.first, f.names, f.from_change) for f in findings] == [
        ("unknown", "README.md", 1, ["--limit"], True)
    ]


def test_ai_docs_finding_lists_cards_of_gone_modules_apart() -> None:
    from docnevis.impact import Finding
    from docnevis.report import describe

    finding = Finding("ai_docs", "", ["AGENTS.md"], listed=["ai-docs/cards/tests.md"])
    assert describe(finding) == (
        "`AGENTS.md` no longer match the code. `ai-docs/cards/tests.md`: its module is gone, "
        "so the card is deleted. Fixed by `docnevis ai-docs --write` or "
        "`docnevis run --mode write`."
    )


def test_renames_pair_removed_and_added_items_by_their_line() -> None:
    from docnevis.impact import renamed_to
    from docnevis.read.facts import Evidence, FactDiff

    def fact(kind: str, name: str, quote: str) -> Fact:
        return Fact(kind, name, {"name": name}, [Evidence("a.c", 3, quote)])

    diff = FactDiff(
        added=[
            fact("cmd", "MOVE", '{"MOVE", 2, 2, "MOVE <old> <new>", handle_rename},'),
            fact("flag", "--max", 'p.add_argument("-n", "--max", type=int)'),
            fact("cmd", "STATS", '{"STATS", 0, 0, "STATS", handle_stats},'),
        ],
        removed=[
            fact("cmd", "RENAME", '{"RENAME", 2, 2, "RENAME <old> <new>", handle_rename},'),
            fact("flag", "--limit", 'p.add_argument("-n", "--limit", type=int)'),
            fact("cmd", "EXIT", '{"EXIT", 0, 0, "EXIT", handle_quit},'),
        ],
    )
    renames = diff.renames()
    assert {k: v.name for k, v in renames.items()} == {
        ("cmd", "rename"): "MOVE",
        ("flag", "-limit"): "--max",
    }
    assert renamed_to("cmd", "RENAME", renames) == "MOVE"
    assert renamed_to("flag", "limit", renames) == "--max"  # written without its dashes
    assert renamed_to("cmd", "EXIT", renames) == ""


def test_unknown_names_say_what_they_were_renamed_to() -> None:
    from docnevis.impact import Finding
    from docnevis.report import describe

    finding = Finding("unknown", "cmd", ["RENAME"], "a.md", 3, 3, renamed_to="MOVE")
    assert describe(finding).endswith("It was renamed to `MOVE`.")


def test_stale_values_need_the_exact_name() -> None:
    from docnevis.read.readings import mentions_any

    # "the given id" is not the field `ID`; "Renames a key" is not the command `RENAME`.
    assert not mentions_any({"x": {"d": "Returns the note with the given id."}}, {"ID"})
    assert not mentions_any({"x": {"d": "Renames a key."}}, {"RENAME"})
    assert mentions_any({"x": {"applies": "add, list, rm"}}, {"rm"})


def test_a_renamed_item_keeps_its_stored_values() -> None:
    from docnevis.read.facts import Evidence
    from docnevis.read.readings import Readings, digest, own_lines, windows, windows_as

    old_text = 'cmds = [\n    {"RENAME", 2, handle_rename},\n    {"QUIT", 0, handle_quit},\n]\n'
    new_text = old_text.replace('"RENAME"', '"MOVE"')

    def fact(name: str, text: str) -> Fact:
        line = next(n for n, t in enumerate(text.splitlines(), 1) if f'"{name}"' in t)
        return Fact("cmd", name, {"name": name}, [Evidence("c.c", line, name)])

    old = [fact("RENAME", old_text), fact("QUIT", old_text)]
    readings = Readings()
    stored = windows(old, "c.c", old_text)["rename"]
    readings.values[("cmd", "rename")] = ("RENAME", digest(stored, "how"), {"d": "Renames."})
    move = fact("MOVE", new_text)
    new = [move, fact("QUIT", new_text)]
    window = digest(windows(new, "c.c", new_text)["move"], "how")
    options = windows_as("MOVE", own_lines(new, "c.c", new_text)["move"], "RENAME")
    assert any(readings.renamed(move, "RENAME", digest(w, "how"), window) for w in options)
    readings.stable_values(move, {"d"}, window, remember=True)
    assert move.fields["d"] == "Renames."
    # Not for an item whose lines changed otherwise.
    other = Fact("cmd", "COPY", {"name": "COPY"}, move.evidence)
    assert not readings.renamed(other, "RENAME", "different", window)


def test_a_rename_only_on_the_definition_line_is_found() -> None:
    from docnevis.read.readings import digest, windows_as

    old = ["  rm: {", "    run() { manager.remove(id); },", "  },"]
    new = ["  remove: {", "    run() { manager.remove(id); },", "  },"]
    assert digest("rm", *old) in windows_as("remove", new, "rm")


def test_every_line_naming_a_removed_item_is_kept_with_its_finding() -> None:
    config = Config(
        llm=default_llm(),
        fact_types={"cmd": FactType(describe="commands", fields=["name"], look_in=["*"])},
        mappings=[Mapping(docs="a.md", facts=["cmd"])],
    )
    doc = ["Commands:", "- `add`", "- `rm`", "- `list` (see `rm`)"]
    claims = ClaimSet()
    for line, name in [(2, "add"), (3, "rm"), (4, "list"), (4, "rm")]:
        claims.add(Claim("a.md", "cmd", line, name, doc[line - 1]))
    findings = analyze(config, _facts("add", "list", fact_type="cmd"), claims, {"a.md": doc})
    (unknown,) = [f for f in findings if f.kind == "unknown"]
    assert (unknown.first, unknown.also) == (3, [4])


def test_a_name_the_code_still_spells_is_not_missing_from_it() -> None:
    config = Config(
        llm=default_llm(),
        fact_types={"make": FactType(describe="targets", fields=["name"], look_in=["Makefile"])},
        mappings=[Mapping(docs="a.md", facts=["make"])],
    )
    makefile = "CC ?= cc\nCPPFLAGS += -Iinclude\nall:\n\tcc x.c\n"
    doc = ["Includes are in `CPPFLAGS`; `OLDVAR` and `gone` are not."]
    claims = ClaimSet()
    for name in ("CPPFLAGS", "OLDVAR", "gone"):
        claims.add(Claim("a.md", "make", 1, name, doc[0]))

    def in_code(fact_type: str, name: str) -> bool:
        from docnevis.read.evidence import exact_name

        return exact_name(name, makefile + "# gone\n")

    before = _facts("all", "CC", "gone", fact_type="make")
    after = _facts("all", "CC", fact_type="make")
    findings = analyze(config, after, claims, {"a.md": doc}, diff_facts(before, after), in_code)
    # CPPFLAGS is in the Makefile (just not counted as a target); `gone` was removed by the
    # change, so it stays reported although the word is still in a comment.
    assert sorted(f.names[0] for f in findings if f.kind == "unknown") == ["OLDVAR", "gone"]


def test_a_command_after_the_program_name_is_the_command() -> None:
    cmds = [Fact("cmd", n, {"name": n}) for n in ("add", "set", "list")]
    assert match_fact("taskflow add", cmds) is cmds[0]
    assert match_fact("`ledger budget set`", cmds) is cmds[1]
    assert match_fact("taskflow count", cmds) is None  # a removed command stays unknown
    routes = [Fact("route", "GET /notes", {"name": "GET /notes"})]
    assert match_fact("DELETE /notes", routes) is None  # one name, not a prefix and a path


def test_a_short_flag_set_below_its_definition_is_that_flag() -> None:
    from docnevis.read.facts import Evidence
    from docnevis.read.readings import note_aliases

    code = (
        'Arg::with_name("min-runs")\n'
        '    .long("min-runs")\n'
        '    .short("m")\n'
        "    .takes_value(true),\n"
        'Arg::with_name("warmup")\n'
        '    .long("warmup")\n'
        '    .short("w"),\n'
    )
    facts = FactSet()
    facts.add(
        Fact("opt", "min-runs", {}, [Evidence("src/main.rs", 1, 'Arg::with_name("min-runs")')])
    )
    facts.add(Fact("opt", "warmup", {}, [Evidence("src/main.rs", 5, 'Arg::with_name("warmup")')]))
    note_aliases(facts, {"src/main.rs": code}.get)
    found = match_fact("-m", facts.of_type("opt"))
    assert found is not None and found.name == "min-runs"
    assert match_fact("-w", facts.of_type("opt")).name == "warmup"  # type: ignore[union-attr]
    assert match_fact("-x", facts.of_type("opt")) is None
    assert match_fact("m", facts.of_type("opt")) is None  # not written as a flag


def test_allowed_values_are_not_aliases() -> None:
    from docnevis.read.facts import Evidence
    from docnevis.read.readings import note_aliases

    code = (
        'arg("exec")\n'
        '    .long("exec")\n'
        '    .short("x"),\n'
        'arg("file-type")\n'
        '    .long("type")\n'
        '    .possible_values(&["f", "file", "x", "executable"]),\n'
        'cmd.Flags().StringP("output", "o", "", "where to write")\n'
        'cmd.Flags().BoolVarP(&quiet, "quiet", "q", false, "no output")\n'
    )
    facts = FactSet()
    for name, line in (("exec", 1), ("file-type", 4), ("output", 7), ("quiet", 8)):
        facts.add(Fact("opt", name, {}, [Evidence("src/app.rs", line, "x")]))
    note_aliases(facts, {"src/app.rs": code}.get)
    found = match_fact("-x", facts.of_type("opt"))
    assert found is not None and found.name == "exec"
    assert match_fact("-o", facts.of_type("opt")).name == "output"  # type: ignore[union-attr]
    assert match_fact("-q", facts.of_type("opt")).name == "quiet"  # type: ignore[union-attr]


def test_the_negated_form_of_a_flag_is_that_flag() -> None:
    facts = [Fact("opt", "releaseDraft"), Fact("flag", "--color")]
    assert match_fact("--no-release-draft", facts[:1]) is facts[0]
    assert match_fact("--no-color", facts[1:]) is facts[1]
    assert match_fact("--no-such-thing", facts) is None


def test_a_flag_read_by_its_short_form_is_named_by_its_long_one() -> None:
    from docnevis.read.facts import Evidence
    from docnevis.read.readings import prefer_long_flags

    facts = FactSet()
    line = 'add.add_argument("-c", "--category", required=True)'
    facts.add(Fact("flag", "-c", {"name": "-c"}, [Evidence("cli.py", 3, line)]))
    facts.add(Fact("flag", "-j", {}, [Evidence("cli.py", 9, 'add_argument("-j")')]))
    usage = 'if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0)'
    facts.add(Fact("usage", "-h", {}, [Evidence("main.c", 5, usage)]))
    facts.add(Fact("usage", "--help", {}, [Evidence("main.c", 5, usage)]))
    prefer_long_flags(facts)
    assert [f.name for f in facts.of_type("flag")] == ["--category", "-j"]  # -j: no long form
    assert match_fact("-c", facts.of_type("flag")).name == "--category"  # type: ignore[union-attr]
    # Both listed as items of their own: both stay.
    assert [f.name for f in facts.of_type("usage")] == ["--help", "-h"]


def test_lists_split_into_sections_count_as_one_list() -> None:
    # eza's README: display, filtering and long view options, each a list under its own
    # heading; none names half the options alone, together they do.
    doc = """\
## Options

### Display options

- **--oneline**: one per line
- **--grid**: as a grid
- **--long**: extended details

### Filtering options

- **--all**: hidden files
- **--reverse**: reverse order
- **--only-dirs**: only directories

### Long view options

- **--binary**: binary prefixes
- **--bytes**: sizes in bytes
- **--group**: each file's group

## Installing

- **--locked**: a cargo flag
"""
    names = ["--oneline", "--grid", "--long", "--all", "--reverse", "--only-dirs"]
    names += ["--binary", "--bytes", "--group", "--totalsize", "--width", "--icons"]
    facts = _facts(*names, fact_type="crd")
    claims = _claims("docs/c.md", "crd", doc, names[:9])
    (finding,) = [
        f
        for f in analyze(CONFIG, facts, claims, {"docs/c.md": doc.splitlines()})
        if f.kind == "incomplete"
    ]
    assert (finding.first, finding.last, finding.block) == (5, 19, "list")
    assert sorted(finding.names) == ["--icons", "--totalsize", "--width"]
    assert finding.sections == ["Display options", "Filtering options", "Long view options"]
    assert 'under "Display options", "Filtering options" and "Long view options"' in describe(
        finding
    )
    # Lists under headings of different levels are not one list.
    claims = _claims("docs/c.md", "crd", doc, names[:6])
    found = analyze(CONFIG, facts, claims, {"docs/c.md": doc.splitlines()})
    assert [f.first for f in found if f.kind == "incomplete"] == [5]
    other = doc.replace("### Filtering options", "## Filtering options").splitlines()
    found = analyze(CONFIG, facts, claims, {"docs/c.md": other})
    assert not [f for f in found if f.kind == "incomplete"]
    # Seen live (Rust sample): a list two sections further on is another list; the two
    # lists next to each other still form one.
    apart = doc.replace("### Filtering options", "### Commands\n\nText.\n\n### Filtering options")
    claims = _claims("docs/c.md", "crd", apart, names[:9])
    found = analyze(CONFIG, facts, claims, {"docs/c.md": apart.splitlines()})
    (joined,) = [f for f in found if f.kind == "incomplete"]
    assert joined.sections == ["Filtering options", "Long view options"]


def test_a_flag_set_in_an_attribute_above_its_field_is_that_flag() -> None:
    # clap's derive (fd): the flag's long name and short form are in `#[clap(...)]` over
    # several lines above the field, which names it differently.
    from docnevis.read.facts import Evidence
    from docnevis.read.readings import note_aliases

    code = (
        "    /// Separate results by the null character\n"
        "    #[clap(\n"
        '        long = "print0",\n'
        "        short = '0',\n"
        "        action,\n"
        "    )]\n"
        "    pub null_separator: bool,\n"
        "    /// Follow symlinks\n"
        "    #[clap(long, short = 'L', alias = \"dereference\")]\n"
        "    pub follow: bool,\n"
    )
    facts = FactSet()
    for name, line in (("null_separator", 7), ("follow", 10)):
        facts.add(Fact("opt", name, {}, [Evidence("src/cli.rs", line, f"pub {name}: bool,")]))
    note_aliases(facts, {"src/cli.rs": code}.get)
    opts = facts.of_type("opt")
    for mention in ("--print0", "-0"):
        assert getattr(match_fact(mention, opts), "name", None) == "null_separator", mention
    for mention in ("-L", "--dereference", "--follow"):
        assert getattr(match_fact(mention, opts), "name", None) == "follow", mention
    assert match_fact("print0", opts) is None  # not written as a flag


def test_optional_letters_in_a_name() -> None:
    flags = [Fact("flag", "color"), Fact("flag", "color-scale"), Fact("flag", "--colour")]
    assert match_fact("--colo[u]r", flags[:2]) is flags[0]
    assert match_fact("--colo[u]r-scale", flags[:2]) is flags[1]
    assert match_fact("--colo[u]r", flags[2:]) is flags[2]


def test_a_short_flag_given_as_a_rust_byte_is_that_flag() -> None:
    from docnevis.read.facts import Evidence
    from docnevis.read.readings import note_aliases

    code = (
        "pub static WIDTH: Arg = Arg { short: Some(b'w'), long: \"width\", takes_value: true };\n"
    )
    facts = FactSet()
    facts.add(Fact("opt", "width", {}, [Evidence("src/flags.rs", 1, "pub static WIDTH")]))
    note_aliases(facts, {"src/flags.rs": code}.get)
    assert getattr(match_fact("-w", facts.of_type("opt")), "name", None) == "width"


def test_a_short_flag_next_to_its_long_one_in_help_text_is_that_flag() -> None:
    from docnevis.read.facts import Evidence
    from docnevis.read.readings import note_aliases

    code = "  -w, --width COLS   set screen width in columns\n  -a, --all   show all\n"
    facts = FactSet()
    facts.add(Fact("opt", "width", {}, [Evidence("src/help.rs", 1, "-w, --width COLS")]))
    facts.add(Fact("opt", "all", {}, [Evidence("src/help.rs", 2, "-a, --all")]))
    note_aliases(facts, {"src/help.rs": code}.get)
    opts = facts.of_type("opt")
    assert getattr(match_fact("-w", opts), "name", None) == "width"
    assert getattr(match_fact("-a", opts), "name", None) == "all"


def test_a_flag_written_with_its_value_is_that_flag() -> None:
    flags = [Fact("flag", "width"), Fact("flag", "level"), Fact("flag", "sort")]
    assert match_fact("--width=(columns)", flags) is flags[0]
    assert match_fact("--level=<depth>", flags) is flags[1]
    assert match_fact("--sort FIELD", flags) is flags[2]
    assert match_fact("--sorted=x", flags) is None


def test_a_flag_held_by_a_field_is_that_item() -> None:
    flags = [Fact("flag", "print0", {"short": "-0"}), Fact("flag", "hidden", {"short": "-H"})]
    assert match_fact("-0", flags) is flags[0]
    assert match_fact("-x", flags) is None


def test_bundled_short_flags_and_alternatives() -> None:
    flags = [
        Fact("flag", "hidden", {"short": "-H"}),
        Fact("flag", "no-ignore", {"short": "-I"}),
    ]
    assert match_fact("-HI", flags) is flags[0]
    assert match_fact("-HX", flags) is None
    files = [Fact("ignore_file", ".fdignore")]
    assert match_fact(".(git|fd)ignore", files) is files[0]
    assert match_fact(".(git|hg)ignore", files) is None


def test_a_route_url_in_an_example_is_that_route() -> None:
    routes = [
        Fact("route", "GET /books"),
        Fact("route", "POST /books"),
        Fact("route", "GET /x/:id"),
    ]
    assert match_fact("$BASE/books", routes) is routes[0]
    assert match_fact("http://localhost:3000/books/", routes) is routes[0]
    assert match_fact("${API}/x/:id", routes) is routes[2]
    assert match_fact("$BASE/nothing", routes) is None


def test_clap_bare_short_and_short_forms_two_subcommands_share() -> None:
    # Seen live (Rust sample): `#[arg(short, long)]` makes `-l` of `level`; `-n` is `--limit`
    # on search and `--lines` on tail; `ignore_case` is proved by the doc comment above it.
    from docnevis.read.facts import Evidence
    from docnevis.read.readings import note_aliases

    code = (
        "        /// Only records at this level or more serious.\n"
        "        #[arg(short, long, value_enum)]\n"
        "        level: Option<Level>,\n"
        "        /// Match the text in any case.\n"
        "        #[arg(short, long)]\n"
        "        ignore_case: bool,\n"
        "        /// Print at most this many records.\n"
        "        #[arg(short = 'n', long, default_value_t = 100)]\n"
        "        limit: usize,\n"
        "        /// How many records.\n"
        "        #[arg(short = 'n', long, default_value_t = 10)]\n"
        "        lines: usize,\n"
        "        /// What to group by.\n"
        "        #[arg(long, value_enum)]\n"
        "        by: GroupBy,\n"
    )
    facts = FactSet()
    for name, line in (("level", 3), ("ignore-case", 4), ("limit", 9), ("lines", 12), ("by", 15)):
        facts.add(Fact("flag", name, {}, [Evidence("src/cli.rs", line, "x")]))
    note_aliases(facts, {"src/cli.rs": code}.get)
    flags = facts.of_type("flag")
    assert {f.name: sorted(f.aliases) for f in flags} == {
        "by": [],
        "ignore-case": ["i"],
        "level": ["l"],
        "limit": ["n"],
        "lines": ["n"],
    }
    assert getattr(match_fact("-l", flags), "name", None) == "level"
    assert getattr(match_fact("-i", flags), "name", None) == "ignore-case"
    assert match_fact("-n", flags) is not None  # shared: it exists, whichever is meant
    assert match_fact("-b", flags) is None


def _grouped(pairs: list[tuple[str, str]]) -> FactSet:
    facts = FactSet()
    for name, command in pairs:
        facts.add(Fact("crd", name, {"name": name, "command": command}))
    return facts


def test_a_list_of_one_group_leaves_out_a_member() -> None:
    # Seen live (Rust sample): the search flags, listed under "Levels and matching": 4 of 10
    # flags (not half of all), but every search flag but the new `--since`.
    flags = [("--file", "global"), ("--format", "global"), ("--quiet", "global")]
    flags += [("--level", "search"), ("--target", "search"), ("--ignore-case", "search")]
    flags += [("--limit", "search"), ("--since", "search"), ("--by", "count")]
    flags += [("--lines", "tail")]
    facts = _grouped(flags)
    doc = "## Search\n\n- `--level`: x\n- `--target`: y\n- `--ignore-case`: z\n- `--limit`: w\n"
    named = ["--level", "--target", "--ignore-case", "--limit"]
    claims = _claims("docs/c.md", "crd", doc, named)
    found = analyze(CONFIG, facts, claims, {"docs/c.md": doc.splitlines()})
    (finding,) = [f for f in found if f.kind == "incomplete"]
    assert finding.names == ["--since"] and finding.group == "command: search"
    assert "items with `command: search`, but not `--since`" in describe(finding)
    # One entry naming a few "such as" examples is not a list of the group.
    prose = "## Search\n\n- Flags such as `--level`, `--target`, `--ignore-case` and `--limit`.\n"
    claims = _claims("docs/c.md", "crd", prose, named)
    found = analyze(CONFIG, facts, claims, {"docs/c.md": prose.splitlines()})
    assert not [f for f in found if f.kind == "incomplete"]
    # With the new flag listed too (5 of 10 flags, half the kind), it is still the list of
    # the search flags: the flags of other commands are not missing from it.
    done = doc + "- `--since`: v\n"
    claims = _claims("docs/c.md", "crd", done, [*named, "--since"])
    found = analyze(CONFIG, facts, claims, {"docs/c.md": done.splitlines()})
    assert not [f for f in found if f.kind == "incomplete"]
    # A group of nearly the whole kind is no group: a list of 6 of 7 resources sharing their
    # API group still leaves out the 7th.
    crds = _grouped([(f"R{i}", "g.io") for i in range(6)] + [("R6", "other.io")])
    table = "| Kind |\n| --- |\n" + "".join(f"| R{i} |\n" for i in range(6))
    claims = _claims("docs/c.md", "crd", table, [f"R{i}" for i in range(6)])
    found = analyze(CONFIG, crds, claims, {"docs/c.md": table.splitlines()})
    assert [f.names for f in found if f.kind == "incomplete"] == [["R6"]]
    # A shared placeholder value is no group.
    facts = _grouped([(n, "none") for n, _ in flags])
    claims = _claims("docs/c.md", "crd", doc, named)
    found = analyze(CONFIG, facts, claims, {"docs/c.md": doc.splitlines()})
    assert not [f for f in found if f.kind == "incomplete"]


def test_names_in_one_entry_of_a_list_are_text() -> None:
    # Seen live (TS sample): "builds a `Library` (`{ loanDays: 14, maxLoans: 5 }`, with no
    # `dataFile`)" in a list of test steps is a sentence, not a list of settings.
    facts = _facts("loanDays", "maxLoans", "dataFile", "host", "port", "logRequests")
    doc = (
        "## Tests\n\n- It builds a `Library` (`loanDays`, `maxLoans`, no `dataFile`).\n"
        "- It listens on port 0.\n- It sends requests.\n"
    )
    claims = _claims("docs/c.md", "crd", doc, ["loanDays", "maxLoans", "dataFile"])
    (finding,) = [
        f
        for f in analyze(CONFIG, facts, claims, {"docs/c.md": doc.splitlines()})
        if f.kind == "incomplete"
    ]
    assert finding.block == "prose" and "(in running text, so maybe on purpose)" in describe(
        finding
    )


def test_an_exact_mention_of_one_kind_does_not_hide_another_kinds() -> None:
    # Seen live (Python sample): the flag `amount` found on a line hid the CSV column `amount`
    # the exact search found there, so a list of columns looked short.
    from docnevis.read.claims import read_claims

    doc = "- Each object has ``id``, ``date``, ``amount`` and ``category``.\n"
    config = Config(
        llm=default_llm(),
        fact_types={
            "column": FactType(describe="CSV columns", fields=["name"], look_in=["a.py"]),
            "flag": FactType(describe="flags", fields=["name"], look_in=["a.py"]),
        },
        mappings=[Mapping(docs="docs/d.rst", facts=["column", "flag"])],
    )
    facts = FactSet()
    for name in ("date", "amount", "category"):
        facts.add(Fact("column", name, {"name": name}))
    facts.add(Fact("flag", "amount", {"name": "amount"}))

    def model(request: Request) -> dict[str, Any]:
        flag = "flags" in (request.system or "")
        line = doc.strip()
        return {"mentions": [{"name": "amount", "line": 1, "quote": line}] if flag else []}

    router = Router(
        default_llm(), Path("/x"), use_cache=False, factory=factory_for(FakeProvider(data=model))
    )
    claims, _ = read_claims(router, config, ["docs/d.rst"], {"docs/d.rst": doc}.__getitem__, facts)
    assert sorted(c.name for c in claims.for_doc("docs/d.rst", "column")) == [
        "amount",
        "category",
        "date",
    ]


def test_text_naming_one_whole_group_leaves_nothing_out() -> None:
    # Seen live (monorepo sample): `board_value` holds the columns and the priorities; "a
    # priority: `low`, `normal` or `high`" does not leave out the columns.
    facts = FactSet()
    for name, kind in [("todo", "column"), ("doing", "column"), ("done", "column")]:
        facts.add(Fact("crd", name, {"name": name, "kind": kind}))
    for name in ("low", "normal", "high"):
        facts.add(Fact("crd", name, {"name": name, "kind": "priority"}))
    doc = "A card has a priority: `low`, `normal` or `high`.\n"
    claims = _claims("docs/c.md", "crd", doc, ["low", "normal", "high"])
    found = analyze(CONFIG, facts, claims, {"docs/c.md": doc.splitlines()})
    assert not [f for f in found if f.kind == "incomplete"]
    # Two of three priorities and one column is no whole group: still reported.
    mixed = "Cards go from `todo` with `low` or `high` priority.\n"
    claims = _claims("docs/c.md", "crd", mixed, ["todo", "low", "high"])
    found = analyze(CONFIG, facts, claims, {"docs/c.md": mixed.splitlines()})
    assert [f for f in found if f.kind == "incomplete"]


def test_text_that_named_a_whole_group_leaves_out_its_new_member() -> None:
    # Seen live (monorepo drift): "a priority: `low`, `normal` or `high`" after `urgent` was
    # added. A sentence of a few examples, with no new member, stays quiet.
    def board(*priorities: str) -> FactSet:
        facts = FactSet()
        for name in ("todo", "doing", "done"):
            facts.add(Fact("crd", name, {"name": name, "kind": "column"}))
        for name in priorities:
            facts.add(Fact("crd", name, {"name": name, "kind": "priority"}))
        return facts

    before = board("low", "normal", "high")
    after = board("low", "normal", "high", "urgent")
    doc = "A card has a priority: `low`, `normal` or `high`.\n"
    claims = _claims("docs/c.md", "crd", doc, ["low", "normal", "high"])
    found = analyze(
        CONFIG, after, claims, {"docs/c.md": doc.splitlines()}, diff_facts(before, after)
    )
    (finding,) = [f for f in found if f.kind == "incomplete"]
    assert finding.names == ["urgent"] and finding.new == ["urgent"]
    assert "(in running text, so maybe on purpose)" in describe(finding)
    found = analyze(CONFIG, after, claims, {"docs/c.md": doc.splitlines()})
    assert not [f for f in found if f.kind == "incomplete"]  # from scratch: nothing new


def test_a_route_with_a_query_string_is_that_route() -> None:
    # Seen live (monorepo sample): an example request `GET /cards?column=later`.
    routes = [Fact("route", "GET /cards"), Fact("route", "GET /cards/:id")]
    assert getattr(match_fact("GET /cards?column=later", routes), "name", None) == "GET /cards"
    assert getattr(match_fact("$BASE/cards?tag=x", routes), "name", None) == "GET /cards"
    assert match_fact("GET /boards?x=1", routes) is None


def test_a_table_row_with_a_whole_per_package_name_shows_it() -> None:
    # Seen live (monorepo sample): `lint (@pinboard/cli)` in one cell was not "shown", so the
    # docs PR summary said "layout only" for a table that gained the row.
    from docnevis.managed import _in_cells
    from docnevis.read.facts import identity

    fact = Fact("script", "lint (@pinboard/cli)")
    assert _in_cells(fact, {identity("lint (@pinboard/cli)"), identity("tsc -b")})
    assert not _in_cells(fact, {identity("lint (@pinboard/core)")})


def test_text_about_other_groups_leaves_nothing_out() -> None:
    # Seen live (pipx): "a tool table may set `suffix`, `apps`, ..." does not leave out the
    # `project` table's keys. A list of 6 of 7 resources sharing an API group still does.
    facts = FactSet()
    for name in ("suffix", "apps", "expose", "lock", "include-dependencies"):
        facts.add(Fact("crd", name, {"name": name, "table": "tool entry"}))
    facts.add(Fact("crd", "tools", {"name": "tools", "table": "tool.pipx"}))
    for name in ("name", "version", "dependencies", "requires-python"):
        facts.add(Fact("crd", name, {"name": name, "table": "project"}))
    names = ["suffix", "apps", "expose", "lock", "include-dependencies", "tools"]
    doc = "A `tools` table may set " + ", ".join(f"`{n}`" for n in names[:5]) + ".\\n"
    claims = _claims("docs/c.md", "crd", doc, names)
    found = analyze(CONFIG, facts, claims, {"docs/c.md": doc.splitlines()})
    assert not [f for f in found if f.kind == "incomplete"]
    crds = FactSet()
    for i in range(6):
        crds.add(Fact("crd", f"R{i}", {"name": f"R{i}", "group": "g.io"}))
    crds.add(Fact("crd", "R6", {"name": "R6", "group": "other.io"}))
    text = "Kinds: " + ", ".join(f"`R{i}`" for i in range(6)) + ".\\n"
    claims = _claims("docs/c.md", "crd", text, [f"R{i}" for i in range(6)])
    found = analyze(CONFIG, crds, claims, {"docs/c.md": text.splitlines()})
    assert [f.names for f in found if f.kind == "incomplete"] == [["R6"]]


def test_a_reference_built_from_the_code_documents_its_kinds() -> None:
    # pipx: docs/reference/cli.rst is `.. sphinx_argparse_cli::`, written from the parser
    # when the docs are built, so its flags are documented though the source names none.
    from docnevis.docformat import built_reference
    from docnevis.impact import built_references

    rst = "CLI\n===\n\n.. sphinx_argparse_cli::\n    :module: pipx.main\n    :func: build_parser\n"
    assert built_reference(rst) == "sphinx_argparse_cli"
    assert built_reference(".. click:: app.cli:main\n   :prog: app\n") == "click"
    assert built_reference("```{typer} app.main:app\n:prog: app\n```\n") == "typer"
    assert built_reference(":::{argparse}\n:module: app\n:::\n") == "argparse"
    assert built_reference("::: mkdocs-click\n    :module: app.cli\n") == "mkdocs-click"
    assert built_reference("Run `click` on the button.\n\n.. note:: argparse\n") is None
    config = Config(
        llm=default_llm(),
        fact_types={
            "flag": FactType(describe="flags", fields=["name"], look_in=["*"]),
            "env": FactType(describe="variables", fields=["name"], look_in=["*"]),
        },
        mappings=[Mapping(docs="docs/cli.rst", facts=["flag"])],
    )
    facts = _facts("--all-shells", "--leave-deps", fact_type="flag")
    facts.add(Fact("env", "PIPX_HOME", {"name": "PIPX_HOME"}))
    doc_lines = {"docs/cli.rst": rst.splitlines()}
    assert built_references(config, doc_lines) == {"docs/cli.rst": ["flag"]}
    findings = analyze(config, facts, ClaimSet(), doc_lines)
    assert [(f.kind, f.fact_type, f.names) for f in findings] == [
        ("undocumented", "env", ["PIPX_HOME"])
    ]
    plain = {"docs/cli.rst": ["CLI", "===", "", "See ``pipx --help``."]}
    assert {f.fact_type for f in analyze(config, facts, ClaimSet(), plain)} == {"env", "flag"}


def test_a_name_with_placeholders_is_a_pattern_not_an_unknown_item() -> None:
    # DocNevis on itself: the AI fix deleted "DOCNEVIS_PROVIDER_<NAME>_<SETTING> variables
    # ... change a provider for CI only" as naming a variable the code does not have.
    config = Config(
        llm=default_llm(),
        fact_types={"env": FactType(describe="env vars", fields=["name"], look_in=["*"])},
        mappings=[Mapping(docs="docs/a.md", facts=["env"])],
    )
    facts = _facts("DOCNEVIS_DEBUG", fact_type="env")
    line = "Set `DOCNEVIS_DEBUG`, or `DOCNEVIS_PROVIDER_<NAME>_<SETTING>` per provider."
    claims = ClaimSet()
    for name in ("DOCNEVIS_DEBUG", "DOCNEVIS_PROVIDER_<NAME>_<SETTING>"):
        claims.add(Claim("docs/a.md", "env", 1, name, line))
    findings = analyze(config, facts, claims, {"docs/a.md": [line]})
    assert [f.kind for f in findings] == []


def test_a_bare_option_under_a_commands_heading_is_that_commands() -> None:
    # DocNevis on itself: `--docs` in the `## ai-docs` section's table (whose row also says
    # "As for `check`") is the option of ai-docs, not of check.
    def opt(name: str, command: str) -> Fact:
        fact = Fact("opt", name, {"name": name, "command": command})
        fact.qualify("command")
        return fact

    known = [opt("--docs", "check"), opt("--docs", "ai-docs")]
    line = "| `--docs <folder>`, `--batch` | As for `check` |"
    assert match_fact("--docs <folder>", known, line, "ai-docs").name == "ai-docs --docs"
    assert match_fact("--docs", known, line, "Options").name == "check --docs"  # the line's


def test_an_example_of_a_pattern_the_doc_gives_is_not_unknown() -> None:
    # DocNevis on itself (CI): `DOCNEVIS_PROVIDER_LOCAL_BASE_URL`, an example of the pattern
    # `DOCNEVIS_PROVIDER_<NAME>_<SETTING>` the same page explains, was "not in the code".
    config = Config(
        llm=default_llm(),
        fact_types={"env": FactType(describe="env vars", fields=["name"], look_in=["*"])},
        mappings=[Mapping(docs="docs/a.md", facts=["env"])],
    )
    facts = _facts("DOCNEVIS_DEBUG", fact_type="env")
    doc = [
        "Override a provider with `DOCNEVIS_PROVIDER_<NAME>_<SETTING>`,",
        "for example `DOCNEVIS_PROVIDER_LOCAL_BASE_URL=http://gpu:11434`.",
        "Also `OTHER_THING`.",
    ]
    claims = ClaimSet()
    claims.add(Claim("docs/a.md", "env", 2, "DOCNEVIS_PROVIDER_LOCAL_BASE_URL", doc[1]))
    claims.add(Claim("docs/a.md", "env", 3, "OTHER_THING", doc[2]))
    findings = analyze(config, facts, claims, {"docs/a.md": doc})
    assert [f.names for f in findings if f.kind == "unknown"] == [["OTHER_THING"]]


def test_options_per_command_are_found_by_their_bare_names() -> None:
    # DocNevis on itself: an AI reading of docs/commands.md missed `--refresh` in the `run`
    # table and `--no-sections` in the `fix` table; the exact search looked only for the full
    # names (`run --refresh`), which no doc writes, so both looked undocumented.
    from docnevis.read.claims import exact_mentions

    def opt(name: str, command: str) -> Fact:
        fact = Fact("opt", name, {"name": name, "command": command})
        fact.qualify("command")
        return fact

    facts = FactSet()
    for fact in (opt("--refresh", "run"), opt("--sections", "fix"), opt("--docs", "check")):
        facts.add(fact)
    doc = [
        "## run",
        "| `--refresh <target>` | Ask again |",
        "## fix",
        "| `--no-sections` | Do not write new sections |",
        "## check",
        "| `--docs <folder>` | The docs |",
    ]
    config = Config(
        llm=default_llm(),
        fact_types={"opt": FactType(describe="options", fields=["name"], look_in=["*"])},
        mappings=[Mapping(docs="docs/a.md", facts=["opt"])],
    )
    claims = ClaimSet()
    for claim in exact_mentions("docs/a.md", "opt", "\n".join(doc), facts.of_type("opt")):
        claims.add(claim)
    assert analyze(config, facts, claims, {"docs/a.md": doc}) == []
    # Removed items are searched by their full names only: `check --docs` is not gone.
    assert (
        exact_mentions("docs/a.md", "opt", "\n".join(doc), [opt("--docs", "x")], loose=False) == []
    )


def test_the_parent_of_items_is_not_an_item() -> None:
    # DocNevis on itself: the commands table's `recipes` row (the parent of `recipes learn`,
    # `check` and `list`) was taken for `recipes check`, so the table looked like a list of all
    # commands leaving out two; then it was noted as a name the reading missed.
    def cmd(name: str, parent: str = "") -> Fact:
        fact = Fact("cmd", name, {"name": name, "parent": parent})
        fact.qualify("parent")
        return fact

    facts = FactSet()
    for fact in (
        cmd("init"),
        cmd("run"),
        cmd("fix"),
        *(cmd(s, "recipes") for s in ("learn", "check", "list")),
    ):
        facts.add(fact)
    doc = ["| `init` | a |", "| `run` | b |", "| `fix` | c |", "| `recipes` | d |"]
    config = Config(
        llm=default_llm(),
        fact_types={"cmd": FactType(describe="commands", fields=["name"], look_in=["*"])},
        mappings=[Mapping(docs="docs/a.md", facts=["cmd"])],
    )
    claims = ClaimSet()
    for n, name in enumerate(("init", "run", "fix", "recipes"), 1):
        claims.add(Claim("docs/a.md", "cmd", n, name, doc[n - 1]))
    unread: dict[tuple[str, str], list[str]] = {}
    findings = analyze(config, facts, claims, {"docs/a.md": doc}, None, lambda _t, _n: True, unread)
    assert [f.kind for f in findings if f.doc] == [] and unread == {}


def test_a_group_list_finding_says_plainly_what_the_items_share() -> None:
    # The README quotes this message (pipx's environment variables page); it read "leaves out
    # `PIPX_OUTPUT` (new), `USE_EMOJI`, which also has it".
    finding = Finding(
        "incomplete",
        "env_var",
        ["PIPX_OUTPUT", "USE_EMOJI"],
        "docs/environment-variables.md",
        22,
        70,
        "table",
        listed=[f"V{i}" for i in range(17)],
        new=["PIPX_OUTPUT"],
        group="kind: settable",
    )
    assert describe(finding) == (
        "This table names 17 `env_var` items with `kind: settable`, but not "
        "`PIPX_OUTPUT` (new) and `USE_EMOJI`, which have it too."
    )
    finding.names = ["USE_EMOJI"]
    assert describe(finding).endswith("but not `USE_EMOJI`, which has it too.")


def test_an_item_of_another_kind_the_doc_is_checked_for_is_not_missing() -> None:
    # DocNevis's getting-started page is checked for the program's environment variables and
    # for the install scripts' ones: `DOCNEVIS_DOWNLOAD_URL`, read as an `env` mention, was
    # "not in the code".
    config = Config(
        llm=default_llm(),
        fact_types={
            "env": FactType(describe="program env vars", fields=["name"], look_in=["a.py"]),
            "install": FactType(describe="installer vars", fields=["name"], look_in=["i.sh"]),
        },
        mappings=[Mapping(docs="docs/a.md", facts=["env", "install"])],
    )
    facts = FactSet()
    facts.add(Fact("env", "DOCNEVIS_DEBUG", {"name": "DOCNEVIS_DEBUG"}))
    facts.add(Fact("install", "DOCNEVIS_DOWNLOAD_URL", {"name": "DOCNEVIS_DOWNLOAD_URL"}))
    line = "Set `DOCNEVIS_DOWNLOAD_URL` for a mirror, or `NO_SUCH_VAR`."
    claims = ClaimSet()
    for name in ("DOCNEVIS_DOWNLOAD_URL", "NO_SUCH_VAR"):
        claims.add(Claim("docs/a.md", "env", 1, name, line))
    findings = analyze(config, facts, claims, {"docs/a.md": [line]})
    assert [f.names for f in findings if f.kind == "unknown"] == [["NO_SUCH_VAR"]]


def test_a_negated_flag_after_its_command_is_that_flag() -> None:
    # DocNevis's own docs: "`init --no-local`" was read as an unknown option, and an AI fix
    # replaced it with another option; `--no-local` is the negated form of init's `--local`.
    def opt(name: str, command: str) -> Fact:
        fact = Fact("opt", name, {"name": name, "command": command})
        fact.qualify("command")
        return fact

    known = [opt("--local", "init"), opt("--docs", "check")]
    assert match_fact("init --no-local", known).name == "init --local"
    assert match_fact("--no-local", known).name == "init --local"
    assert match_fact("init --no-such-flag", known) is None


def test_a_doc_route_with_other_parameter_names_is_the_route_of_that_shape() -> None:
    """Docs shorten path parameters (`{fcid}` for `{federationContextId}`): still that route,
    when one route of that method has that shape."""
    from docnevis.impact import match_fact
    from docnevis.read.facts import Fact

    routes = [
        Fact("api_route", n, {"name": n}, [])
        for n in ("GET /{federationContextId}/zones/{zoneId}", "POST /{federationContextId}/zones")
    ]
    assert match_fact("GET /{fcid}/zones/{zoneId}", routes) is routes[0]
    assert match_fact("GET /:fcid/zones/:zone", routes) is routes[0]
    assert match_fact("DELETE /{fcid}/zones/{zoneId}", routes) is None


def test_a_name_another_kinds_files_define_is_in_the_code() -> None:
    """sample-js: the README's `EXIT_OK` (the CLI's exit code, defined in src/cli.js) was read
    as a library export; the export files lack it, but the code has it ("code"), so it is not
    "not in the code", and no note says the export reading missed it (that is for names the
    kind's own files spell, "kind")."""
    from docnevis.read.facts import Evidence

    config = Config(
        llm=default_llm(),
        fact_types={"export": FactType(describe="exports", fields=["name"], look_in=["*.js"])},
        mappings=[Mapping(docs="README.md", facts=["export"])],
    )
    facts = FactSet()
    facts.add(Fact("export", "run", {"name": "run"}, [Evidence("src/index.js", 1, "run")]))
    line = "The CLI exits with `EXIT_OK` (0), `EXIT_GONE` and `helper`."
    claims = ClaimSet()
    for name in ("EXIT_OK", "EXIT_GONE", "helper"):
        claims.add(Claim("README.md", "export", 3, name, line))
    where = {"EXIT_OK": "code", "helper": "kind"}
    unread: dict[tuple[str, str], list[str]] = {}
    findings = analyze(
        config,
        facts,
        claims,
        {"README.md": ["# t", "", line]},
        None,
        lambda kind, name: where.get(name, ""),
        unread,
    )
    assert [f.names for f in findings if f.kind == "unknown"] == [["EXIT_GONE"]]
    assert unread == {("README.md", "export"): ["helper"]}


def test_only_code_like_names_count_when_other_kinds_files_spell_them() -> None:
    from docnevis.pipeline import _CODE_NAME

    assert all(_CODE_NAME.search(n) for n in ("EXIT_OK", "maxRetries", "v1beta1"))
    assert not any(_CODE_NAME.search(n) for n in ("File", "files", "ApplicationInstance"[:11]))


def test_a_flag_written_with_its_value_is_that_value() -> None:
    """fd's README writes `--color=always`; the item is the value `always` of `--color`."""
    values = [Fact("flag_value", n, {"name": n}) for n in ("--color always", "--color never")]
    assert match_fact("--color=always", values) is values[0]
    assert match_fact("--color=sometimes", values) is None


def test_names_made_only_of_symbols_are_items_of_their_own() -> None:
    """fd's placeholders `{}`, `{.}`, `{/}`, `{//}`, `{/.}`: each its own item, proved by its
    exact text (not inside a longer one) and matched exactly in docs."""
    from docnevis.read.evidence import has_whole_name
    from docnevis.read.facts import identity

    names = ["{}", "{.}", "{/}", "{//}", "{/.}"]
    assert len({identity(n) for n in names}) == 5
    assert has_whole_name("{/.}", 'AhoCorasick::new(["{}", "{/.}"])')
    assert not has_whole_name("{/}", 'f.write_str("{//}")')
    assert not has_whole_name("{.}", 'f.write_str("{/.}")')
    facts = [Fact("placeholder", n, {"name": n}) for n in names]
    assert match_fact("`{//}`", facts) is facts[3]
    assert match_fact("{x}", facts) is None


def test_a_list_of_the_items_marked_yes_is_that_groups_list() -> None:
    """fd's README shows the output of `fd -h`: the options with `short_help: yes`. It names
    half of all options, but the hidden ones are not missing from it; a new shown option is."""
    facts = FactSet()
    shown = ["--hidden", "--glob", "--type", "--size", "--count"]
    hidden = ["--quiet", "--prune", "--regex"]
    for name in shown + hidden:
        mark = "yes" if name in shown else "no"
        facts.add(Fact("crd", name, {"name": name, "short_help": mark}))
    doc = "```\nOptions:\n  -H, --hidden   x\n  -g, --glob   y\n  -t, --type <t>   z\n"
    doc += "  -S, --size <s>   w\n```\n"
    claims = _claims("docs/c.md", "crd", doc, ["--hidden", "--glob", "--type", "--size"])
    found = analyze(CONFIG, facts, claims, {"docs/c.md": doc.splitlines()})
    (finding,) = [f for f in found if f.kind == "incomplete"]
    assert finding.names == ["--count"] and finding.group == "short_help: yes"


def test_a_code_block_listing_one_group_is_that_groups_list_under_half_the_kind() -> None:
    """On GitHub the reading missed fd's `[pattern]` and `[path]`, so the `fd -h` block named
    23 of 50 options (under half): still the list of the options shown in short help."""
    facts = FactSet()
    shown = ["--hidden", "--glob", "--type", "--size", "--count"]
    hidden = ["--quiet", "--prune", "--regex", "--and", "--exact", "-1"]
    for name in shown + hidden:
        mark = "yes" if name in shown else "no"
        facts.add(Fact("crd", name, {"name": name, "short_help": mark}))
    doc = "```\nOptions:\n  -H, --hidden   x\n  -g, --glob   y\n  -t, --type <t>   z\n"
    doc += "  -S, --size <s>   w\n```\n"
    claims = _claims("docs/c.md", "crd", doc, ["--hidden", "--glob", "--type", "--size"])
    found = analyze(CONFIG, facts, claims, {"docs/c.md": doc.splitlines()})
    (finding,) = [f for f in found if f.kind == "incomplete"]
    assert finding.names == ["--count"] and finding.group == "short_help: yes"


def test_a_usage_line_mentions_its_arguments() -> None:
    from docnevis.read.claims import exact_mentions

    known = [Fact("arg", n, {"name": n}) for n in ("pattern", "path", "depth")]
    found = exact_mentions("README.md", "arg", "Usage: fd [OPTIONS] [pattern] [path]...\n", known)
    assert sorted(c.name for c in found) == ["path", "pattern"]


def test_a_pr_check_names_only_the_undocumented_items_the_change_added() -> None:
    from docnevis.impact import only_changes

    old_and_new = Finding("undocumented", "flag", ["--quiet", "--count"], new=["--count"])
    old_and_new.from_change = True
    (kept,) = only_changes([old_and_new, Finding("undocumented", "flag", ["--prune"])])
    assert kept.names == ["--count"]


def test_one_example_command_naming_several_options_is_no_list() -> None:
    """sample-js: `taskflow add ... -p <priority> -t work -d <due>` in a code block."""
    facts = FactSet()
    for name in ("-p", "-t", "-d", "-f", "--sort", "--title"):
        facts.add(Fact("crd", name, {"name": name, "type": "string"}))
    for name in ("--all", "--json"):
        facts.add(Fact("crd", name, {"name": name, "type": "boolean"}))
    doc = "```\ntaskflow add Write report -p <priority> -t work -d <due>\n```\n"
    claims = _claims("docs/c.md", "crd", doc, ["-p", "-t", "-d"])
    found = analyze(CONFIG, facts, claims, {"docs/c.md": doc.splitlines()})
    assert not [f for f in found if f.kind == "incomplete"]


def test_items_kept_out_of_the_docs_are_never_reported_missing() -> None:
    """fd's hidden options (`short_help: no`) are left out of its README on purpose:
    `keep_out_of_docs` keeps them out of "not documented" and of lists' missing items."""
    import yaml

    from docnevis.config import FactType

    raw = yaml.safe_load(
        "fields: [short_help]\nlook_in: [a]\ndescribe: d\nkeep_out_of_docs: {short_help: no}\n"
    )
    flag = FactType.model_validate(raw)  # YAML reads `no` as false
    config = Config(
        llm=default_llm(),
        fact_types={"crd": flag},
        mappings=[Mapping(docs="docs/c.md", facts=["crd"])],
    )
    facts = FactSet()
    for name, mark in (
        ("--hidden", "yes"),
        ("--glob", "yes"),
        ("--type", "yes"),
        ("--count", "yes"),
        ("--quiet", "no"),
        ("--prune", "no"),
    ):
        facts.add(Fact("crd", name, {"name": name, "short_help": mark}))
    doc = "- `--hidden`: a\n- `--glob`: b\n- `--type`: c\n"
    claims = _claims("docs/c.md", "crd", doc, ["--hidden", "--glob", "--type"])
    found = analyze(config, facts, claims, {"docs/c.md": doc.splitlines()})
    missing = sorted(n for f in found if f.kind in ("incomplete", "undocumented") for n in f.names)
    assert missing == ["--count", "--count"]  # once missing from the list, once undocumented
    with pytest.raises(ValueError, match="keep_out_of_docs names stability"):
        FactType(describe="d", fields=["name"], look_in=["a"], keep_out_of_docs={"stability": "x"})


def test_init_proposes_items_to_keep_out_of_the_docs() -> None:
    from docnevis.init import _kept_out

    fields = ["name", "short_help", "stability"]
    raw = [
        {"field": "short_help", "value": "no"},
        {"field": "stability", "value": "internal"},
        {"field": "stability", "value": "experimental"},
        {"field": "nope", "value": "x"},
    ]
    assert _kept_out(raw, fields) == {"short_help": "no", "stability": ["internal", "experimental"]}


def test_a_listed_item_with_a_slipped_mark_still_belongs_to_the_group() -> None:
    """A user's run read fd's `--type` as `short_help: no` (it has `hide_possible_values`):
    the `fd -h` block is still the list of the options shown in short help."""
    facts = FactSet()
    shown = ["--hidden", "--glob", "--size", "--follow", "--count"]
    for name in shown:
        facts.add(Fact("crd", name, {"name": name, "short_help": "yes"}))
    facts.add(Fact("crd", "--type", {"name": "--type", "short_help": "no"}))  # the slip
    for name in ("--quiet", "--prune", "--regex", "--and", "--exact", "-1", "--batch-size"):
        facts.add(Fact("crd", name, {"name": name, "short_help": "no"}))
    doc = "```\nOptions:\n  -H, --hidden   a\n  -g, --glob   b\n  -t, --type <t>   c\n"
    doc += "  -S, --size <s>   d\n  -L, --follow   e\n```\n"
    named = ["--hidden", "--glob", "--type", "--size", "--follow"]
    claims = _claims("docs/c.md", "crd", doc, named)
    found = analyze(CONFIG, facts, claims, {"docs/c.md": doc.splitlines()})
    (finding,) = [f for f in found if f.kind == "incomplete"]
    assert finding.names == ["--count"]


def test_a_pr_check_names_only_what_the_change_left_out_of_a_list() -> None:
    from docnevis.impact import only_changes

    old_gap = Finding(
        "incomplete",
        "flag",
        ["--count", "--max-results"],
        "README.md",
        1,
        9,
        "code",
        new=["--count"],
        from_change=True,
    )
    (kept,) = only_changes([old_gap])
    assert kept.names == ["--count"]


def test_changelogs_are_never_checked_against_todays_code() -> None:
    """fd's CHANGELOG says "Add `--ignore-contain` option": still true after the rename, so it
    is never flagged (a fix would rewrite history), and init does not offer it for mapping."""
    from docnevis.docformat import is_history_doc
    from docnevis.impact import removed_mentions

    for path in (
        "CHANGELOG.md",
        "docs/changelog.rst",
        "HISTORY.rst",
        "NEWS",
        "RELEASES.md",
        "changelog.d/1234.feature.md",
        "code:CHANGELOG.md",
        "docs/release-notes/1.0.md",
    ):
        assert is_history_doc(path), path
    for path in ("README.md", "docs/changes-to-make.md", "docs/news-feed.md"):
        assert not is_history_doc(path), path
    old = _facts("--ignore-contain", fact_type="crd")
    new = _facts("--ignore-containing", fact_type="crd")
    lines = {
        "CHANGELOG.md": ["- Add `--ignore-contain` option"],
        "README.md": ["Use `--ignore-contain` to skip folders"],
    }
    found = removed_mentions(CONFIG, diff_facts(old, new), new, lines)
    assert [f.doc for f in found] == ["README.md"]
