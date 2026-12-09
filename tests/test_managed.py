"""Managed regions: marked doc sections rebuilt from facts."""

from __future__ import annotations

from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from docnevis import cli
from docnevis.config import (
    Column,
    Config,
    ConfigError,
    FactType,
    ManagedRegion,
    Mapping,
    default_llm,
    dump_config,
    parse_config,
)
from docnevis.impact import Finding, add_managed, split_blocks
from docnevis.managed import (
    RegionError,
    find_regions,
    humanize,
    order_facts,
    render_region,
    update_doc,
)
from docnevis.read.facts import Fact, FactSet

DOC = """\
# Resources

<!-- docnevis:begin id=table -->
| Resource | Kind |
| -------- | ---- |
| Zone | `Zone` |
| Image | `Image` |
<!-- docnevis:end -->

Text in between stays as it is.

<!-- docnevis:begin id=tree -->
```text
Operator
├── ImageReconciler
└── ZoneReconciler
```
<!-- docnevis:end -->
"""

TABLE = ManagedRegion(
    id="table",
    fact_type="crd",
    columns=[
        Column(header="Resource", value="{{ display }}"),
        Column(header="Kind", value="`{{ name }}`"),
    ],
)
TREE = ManagedRegion(
    id="tree", fact_type="ctrl", template="tree", root="Operator", item="{{ name }}", fence="text"
)
MAPPING = Mapping(docs="docs/r.md", facts=["crd", "ctrl"], managed=[TABLE, TREE])


def _facts() -> FactSet:
    facts = FactSet()
    for name in ("Image", "Zone", "AvailabilityZone"):
        facts.add(Fact("crd", name, {"name": name, "group": "x.io"}))
    for name in ("ImageReconciler", "ZoneReconciler", "AvailabilityZoneReconciler"):
        facts.add(Fact("ctrl", name, {"name": name}))
    return facts


FIELDS = {"crd": ["name", "group"], "ctrl": ["name"]}


def test_find_regions_and_marker_problems() -> None:
    regions, problems = find_regions(DOC.split("\n"))
    assert [(r.id, r.begin, r.end) for r in regions] == [("table", 3, 8), ("tree", 12, 18)]
    assert problems == []
    _, problems = find_regions(
        ["<!-- docnevis:begin id=a -->", "<!-- docnevis:begin id=b -->", "x"]
    )
    assert any("starts inside" in p for p in problems) and any(
        "no docnevis:end" in p for p in problems
    )
    _, problems = find_regions(["<!-- docnevis:end -->"])
    assert problems == ["line 1: docnevis:end without a begin"]
    regions, problems = find_regions(
        [
            ".. docnevis:begin id=a",
            "x",
            ".. docnevis:end",
            "// docnevis:begin id=a",
            "// docnevis:end",
        ]
    )
    assert len(regions) == 2 and "used twice" in problems[0]


def test_humanize() -> None:
    assert humanize("AvailabilityZone") == "Availability Zone"
    assert humanize("APIServer") == "API Server"
    assert humanize("snake_case_name") == "snake case name"


def test_order_keeps_existing_order_and_appends_new() -> None:
    facts = _facts().of_type("crd")
    existing = "| Zone | `Zone` |\n| Image | `Image` |"
    assert [f.name for f in order_facts(facts, existing, "keep", {})] == [
        "Zone",
        "Image",
        "AvailabilityZone",
    ]
    assert [f.name for f in order_facts(facts, existing, "name", {})] == [
        "AvailabilityZone",
        "Image",
        "Zone",
    ]


def test_update_doc_rebuilds_regions_with_a_minimal_diff(tmp_path: Path) -> None:
    update = update_doc("docs/r.md", DOC, MAPPING, _facts(), FIELDS, tmp_path)
    assert update.changed == ["table", "tree"] and update.problems == []
    assert "| Availability Zone | `AvailabilityZone` |" in update.new
    assert "├── ZoneReconciler\n└── AvailabilityZoneReconciler\n```" in update.new
    assert "Text in between stays as it is." in update.new
    diff = update.diff()
    assert "+| Availability Zone | `AvailabilityZone` |" in diff
    assert "-└── ZoneReconciler" in diff and "+└── AvailabilityZoneReconciler" in diff
    # A second run changes nothing.
    again = update_doc("docs/r.md", update.new, MAPPING, _facts(), FIELDS, tmp_path)
    assert again.changed == [] and again.new == update.new


def test_update_doc_problems_leave_the_doc_unchanged(tmp_path: Path) -> None:
    broken = DOC.replace("<!-- docnevis:end -->\n\nText", "\nText", 1)
    update = update_doc("docs/r.md", broken, MAPPING, _facts(), FIELDS, tmp_path)
    assert update.new == broken and update.problems

    unknown = DOC.replace("id=tree", "id=other")
    update = update_doc("docs/r.md", unknown, MAPPING, _facts(), FIELDS, tmp_path)
    assert any("'other' is not in the config" in p for p in update.problems)
    assert any("'tree' is configured but has no markers" in p for p in update.problems)

    no_facts = FactSet()
    update = update_doc("docs/r.md", DOC, MAPPING, no_facts, FIELDS, tmp_path)
    assert update.new == DOC and any("left unchanged" in p for p in update.problems)


def test_list_default_columns_and_custom_template(tmp_path: Path) -> None:
    facts = _facts().of_type("crd")
    listed = render_region(
        ManagedRegion(id="l", template="list", order="name"), facts, ["name"], [], {}, tmp_path
    )
    assert listed == ["- `AvailabilityZone`", "- `Image`", "- `Zone`"]
    table = render_region(
        ManagedRegion(id="t", order="name"),
        facts,
        ["name", "group"],
        [],
        {"Zone": "The Zone"},
        tmp_path,
    )
    assert table[0] == "| Name | Group |"
    assert table[1] == "| --- | --- |"
    assert table[2] == "| AvailabilityZone | x.io |"

    (tmp_path / "t.j2").write_text(
        "{% for f in facts %}* {{ f.display }} ({{ f.group }})\n{% endfor %}"
    )
    custom = render_region(
        ManagedRegion(id="c", template="t.j2", order="name"), facts, [], [], {}, tmp_path
    )
    assert custom == ["* Availability Zone (x.io)", "* Image (x.io)", "* Zone (x.io)"]


def test_templates_are_sandboxed_and_stay_in_the_repo(tmp_path: Path) -> None:
    facts = _facts().of_type("crd")
    evil = ManagedRegion(id="e", template="list", item="{{ name.__class__.__mro__ }}")
    with pytest.raises(RegionError):
        render_region(evil, facts, [], [], {}, tmp_path)
    outside = ManagedRegion(id="o", template="../../etc/passwd")
    with pytest.raises(RegionError, match="not found in the repo"):
        render_region(outside, facts, [], [], {}, tmp_path)


def test_config_requires_fact_type_when_ambiguous() -> None:
    data = Config(llm=default_llm()).model_dump(mode="json")
    data["fact_types"] = {
        "a": {"describe": "d", "fields": ["name"], "look_in": ["*"]},
        "b": {"describe": "d", "fields": ["name"], "look_in": ["*"]},
    }
    data["mappings"] = [{"docs": "x.md", "facts": ["a", "b"], "managed": [{"id": "r"}]}]
    with pytest.raises(ConfigError, match="needs a fact_type"):
        parse_config(data)
    data["mappings"][0]["facts"] = ["a"]
    assert parse_config(data).mappings[0].managed[0].template == "table"


def test_markers_separate_blocks_and_findings_become_fixable(tmp_path: Path) -> None:
    lines = DOC.split("\n")
    kinds = [(b.first, b.kind) for b in split_blocks(lines)]
    assert (4, "table") in kinds and (13, "code") in kinds
    update = update_doc("docs/r.md", DOC, MAPPING, _facts(), FIELDS, tmp_path)
    inside = Finding("incomplete", "crd", ["AvailabilityZone"], "docs/r.md", 4, 7, "table")
    outside = Finding("incomplete", "crd", ["X"], "docs/r.md", 10, 10, "prose")
    findings = add_managed([inside, outside], [update])
    assert inside.fixable and not outside.fixable
    managed = [f for f in findings if f.kind == "managed"]
    assert [f.names for f in managed] == [["table"], ["tree"]]

    # On a PR check, a section counts as caused by the change when facts of its kind changed,
    # even with no finding inside it (say a field value the table shows).
    plain = add_managed([], [update])
    assert not any(f.from_change for f in plain)
    region_types = set(update.region_types.values())
    by_type = add_managed([], [update], changed_types=region_types)
    assert all(f.from_change for f in by_type if f.kind == "managed")


def test_update_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    (repo / "docs" / "r.md").write_text(DOC)
    config = Config(
        llm=default_llm(),
        fact_types={
            "crd": FactType(describe="d", fields=["name", "group"], look_in=["api/*"]),
            "ctrl": FactType(describe="d", fields=["name"], look_in=["ctrl/*"]),
        },
        mappings=[MAPPING],
    )
    (repo / ".docnevis.yml").write_text(dump_config(config))
    facts_file = tmp_path / "facts.json"
    _facts().save(facts_file)
    monkeypatch.setattr(cli, "out", Console(width=200))
    runner = CliRunner()
    base = ["update", str(repo), "--facts", str(facts_file)]

    result = runner.invoke(cli.app, [*base, "--check"])
    assert result.exit_code == 1 and "2 of 2 generated sections out of date" in result.output
    assert (repo / "docs" / "r.md").read_text() == DOC  # nothing written without --write

    result = runner.invoke(cli.app, [*base, "--write"])
    assert result.exit_code == 0 and "Updated 2 of 2 generated sections" in result.output
    assert "AvailabilityZoneReconciler" in (repo / "docs" / "r.md").read_text()

    result = runner.invoke(cli.app, [*base, "--check"])
    assert result.exit_code == 0 and "All 2 generated sections are up to date" in result.output


def test_generated_section_of_one_type_is_not_a_list_of_another(tmp_path: Path) -> None:
    update = update_doc("docs/r.md", DOC, MAPPING, _facts(), FIELDS, tmp_path)
    # The "table" region is built from crd facts; a ctrl "list" found inside it is not real.
    cross = Finding("incomplete", "ctrl", ["X"], "docs/r.md", 4, 7, "table")
    same = Finding("incomplete", "crd", ["AvailabilityZone"], "docs/r.md", 4, 7, "table")
    findings = add_managed([cross, same], [update])
    assert cross not in findings and same in findings and same.fixable

    up_to_date = update_doc("docs/r.md", update.new, MAPPING, _facts(), FIELDS, tmp_path)
    again = Finding("incomplete", "crd", ["Other"], "docs/r.md", 4, 8, "table")
    add_managed([again], [up_to_date])
    assert not again.fixable  # nothing to rebuild, so `update` would not fix it


def test_markers_must_be_whole_lines() -> None:
    lines = [
        "Text that mentions `docnevis:begin` and `docnevis:end` is not a marker.",
        "<!-- docnevis:begin id=a source=x -->",
        "  .. docnevis:begin id=b",
        "/* docnevis:end */",
        "# docnevis:end",
    ]
    regions, problems = find_regions(lines)
    assert problems == [
        "line 3: region 'b' starts inside 'a'",
        "line 5: docnevis:end without a begin",
    ]
    assert [(r.id, r.begin, r.end) for r in regions] == [("a", 2, 4)]


def test_columns_empty_in_every_row_are_left_out(tmp_path: Path) -> None:
    facts = _facts().of_type("crd")
    columns = [
        Column(header="Name", value="`{{ name }}`"),
        Column(header="Group", value="{{ fields.group }}"),
        Column(header="Notes", value="{{ fields.notes }}"),
        Column(header="Short", value="`{{ fields.short }}`"),
    ]
    table = render_region(
        ManagedRegion(id="t", order="name", columns=columns), facts, ["name"], [], {}, tmp_path
    )
    assert table[0] == "| Name | Group |"  # Notes and Short have no values


def test_cells_without_a_value_are_marked(tmp_path: Path) -> None:
    facts = [
        Fact("t", "all", {"name": "all", "kind": "target", "default": "n/a", "code": "none"}),
        Fact("t", "CC", {"name": "CC", "kind": "variable", "default": "cc", "code": "n/a"}),
        Fact("t", "clean", {"name": "clean", "kind": "target", "default": "", "code": ""}),
    ]
    columns = [
        Column(header="Name", value="`{{ name }}`"),
        Column(header="Kind", value="{{ fields.kind }}"),
        Column(header="Default", value="{{ fields.default }}"),
        Column(header="Code", value="{{ fields.code }}"),  # only placeholders: left out
    ]
    table = render_region(
        ManagedRegion(id="t", order="name", columns=columns), facts, ["name"], [], {}, tmp_path
    )
    assert table == [
        "| Name | Kind | Default |",
        "| --- | --- | --- |",
        "| `all` | target | n/a |",
        "| `CC` | variable | cc |",
        "| `clean` | target | - |",  # the AI gave nothing: a plain mark
    ]


def test_a_new_row_changes_one_line(tmp_path: Path) -> None:
    facts = _facts().of_type("crd")
    region = ManagedRegion(id="t", order="name")
    before = render_region(region, facts[:2], ["name", "group"], [], {}, tmp_path)
    after = render_region(region, facts, ["name", "group"], [], {}, tmp_path)
    assert [line for line in after if line not in before] == ["| Zone | x.io |"]


def test_an_up_to_date_generated_table_documents_its_facts(tmp_path: Path) -> None:
    facts = FactSet()
    for method, path in (("GET", "/notes"), ("POST", "/notes")):
        name = f"{method} {path}"
        facts.add(Fact("route", name, {"name": name, "method": method, "path": path}))
    mapping = Mapping(
        docs="docs/api.md",
        facts=["route"],
        managed=[
            ManagedRegion(
                id="routes",
                columns=[
                    Column(header="Method", value="{{ fields.method }}"),
                    Column(header="Path", value="{{ fields.path }}"),
                ],
            )
        ],
    )
    empty = "# API\n\n<!-- docnevis:begin id=routes -->\n<!-- docnevis:end -->\n"
    fields = {"route": ["name", "method", "path"]}
    current = update_doc("docs/api.md", empty, mapping, facts, fields, tmp_path).new
    assert "| GET | /notes |" in current  # the names never appear as one string

    def findings() -> list[Finding]:
        return [
            Finding("incomplete", "route", ["POST /notes"], "docs/api.md", 4, 6, "table"),
            Finding("undocumented", "route", ["GET /notes", "POST /notes"]),
        ]

    update = update_doc("docs/api.md", current, mapping, facts, fields, tmp_path)
    assert add_managed(findings(), [update]) == []  # up to date: artifacts dropped

    stale = update_doc("docs/api.md", empty, mapping, facts, fields, tmp_path)
    kinds = sorted(f.kind for f in add_managed(findings(), [stale]))
    assert kinds == ["incomplete", "managed", "undocumented"]  # out of date: still reported


def test_an_out_of_date_table_reports_only_what_it_does_not_show(tmp_path: Path) -> None:
    def routes(*names: str) -> FactSet:
        facts = FactSet()
        for name in names:
            method, path = name.split()
            facts.add(Fact("route", name, {"name": name, "method": method, "path": path}))
        return facts

    mapping = Mapping(
        docs="docs/api.md",
        facts=["route"],
        managed=[
            ManagedRegion(
                id="routes",
                columns=[
                    Column(header="Method", value="{{ fields.method }}"),
                    Column(header="Path", value="{{ fields.path }}"),
                ],
            )
        ],
    )
    fields = {"route": ["name", "method", "path"]}
    empty = "# API\n\n<!-- docnevis:begin id=routes -->\n<!-- docnevis:end -->\n"
    two = routes("GET /notes", "POST /notes")
    doc = update_doc("docs/api.md", empty, mapping, two, fields, tmp_path).new
    three = routes("GET /notes", "POST /notes", "GET /stats")
    update = update_doc("docs/api.md", doc, mapping, three, fields, tmp_path)
    assert update.changed == ["routes"]
    every = ["GET /notes", "POST /notes", "GET /stats"]
    findings = add_managed(
        [
            Finding("incomplete", "route", list(every), "docs/api.md", 4, 7, "table"),
            Finding("undocumented", "route", list(every), new=["GET /stats"]),
        ],
        [update],
    )
    by_kind = {f.kind: f.names for f in findings}
    assert by_kind == {
        "incomplete": ["GET /stats"],
        "undocumented": ["GET /stats"],
        "managed": ["routes"],
    }


def test_a_multi_line_value_keeps_its_lines_in_one_cell(tmp_path: Path) -> None:
    fact = Fact("t", "cover", {"name": "cover", "command": "mkdir -p bin\n\tgo test | tee\n\t"})
    columns = [
        Column(header="Target", value="`{{ name }}`"),
        Column(header="Command", value="{{ fields.command }}"),
    ]
    table = render_region(ManagedRegion(id="t", columns=columns), [fact], [], [], {}, tmp_path)
    assert table[2] == "| `cover` | mkdir -p bin<br>go test \\| tee |"


def test_shown_in_tells_flags_from_arguments() -> None:
    from docnevis.managed import shown_in

    facts = [Fact("flag", n, {"name": n}) for n in ("--limit", "limit", "--max", "--to")]
    body = ["| `--limit` | list |", "| `max` | arg |", "- `--to`"]
    assert shown_in(body, facts) == {"--limit", "--to"}
    # A list line with the flag does not show the argument of the same word, and back.
    assert shown_in(["- `--limit`", "- limit"], facts) == {"--limit", "limit"}
    assert shown_in(["- `--limit`"], facts) == {"--limit"}


def test_region_change_names_items_and_ignores_padding() -> None:
    from docnevis.managed import region_change

    facts = [Fact("cmd", n, {"name": n}, []) for n in ["add", "list", "count"]]
    old = [
        "| Command | Does |",
        "|---|---|",
        "| `add`  | Adds |",
        "| `list` | Lists |",
        "| `rm` | Drops |",
    ]
    new = ["| Command | Does |", "| --- | --- |", "| `add` | Adds |", "| `list` | Lists all |"]
    new.append("| `count` | Counts |")
    change = region_change(old, new, facts, "md")
    # `add` only lost padding (a compact rewrite), `list` changed, `rm` is gone.
    assert (change.added, change.changed, change.removed) == (["count"], ["list"], 1)
    rst_old = [
        ".. list-table::",
        "",
        "   * - Command",
        "     - Does",
        "   * - ``add``",
        "     - Adds",
    ]
    rst_new = [*rst_old, "   * - ``count``", "     - Counts"]
    change = region_change(rst_old, rst_new, facts, "rst")
    assert (change.added, change.changed, change.removed) == (["count"], [], 0)
    tree = region_change(["Root", "└── add"], ["Root", "├── add", "└── list"], facts, "md")
    assert tree.added == ["list"] and tree.changed == []


def test_a_rewritten_header_gets_a_compact_separator() -> None:
    """A padded table rewritten compact gets `| --- |` under its header, keeping alignment;
    a table whose header stays as it was keeps its separator as written (`|---|---|`)."""
    from docnevis.docformat import _render_pipe

    padded = ["| Resource   | Type   |", "| :--------- | -----: |", "| Federation | `Fed` |"]
    out = _render_pipe(["Resource", "Type"], [["Federation", "`Fed`"]], padded)
    assert out[:2] == ["| Resource | Type |", "| :--- | ---: |"]
    compact = ["| Resource | Type |", "|---|---|", "| Federation | `Fed` |"]
    out = _render_pipe(["Resource", "Type"], [["Federation", "`Fed`"]], compact)
    assert out[1] == "|---|---|"
