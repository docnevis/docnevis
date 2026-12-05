"""Docs written in reStructuredText and AsciiDoc: reading, generated sections, fixes."""

from __future__ import annotations

from pathlib import Path

import pytest

from docnevis.aidocs.llms import first_paragraph
from docnevis.config import Column, Config, FactType, ManagedRegion, Mapping, default_llm
from docnevis.docformat import (
    code_spans,
    doc_format,
    heading_lines,
    heading_title,
    parse_table,
    render_heading,
    render_table,
)
from docnevis.handedits import doc_edits, record_doc
from docnevis.impact import analyze, split_blocks
from docnevis.managed import shown_in, update_doc
from docnevis.outline import section_end, siblings, without_section
from docnevis.read.claims import ClaimSet, exact_mentions
from docnevis.read.facts import Evidence, Fact, FactSet
from docnevis.read.readings import Readings
from docnevis.write.prose import _check_edit


def _kinds(text: str, fmt: str) -> list[tuple[int, int, str]]:
    return [(b.first, b.last, b.kind) for b in split_blocks(text.split("\n"), fmt)]  # type: ignore[arg-type]


def test_formats_by_suffix() -> None:
    assert doc_format("docs/a.rst") == "rst" and doc_format("a.adoc") == "adoc"
    assert doc_format("README.md") == "md" and doc_format("notes.txt") == "md"


def test_code_spans_in_every_format() -> None:
    assert code_spans("Run ``add`` and ``list``.") == ["add", "list"]  # not " and "
    assert code_spans("Use `add` or `+list+`.") == ["add", "+list+"]
    assert code_spans("See `the guide <https://x.y>`_ and `name`_.") == []  # reST references
    # Found by fuzzing: what is left around a reference never joins into a span.
    assert code_spans("``0`1`0`_`") == []


RST = """\
Ledger
======

Commands
~~~~~~~~

- ``add``: adds a transaction
- ``list``: lists them
- ``top``: the largest expenses

#. first step
#. second step

.. note::

   A note about ``add``.

.. code-block:: console

   $ ledger add 5 food
   $ ledger list

Run it like this::

   ledger top -n 3

.. a comment
   that goes on

+---------+-------------+
| Command | Description |
+=========+=============+
| ``add`` | Adds.       |
+---------+-------------+

=======  ===========
Command  Description
=======  ===========
``add``  Adds.
=======  ===========
"""


def test_rst_blocks() -> None:
    blocks = _kinds(RST, "rst")
    assert (1, 2, "heading") in blocks and (4, 5, "heading") in blocks  # ~~~ is a title
    assert (7, 9, "list") in blocks
    assert (11, 12, "list") in blocks  # #. items are a list, not headings
    assert (18, 21, "code") in blocks  # the code-block directive, whole
    assert (25, 25, "code") in blocks  # the literal block after "::"
    assert not any(first == 27 for first, _, _ in blocks)  # the comment
    assert (30, 34, "table") in blocks  # a grid table is one table
    assert (36, 40, "table") in blocks  # and a simple table
    assert (16, 16, "prose") in blocks  # the note's body is text


ADOC = """\
= Ledger
:toc: left

== Commands

* `add`: adds a transaction
* `list`: lists them
* `top`: the largest expenses

// a comment
. first step
. second step

[source,console]
----
$ ledger add 5 food
$ ledger list
----

[cols="1,2"]
|===
|Command |Description

|`add` |Adds.

|`list` |Lists.
|===
"""


def test_adoc_blocks() -> None:
    blocks = _kinds(ADOC, "adoc")
    assert (1, 1, "heading") in blocks and (4, 4, "heading") in blocks
    assert (6, 8, "list") in blocks
    assert (11, 12, "list") in blocks  # ". item" lists, the comment above is not glued on
    assert (14, 18, "code") in blocks  # the listing with its [source] line
    assert (20, 27, "table") in blocks  # one table, blank lines and all
    assert not any(first == 2 for first, _, _ in blocks)  # the :toc: attribute


def test_headings_with_lines_and_sections() -> None:
    rst = ["Top", "===", "", "Add", "---", "", "Text.", "", "List", "----", "", "More.", ""]
    heads = heading_lines(rst, "rst")
    assert [(h.line, h.level, h.text, h.end) for h in heads] == [
        (1, 1, "Top", 2),
        (4, 2, "Add", 5),
        (9, 2, "List", 10),
    ]
    assert section_end(rst, heads[1], heads) == 7
    adoc = ["= Top", "", "== Add", "", "Text.", "", "== List", ""]
    assert [(h.line, h.level) for h in heading_lines(adoc, "adoc")] == [(1, 1), (3, 2), (7, 2)]
    facts = [Fact("cmd", n, {"name": n}) for n in ("add", "list", "top")]
    assert [h.text for h in siblings(rst, facts, "rst")] == ["Add", "List"]
    missing, _ = without_section(rst, facts, "rst")
    assert [f.name for f in missing] == ["top"]


def test_new_headings_match_their_siblings() -> None:
    rst = ["Add", "---", "", "Text.", ""]
    sib = heading_lines(rst, "rst")[0]
    assert render_heading("rst", sib, sib.level, "top") == ["top", "---"]
    over = heading_lines(["===", "Add", "===", ""], "rst")[0]
    assert render_heading("rst", over, over.level, "top") == ["===", "top", "==="]
    assert render_heading("adoc", None, 2, "top") == ["== top"]
    assert render_heading("md", None, 3, "top") == ["### top"]
    assert heading_title("### `top`") == "`top`"
    assert heading_title("top\n~~~") == "top" and heading_title("== top") == "top"


HEADERS = ["Command", "Description"]
ROWS = [["``add``", "Adds a transaction."], ["``cover``", "mkdir -p bin\ngo test ./..."]]


@pytest.mark.parametrize(
    ("fmt", "existing", "style"),
    [
        ("rst", [], "list-table"),
        ("rst", ["+---+", "| a |", "+===+", "| b |", "+---+"], "grid"),
        ("rst", ["===  ===", "a    b", "===  ===", "c    d", "===  ==="], "simple"),
        ("adoc", [], "rows"),
        (
            "adoc",
            ['[cols="2*",options="header"]', "|===", "|a", "|b", "", "|c", "|d", "|==="],
            "cells",
        ),
        ("md", [], "pipe"),
    ],
)
def test_tables_keep_their_form_and_read_back(fmt: str, existing: list[str], style: str) -> None:
    out = render_table(fmt, HEADERS, ROWS, existing)  # type: ignore[arg-type]
    table = parse_table(fmt, out)  # type: ignore[arg-type]
    assert table is not None and table.style == style
    assert table.header == HEADERS
    plain = [[c.replace("``", "`") for c in row] for row in table.rows]
    expected = [[c.replace("``", "`") for c in row] for row in ROWS]
    if fmt == "md":
        expected[1][1] = "mkdir -p bin<br>go test ./..."
    assert [[c.strip("`") for c in r] for r in plain] == [
        [c.strip("`") for c in r] for r in expected
    ]
    # Written again from itself: the same text (a second run changes nothing).
    assert render_table(fmt, HEADERS, ROWS, out) == out  # type: ignore[arg-type]


def test_an_empty_rst_cell_is_not_a_bullet() -> None:
    out = render_table("rst", ["A", "B"], [["x", "-"]])
    assert "     - \\-" in out


CMD = FactType(describe="commands", fields=["name", "description"], look_in=["cli.py"])


def _facts(*names: str) -> FactSet:
    facts = FactSet()
    for n in names:
        facts.add(
            Fact(
                "cmd",
                n,
                {"name": n, "description": f"Does {n}."},
                [Evidence("cli.py", 1, f'add_parser("{n}")')],
            )
        )
    return facts


MAPPING = {
    "rst": Mapping(
        docs="docs/cli.rst",
        facts=["cmd"],
        managed=[
            ManagedRegion(
                id="cmds",
                template="table",
                columns=[
                    Column(header="Command", value="`{{ name }}`"),
                    Column(header="Description", value="{{ description }}"),
                ],
            )
        ],
    ),
    "adoc": Mapping(
        docs="docs/cli.adoc",
        facts=["cmd"],
        managed=[ManagedRegion(id="cmds", template="list", item="`{{ name }}`")],
    ),
}


def test_generated_sections_in_rst_and_adoc(tmp_path: Path) -> None:
    rst = "CLI\n===\n\n.. docnevis:begin id=cmds\n.. docnevis:end\n\nAfter.\n"
    first = update_doc("docs/cli.rst", rst, MAPPING["rst"], _facts("add", "list"), {}, tmp_path)
    assert first.new.split("\n")[3:9] == [
        ".. docnevis:begin id=cmds",
        "",
        ".. list-table::",
        "   :header-rows: 1",
        "",
        "   * - Command",
    ]
    assert "   * - ``add``" in first.new and "     - Does add." in first.new
    again = update_doc(
        "docs/cli.rst", first.new, MAPPING["rst"], _facts("add", "list"), {}, tmp_path
    )
    assert again.changed == []  # stable
    more = update_doc(
        "docs/cli.rst", first.new, MAPPING["rst"], _facts("add", "list", "top"), {}, tmp_path
    )
    added = [line for line in more.new.split("\n") if line not in first.new.split("\n")]
    assert added == ["   * - ``top``", "     - Does top."]  # one row, nothing else moves

    adoc = "= CLI\n\n// docnevis:begin id=cmds\n// docnevis:end\n"
    out = update_doc("docs/cli.adoc", adoc, MAPPING["adoc"], _facts("add", "list"), {}, tmp_path)
    assert "* `add`\n* `list`" in out.new


def test_a_grid_table_a_person_wrote_stays_a_grid(tmp_path: Path) -> None:
    rst = (
        ".. docnevis:begin id=cmds\n\n"
        "+---------+-----------+\n| Command | Description |\n+=========+===========+\n"
        "| ``add`` | Does add. |\n+---------+-----------+\n\n.. docnevis:end\n"
    )
    out = update_doc("docs/cli.rst", rst, MAPPING["rst"], _facts("add", "list"), {}, tmp_path)
    table = parse_table("rst", out.new.split("\n"))
    assert table is not None and table.style == "grid"
    assert [r[0] for r in table.rows] == ["``add``", "``list``"]


def test_what_a_generated_rst_table_shows() -> None:
    body = render_table("rst", ["Method", "Path"], [["GET", "/notes"], ["POST", "/notes"]])
    routes = [Fact("route", n, {"name": n}) for n in ("GET /notes", "POST /notes", "GET /tags")]
    assert shown_in(body, routes, "rst") == {"GET /notes", "POST /notes"}


def test_hand_edits_in_an_rst_table(tmp_path: Path) -> None:
    config = Config(llm=default_llm(), fact_types={"cmd": CMD}, mappings=[MAPPING["rst"]])
    facts = _facts("add", "list")
    readings = Readings()
    for f in facts.of_type("cmd"):
        readings.values[("cmd", f.name)] = (f.name, "w", {"description": f.fields["description"]})
    rst = "CLI\n===\n\n.. docnevis:begin id=cmds\n.. docnevis:end\n"
    text = update_doc("docs/cli.rst", rst, MAPPING["rst"], facts, {}, tmp_path).new
    record_doc(readings, "docs/cli.rst", text)
    edited = text.replace("     - Does add.", "     - Adds one transaction.")
    edits = doc_edits(config, {"docs/cli.rst": edited}, facts, readings)
    assert [(e.item, e.field, e.kept) for e in edits] == [("add", "description", True)]
    assert readings.values[("cmd", "add")][2]["description"] == "Adds one transaction."


def test_an_incomplete_rst_list_is_found_and_a_code_example_is_not_a_list() -> None:
    config = Config(
        llm=default_llm(),
        fact_types={"cmd": CMD},
        mappings=[Mapping(docs="docs/cli.rst", facts=["cmd"])],
    )
    facts = _facts("add", "list", "top", "count")
    lines = RST.split("\n")
    claims = ClaimSet()
    for c in exact_mentions("docs/cli.rst", "cmd", RST, facts.of_type("cmd")):
        claims.add(c)
    findings = analyze(config, facts, claims, {"docs/cli.rst": lines})
    incomplete = [(f.first, f.last, f.block) for f in findings if f.kind == "incomplete"]
    assert (7, 9, "list") in incomplete  # the list leaves out count
    assert not any(first == 18 for first, _, _ in incomplete)  # the console example


def test_first_paragraph_of_rst_and_adoc() -> None:
    rst = ".. image:: badge.svg\n   :alt: build\n\nLedger\n======\n\nA small ``ledger`` tool.\n"
    assert first_paragraph(rst, "rst") == "A small ledger tool."
    adoc = "= Ledger\n:toc: left\n\nA small `ledger` tool, see link:docs/a.adoc[the guide].\n"
    assert first_paragraph(adoc, "adoc") == "A small ledger tool, see the guide."


def test_prose_edits_with_rst_literals() -> None:
    from tests.test_prose import CONFIG, INCOMPLETE
    from tests.test_prose import _facts as prose_facts

    doc = "# C\n\n## R\n\nThe operator manages ``Widget``, ``Gadget`` and ``Gizmo`` resources.\n"
    old = "``Widget``, ``Gadget`` and ``Gizmo`` resources"
    new = "``Widget``, ``Gadget``, ``Gizmo`` and ``Sprocket`` resources"
    assert _check_edit(INCOMPLETE, doc, old, new, ["Sprocket"], prose_facts()) is None
    assert CONFIG is not None


def test_paths_in_rst_and_adoc_marks() -> None:
    from docnevis.docpaths import _MARKED

    tokens = [
        next(g for g in m.groups() if g is not None)
        for line in ("See ``docs/a.rst``.", "See `+docs/b.adoc+` or *docs/c.adoc*.")
        for m in _MARKED.finditer(line)
    ]
    assert tokens == ["docs/a.rst", "docs/b.adoc", "docs/c.adoc"]


def test_new_pages_use_the_projects_doc_format(tmp_path: Path) -> None:
    from docnevis.repo import Inventory
    from docnevis.write.generate import Page, PageSection, _render_page, project_format

    (tmp_path / "docs").mkdir()
    (tmp_path / "README.md").write_text("# Ledger\n")
    for name in ("a.rst", "b.rst"):
        (tmp_path / "docs" / name).write_text("A\n=\n")
    assert project_format(Inventory.scan(tmp_path)) == "rst"
    config = Config(
        llm=default_llm(), fact_types={"cmd": CMD}, mappings=[Mapping(docs="README.md", facts=[])]
    )
    page = Page(
        "docs/cli.rst",
        "CLI",
        "The commands.",
        ["cmd"],
        [
            PageSection("Usage", "prose", body="Run ``ledger``."),
            PageSection("Commands", "reference", fact_type="cmd", columns=[("Command", "name")]),
        ],
    )
    text = _render_page(page, _facts("add"), config, tmp_path)
    lines = text.split("\n")
    assert lines[:3] == ["===", "CLI", "==="]
    assert "Usage\n-----" in text and "Commands\n--------" in text
    assert ".. docnevis:begin id=cli-cmd" in text and ".. docnevis:end" in text
    assert "   * - ``add``" in text
    assert [h.text for h in heading_lines(lines, "rst")] == ["CLI", "Usage", "Commands"]


def test_links_to_a_page_that_changed_format_are_found_and_fixed() -> None:
    from docnevis.docpaths import PathIndex, fix_paths, path_findings

    readme = [
        "- [docs/cli.md](docs/cli.md) covers the commands.",
        "- [Guide](docs/guide.md#usage) and [site](https://example.com/x.md).",
        "- See `the API <docs/api.md>`_ and link:docs/old.adoc[the old page].",
    ]
    index = PathIndex(
        files=["README.md", "docs/cli.rst", "docs/guide.adoc", "docs/api.rst", "src/a.py"],
        before=[],
        moves={},
    )
    found = path_findings({"README.md": readme}, index)
    assert [(f.names[0], f.detail, f.fixable) for f in found] == [
        ("docs/cli.md", "docs/cli.rst", True),
        ("docs/guide.md", "docs/guide.adoc", True),
        ("docs/api.md", "docs/api.rst", True),
        ("docs/old.adoc", "", False),
    ]
    fixed = fix_paths("\n".join(readme), found).split("\n")
    assert fixed[0] == "- [docs/cli.rst](docs/cli.rst) covers the commands."
    assert "[Guide](docs/guide.adoc#usage)" in fixed[1] and "https://example.com/x.md" in fixed[1]
    assert "`the API <docs/api.rst>`_" in fixed[2]
    # Relative to the doc: a page in docs/ links its neighbour without the folder.
    inside = path_findings({"docs/a.md": ["[CLI](cli.md)"]}, index)
    assert [(f.names[0], f.detail) for f in inside] == [("cli.md", "docs/cli.rst")]
    assert fix_paths("[CLI](cli.md)", [*inside]) == "[CLI](cli.rst)"


def test_rst_cells_that_look_like_markup_are_escaped() -> None:
    out = render_table("rst", ["Name", "Default"], [["``--description``", '""'], ["x", "- y"]])
    assert '     - \\""' in out and "     - \\- y" in out
    from docnevis.handedits import _decode

    assert _decode('\\""', "", "", "rst") == '""'


def test_kept_table_options_still_fit_the_columns() -> None:
    adoc = render_table(
        "adoc",
        ["A", "B", "C"],
        [["1", "2", "3"]],
        ['[cols="1,2"]', "|===", "|x |y", "", "|1 |2", "|==="],
    )
    assert adoc[0] == '[cols="3*"]'
    rst = render_table(
        "rst",
        ["A", "B", "C"],
        [["1", "2", "3"]],
        [".. list-table::", "   :header-rows: 1", "   :widths: 1 2", "", "   * - x", "     - y"],
    )
    assert not any(":widths:" in line for line in rst)


def test_rebuilt_values_and_tables_keep_their_shape() -> None:
    # DocNevis on itself: a docstring wrapped over three source lines became three `<br>`
    # lines in its table cell; a rebuild rewrote `|---|` as `| --- |`; a link to the heading
    # of `recipes learn` had a space in it.
    from docnevis.docformat import render_table
    from docnevis.managed import anchor
    from docnevis.read.valueformat import format_value

    wrapped = "Propose a config for a repository (the AI suggests),\n    mark the tables."
    assert format_value(wrapped, "oneline") == (
        "Propose a config for a repository (the AI suggests), mark the tables."
    )
    assert anchor("recipes learn") == "recipes-learn" and anchor("ai-docs") == "ai-docs"
    assert anchor("`GET /books`") == "get-books"
    existing = ["| Command | What |", "|---|---|", "| `a` | x |"]
    table = render_table("md", ["Command", "What"], [["`a`", "x"], ["`b`", "y"]], existing)
    assert table[1] == "|---|---|" and table[3] == "| `b` | y |"
    assert render_table("md", ["A"], [["x"]], existing)[1] == "| --- |"  # other column count
