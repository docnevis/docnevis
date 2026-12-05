"""Fuzz tests (Hypothesis) for the parsing of docs and DocNevis's markers: random and
almost-valid Markdown, reST and AsciiDoc must never crash a parser, and what DocNevis writes
must read back as it was written."""

from __future__ import annotations

import os
from itertools import pairwise

from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from docnevis.docformat import (
    code_spans,
    heading_lines,
    parse_table,
    region_markers,
    render_table,
    structure,
    without_code_spans,
)
from docnevis.handedits import _decode
from docnevis.impact import split_blocks
from docnevis.managed import BEGIN, END, find_regions, region_block, set_regions

FORMATS = ("md", "rst", "adoc")
# 150 examples per test in normal runs; DOCNEVIS_FUZZ=deep tries 3,000 (about a minute).
# In CI the same cases every run (a change is not failed by a case unrelated to it); local
# runs draw new ones, which is how new problems are found.
settings.register_profile(
    "normal",
    max_examples=150,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    derandomize=bool(os.environ.get("CI")),
)
settings.register_profile(
    "deep", max_examples=3000, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.load_profile(os.environ.get("DOCNEVIS_FUZZ", "normal"))
FUZZ = settings()

words = st.text(alphabet=st.characters(codec="utf-8", exclude_categories=("Cs", "Cc")), max_size=20)
ids = st.from_regex(r"[A-Za-z0-9_.-]{1,8}", fullmatch=True)


def _marker_lines(fmt: str) -> st.SearchStrategy[str]:
    return ids.map(lambda i: region_markers(fmt, i)[0]) | st.just(region_markers(fmt, "x")[1])


# Lines that look like the pieces of real docs, so the parsers get past their first checks.
PIECES = {
    "md": [
        "# {}",
        "## {}",
        "### {}",
        "- {}",
        "* {}",
        "1. {}",
        "  - {}",
        "| {} | {} |",
        "|---|---|",
        "| --- | :-: |",
        "```",
        "```{}",
        "~~~",
        "    {}",
        "<!-- {} -->",
        "> {}",
        "`{}`",
        "**{}**",
        "[{}]({})",
        "{}",
        "",
    ],
    "rst": [
        "{}",
        "=====",
        "-----",
        "~~~~~",
        "{}::",
        "   {}",
        ".. {}",
        ".. list-table::",
        "   :header-rows: 1",
        "   * - {}",
        "     - {}",
        "+---+---+",
        "| {} | {} |",
        "+===+===+",
        "=== ===",
        "{} {}",
        ".. code-block:: {}",
        "#. {}",
        "- {}",
        "``{}``",
        "",
    ],
    "adoc": [
        "= {}",
        "== {}",
        "=== {}",
        "|===",
        "| {} | {}",
        "|{}",
        '[cols="1,1"]',
        "----",
        "....",
        "// {}",
        ":{}: {}",
        "* {}",
        ". {}",
        "{} +",
        "`{}`",
        "[source,{}]",
        "",
    ],
}


@st.composite
def docs(draw: st.DrawFn, fmt: str) -> list[str]:
    lines = []
    for _ in range(draw(st.integers(0, 40))):
        kind = draw(st.integers(0, 9))
        if kind == 0:
            lines.append(draw(_marker_lines(fmt)))
        elif kind == 1:
            lines.append(draw(words))  # anything at all
        else:
            piece = draw(st.sampled_from(PIECES[fmt]))
            lines.append(piece.format(*(draw(words) for _ in range(piece.count("{}")))))
    return lines


@FUZZ
@given(st.data())
def test_no_parser_crashes_on_any_doc(data: st.DataObject) -> None:
    for fmt in FORMATS:
        lines = data.draw(docs(fmt), label=fmt)
        text = "\n".join(lines)
        blocks = split_blocks(lines, fmt)  # type: ignore[arg-type]
        # Blocks are in order, inside the doc, and never overlap.
        for a, b in pairwise(blocks):
            assert a.last < b.first
        assert all(1 <= b.first <= b.last <= len(lines) for b in blocks)
        for h in heading_lines(lines, fmt):  # type: ignore[arg-type]
            assert 1 <= h.start <= h.line <= h.end <= len(lines)
        structure(lines, fmt)  # type: ignore[arg-type]
        for span in code_spans(text):
            assert span in text
        without_code_spans(text)
        parse_table(fmt, lines)  # type: ignore[arg-type]


@FUZZ
@given(st.data())
def test_found_regions_are_well_formed(data: st.DataObject) -> None:
    lines = data.draw(docs(data.draw(st.sampled_from(FORMATS))))
    regions, problems = find_regions(lines)
    for region in regions:
        assert BEGIN.search(lines[region.begin - 1]) and END.search(lines[region.end - 1])
        assert region.begin < region.end
    for a, b in pairwise(regions):
        assert a.end < b.begin  # never nested or overlapping
    if not problems:
        assert len({r.id for r in regions}) == len(regions)


@FUZZ
@given(
    fmt=st.sampled_from(FORMATS),
    before=st.lists(words, max_size=6),
    after=st.lists(words, max_size=6),
    old=st.lists(words, max_size=5),
    new=st.lists(words, max_size=5),
    region_id=ids,
)
def test_rewriting_a_region_changes_only_that_region(
    fmt: str,
    before: list[str],
    after: list[str],
    old: list[str],
    new: list[str],
    region_id: str,
) -> None:
    # Text that happens to look like a marker is not plain text: leave such cases out.
    plain = [ln for ln in before + after + old + new if BEGIN.search(ln) or END.search(ln)]
    if plain:
        return
    lines = [*before, *region_block(region_id, old, fmt), *after]  # type: ignore[arg-type]
    text, missing, problems = set_regions("\n".join(lines), {region_id: new})
    assert not problems and missing == []
    out = text.split("\n")
    assert out[: len(before)] == before  # untouched around the region
    assert out[len(out) - len(after) :] == after if after else True
    (region,) = find_regions(out)[0]
    assert region.body(out) == new


# Cell values as DocNevis writes them: never empty (an empty cell is written "-"), and read
# back through the same decoding the hand-edit check uses.
cells = (
    st.text(
        alphabet=st.characters(
            codec="utf-8", exclude_categories=("Cs", "Cc", "Zl", "Zp"), exclude_characters="\t"
        ),
        max_size=12,
    )
    .map(str.strip)
    .filter(lambda c: c not in ("", "-") and "<br>" not in c and "``" not in c)
)
STYLES = {"md": [None], "rst": [None, "grid", "simple"], "adoc": [None, "cells"]}


@FUZZ
@given(st.data())
def test_every_table_form_reads_back_as_written(data: st.DataObject) -> None:
    fmt = data.draw(st.sampled_from(FORMATS))
    style = data.draw(st.sampled_from(STYLES[fmt]))
    width = data.draw(st.integers(1, 4))
    headers = data.draw(st.lists(cells, min_size=width, max_size=width))
    rows = data.draw(
        st.lists(st.lists(cells, min_size=width, max_size=width), min_size=1, max_size=4)
    )
    # The form to keep, as an existing table in that form would give it.
    existing = render_table(fmt, ["a", "b"], [["1", "2"]])  # type: ignore[arg-type]
    if style == "grid":
        existing = ["+---+---+", "| a | b |", "+===+===+", "| 1 | 2 |", "+---+---+"]
    elif style == "simple":
        existing = ["=  =", "a  b", "=  =", "1  2", "=  ="]
    elif style == "cells":
        existing = ['[cols="2*"]', "|===", "|a", "|b", "", "|1", "|2", "|==="]
    body = render_table(fmt, headers, rows, existing)  # type: ignore[arg-type]
    table = parse_table(fmt, body)  # type: ignore[arg-type]
    assert table is not None, body
    assert [_decode(c, "", "", fmt) for c in table.header] == headers, body  # type: ignore[arg-type]
    read = [[_decode(c, "", "", fmt) for c in row] for row in table.rows]  # type: ignore[arg-type]
    assert read == rows, body


names = st.from_regex(r"[a-z][a-z0-9-]{0,8}", fullmatch=True)


@FUZZ
@given(
    fmt=st.sampled_from(FORMATS),
    items=st.dictionaries(names, st.tuples(cells, cells), min_size=1, max_size=5),
)
# Found: a description naming another item ("c") moved that item's row in a reST list-table.
@example(fmt="rst", items={"a": ("0", "c"), "b": ("0", "0"), "c": ("0", "0")})
@example(fmt="adoc", items={"a": ("0", "c"), "b": ("0", "0"), "c": ("0", "0")})
def test_a_rebuilt_table_is_stable_and_never_a_hand_edit(
    fmt: str, items: dict[str, tuple[str, str]]
) -> None:
    # Values with code, pipes, markup or other scripts: what DocNevis writes into a table it
    # must read back as its own (no "edited by hand"), and a second rebuild changes nothing.
    from pathlib import Path

    from docnevis.config import Column, Config, FactType, ManagedRegion, Mapping, default_llm
    from docnevis.handedits import doc_edits, record_doc
    from docnevis.managed import update_doc
    from docnevis.read.facts import Fact, FactSet
    from docnevis.read.readings import Readings

    doc = f"docs/cli.{fmt}"
    columns = [
        Column(header="Command", value="`{{ name }}`"),
        Column(header="Default", value="{{ default }}"),
        Column(header="Description", value="{{ description }}"),
    ]
    mapping = Mapping(
        docs=doc,
        facts=["cmd"],
        managed=[ManagedRegion(id="cmds", template="table", columns=columns)],
    )
    kind = FactType(describe="c", fields=["name", "default", "description"], look_in=["*"])
    config = Config(llm=default_llm(), fact_types={"cmd": kind}, mappings=[mapping])
    facts, readings = FactSet(), Readings()
    for name, (default, description) in items.items():
        facts.add(Fact("cmd", name, {"name": name, "default": default, "description": description}))
        readings.values[("cmd", name)] = (name, "w", {"description": description})
    begin, end = region_markers(fmt, "cmds")  # type: ignore[arg-type]
    blank = [""] if fmt == "rst" else []
    text = "\n".join(["Title", "", begin, *blank, end, ""])
    fields = {"cmd": kind.fields}
    first = update_doc(doc, text, mapping, facts, fields, Path("/x"))
    assert not first.problems, first.problems
    second = update_doc(doc, first.new, mapping, facts, fields, Path("/x"))
    assert second.new == first.new  # stable
    record_doc(readings, doc, first.new)
    assert doc_edits(config, {doc: first.new}, facts, readings) == [], first.new


def test_what_the_fuzzing_found() -> None:
    from docnevis.handedits import _decode as decode

    # An AsciiDoc table whose first line has no cells crashed the parser.
    assert parse_table("adoc", ["|===", "= ", "", "|==="]) is None
    # One column of a reST simple table reads as a section title: a grid is written instead.
    body = render_table("rst", ["name"], [["add"]], ["=  =", "a  b", "=  =", "1  2", "=  ="])
    table = parse_table("rst", body)
    assert body[0].startswith("+") and table is not None and table.rows == [["add"]]
    # reST cells: a leading backslash, a pipe, a `|x` that is not a line block, and code.
    for value in ("\\0", "\\|", "|0", "`0`", "a | b"):
        body = render_table("rst", ["h"], [[value]])
        table = parse_table("rst", body)
        assert table is not None and decode(table.rows[0][0], "", "", "rst") == value, body
    # A pipe after a backslash in AsciiDoc was un-escaped twice (found on Windows' run).
    for value in ("\\|", "a|b", "x\\"):
        table = parse_table("adoc", render_table("adoc", ["h"], [[value]]))
        assert table is not None and decode(table.rows[0][0], "", "", "adoc") == value
    # One AsciiDoc column, a row per line: the first line before a blank one is the header.
    table = parse_table("adoc", ["|===", "|name", "", "|add", "|list", "|==="])
    assert table is not None and table.header == ["name"] and table.rows == [["add"], ["list"]]
