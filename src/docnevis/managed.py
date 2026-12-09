"""Managed regions: marked sections of docs that DocNevis rebuilds from facts.

A region starts at a line containing `docnevis:begin id=<id>` and ends at the next line
containing `docnevis:end`. The markers can sit in any comment syntax, for example
`<!-- docnevis:begin id=x -->` in Markdown or HTML, `.. docnevis:begin id=x` in reST, or
`// docnevis:begin id=x` in AsciiDoc. Everything between the markers is replaced.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jinja2 import TemplateError
from jinja2.sandbox import SandboxedEnvironment

from docnevis.config import Column, ManagedRegion, Mapping
from docnevis.docformat import (
    Format,
    doc_format,
    parse_table,
    region_markers,
    render_fence,
    render_list,
    render_table,
    wrap_region,
)
from docnevis.read.evidence import names_item
from docnevis.read.facts import Fact, FactSet, identity

# A marker is a whole line: optional comment syntax around the marker text and nothing else,
# so prose that merely mentions the markers is not mistaken for one.
_COMMENT = r"(?:<!--|\.\.|//|#|/\*|;|--)?"
_CLOSE = r"(?:-->|\*/)?"
BEGIN = re.compile(rf"^\s*{_COMMENT}\s*docnevis:begin\s+id=([A-Za-z0-9_.-]+)[^>]*?\s*{_CLOSE}\s*$")
END = re.compile(rf"^\s*{_COMMENT}\s*docnevis:end\s*{_CLOSE}\s*$")

# Templates can come from the repository being checked (for example in a pull request), so
# they run in Jinja's sandbox: no access to files, imports or Python internals.
_env = SandboxedEnvironment(autoescape=False, keep_trailing_newline=True)


def anchor(text: str) -> str:
    """The id a heading gets on GitHub and most renderers: `recipes learn` is `recipes-learn`,
    so a template can link an item's own section: `[{{ name }}](#{{ name | anchor }})`."""
    kept = re.sub(r"[^\w\- ]", "", str(text).strip().lower())
    return kept.replace(" ", "-")


_env.filters["anchor"] = anchor


class RegionError(Exception):
    pass


@dataclass(frozen=True)
class Region:
    id: str
    begin: int  # 1-based line of the begin marker
    end: int  # 1-based line of the end marker

    def body(self, lines: list[str]) -> list[str]:
        return lines[self.begin : self.end - 1]


def find_regions(lines: list[str]) -> tuple[list[Region], list[str]]:
    """The regions in a doc, and problems with the markers (unclosed, nested, duplicate)."""
    regions: list[Region] = []
    problems: list[str] = []
    open_id: str | None = None
    open_line = 0
    for n, line in enumerate(lines, 1):
        begin = BEGIN.search(line)
        if begin:
            if open_id is not None:
                problems.append(f"line {n}: region {begin.group(1)!r} starts inside {open_id!r}")
                continue
            open_id, open_line = begin.group(1), n
        elif END.search(line):
            if open_id is None:
                problems.append(f"line {n}: docnevis:end without a begin")
                continue
            regions.append(Region(open_id, open_line, n))
            open_id = None
    if open_id is not None:
        problems.append(f"line {open_line}: region {open_id!r} has no docnevis:end")
    seen: set[str] = set()
    for region in regions:
        if region.id in seen:
            problems.append(f"line {region.begin}: region id {region.id!r} is used twice")
        seen.add(region.id)
    return regions, problems


def humanize(name: str) -> str:
    """ "AvailabilityZone" -> "Availability Zone", "APIServer" -> "API Server"."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name)
    return re.sub(r"[_\s]+", " ", spaced).strip()


def _context(fact: Fact, display_names: dict[str, str]) -> dict[str, Any]:
    return {
        **fact.fields,
        "fields": fact.fields,
        "name": fact.name,
        "display": display_names.get(fact.name) or humanize(fact.name),
    }


def _render(source: str, context: dict[str, Any]) -> str:
    try:
        return _env.from_string(source).render(**context)
    except TemplateError as e:
        raise RegionError(f"template {source!r}: {e}. Fix it in .docnevis.yml.") from e


# What starts a row or item before its first cell: table bars, list marks, tree branches,
# reST list-table marks, and code or bold marks around the name.
_LEAD = re.compile(r"^[\s|*+#.\-│├└─]*(?:\d+[.)]\s+)?[`*_]*")


def _position(fact: Fact, text: str, display: str) -> int | None:
    """Where the doc lists an item: the row or line that starts with its name (written with
    or without its dashes), else the first place that names it."""
    offset = 0
    names = [fact.name, display, fact.name.lstrip("-")]
    for line in text.split("\n"):
        lead = _LEAD.match(line)
        rest = line[lead.end() if lead else 0 :]
        for candidate in names:
            if candidate and re.match(rf"{re.escape(candidate)}(?![A-Za-z0-9_-])", rest):
                return offset
        offset += len(line) + 1
    for candidate in (fact.name, display):
        m = re.search(rf"(?<![A-Za-z0-9]){re.escape(candidate)}(?![A-Za-z0-9])", text)
        if m:
            return m.start()
    return None


def order_facts(
    facts: list[Fact], existing: str, order: str, display_names: dict[str, str]
) -> list[Fact]:
    """Keep the order the doc already uses, so the change is as small as possible; facts the
    doc does not list yet go at the end, by name."""
    by_name = sorted(facts, key=lambda f: f.name.lower())
    if order == "name":
        return by_name
    placed: list[tuple[int, Fact]] = []
    new: list[tuple[int, Fact]] = []
    for fact in by_name:
        pos = _position(fact, existing, display_names.get(fact.name) or humanize(fact.name))
        (new if pos is None else placed).append((pos or 0, fact))
    return [f for _, f in sorted(placed, key=lambda p: p[0])] + [f for _, f in new]


# Shown in a table cell the code gives no value for (when the AI did not say "none" or "n/a").
EMPTY_CELL = "-"
_PLACEHOLDERS = frozenset({"", "-", "none", "n/a"})


def _has_value(cell: str) -> bool:
    return cell.strip(" `*_").lower() not in _PLACEHOLDERS


def _cell(text: str) -> str:
    """A cell value: each line of a multi-line value (a Make recipe) trimmed. Each format
    writes the lines its own way (`<br>` in Markdown, a line block in reST, ` +` in AsciiDoc)."""
    return "\n".join(line.strip() for line in text.split("\n") if line.strip())


def _table(
    columns: list[Column],
    contexts: list[dict[str, Any]],
    fmt: Format = "md",
    existing: list[str] | None = None,
) -> list[str]:
    rows = [[_cell(_render(c.value, ctx)) for c in columns] for ctx in contexts]
    headers = [c.header for c in columns]
    # A column with no value in any row says nothing; leave it out. A cell holding only
    # formatting (an empty `{{ x }}` renders as two backticks) counts as empty, and so does a
    # placeholder ("none", "n/a").
    keep = [i for i in range(len(columns)) if not rows or any(_has_value(r[i]) for r in rows)]
    headers = [headers[i] for i in keep]
    # In a column that has values, an empty cell shows EMPTY_CELL, so it does not look like
    # missing data.
    rows = [[r[i] if r[i].strip(" `*_") else EMPTY_CELL for i in keep] for r in rows]
    # In the doc's own form: Markdown rows without padding (a new or longer value changes
    # only its own line in a diff), and a reST or AsciiDoc table as the section has it.
    return render_table(fmt, headers, rows, existing)


def default_columns(fields: list[str]) -> list[Column]:
    names = list(dict.fromkeys(["name", *fields]))
    return [
        Column(
            header=humanize(f).capitalize(),
            value="{{ name }}" if f == "name" else f"{{{{ fields.{f} }}}}",
        )
        for f in names
    ]


_FRAME = re.compile(r"^\s*(\.\. [\w:-]+::|:[\w-]+:|\[.*\]\s*$|\|===)")


def render_region(
    cfg: ManagedRegion,
    facts: list[Fact],
    fields: list[str],
    existing: list[str],
    display_names: dict[str, str],
    repo_root: Path,
    fmt: Format = "md",
) -> list[str]:
    # The order the doc already uses, read from its content, not from a table's directive
    # and options (".. list-table::" names no command `list`).
    content = [line for line in existing if not _FRAME.match(line)]
    table = parse_table(fmt, existing) if cfg.template == "table" else None
    if table is not None and table.rows:
        # Only each row's first cell: a description that names another item (reST's
        # `- list` line, an AsciiDoc cell per line) must not move that item's row.
        content = [row[0] for row in table.rows if row]
    ordered = order_facts(facts, "\n".join(content), cfg.order, display_names)
    contexts = [_context(f, display_names) for f in ordered]
    if cfg.template == "table":
        out = _table(cfg.columns or default_columns(fields), contexts, fmt, existing)
    elif cfg.template == "list":
        out = _as_wrapped(render_list(fmt, [_render(cfg.item, ctx) for ctx in contexts]), existing)
    elif cfg.template == "tree":
        items = [_render(cfg.item, ctx) for ctx in contexts]
        out = [cfg.root] if cfg.root else []
        out += [("└── " if i == len(items) - 1 else "├── ") + item for i, item in enumerate(items)]
    else:
        path = (repo_root / cfg.template).resolve()
        if not path.is_relative_to(repo_root.resolve()) or not path.is_file():
            raise RegionError(
                f"region {cfg.id!r}: template {cfg.template!r} not found in the repo. Use table, "
                "list or tree, or the path of a Jinja2 file in the code repository."
            )
        text = _render(path.read_text(encoding="utf-8"), {"facts": contexts, "region": cfg.id})
        out = text.rstrip("\n").split("\n")
    if cfg.fence is not None:
        out = render_fence(fmt, cfg.fence, out)
    elif fmt == "rst" and cfg.template == "tree":
        out = render_fence(fmt, "", out)  # lines of a tree run together in a reST paragraph
    return wrap_region(fmt, out)


_LIST_ENTRY = re.compile(r"^\s*(?:[-*+]|\d+[.)]|#\.)\s")


def _as_wrapped(rendered: list[str], existing: list[str]) -> list[str]:
    """Each rendered entry whose text is the same as an existing entry's, wrapped over several
    lines by its author, keeps those lines: a rebuild that changes nothing in it must not
    reflow it."""
    entries: dict[str, list[str]] = {}
    current: list[str] = []
    for line in [*existing, ""]:
        if _LIST_ENTRY.match(line) or not line.strip():
            if current:
                entries.setdefault(" ".join(" ".join(current).split()), list(current))
            current = [line] if line.strip() else []
        elif current and line[:1].isspace():
            current.append(line)
        else:
            current = []
    out: list[str] = []
    for line in rendered:
        out += entries.get(" ".join(line.split()), [line])
    return out


def _cells(line: str) -> set[str]:
    return {identity(c.strip(" `*")) for c in line.strip().strip("|").split("|")}


_FLAG = re.compile(r"(?<![\w-])--?\w[\w-]*")


def shown_in(body: list[str], facts: list[Fact], fmt: Format = "md") -> set[str]:
    """Names of the facts a generated section's text shows: a table row whose
    cells hold every word of the name (a route split into Method and Path columns), or
    another line that names it as whole words. A flag ("--limit") and an argument of the
    same word ("limit") are told apart by the dashes."""
    table = parse_table(fmt, body) if fmt != "md" else None
    if table is not None:
        rows = [{identity(c.strip(" `*")) for c in row} for row in [table.header, *table.rows]]
        plain = [line for i, line in enumerate(body) if i not in set(table.lines)]
    else:
        rows = [_cells(line) for line in body if line.strip().startswith("|")]
        plain = [line for line in body if not line.strip().startswith("|")]
    shown = set()
    for fact in facts:
        dashed = fact.name.strip(" `").startswith("-")
        if any(_in_cells(fact, cells) for cells in rows) or any(
            names_item(fact.name, line if dashed else _FLAG.sub(" ", line)) for line in plain
        ):
            shown.add(fact.name)
    return shown


@dataclass
class RegionChange:
    """What rebuilding a generated section changes, item by item, for the docs PR."""

    added: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    # Rows or lines that name no current item and are gone (removed items).
    removed: int = 0


_BRANCH = re.compile(r"^[\s│├└─]+")

# A row or line of a generated section: the words of its cells (None for a line outside a
# table) and its text with the cell padding left out, so a compact rewrite changes nothing.
_Unit = tuple[set[str] | None, tuple[str, ...]]


def _units(body: list[str], fmt: Format) -> list[_Unit]:
    table = parse_table(fmt, body)
    out: list[_Unit] = []
    if table is not None:
        out += [({identity(c.strip(" `*")) for c in row}, tuple(row)) for row in table.rows]
    in_table = set(table.lines) if table is not None else set()
    for i, line in enumerate(body):
        if i in in_table or not line.strip() or _FRAME.match(line):
            continue
        # A tree's branch marks change when an item is added below (└── becomes ├──).
        out.append((None, (_BRANCH.sub("", line).strip(),)))
    return out


def _in_cells(fact: Fact, cells: set[str]) -> bool:
    """Whether a row's cells (their identities) name the item: one cell holds the whole name
    (`lint (@pinboard/cli)`), or the cells hold every word of it (a route split into Method
    and Path)."""
    return identity(fact.name) in cells or {identity(w) for w in fact.name.split()} <= cells


def _names_unit(unit: _Unit, fact: Fact) -> bool:
    cells, text = unit
    if cells is not None:
        return _in_cells(fact, cells)
    dashed = fact.name.strip(" `").startswith("-")
    line = text[0]
    return names_item(fact.name, line if dashed else _FLAG.sub(" ", line))


def region_change(old: list[str], new: list[str], facts: list[Fact], fmt: Format) -> RegionChange:
    """The items a rebuild adds, the items whose row or line changes, and how many rows of
    items that no longer exist it removes."""
    before, after = _units(old, fmt), _units(new, fmt)
    change = RegionChange()
    for fact in facts:
        was = [unit[1] for unit in before if _names_unit(unit, fact)]
        now = [unit[1] for unit in after if _names_unit(unit, fact)]
        if now and not was:
            change.added.append(fact.name)
        elif now and was != now:
            change.changed.append(fact.name)
    kept = {text for _, text in after}
    change.removed = sum(
        1 for unit in before if unit[1] not in kept and not any(_names_unit(unit, f) for f in facts)
    )
    return change


@dataclass
class DocUpdate:
    doc: str
    old: str
    new: str
    # Ids of regions whose content changed.
    changed: list[str] = field(default_factory=list)
    # Regions (by id) and where they are in the old text, for linking findings to them.
    regions: list[Region] = field(default_factory=list)
    # Region id -> the fact type it is built from.
    region_types: dict[str, str] = field(default_factory=dict)
    # Region id -> names of the facts its current text already shows.
    region_shows: dict[str, set[str]] = field(default_factory=dict)
    # Region id -> what its rebuild changes, item by item (changed regions only).
    region_changes: dict[str, RegionChange] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    def diff(self) -> str:
        return "".join(
            difflib.unified_diff(
                self.old.splitlines(keepends=True),
                self.new.splitlines(keepends=True),
                fromfile=f"a/{self.doc}",
                tofile=f"b/{self.doc}",
            )
        )


def update_doc(
    doc: str,
    text: str,
    mapping: Mapping,
    facts: FactSet,
    fact_fields: dict[str, list[str]],
    repo_root: Path,
) -> DocUpdate:
    lines = text.split("\n")
    fmt = doc_format(doc)
    regions, marker_problems = find_regions(lines)
    result = DocUpdate(doc, text, text, regions=regions, problems=list(marker_problems))
    configured = {r.id: r for r in mapping.managed}
    for missing in sorted(set(configured) - {r.id for r in regions}):
        result.problems.append(f"region {missing!r} is configured but has no markers in the doc")
    if marker_problems:
        return result  # broken markers: change nothing
    new_lines = list(lines)
    # Replace from the bottom up so earlier line numbers stay valid.
    for region in sorted(regions, key=lambda r: r.begin, reverse=True):
        cfg = configured.get(region.id)
        if cfg is None:
            result.problems.append(
                f"line {region.begin}: region {region.id!r} is not in the config"
            )
            continue
        fact_type = cfg.fact_type or mapping.facts[0]
        result.region_types[region.id] = fact_type
        result.region_shows[region.id] = shown_in(region.body(lines), facts.of_type(fact_type), fmt)
        if not facts.of_type(fact_type):
            # Never wipe a section because reading found nothing (for example a failed run).
            result.problems.append(
                f"region {region.id!r}: no {fact_type} facts were read; left unchanged"
            )
            continue
        try:
            body = render_region(
                cfg,
                facts.of_type(fact_type),
                fact_fields.get(fact_type, []),
                region.body(lines),
                mapping.display_names,
                repo_root,
                fmt,
            )
        except RegionError as e:
            result.problems.append(str(e))
            continue
        if body != region.body(lines):
            result.changed.append(region.id)
            result.region_changes[region.id] = region_change(
                region.body(lines), body, facts.of_type(fact_type), fmt
            )
            new_lines[region.begin : region.end - 1] = body
    result.changed.reverse()
    result.new = "\n".join(new_lines)
    return result


def set_regions(text: str, bodies: dict[str, list[str]]) -> tuple[str, list[str], list[str]]:
    """Replace the content of the named regions in a text.

    Returns the new text, the ids that have no markers in the text yet, and marker problems.
    With broken markers nothing is changed.
    """
    lines = text.split("\n")
    regions, problems = find_regions(lines)
    if problems:
        return text, [], problems
    for region in sorted(regions, key=lambda r: r.begin, reverse=True):
        if region.id in bodies:
            lines[region.begin : region.end - 1] = bodies[region.id]
    present = {r.id for r in regions}
    return "\n".join(lines), [i for i in bodies if i not in present], []


def region_block(region_id: str, body: list[str], fmt: Format = "md") -> list[str]:
    begin, end = region_markers(fmt, region_id)
    return [begin, *body, end]
