"""Generated sections proposed by `docnevis init` in docs that already exist.

A table or list that lists every item of one kind (every command, every option) can be
rebuilt from the code instead of kept by hand. The AI says which blocks are such lists and
how each row or line is written (templates with `{{ field }}` placeholders); DocNevis keeps a
proposal only when the templates reproduce the block's own rows, and then puts the begin and
end markers around the block. The text stays as it is until the first write run rebuilds it,
whose diff shows every change.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from jinja2 import TemplateSyntaxError
from jinja2.sandbox import SandboxedEnvironment

from docnevis.config import Column, FactType, ManagedRegion, Mapping
from docnevis.docformat import Format, doc_format, parse_table, region_markers, wrap_region
from docnevis.impact import split_blocks
from docnevis.llm.base import estimate_tokens
from docnevis.llm.router import Router, ask
from docnevis.managed import anchor, find_regions

PROMPT_VERSION = "init-sections-v2"
# Lines of a block shown to the model (enough to see its pattern).
BLOCK_LINES = 40
# A block needs this many items to be worth generating.
MIN_ITEMS = 3
# Share of a block's rows or lines its templates must reproduce.
MATCH_SHARE = 0.8

SYSTEM = """\
You configure DocNevis, a tool that keeps documentation in sync with code. It rebuilds
"generated sections" of docs from facts it reads in the code: tables and lists that name
every item of one kind (every CLI command, every config option).

You get the kinds of facts DocNevis tracks (fact types, with their fields) and numbered
tables and lists from the project's docs. Pick the blocks that can become generated sections:
- the block names items of exactly one fact type, one item per row (table) or line (list or
  tree), and is meant to name all of them (a reference), not a few examples;
- everything in each row can come from the item's fields: no opinions, history or advice.

For each block you pick, say how its rows or lines are written, as templates with
{{ field }} placeholders (Jinja2), so the same block can be written from the facts:
- table: columns in order, header copied exactly, value the cell's template, e.g.
  "`{{ name }}`" or "{{ description }}". Every column needs a template with a field.
- list: item, the template of one line without its list marker, e.g.
  "`{{ name }}`: {{ description }}".
- tree: a code block drawn with ├── and └──: root, its first line copied exactly, and item.
Use "name" for the item's name, "display" for the name split into words (`AvailabilityZone`
as Availability Zone), and the fact type's fields. A link to the item's own heading is
"#{{ name | anchor }}" (`recipes learn` becomes `#recipes-learn`). A field it lacks may be added in
new_fields with what it means. why: one short sentence. Leave out blocks that do not fit."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "sections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "block": {"type": "integer"},
                    "fact_type": {"type": "string"},
                    "template": {"type": "string", "enum": ["table", "list", "tree"]},
                    "columns": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "header": {"type": "string"},
                                "value": {"type": "string"},
                            },
                            "required": ["header", "value"],
                            "additionalProperties": False,
                        },
                    },
                    "item": {"type": "string"},
                    "root": {"type": "string"},
                    "new_fields": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "field": {"type": "string"},
                                "meaning": {"type": "string"},
                            },
                            "required": ["field", "meaning"],
                            "additionalProperties": False,
                        },
                    },
                    "why": {"type": "string"},
                },
                "required": [
                    "block",
                    "fact_type",
                    "template",
                    "columns",
                    "item",
                    "root",
                    "new_fields",
                    "why",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["sections"],
    "additionalProperties": False,
}

_ENV = SandboxedEnvironment()
_ENV.filters["anchor"] = anchor
# `{{ name }}`, `{{ fields.help }}`, or with filters: `{{ name | anchor }}`.
_FIELD = re.compile(r"\{\{\s*(?:fields\.)?([A-Za-z_][A-Za-z0-9_]*)\s*((?:\|\s*[a-z_]+\s*)*)\}\}")
_TREE = re.compile(r"^\s*(?:│\s*)*[├└]──\s?")
_LIST = re.compile(r"^\s*(?:[-*+]|\d+[.)]|#\.|\.)\s+")


@dataclass
class Candidate:
    """A table or list in a doc, as shown to the model."""

    doc: str
    first: int  # 1-based
    last: int
    kind: str  # table, list, tree
    lines: list[str]
    fence: str | None = None  # a tree's code fence info string


@dataclass
class ProposedSection:
    doc: str
    first: int
    last: int
    region: ManagedRegion
    why: str
    # Fields the fact type gains: name -> what it means.
    new_fields: dict[str, str] = field(default_factory=dict)


@dataclass
class SectionsProposal:
    sections: list[ProposedSection] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    calls: int = 0


def _fence(line: str) -> str | None:
    m = re.match(r"^\s*(```+|~~~+)\s*([\w+-]*)", line)
    return m.group(2) if m else None


def candidates(doc: str, text: str) -> list[Candidate]:
    """Tables, lists and trees with enough items, outside generated sections."""
    lines = text.split("\n")
    fmt = doc_format(doc)
    regions, problems = find_regions(lines)
    if problems:
        return []
    inside = {n for r in regions for n in range(r.begin, r.end + 1)}
    out: list[Candidate] = []
    for block in split_blocks(lines, fmt):
        if any(n in inside for n in range(block.first, block.last + 1)):
            continue
        body = lines[block.first - 1 : block.last]
        if block.kind == "table":
            table = parse_table(fmt, body)
            if table is not None and len(table.rows) >= MIN_ITEMS:
                out.append(Candidate(doc, block.first, block.last, "table", body))
        elif block.kind == "list":
            items = [line for line in body if _LIST.match(line)]
            if len(items) >= MIN_ITEMS:
                out.append(Candidate(doc, block.first, block.last, "list", body))
        elif block.kind == "code" and sum(bool(_TREE.match(line)) for line in body) >= MIN_ITEMS:
            fence = _fence(body[0]) if body else None
            out.append(Candidate(doc, block.first, block.last, "tree", body, fence))
    return out


def _regex(template: str) -> re.Pattern[str]:
    """A template as a pattern its rendered text matches (each field: any text)."""
    texts, at = [], 0
    for m in _FIELD.finditer(template):
        texts.append(template[at : m.start()])
        at = m.end()
    texts.append(template[at:])
    last = len(texts) - 1
    pattern = "(.*?)".join(
        re.escape(t.strip() if i in (0, last) else t) for i, t in enumerate(texts)
    )
    return re.compile(rf"^\s*{pattern}\s*$", re.S)


def _normal(template: str) -> str:
    """Fields written as `{{ fields.x }}`, as everywhere in the config; name and display
    stay as they are."""

    def write(m: re.Match[str]) -> str:
        field = m.group(1) if m.group(1) in ("name", "display") else f"fields.{m.group(1)}"
        filters = " ".join(m.group(2).split())
        return f"{{{{ {field}{' ' + filters if filters else ''} }}}}"

    return _FIELD.sub(write, template)


def _template_problem(template: str, fields: set[str]) -> str:
    try:
        _ENV.parse(template)
    except TemplateSyntaxError as e:
        return f"template {template!r} is not valid Jinja2 ({e.message})"
    used = {m.group(1) for m in _FIELD.finditer(template)}
    if not used:
        return f"template {template!r} names no field"
    unknown = used - fields
    if unknown:
        names = ", ".join(sorted(unknown))
        what = "an unknown field" if len(unknown) == 1 else "unknown fields"
        return f"template {template!r} uses {what}: {names}"
    return ""


def _share(matches: list[bool]) -> float:
    return sum(matches) / len(matches) if matches else 0.0


def _check(
    item: dict[str, Any],
    cand: Candidate,
    fact_types: dict[str, FactType],
) -> tuple[ProposedSection | None, str]:
    """A proposal kept only when its templates write the block's own rows."""
    fact_type = str(item.get("fact_type", ""))
    where = f"{cand.doc}:{cand.first}-{cand.last}"
    if fact_type not in fact_types:
        return None, f"{where}: unknown fact type {fact_type!r}"
    new_fields = {
        str(f.get("field", "")).strip(): str(f.get("meaning", "")).strip()
        for f in item.get("new_fields", [])
        if re.fullmatch(r"[a-z][a-z0-9_]*", str(f.get("field", "")).strip())
    }
    fields = {"name", "display", *fact_types[fact_type].fields, *new_fields}
    template = str(item.get("template", ""))
    if template != cand.kind:
        return None, f"{where}: is a {cand.kind}, not a {template}"
    fmt = doc_format(cand.doc)
    region = ManagedRegion(id="", template=template, fact_type=fact_type)
    if template == "table":
        table = parse_table(fmt, cand.lines)
        columns = [Column(header=str(c["header"]), value=str(c["value"])) for c in item["columns"]]
        if table is None:
            return None, f"{where}: not a table"
        if [c.header.strip() for c in columns] != [h.strip() for h in table.header]:
            return None, f"{where}: the columns do not match the table's headers"
        for column in columns:
            if problem := _template_problem(column.value, fields):
                return None, f"{where}: {problem}"
        named = [
            i
            for i, c in enumerate(columns)
            if {"name", "display"} & {m.group(1) for m in _FIELD.finditer(c.value)}
        ]
        if not named:
            return None, f"{where}: no column shows the item's name"
        for i, column in enumerate(columns):
            pattern = _regex(column.value)
            cells = [row[i] if i < len(row) else "" for row in table.rows]
            share = _share([bool(pattern.match(cell)) for cell in cells])
            # The name column must fit every row; others most rows (a "-" for none).
            needed = 1.0 if i in named else MATCH_SHARE
            ok = [bool(pattern.match(c)) or c.strip() in ("", "-") for c in cells]
            if (share if i in named else _share(ok)) < needed:
                return None, f"{where}: column {column.header!r} does not fit its cells"
        region.columns = [Column(header=c.header, value=_normal(c.value)) for c in columns]
    else:
        item_template = str(item.get("item", ""))
        if problem := _template_problem(item_template, fields):
            return None, f"{where}: {problem}"
        if not {"name", "display"} & {m.group(1) for m in _FIELD.finditer(item_template)}:
            return None, f"{where}: the item template does not show the item's name"
        if template == "list":
            lines = [_LIST.sub("", line) for line in cand.lines if _LIST.match(line)]
        else:
            lines = [_TREE.sub("", line) for line in cand.lines if _TREE.match(line)]
            body = [line for line in cand.lines if _fence(line) is None and line.strip()]
            root = str(item.get("root", "")).strip()
            if not body or root != body[0].strip():
                return None, f"{where}: the root is not the tree's first line"
            region.root = root
            region.fence = cand.fence
        pattern = _regex(item_template)
        if _share([bool(pattern.match(line)) for line in lines]) < MATCH_SHARE:
            return None, f"{where}: the item template does not fit its lines"
        region.item = _normal(item_template)
    return ProposedSection(
        cand.doc, cand.first, cand.last, region, str(item.get("why", "")), new_fields
    ), ""


def _region_id(doc: str, fact_type: str, taken: set[str]) -> str:
    stem = re.sub(r"[^a-z0-9]+", "-", doc.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()).strip("-")
    base = f"{stem or 'doc'}-{fact_type.replace('_', '-')}"
    rid, n = base, 2
    while rid in taken:
        rid, n = f"{base}-{n}", n + 1
    taken.add(rid)
    return rid


def _prompt(fact_types: dict[str, FactType], cands: list[Candidate]) -> str:
    kinds = {
        name: {"describe": ft.describe, "fields": ft.fields} for name, ft in fact_types.items()
    }
    parts = ["# Fact types", json.dumps(kinds, indent=1), "", "# Blocks"]
    for i, cand in enumerate(cands):
        shown = cand.lines[:BLOCK_LINES]
        more = len(cand.lines) - len(shown)
        parts += [
            "",
            f"## Block {i}: {cand.kind} in {cand.doc}, lines {cand.first}-{cand.last}",
            *shown,
        ]
        if more > 0:
            parts.append(f"(... {more} more lines)")
    return "\n".join(parts)


def propose_sections(
    router: Router,
    fact_types: dict[str, FactType],
    mappings: list[Mapping],
    texts: dict[str, str],
    budget_tokens: int,
) -> SectionsProposal:
    """Generated sections for the blocks of the mapped docs (`texts`: doc -> text) that list
    every item of one kind. One request per part of the blocks; a bad answer skips that
    part (reported), since nothing is lost: the docs stay hand-written."""
    result = SectionsProposal()
    mapped = {m.docs for m in mappings}
    cands = [c for doc in sorted(mapped & set(texts)) for c in candidates(doc, texts[doc])]
    if not cands or not fact_types:
        return result
    groups: list[list[Candidate]] = [[]]
    for cand in cands:
        trial = [*groups[-1], cand]
        if groups[-1] and estimate_tokens(_prompt(fact_types, trial)) > budget_tokens:
            groups.append([cand])
        else:
            groups[-1] = trial
    taken: set[str] = set()
    for group in groups:
        prompt = _prompt(fact_types, group)
        options = {"system": SYSTEM, "json_schema": SCHEMA, "prompt_version": PROMPT_VERSION}
        response, bad = ask(router, "rules", prompt, **options)
        result.calls += 1
        if response is None:
            response, bad = ask(
                router, "rules", f"{prompt}\n\nYour previous answer: {bad}.", **options
            )
            result.calls += 1
        if response is None:
            result.dropped.append(f"blocks in {', '.join(sorted({c.doc for c in group}))}: {bad}")
            continue
        seen: set[int] = set()
        for item in (response.data or {}).get("sections", []):
            index = item.get("block")
            if not isinstance(index, int) or not 0 <= index < len(group) or index in seen:
                continue
            seen.add(index)
            section, problem = _check(item, group[index], fact_types)
            if section is None:
                result.dropped.append(problem)
                continue
            section.region.id = _region_id(section.doc, section.region.fact_type or "", taken)
            result.sections.append(section)
    return result


def add_markers(doc: str, text: str, sections: list[ProposedSection]) -> str:
    """The doc with begin and end markers around each proposed section (its text unchanged)."""
    lines = text.split("\n")
    fmt: Format = doc_format(doc)
    for s in sorted((s for s in sections if s.doc == doc), key=lambda s: s.first, reverse=True):
        begin, end = region_markers(fmt, s.region.id)
        body = lines[s.first - 1 : s.last]
        wrapped = wrap_region(fmt, body) if fmt == "rst" else body
        lines[s.first - 1 : s.last] = [begin, *wrapped, end]
    return "\n".join(lines)


def apply_sections(
    proposal: SectionsProposal, fact_types: dict[str, FactType], mappings: list[Mapping]
) -> None:
    """Record the kept sections in the config: each in its doc's mapping, new fields on
    their fact types."""
    for s in proposal.sections:
        fact_type = s.region.fact_type or ""
        ft = fact_types[fact_type]
        for name, meaning in s.new_fields.items():
            if name not in ft.fields:
                ft.fields.append(name)
                if meaning:
                    ft.field_help[name] = meaning
        mapping = next(m for m in mappings if m.docs == s.doc)
        if fact_type not in mapping.facts:
            mapping.facts.append(fact_type)
        mapping.managed.append(s.region)
