"""Edits people made by hand inside what DocNevis generates, so none is lost silently.

DocNevis remembers what it last wrote (`Readings.written`): each generated section of the docs
as text, and the docs for AI agents. A section whose text differs from that was edited by
hand. In a generated table, a changed cell that shows a value the AI wrote (a description)
is adopted: it becomes the item's stored value and stays in every rebuild until the item's own
code changes. Anything read from the code (a name, a default a recipe captured, a whole list)
would make the docs wrong if kept, so it is put back, and the edit is reported with its text.
Cards and the AGENTS.md overview keep edits anyway (an update starts from their current text),
so they are only reported when an update rewrites them.
"""

from __future__ import annotations

import difflib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from docnevis.config import CODE_PREFIX, Column, Config, ManagedRegion, Mapping
from docnevis.docformat import Format, doc_format, parse_table
from docnevis.managed import EMPTY_CELL, _cells, default_columns, find_regions
from docnevis.read.facts import Fact, FactSet, identity
from docnevis.read.readings import Readings, digest
from docnevis.words import joined, plural

AI_PREFIX = "ai:"
# A column that shows one field, maybe with fixed text around it ("`{{ name }}`").
_ONE_FIELD = re.compile(r"^([^{}]*)\{\{\s*(?:fields\.)?(\w+)\s*\}\}([^{}]*)$")


@dataclass
class HandEdit:
    path: str
    section: str = ""  # a region id; "" for a whole generated file
    kept: bool = False
    item: str = ""  # the item a table cell belongs to
    field: str = ""  # the field the cell shows
    before: str = ""  # what DocNevis had written there
    after: str = ""  # what the person wrote
    # A section DocNevis has not written yet (just marked): its text was already there.
    existing: bool = False

    @property
    def where(self) -> str:
        return f"`{self.path}`" + (f", section `{self.section}`" if self.section else "")


def region_key(doc: str, region_id: str) -> str:
    return f"{doc}#{region_id}"


def record_doc(readings: Readings, doc: str, text: str) -> None:
    """Remember the generated sections of a doc as this run leaves them."""
    regions, problems = find_regions(text.split("\n"))
    if problems:
        return
    lines = text.split("\n")
    for region in regions:
        readings.put_written(region_key(doc, region.id), "\n".join(region.body(lines)))


def record_ai_doc(readings: Readings, path: str, text: str) -> None:
    """Remember a doc for AI agents as this run leaves it: AGENTS.md section by section,
    other files by fingerprint."""
    lines = text.split("\n")
    regions, problems = find_regions(lines)
    if regions and not problems:
        for region in regions:
            body = "\n".join(region.body(lines))
            readings.put_written(AI_PREFIX + region_key(path, region.id), body)
    else:
        readings.put_written(AI_PREFIX + path, digest(text))


def _table(body: list[str], fmt: Format) -> tuple[list[str], list[list[str]]] | None:
    table = parse_table(fmt, body)
    if table is None or not table.header:
        return None
    return table.header, table.rows


def _row_for(fact: Fact, rows: list[list[str]]) -> list[str] | None:
    """The item's row: the one whose first cell is its name (with or without its dashes),
    else one whose cells hold every word of it (a route split into Method and Path). Another
    row may name it too (`NotFoundError` extends `TaskflowError`)."""
    first = _row_by_first_cell(fact, rows)
    if first is not None:
        return first
    parts = {identity(w) for w in fact.name.split()}
    for row in rows:
        cells = _cells("| " + " | ".join(row) + " |")
        if identity(fact.name) in cells or parts <= cells:
            return row
    return None


def _field_of(column: Column) -> tuple[str, str, str] | None:
    m = _ONE_FIELD.match(column.value.strip())
    return (m.group(1), m.group(2), m.group(3)) if m else None


def _decode(cell: str, prefix: str, suffix: str, fmt: Format = "md") -> str:
    """The value a person wrote in a cell, without the column's fixed text around it."""
    text = cell
    if fmt == "rst":  # `x` in a column's template is written ``x`` in reST
        prefix, suffix = (s if "``" in s else s.replace("`", "``") for s in (prefix, suffix))
        # A cell reST would read as markup is written with a backslash in front.
        text = "\n".join(s[1:] if s.startswith("\\") else s for s in text.split("\n"))
    if prefix and suffix and text.startswith(prefix) and text.endswith(suffix):
        text = text[len(prefix) : len(text) - len(suffix)]
    if fmt == "rst":  # values keep Markdown's `x`; reST cells write it ``x``
        text = re.sub(r"(?<!`)``([^`\n]+)``(?!`)", r"`\1`", text)
    if fmt == "md":  # Markdown cells keep \| and <br> as written (AsciiDoc's are read already)
        text = text.replace("<br>", "\n").replace("\\|", "|")
    text = text.strip()
    return "" if text == EMPTY_CELL else text


def _ai_fields(readings: Readings, fact: Fact) -> set[str]:
    stored = readings.values.get((fact.type, identity(fact.name)))
    return set(stored[2]) if stored is not None else set()


def _adopt(readings: Readings, fact: Fact, field: str, value: str) -> None:
    fact.fields[field] = value
    key = (fact.type, identity(fact.name))
    name, window, values = readings.values[key]
    readings.values[key] = (name, window, {**values, field: value})


def _table_edits(
    doc: str,
    cfg: ManagedRegion,
    fields: list[str],
    written: list[str],
    current: list[str],
    facts: list[Fact],
    readings: Readings,
) -> list[HandEdit]:
    fmt = doc_format(doc)
    before, now = _table(written, fmt), _table(current, fmt)
    if before is None or now is None:
        return _line_edits(doc, cfg.id, written, current)
    edits: list[HandEdit] = []
    (old_head, old_rows), (new_head, new_rows) = before, now
    if old_head != new_head:
        edits.append(HandEdit(doc, cfg.id, before=" | ".join(old_head), after=" | ".join(new_head)))
    columns = {c.header: c for c in (cfg.columns or default_columns(fields))}
    matched: list[list[str]] = []
    for fact in facts:
        old, new = _row_for(fact, old_rows), _row_for(fact, new_rows)
        if new is not None:
            matched.append(new)
        if old is None:
            continue  # not written last time (a new item): nothing a person changed
        if new is None:
            edits.append(HandEdit(doc, cfg.id, item=fact.name, before=" | ".join(old)))
            continue  # a row someone deleted is put back
        for i, header in enumerate(new_head):
            if header not in old_head or header not in columns:
                continue
            was, now_cell = old[old_head.index(header)], new[i] if i < len(new) else ""
            if was == now_cell:
                continue
            shown = _field_of(columns[header])
            if shown is not None and shown[1] in _ai_fields(readings, fact):
                value = _decode(now_cell, shown[0], shown[2], fmt)
                _adopt(readings, fact, shown[1], value)
                edits.append(HandEdit(doc, cfg.id, True, fact.name, shown[1], was, now_cell))
            else:
                field = shown[1] if shown else header
                edits.append(HandEdit(doc, cfg.id, False, fact.name, field, was, now_cell))
    for row in new_rows:
        if row not in matched and row not in old_rows:
            edits.append(HandEdit(doc, cfg.id, after=" | ".join(row)))  # a row someone added
    return edits


def _row_by_first_cell(fact: Fact, rows: list[list[str]]) -> list[str] | None:
    """The row whose first cell is the item's name written without its dashes (`all` for
    `--all`): people often leave them out."""
    for strip in (False, True):
        name = fact.name.strip(" `")
        name = (name.lstrip("-") if strip else name).lower()
        for row in rows:
            cell = row[0].strip(" `*") if row else ""
            if (cell.lstrip("-") if strip else cell).lower() == name:
                return row
    return None


def _existing_text(
    doc: str,
    cfg: ManagedRegion,
    fields: list[str],
    current: list[str],
    facts: list[Fact],
    readings: Readings,
) -> list[HandEdit]:
    """Adopt what a table people wrote says for values the AI would fill (descriptions,
    meanings), so the first rebuild keeps their wording; values read from the code exactly
    (by recipes) and new items are written from the code."""
    fmt = doc_format(doc)
    table = _table(current, fmt)
    if table is None:
        return []
    head, rows = table
    columns = {c.header: c for c in (cfg.columns or default_columns(fields))}
    edits: list[HandEdit] = []
    for fact in facts:
        row = _row_for(fact, rows)
        if row is None:
            continue
        for i, header in enumerate(head):
            shown = _field_of(columns[header]) if header in columns else None
            if shown is None or shown[1] not in _ai_fields(readings, fact) or i >= len(row):
                continue
            value = _decode(row[i], shown[0], shown[2], fmt)
            if not value or value == str(fact.fields.get(shown[1], "")):
                continue
            before = str(fact.fields.get(shown[1], ""))
            _adopt(readings, fact, shown[1], value)
            edits.append(HandEdit(doc, cfg.id, True, fact.name, shown[1], before, row[i], True))
    return edits


_EXPR = re.compile(r"\{\{\s*(.*?)\s*\}\}")
_ENTRY = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(.*)$")


def _item_pattern(item: str) -> re.Pattern[str] | None:
    """The item template as a pattern that reads the values back: `{{ name }}` and
    `{{ fields.x }}` capture, other expressions match any text, the rest is literal."""
    parts, last, names = [], 0, []
    for m in _EXPR.finditer(item):
        parts.append(re.escape(item[last : m.start()]))
        field = re.fullmatch(r"(?:fields\.)?(\w+)", m.group(1))
        if field and field.group(1) not in names:
            names.append(field.group(1))
            parts.append(f"(?P<{field.group(1)}>.+?)")
        else:
            parts.append(".+?")
        last = m.end()
    parts.append(re.escape(item[last:]))
    return re.compile("".join(parts), re.DOTALL) if "name" in names else None


def _entries(body: list[str]) -> list[str]:
    """The entries of a list, each with its wrapped lines joined."""
    out: list[str] = []
    for line in body:
        m = _ENTRY.match(line)
        if m:
            out.append(m.group(1).strip())
        elif out and line.strip() and line[:1].isspace():
            out[-1] += " " + line.strip()
    return out


def _existing_list(
    doc: str, cfg: ManagedRegion, current: list[str], facts: list[Fact], readings: Readings
) -> list[HandEdit]:
    """Adopt what a list people wrote says for values the AI would fill (the meaning of fd's
    `{/.}` placeholder), so the first rebuild keeps their wording."""
    pattern = _item_pattern(cfg.item)
    if pattern is None:
        return []
    found = [m for m in (pattern.fullmatch(e) for e in _entries(current)) if m is not None]
    edits: list[HandEdit] = []
    for fact in facts:
        match = next(
            (m for m in found if identity(m.group("name").strip(" `")) == identity(fact.name)),
            None,
        )
        if match is None:
            continue
        for field, value in match.groupdict().items():
            value = value.strip()
            if field == "name" or field not in _ai_fields(readings, fact):
                continue
            before = str(fact.fields.get(field, ""))
            if not value or value == before:
                continue
            _adopt(readings, fact, field, value)
            edits.append(HandEdit(doc, cfg.id, True, fact.name, field, before, value, True))
    return edits


def _line_edits(path: str, section: str, written: list[str], current: list[str]) -> list[HandEdit]:
    removed, added = [], []
    for line in difflib.ndiff(written, current):
        if line.startswith("- "):
            removed.append(line[2:])
        elif line.startswith("+ "):
            added.append(line[2:])
    if not removed and not added:
        return []
    return [HandEdit(path, section, before="\n".join(removed), after="\n".join(added))]


def doc_edits(
    config: Config, docs: dict[str, str], facts: FactSet, readings: Readings
) -> list[HandEdit]:
    """Hand edits in the generated sections of the mapped docs (`docs`: path -> text). Edits
    to values the AI wrote are adopted into `facts` and `readings`; the rest are put back by
    the next rebuild and only reported."""
    edits: list[HandEdit] = []
    fields = {name: ft.fields for name, ft in config.fact_types.items()}
    for mapping in config.mappings:
        text = docs.get(mapping.docs)
        if text is None or not mapping.managed:
            continue
        edits += _mapping_edits(mapping, text, facts, fields, readings)
    return edits


def _mapping_edits(
    mapping: Mapping,
    text: str,
    facts: FactSet,
    fields: dict[str, list[str]],
    readings: Readings,
) -> list[HandEdit]:
    lines = text.split("\n")
    regions, problems = find_regions(lines)
    if problems:
        return []
    configured = {r.id: r for r in mapping.managed}
    edits: list[HandEdit] = []
    for region in regions:
        cfg = configured.get(region.id)
        written = readings.written.get(region_key(mapping.docs, region.id))
        if cfg is not None and written is None and cfg.template == "list":
            # The same for a list people wrote: each entry read back through the item template.
            fact_type = cfg.fact_type or mapping.facts[0]
            edits += _existing_list(
                mapping.docs, cfg, region.body(lines), facts.of_type(fact_type), readings
            )
        if cfg is not None and written is None and cfg.template == "table":
            # Never written by DocNevis (marked by a person or `docnevis init` around a table
            # people wrote): the text it has for values the AI would write is kept.
            fact_type = cfg.fact_type or mapping.facts[0]
            edits += _existing_text(
                mapping.docs,
                cfg,
                fields.get(fact_type, []),
                region.body(lines),
                facts.of_type(fact_type),
                readings,
            )
        if cfg is None or written is None:
            continue  # never written by DocNevis yet: nothing to compare with
        current = region.body(lines)
        if "\n".join(current) == written:
            continue
        fact_type = cfg.fact_type or mapping.facts[0]
        if cfg.template == "table":
            edits += _table_edits(
                mapping.docs,
                cfg,
                fields.get(fact_type, []),
                written.split("\n"),
                current,
                facts.of_type(fact_type),
                readings,
            )
        else:
            edits += _line_edits(mapping.docs, region.id, written.split("\n"), current)
    return edits


# How DocNevis signs the commits of its docs PRs (deliver.py writes them).
OWN_COMMITTER = "docnevis@users.noreply.github.com"
OWN_TRAILER = "DocNevis-Proposal:"


def written_by_docnevis(root: Path, path: str, text: str) -> bool:
    """Whether the file is as DocNevis's own docs PR left it: the last commit that changed it
    is one of DocNevis's proposal commits, and it has not changed since. With docs in another
    repository, the code repository's PR (AI docs, docs kept in the code) can be merged before
    the docs repository's, which holds the record of what DocNevis wrote; its files are not
    hand edits."""
    try:
        log = subprocess.run(
            ["git", "-C", str(root), "log", "-1", "--format=%H%x00%ce%x00%B", "--", path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        sha, email, body = ([*log.stdout.split("\0", 2), "", ""])[:3]
        if log.returncode or email != OWN_COMMITTER or OWN_TRAILER not in body:
            return False
        shown = subprocess.run(
            ["git", "-C", str(root), "show", f"{sha.strip()}:{path}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError:
        return False
    return shown.returncode == 0 and shown.stdout == text


def own_root(code_root: Path, docs_root: Path) -> Path | None:
    """The code repository, when the docs live in another one (DocNevis's own PR there can be
    merged first); else None."""
    return None if docs_root.resolve() == code_root.resolve() else code_root


def without_own_docs(
    readings: Readings, texts: dict[str, str], code_root: Path, docs_root: Path
) -> dict[str, str]:
    """The docs to check for hand edits: with docs in another repository, a doc kept in the
    code repository (`code:README.md`) as DocNevis's own merged PR wrote it is recorded as
    written and left out."""
    if docs_root.resolve() == code_root.resolve():
        return texts
    kept = dict(texts)
    for doc in [d for d in kept if d.startswith(CODE_PREFIX)]:
        if written_by_docnevis(code_root, doc.removeprefix(CODE_PREFIX), kept[doc]):
            record_doc(readings, doc, kept.pop(doc))
    return kept


def ai_doc_edits(
    readings: Readings, texts: dict[str, str], root: Path | None = None
) -> list[HandEdit]:
    """Hand edits in the docs for AI agents (`texts`: path -> current text). AGENTS.md is
    compared section by section; other files (llms files, cards) by fingerprint. With the
    code repository's `root`, files DocNevis's own merged PR wrote are recorded as written."""
    edits: list[HandEdit] = []
    for path, text in sorted(texts.items()):
        if root is not None and written_by_docnevis(root, path, text):
            record_ai_doc(readings, path, text)
            continue
        lines = text.split("\n")
        regions, problems = find_regions(lines)
        if regions and not problems:
            for region in regions:
                written = readings.written.get(AI_PREFIX + region_key(path, region.id))
                if written is not None and "\n".join(region.body(lines)) != written:
                    edits += _line_edits(path, region.id, written.split("\n"), region.body(lines))
        else:
            written = readings.written.get(AI_PREFIX + path)
            if written is not None and written != digest(text):
                edits.append(HandEdit(path))
    return edits


# AGENTS.md sections the AI writes from their current text (edits are its starting point).
AI_WRITTEN_SECTIONS = ("agents-overview", "agents-commands")


def describe_edit(edit: HandEdit, cards_dir: str = "") -> str:
    """One line for a report or a docs PR."""
    if edit.kept and edit.existing:
        return (
            f"{edit.where}: the {edit.field} of `{edit.item}` keeps the wording people wrote, "
            f"until the code of `{edit.item}` changes."
        )
    if edit.kept:
        return (
            f"{edit.where}: the {edit.field} of `{edit.item}` was edited by hand. Kept, and "
            f"used from now on, until the code of `{edit.item}` changes."
        )
    starting_point = edit.section in AI_WRITTEN_SECTIONS or (
        cards_dir and edit.path.startswith(cards_dir)
    )
    if starting_point:
        return (
            f"{edit.where} was edited by hand. It is kept; when the code changes, the update "
            "starts from your text."
        )
    if edit.item and edit.field and edit.before and edit.after:
        return (
            f"{edit.where}: the {edit.field} of `{edit.item}` was changed by hand from "
            f"{_quote(edit.before)} to {_quote(edit.after)}. It comes from the code, so it is "
            "put back; change the code, or write it outside the generated section."
        )
    if edit.item and not edit.after:
        return (
            f"{edit.where}: the row of `{edit.item}` was deleted by hand. It is in the code, so "
            "it is put back."
        )
    if not edit.section:
        return (
            f"{edit.where} was edited by hand. It is built from the docs and code, so the edit "
            "is replaced; edit the docs or code instead."
        )
    added = f" (your text: {_quote(edit.after)})" if edit.after else ""
    return (
        f"{edit.where} was edited by hand{added}. This section is built from the code, so the "
        "edit is replaced; write it outside the generated section to keep it."
    )


def _quote(text: str) -> str:
    one = " ".join(text.split())
    return f"`{one[:117]}...`" if len(one) > 120 else f"`{one}`"


def summarized(edits: list[HandEdit], cards_dir: str = "") -> list[str]:
    """One line per hand edit, except the text a just-marked section already had: one line
    per section (a table people wrote keeps many values at once)."""
    lines: list[str] = []
    done: set[tuple[str, str]] = set()
    for edit in edits:
        if not edit.existing:
            lines.append(describe_edit(edit, cards_dir))
            continue
        key = (edit.path, edit.section)
        if key in done:
            continue
        done.add(key)
        same = [e for e in edits if e.existing and (e.path, e.section) == key]
        if len(same) == 1:
            lines.append(describe_edit(edit, cards_dir))
            continue
        fields = joined(list(dict.fromkeys(e.field for e in same)))
        count = len({e.item for e in same})
        keep = "keeps" if count == 1 else "keep"
        lines.append(
            f"{edit.where}: {plural(count, 'item')} {keep} the {fields} people wrote, until "
            "the item's code changes."
        )
    return lines


def markdown(edits: list[HandEdit], cards_dir: str = "") -> list[str]:
    if not edits:
        return []
    # A section just marked keeps the text people wrote: no one edited DocNevis's output.
    title = "Kept as people wrote it" if all(e.existing for e in edits) else "Hand edits"
    return ["", f"### {title}", ""] + [f"- {line}" for line in summarized(edits, cards_dir)]
