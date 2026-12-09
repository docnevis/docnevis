"""What differs between doc formats: Markdown, reStructuredText and AsciiDoc.

Code spans, headings (with their lines), the block structure (code blocks, comments, tables,
list items) and how DocNevis writes tables, lists and headings into a doc. A generated table
keeps the form the doc already uses (a reST grid, simple or list-table; an AsciiDoc table
with a row per line or a cell per line); a new one gets the form that diffs best.
Markdown output is what DocNevis always wrote.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Literal

Format = Literal["md", "rst", "adoc"]

RST_SUFFIXES = (".rst", ".rest")
ADOC_SUFFIXES = (".adoc", ".asciidoc", ".asc")


def doc_format(path: str) -> Format:
    suffix = PurePosixPath(path).suffix.lower()
    if suffix in RST_SUFFIXES:
        return "rst"
    if suffix in ADOC_SUFFIXES:
        return "adoc"
    return "md"


FORMAT_NAMES: dict[Format, str] = {
    "md": "Markdown",
    "rst": "reStructuredText",
    "adoc": "AsciiDoc",
}

# --- code spans ---------------------------------------------------------------------------

# ``x`` (reST, also Markdown) or `x`; never a reST reference (`text <url>`_ or `name`_), so the
# text between two double-backtick spans is not taken for one.
CODE_SPAN = re.compile(r"``(?P<d>[^`\n]+?)``(?!_)|(?<!`)`(?P<s>[^`\n]+?)`(?![`_])")


# reST references (`text <url>`_, `name`_, `name`__), taken out before looking for spans.
_RST_REFERENCE = re.compile(r"(?<!`)`[^`\n]+`__?")


def code_spans(text: str) -> list[str]:
    """The text inside every code span, in order."""
    # A line break, not a space: no span crosses it, so what is left around a reference never
    # joins into a span of its own (`` ``0`1`0`_` `` has none).
    text = _RST_REFERENCE.sub("\n", text)
    return [
        m.group("d") if m.group("d") is not None else m.group("s") for m in CODE_SPAN.finditer(text)
    ]


def without_code_spans(text: str, repl: str | Callable[[re.Match[str]], str] = " ") -> str:
    return CODE_SPAN.sub(repl, _RST_REFERENCE.sub(" ", text))


# Links whose parts are not prose: Markdown [t](u), reST `t <u>`_, AsciiDoc link:u[t] / u[t].
LINK_TARGETS = re.compile(
    r"\]\([^)]*\)|`[^`\n]*<[^>\n]+>`__?|\b(?:link|xref|include|image):\S*?\[|https?://\S+"
)


def rst_literals(text: str) -> str:
    """Markdown-style `x` spans as reST literals ``x`` (a single backtick is not code there)."""
    return re.sub(r"(?<!`)`([^`\n]+)`(?![`_])", r"``\1``", text)


# --- headings -----------------------------------------------------------------------------

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_ADOC_HEADING = re.compile(r"^(={1,6})\s+(.+?)\s*$")
# Characters reStructuredText allows for section adornments.
_RST_ADORNMENT = re.compile(r"""^([=\-`:'"~^_*+#<>.!$%&(),/;?@\[\]\\{|}])\1+\s*$""")


@dataclass(frozen=True)
class Heading:
    line: int  # 1-based line of the title text
    level: int
    text: str
    first: int = 0  # 1-based first line (an overline), 0 = `line`
    last: int = 0  # 1-based last line (an underline), 0 = `line`
    style: str = ""  # reST: the adornment character, with "/" in front when overlined

    @property
    def start(self) -> int:
        return self.first or self.line

    @property
    def end(self) -> int:
        return self.last or self.line


def heading_lines(lines: list[str], fmt: Format = "md") -> list[Heading]:
    if fmt == "rst":
        return _rst_headings(lines)
    if fmt == "adoc":
        return _adoc_headings(lines)
    found, fence = [], False
    for n, line in enumerate(lines, 1):
        if line.lstrip().startswith(("```", "~~~")):
            fence = not fence
            continue
        if not fence and (m := _MD_HEADING.match(line)):
            found.append(Heading(n, len(m.group(1)), m.group(2)))
    return found


def _rst_headings(lines: list[str]) -> list[Heading]:
    """Titles underlined (and optionally overlined). reST has no fixed levels: the first
    adornment style seen is level 1, the next new one level 2, and so on."""
    styles: list[str] = []
    found: list[Heading] = []
    literal = _rst_literal_lines(lines)
    i = 0
    while i < len(lines) - 1:
        title, under = lines[i], lines[i + 1]
        m = _RST_ADORNMENT.match(under)
        over = i > 0 and lines[i - 1].strip() != "" and lines[i - 1].rstrip() == under.rstrip()
        is_title = (
            m is not None
            and i not in literal
            and title.strip() != ""
            and (over or not title[:1].isspace())
            and not _RST_ADORNMENT.match(title)
            and len(under.rstrip()) >= len(title.rstrip())
        )
        if is_title and m is not None:
            style = ("/" if over else "") + m.group(1)
            if style not in styles:
                styles.append(style)
            first = i if over else 0  # 1-based line of the overline is i
            found.append(
                Heading(i + 1, styles.index(style) + 1, title.strip(), first, i + 2, style)
            )
            i += 2
            continue
        i += 1
    return found


def _adoc_headings(lines: list[str]) -> list[Heading]:
    found, block = [], ""
    for n, line in enumerate(lines, 1):
        stripped = line.strip()
        if _adoc_delimiter(stripped):
            block = "" if block == stripped else (block or stripped)
            continue
        if not block and (m := _ADOC_HEADING.match(line)):
            found.append(Heading(n, len(m.group(1)), m.group(2)))
    return found


def _adoc_delimiter(stripped: str) -> bool:
    """A line that opens or closes an AsciiDoc delimited block (listing, literal, example,
    sidebar, comment, passthrough, quote, table, fenced code)."""
    if stripped in ("```", "--"):
        return True
    return len(stripped) >= 4 and len(set(stripped)) == 1 and stripped[0] in "-.=*/+_"


def render_heading(fmt: Format, like: Heading | None, level: int, title: str) -> list[str]:
    """A heading in the doc's own form, at the level (and reST style) of `like`."""
    title = title.strip()
    if fmt == "rst":
        style = like.style if like is not None and like.style else "-"
        char = style[-1]
        rule = char * max(len(title), 3)
        return [rule, title, rule] if style.startswith("/") else [title, rule]
    if fmt == "adoc":
        return [f"{'=' * max(level, 2)} {title}"]
    return [f"{'#' * max(level, 1)} {title}"]


def heading_title(text: str) -> str:
    """A heading the AI wrote, as plain title text (without `#`, `=` or an underline)."""
    lines = [line for line in text.strip().split("\n") if line.strip()]
    lines = [line for line in lines if not _RST_ADORNMENT.match(line.strip())]
    first = lines[0].strip() if lines else ""
    return re.sub(r"^(#{1,6}|={1,6})\s+", "", first).rstrip("#").strip()


# --- block structure ----------------------------------------------------------------------

BlockKind = Literal["table", "list", "code", "heading", "prose", "skip"]


@dataclass(frozen=True)
class Span:
    first: int  # 0-based, inclusive
    last: int
    kind: BlockKind


_RST_LIST = re.compile(r"^(?:[-*+]|#\.|\d+[.)]|\(\d+\)|[a-zA-Z][.)])\s+\S")
_ADOC_LIST = re.compile(r"^(?:[*-]{1,5}|\.{1,5}|\d+\.)\s+\S")
_MD_LIST_PREFIXES = ("- ", "* ", "+ ")
_RST_DIRECTIVE = re.compile(r"^\s*\.\.\s+([\w:-]+)::")
_RST_CODE = ("code-block", "code", "sourcecode", "literalinclude", "highlight", "parsed-literal")

# Directives that write a command-line reference from the code when the docs are built:
# Sphinx's sphinx-argparse-cli, sphinx-argparse, sphinx-click, sphinxcontrib-autoprogram and
# sphinxcontrib-typer (as reST or MyST directives), MkDocs' mkdocs-click and mkdocs-typer.
_BUILT_NAMES = r"sphinx_argparse_cli|argparse|click|autoprogram|typer"
_BUILT_REFERENCE = re.compile(
    rf"^\s*(?:\.\.\s+(?P<rst>{_BUILT_NAMES})::"
    rf"|(?:`{{3,}}|:{{3,}})\s*\{{(?P<myst>{_BUILT_NAMES})\}}"
    r"|:::\s*(?P<mkdocs>mkdocs-click|mkdocs-typer)\b)",
    re.M,
)


def built_reference(text: str) -> str | None:
    """The directive (`sphinx_argparse_cli`, `click`, `mkdocs-click`, ...) when the doc has a
    command-line reference written from the code at build time: the built page documents
    every command and option the parser has, though the source names none of them."""
    m = _BUILT_REFERENCE.search(text)
    return (m.group("rst") or m.group("myst") or m.group("mkdocs")) if m else None


_RST_TABLE = ("list-table", "csv-table", "table")


def list_marker(line: str, fmt: Format) -> str:
    """The kind of marker a list item uses ("-", "#.", "1.", "*", ".."), so a list of another
    kind after a blank line is a new list."""
    token = line.strip().split(" ", 1)[0]
    if re.fullmatch(r"\(?\d+[.)]", token):
        return "1."
    if re.fullmatch(r"[a-zA-Z][.)]", token):
        return "a."
    return token


def is_list_item(line: str, fmt: Format = "md") -> bool:
    stripped = line.strip()
    if fmt == "rst":
        return bool(_RST_LIST.match(stripped))
    if fmt == "adoc":
        return bool(_ADOC_LIST.match(stripped))
    return stripped[:2] in _MD_LIST_PREFIXES or (
        stripped[:1].isdigit() and stripped[1:3] in (". ", ") ")
    )


def structure(lines: list[str], fmt: Format) -> dict[int, Span]:
    """Blocks a format marks by syntax rather than by blank lines (by first line): code
    blocks, tables written as one construct, headings, and comments ("skip")."""
    if fmt == "rst":
        return _rst_structure(lines)
    if fmt == "adoc":
        return _adoc_structure(lines)
    return {}


def _indented_until(lines: list[str], start: int, base: int) -> int:
    """Last line (0-based) of the indented body that follows line `start` (blank lines
    inside it included, trailing ones not)."""
    last = start
    j = start + 1
    while j < len(lines):
        line = lines[j]
        if line.strip() and len(line) - len(line.lstrip()) <= base:
            break
        if line.strip():
            last = j
        j += 1
    return last


def _rst_literal_lines(lines: list[str]) -> set[int]:
    covered: set[int] = set()
    for span in _rst_blocks(lines, headings=False).values():
        if span.kind in ("code", "skip"):
            covered |= set(range(span.first, span.last + 1))
    return covered


def _rst_structure(lines: list[str]) -> dict[int, Span]:
    spans = _rst_blocks(lines, headings=True)
    return spans


def _rst_blocks(lines: list[str], *, headings: bool) -> dict[int, Span]:
    spans: dict[int, Span] = {}
    covered: set[int] = set()
    if headings:
        for h in _rst_headings(lines):
            span = Span(h.start - 1, h.end - 1, "heading")
            spans[span.first] = span
            covered |= set(range(span.first, span.last + 1))
    i, n = 0, len(lines)
    while i < n:
        if i in covered:
            i += 1
            continue
        line = lines[i]
        stripped = line.strip()
        base = len(line) - len(line.lstrip())
        directive = _RST_DIRECTIVE.match(line)
        if directive:
            name = directive.group(1)
            last = _indented_until(lines, i, base)
            kind: BlockKind = (
                "code" if name in _RST_CODE else "table" if name in _RST_TABLE else "prose"
            )
            if kind != "prose":
                spans[i] = Span(i, last, kind)
                i = last + 1
                continue
            # Other directives (note, image, ...): their options are skipped, their body is
            # ordinary text.
            last = i
            while (
                last + 1 < n
                and lines[last + 1].strip().startswith(":")
                and (len(lines[last + 1]) - len(lines[last + 1].lstrip()) > base)
            ):
                last += 1
            spans[i] = Span(i, last, "skip")
            i = last + 1
            continue
        comment = stripped.startswith("..") and (stripped == ".." or stripped[2:3] == " ")
        if comment and "docnevis:" not in stripped:
            # A comment (DocNevis markers are separators already), with its indented lines.
            last = _indented_until(lines, i, base)
            spans[i] = Span(i, last, "skip")
            i = last + 1
            continue
        if stripped.startswith("+") and re.match(r"^\+[-=+]+\+$", stripped):
            last = i
            while last + 1 < n and lines[last + 1].strip()[:1] in ("+", "|"):
                last += 1
            spans[i] = Span(i, last, "table")
            i = last + 1
            continue
        if re.match(r"^=+( +=+)+$", stripped):
            last = _simple_table_end(lines, i)
            if last > i:
                spans[i] = Span(i, last, "table")
                i = last + 1
                continue
        if stripped.endswith("::") and not directive:
            # A paragraph ending in "::" introduces an indented literal block.
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            if j < n and len(lines[j]) - len(lines[j].lstrip()) > base:
                last = _indented_until(lines, j - 1, base)
                spans[j] = Span(j, last, "code")
                covered |= set(range(j, last + 1))
        i += 1
    return spans


def _simple_table_end(lines: list[str], start: int) -> int:
    """Last line of a reST simple table that starts with the border at `start`: it has
    three borders (or two, without a header) and ends at the last one."""
    border = lines[start].rstrip()
    borders = [start]
    j = start + 1
    while j < len(lines) and len(borders) < 3:
        stripped = lines[j].rstrip()
        if stripped == border or (re.match(r"^=+( +=+)+$", stripped.strip()) and stripped):
            borders.append(j)
        elif not stripped and len(borders) >= 2:
            break
        j += 1
    return borders[-1] if len(borders) >= 2 else start


def _adoc_structure(lines: list[str]) -> dict[int, Span]:
    spans: dict[int, Span] = {}
    for h in _adoc_headings(lines):
        spans[h.line - 1] = Span(h.line - 1, h.line - 1, "heading")
    i, n = 0, len(lines)
    while i < n:
        stripped = lines[i].strip()
        if _adoc_delimiter(stripped) or stripped.startswith("|==="):
            j = i + 1
            while j < n and lines[j].strip() != stripped:
                j += 1
            last = min(j, n - 1)
            kind: BlockKind = "skip"
            if stripped.startswith("|==="):
                kind = "table"
            elif stripped[0] in "-.`" or stripped == "++++":
                kind = "code"
            elif stripped[0] == "/":
                kind = "skip"  # a comment block
            else:
                # Example, sidebar, quote, open blocks: only the delimiters are skipped.
                spans[i] = Span(i, i, "skip")
                if j < n:
                    spans[j] = Span(j, j, "skip")
                i += 1
                continue
            first = i
            # Attribute lines right above ([source,go], [cols="1,2"], .Title) belong to it.
            while first > 0 and re.match(r"^\[.*\]$|^\.\S", lines[first - 1].strip()):
                first -= 1
                spans.pop(first, None)
            spans[first] = Span(first, last, kind)
            i = last + 1
            continue
        if stripped.startswith("//") and not stripped.startswith("///"):
            if "docnevis:" not in stripped:
                spans[i] = Span(i, i, "skip")
        elif re.match(r"^:[\w-]+!?:", stripped):
            spans[i] = Span(i, i, "skip")  # a document attribute (:toc: left)
        i += 1
    return spans


# --- tables -------------------------------------------------------------------------------


@dataclass
class Table:
    header: list[str]
    rows: list[list[str]]
    style: str  # md: pipe; rst: list-table, grid, simple; adoc: rows, cells
    head: list[str] = field(default_factory=list)  # lines kept above (directive and options)
    lines: list[int] = field(default_factory=list)  # 0-based body lines that are the table


DEFAULT_STYLE: dict[Format, str] = {"md": "pipe", "rst": "list-table", "adoc": "rows"}


def parse_table(fmt: Format, body: list[str]) -> Table | None:
    """The first table in a generated section's text, in any form DocNevis writes."""
    if fmt == "rst":
        return _rst_list_table(body) or _rst_grid(body) or _rst_simple(body)
    if fmt == "adoc":
        return _adoc_table(body)
    return _md_table(body)


def _split_pipe(line: str) -> list[str]:
    inner = line.strip()
    inner = inner[1:] if inner.startswith("|") else inner
    inner = inner[:-1] if inner.endswith("|") and not inner.endswith("\\|") else inner
    return [c.strip() for c in re.split(r"(?<!\\)\|", inner)]


def _md_table(body: list[str]) -> Table | None:
    idx = [i for i, line in enumerate(body) if line.strip().startswith("|")]
    if len(idx) < 2:
        return None
    rows = [_split_pipe(body[i]) for i in idx]
    return Table(rows[0], rows[2:], "pipe", lines=idx)


_LIST_TABLE_ROW = re.compile(r"^[*+-]\s+-(?:\s+|$)")


def _rst_list_table(body: list[str]) -> Table | None:
    start = next((i for i, line in enumerate(body) if ".. list-table::" in line), None)
    if start is None:
        return None
    head = [body[start]]
    i = start + 1
    while i < len(body) and (body[i].strip().startswith(":") or not body[i].strip()):
        if body[i].strip():
            head.append(body[i])
        i += 1
    rows: list[list[str]] = []
    cell: list[str] | None = None
    used = list(range(start, i))
    for j in range(i, len(body)):
        stripped = body[j].strip()
        if not stripped:
            continue
        used.append(j)
        row = _LIST_TABLE_ROW.match(stripped)
        if row:
            # A row is a bullet of any kind followed by its first cell: `* - a` or `- - a`.
            rows.append([])
            cell = [stripped[row.end() :]]
            rows[-1].append("")
        elif stripped.startswith("- ") or stripped == "-":
            cell = [stripped[2:]]
            if rows:
                rows[-1].append("")
        elif cell is not None:
            cell.append(stripped)
        else:
            continue
        if rows and cell is not None:
            rows[-1][-1] = _line_block(cell)
    header_rows = 1 if any(":header-rows: 1" in h for h in head) else 0
    if not rows:
        return None
    header = rows[0] if header_rows else []
    return Table(header, rows[header_rows:], "list-table", head, used)


def _line_block(cell: list[str]) -> str:
    """A list-table cell's text; a line block (`| a` / `| b`) is a value of several lines."""
    # reST's line block is `| ` with a space (or a lone `|` for an empty line); `|0` is text.
    if all(c == "|" or c.startswith("| ") for c in cell if c):
        return "\n".join(c[1:].strip() for c in cell)
    return " ".join(cell).strip()


def _rst_grid(body: list[str]) -> Table | None:
    idx = [i for i, line in enumerate(body) if line.strip()[:1] in ("+", "|")]
    borders = [i for i in idx if re.match(r"^\+[-=+]+\+$", body[i].strip())]
    if len(borders) < 2:
        return None
    border = body[borders[0]].strip()
    cuts = [k for k, ch in enumerate(border) if ch == "+"]
    indent = len(body[borders[0]]) - len(body[borders[0]].lstrip())
    groups: list[list[str]] = []
    header_end = next((b for b in borders if "=" in body[b]), None)
    header: list[str] = []
    for a, b in itertools.pairwise(borders):
        texts = ["" for _ in cuts[1:]]
        for i in range(a + 1, b):
            line = body[i][indent:]
            for c, (lo, hi) in enumerate(itertools.pairwise(cuts)):
                part = line[lo + 1 : hi].strip() if len(line) > lo else ""
                if part:
                    texts[c] = f"{texts[c]}\n{part}" if texts[c] else part
        if b == header_end:
            header = texts
        else:
            groups.append(texts)
    return Table(header, groups, "grid", lines=list(range(borders[0], borders[-1] + 1)))


def _rst_simple(body: list[str]) -> Table | None:
    borders = [i for i, line in enumerate(body) if re.match(r"^=+( +=+)+$", line.strip())]
    if len(borders) < 2:
        return None
    border = body[borders[0]]
    cols = [(m.start(), m.end()) for m in re.finditer(r"=+", border)]

    def cells(line: str) -> list[str]:
        out = []
        for c, (lo, _) in enumerate(cols):
            hi = cols[c + 1][0] if c + 1 < len(cols) else len(line)
            out.append(line[lo:hi].strip())
        return out

    has_header = len(borders) >= 3
    header = cells(body[borders[0] + 1]) if has_header else []
    start = borders[1] if has_header else borders[0]
    rows: list[list[str]] = []
    for i in range(start + 1, borders[-1]):
        if not body[i].strip():
            continue
        parts = cells(body[i])
        if rows and not parts[0]:
            rows[-1] = [f"{a}\n{b}" if b else a for a, b in zip(rows[-1], parts, strict=False)]
        else:
            rows.append(parts)
    return Table(header, rows, "simple", lines=list(range(borders[0], borders[-1] + 1)))


def _adoc_cells(line: str) -> list[str]:
    """The cells a line of an AsciiDoc table starts (`|a |b`); none for a continuation."""
    stripped = line.strip()
    if not stripped.startswith("|"):
        return []
    return [p.strip() for p in re.split(r"(?<!\\)\|", stripped)[1:]]


def _count_cols(spec: str) -> int:
    """Columns an AsciiDoc `cols` value declares: "1,2" is two, "4*" four, "2*,1" three."""
    total = 0
    for part in spec.split(","):
        m = re.match(r"\s*(\d+)\*", part)
        total += int(m.group(1)) if m else 1
    return total


def _adoc_table(body: list[str]) -> Table | None:
    opens = [i for i, line in enumerate(body) if line.strip().startswith("|===")]
    if len(opens) < 2:
        return None
    a, b = opens[0], opens[1]
    head: list[str] = []
    k = a - 1
    while k >= 0 and re.match(r"^\[.*\]$|^\.\S", body[k].strip()):
        head.insert(0, body[k])
        k -= 1
    groups: list[list[str]] = [[]]
    for line in body[a + 1 : b]:
        if line.strip():
            groups[-1].append(line)
        elif groups[-1]:
            groups.append([])
    groups = [g for g in groups if g]
    # A cell per line: some row (after the first) is several lines of one cell each.
    style = (
        "cells"
        if any(len(g) > 1 and all(len(_adoc_cells(line)) == 1 for line in g) for g in groups[1:])
        else "rows"
    )
    cells: list[str] = []
    for group in groups:
        for line in group:
            parts = _adoc_cells(line)
            if parts:
                cells += parts
            elif cells:
                cells[-1] = f"{cells[-1]}\n{line.strip()}"
    values = [c.removesuffix(" +").replace(" +\n", "\n").replace("\\|", "|") for c in cells]
    values = [v.replace(" +\n", "\n") for v in values]
    declared = next(
        (_count_cols(m.group(1)) for h in head if (m := re.search(r'cols="?([^"\]]+)', h))),
        0,
    )
    first = groups[0] if groups else []
    if style == "rows":
        width = declared or (len(_adoc_cells(first[0])) if first else 1)
    else:
        width = declared or len(first) or 1
    if width < 1:
        return None  # its first line has no cells: not a table DocNevis can read
    rows = [values[i : i + width] for i in range(0, len(values), width)]
    # A header: marked as such, or (implicitly) a first row on one line with a blank after it.
    # (Asciidoctor's rule; with one column, a row per line and a cell per line look the same.)
    implicit = (style == "rows" or width == 1) and len(first) == 1 and len(groups) > 1
    if any("header" in h for h in head) or implicit:
        header, data = (rows[0], rows[1:]) if rows else ([], [])
    else:
        header, data = [], rows
    return Table(header, data, style, head, lines=list(range(a - len(head), b + 1)))


def table_style(fmt: Format, body: list[str]) -> tuple[str, list[str]]:
    """The form of the table a generated section already has (and its directive lines), or
    the format's default for a new one."""
    table = parse_table(fmt, body)
    if table is None:
        return DEFAULT_STYLE[fmt], []
    return table.style, table.head


def render_table(
    fmt: Format, headers: list[str], rows: list[list[str]], existing: list[str] | None = None
) -> list[str]:
    """A table in the doc's own form. Cell values may span several lines ("\\n")."""
    style, head = table_style(fmt, existing or [])
    if fmt == "rst":
        if style == "grid":
            return _render_grid(headers, rows)
        if style == "simple" and len(headers) > 1:
            # One column of a simple table reads as a section title (`====` / name / `====`).
            return _render_simple(headers, rows)
        if style == "simple":
            return _render_grid(headers, rows)
        return _render_list_table(headers, rows, head)
    if fmt == "adoc":
        return _render_adoc(headers, rows, style, head)
    return _render_pipe(headers, rows, existing or [])


_PIPE_SEPARATOR = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)*\s*:?-{3,}:?\s*\|?\s*$")


def _render_pipe(
    headers: list[str], rows: list[list[str]], existing: list[str] | None = None
) -> list[str]:
    def cell(text: str) -> str:
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        return "<br>".join(lines).replace("|", "\\|")

    # Compact rows, no padding: a new or longer value changes only its own line in a diff.
    def line(cells: list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    # The separator row as the table already writes it (`|---|---|`), when the header row
    # stays as it was: a rebuild then changes no line it does not need to. A header rewritten
    # compact gets a compact separator too (not a padded `| ------------ |` under it), with
    # the old alignment colons.
    header = line([cell(h) for h in headers])
    separator = line(["---"] * len(headers))
    old_lines = existing or []
    for i, old in enumerate(old_lines):
        if _PIPE_SEPARATOR.match(old) and len(_split_pipe(old)) == len(headers):
            if i > 0 and old_lines[i - 1].strip() == header:
                separator = old.strip()
            else:
                separator = line([_aligned(c) for c in _split_pipe(old)])
            break
    return [
        header,
        separator,
        *(line([cell(c) for c in r]) for r in rows),
    ]


def _aligned(cell: str) -> str:
    """A separator cell written compact, keeping its alignment (`:---`, `---:`, `:---:`)."""
    cell = cell.strip()
    left, right = cell.startswith(":"), cell.endswith(":") and len(cell) > 1
    return (":" if left else "") + "---" + (":" if right else "")


# A cell line reST would read as markup: only punctuation ("" reads as a title overline) or
# starting like a list item.
# A cell line reST would read as markup (and a leading backslash, which reST would drop)
# is written with a backslash in front.
_RST_MARKUP_START = re.compile(r"^(?:[^\w\s]+$|[-*+]\s|#\.\s|\d+\.\s|\\)")


def _rst_cell(text: str) -> str:
    text = rst_literals(text)
    lines = [("\\" + line) if _RST_MARKUP_START.match(line) else line for line in text.split("\n")]
    return "\n".join(lines)


def _render_list_table(headers: list[str], rows: list[list[str]], head: list[str]) -> list[str]:
    # A :widths: option for another number of columns would be an error: it is dropped.
    head = [
        h
        for h in head
        if not (
            h.strip().startswith(":widths:")
            and len(h.split(":", 2)[2].split()) not in (1, len(headers))
        )
    ]
    head = head or [".. list-table::", "   :header-rows: 1"]
    if not any(":header-rows:" in h for h in head):
        head = [*head, "   :header-rows: 1"]
    out = [*head, ""]
    for row in [headers, *rows]:
        for c, value in enumerate(row):
            lead = "   * - " if c == 0 else "     - "
            lines = [line.strip() for line in _rst_cell(value).split("\n") if line.strip()]
            if len(lines) <= 1:
                out.append((lead + (lines[0] if lines else "")).rstrip())
            else:
                out.append(f"{lead}| {lines[0]}")
                out += [f"       | {line}" for line in lines[1:]]
    return out


def _cell_lines(rows: list[list[str]]) -> list[list[list[str]]]:
    return [[_rst_cell(v).split("\n") or [""] for v in row] for row in rows]


def _render_grid(headers: list[str], rows: list[list[str]]) -> list[str]:
    all_rows = _cell_lines([headers, *rows])
    widths = [max(len(line) for row in all_rows for line in row[c]) for c in range(len(headers))]

    def border(ch: str) -> str:
        return "+" + "+".join(ch * (w + 2) for w in widths) + "+"

    out = [border("-")]
    for r, row in enumerate(all_rows):
        height = max(len(cell) for cell in row)
        for k in range(height):
            parts = [
                (cell[k] if k < len(cell) else "").ljust(w)
                for cell, w in zip(row, widths, strict=False)
            ]
            out.append("| " + " | ".join(parts) + " |")
        out.append(border("=" if r == 0 and headers else "-"))
    return out


def _render_simple(headers: list[str], rows: list[list[str]]) -> list[str]:
    all_rows = _cell_lines([headers, *rows])
    widths = [
        max(1, *(len(line) for row in all_rows for line in row[c])) for c in range(len(headers))
    ]
    rule = "  ".join("=" * w for w in widths)

    def lines_of(row: list[list[str]]) -> list[str]:
        first = " ".join(row[0])  # the first column cannot continue on another line
        cells = [[first], *row[1:]]
        height = max(len(cell) for cell in cells)
        return [
            "  ".join(
                (cell[k] if k < len(cell) else "").ljust(w)
                for cell, w in zip(cells, widths, strict=False)
            ).rstrip()
            for k in range(height)
        ]

    out = [rule, *lines_of(all_rows[0]), rule]
    for row in all_rows[1:]:
        out += lines_of(row)
    return [*out, rule]


def _adoc_cell(text: str) -> str:
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    return " +\n".join(lines).replace("|", "\\|")


def _render_adoc(
    headers: list[str], rows: list[list[str]], style: str, head: list[str]
) -> list[str]:
    # Kept attribute lines must still fit: a `cols` for another number of columns is reset.
    head = [
        re.sub(r'cols="?[^",\]]*(?:,[^",\]]*)*"?', f'cols="{len(headers)}*"', h)
        if (m := re.search(r'cols="?([^"\]]+)', h)) and _count_cols(m.group(1)) != len(headers)
        else h
        for h in head
    ]
    if style == "cells":
        # A cell per line: the columns must be declared (else the first line, one cell, makes
        # a table of one column), and so must a header written on several lines.
        if not any("cols=" in h for h in head):
            head = [f'[cols="{len(headers)}*"]', *head]
        if headers and not any("header" in h for h in head):
            head = [*head, '[options="header"]']
    out = [*head, "|==="]
    if style == "cells":
        out += [f"|{_adoc_cell(h)}" for h in headers]
        for row in rows:
            out.append("")
            out += [f"|{_adoc_cell(c)}" for c in row]
    else:
        out.append(" ".join(f"|{_adoc_cell(h)}" for h in headers))
        out.append("")
        out += [" ".join(f"|{_adoc_cell(c)}" for c in row) for row in rows]
    out.append("|===")
    return out


def render_list(fmt: Format, items: list[str]) -> list[str]:
    if fmt == "adoc":
        return [f"* {item}" for item in items]
    if fmt == "rst":
        return [f"- {rst_literals(item)}" for item in items]
    return [f"- {item}" for item in items]


def render_fence(fmt: Format, language: str, lines: list[str]) -> list[str]:
    if fmt == "rst":
        directive = f".. code-block:: {language}" if language else "::"
        return [directive, "", *(f"   {line}" if line else "" for line in lines)]
    if fmt == "adoc":
        return [*([f"[source,{language}]"] if language else []), "----", *lines, "----"]
    return [f"```{language}", *lines, "```"]


def wrap_region(fmt: Format, body: list[str]) -> list[str]:
    """The content between a region's markers. reST needs a blank line after the
    `.. docnevis:begin` comment (else the content is read as part of it) and before the end
    comment."""
    if fmt == "rst":
        return ["", *body, ""]
    return body


def region_markers(fmt: Format, region_id: str) -> tuple[str, str]:
    if fmt == "rst":
        return f".. docnevis:begin id={region_id}", ".. docnevis:end"
    if fmt == "adoc":
        return f"// docnevis:begin id={region_id}", "// docnevis:end"
    return f"<!-- docnevis:begin id={region_id} -->", "<!-- docnevis:end -->"


# Files that record the past: a changelog's "Add `--ignore-contain`" stays true after the
# option is renamed, so they are never checked against today's code.
_HISTORY_NAME = re.compile(
    r"^(changelog|changes|history|news|releases?|release[-_ ]notes)(\.[\w.]+)?$", re.IGNORECASE
)
_HISTORY_DIRS = {
    "changelog",
    "changelog.d",
    "changes",
    "newsfragments",
    "release-notes",
    "releases",
}


def is_history_doc(path: str) -> bool:
    """Whether a doc is a changelog, release notes or the like (`CHANGELOG.md`,
    `docs/changelog.rst`, `changelog.d/1234.feature.md`)."""
    parts = path.removeprefix("code:").lower().split("/")
    return bool(_HISTORY_NAME.match(parts[-1])) or any(d in _HISTORY_DIRS for d in parts[:-1])
