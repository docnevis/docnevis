"""Compare what the docs say (claims) with what the code defines (facts)."""

from __future__ import annotations

import difflib
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Literal

from docnevis.config import Config
from docnevis.docformat import (
    BlockKind,
    Format,
    Heading,
    built_reference,
    code_spans,
    doc_format,
    is_history_doc,
    is_list_item,
    list_marker,
    parse_table,
    structure,
)
from docnevis.managed import BEGIN, END, DocUpdate, find_regions
from docnevis.outline import headings, is_item_heading, without_section
from docnevis.read.claims import Claim, ClaimSet, exact_mentions
from docnevis.read.evidence import ROUTE_METHODS, braces
from docnevis.read.facts import (
    Fact,
    FactChange,
    FactDiff,
    FactSet,
    identity,
    normalize_name,
    same_value,
)

# A doc block that names at least this many facts of one type, and at least half of them,
# is treated as a list of that type, so a missing fact means the list is incomplete.
MIN_LIST_ITEMS = 3

FindingKind = Literal[
    "incomplete",
    "unknown",
    "changed",
    "undocumented",
    "managed",
    "missing_section",
    "ai_docs",
    "config",
    "missing_path",
]


@dataclass(frozen=True)
class Block:
    first: int  # 1-based
    last: int
    kind: BlockKind

    def contains(self, line: int) -> bool:
        return self.first <= line <= self.last


def _kind(lines: list[str], fmt: Format = "md") -> BlockKind:
    stripped = [s.strip() for s in lines if s.strip()]
    if stripped and all(s.startswith("|") for s in stripped):
        return "table"
    first = stripped[0] if stripped else ""
    if is_list_item(first, fmt):
        return "list"
    return "prose"


def _is_separator(line: str) -> bool:
    """Blank lines, DocNevis markers and one-line comments separate blocks."""
    stripped = line.strip()
    if not stripped or BEGIN.search(stripped) or END.search(stripped):
        return True
    return stripped.startswith("<!--") and stripped.endswith("-->")


def split_blocks(lines: list[str], fmt: Format = "md") -> list[Block]:
    """Paragraphs, lists, tables, headings and code blocks of a doc. reST and AsciiDoc mark
    some blocks by syntax (literal blocks, directives, `|===` tables, `----` listings,
    underlined titles, comments); those are taken whole first."""
    blocks: list[Block] = []
    marked = structure(lines, fmt)
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if _is_separator(line):
            i += 1
            continue
        if i in marked:
            span = marked[i]
            if span.kind != "skip":
                blocks.append(Block(span.first + 1, span.last + 1, span.kind))
            i = span.last + 1
            continue
        if fmt == "md" and line.lstrip().startswith(("```", "~~~")):
            fence = line.lstrip()[:3]
            j = i + 1
            while j < n and not lines[j].lstrip().startswith(fence):
                j += 1
            blocks.append(Block(i + 1, min(j, n - 1) + 1, "code"))
            i = j + 1
            continue
        if fmt == "md" and line.lstrip().startswith("#"):
            blocks.append(Block(i + 1, i + 1, "heading"))
            i += 1
            continue
        j = i
        while True:
            while (
                j + 1 < n
                and not _is_separator(lines[j + 1])
                and j + 1 not in marked
                and not (fmt == "md" and lines[j + 1].lstrip().startswith(("#", "```", "~~~")))
            ):
                j += 1
            # A list goes on after blank lines when the next line is another item or an
            # indented paragraph of the last item (a "loose" Markdown list).
            k = j + 1
            while k < n and not lines[k].strip():
                k += 1
            if (
                _kind(lines[i : j + 1], fmt) == "list"
                and k > j + 1
                and k < n
                and k not in marked
                and (_kind([lines[k]], fmt) == "list" or lines[k][:1] in (" ", "\t"))
                # In reST and AsciiDoc another kind of marker starts another list.
                and (
                    fmt == "md"
                    or _kind([lines[k]], fmt) != "list"
                    or list_marker(lines[k], fmt) == list_marker(lines[i], fmt)
                )
            ):
                j = k
                continue
            break
        blocks.append(Block(i + 1, j + 1, _kind(lines[i : j + 1], fmt)))
        i = j + 1
    return blocks


# A code block is a list (like a tree of names) only when most of its lines name an item;
# example code that calls a few functions is not.
CODE_LIST_SHARE = 0.6


# Lines that frame a code block rather than hold code: fences, reST directives and their
# options, AsciiDoc delimiters and attribute lines.
_CODE_FRAME = re.compile(r"^(```|~~~|\.\. [\w:-]+::|:[\w-]+:|-{4,}|\.{4,}|\[.*\]$|::$)")


def _code_is_list(lines: list[str], block: Block, claims: list[Claim]) -> bool:
    content = [
        n
        for n in range(block.first, block.last + 1)
        if lines[n - 1].strip() and not _CODE_FRAME.match(lines[n - 1].strip())
    ]
    named = {c.line for c in claims}
    return bool(content) and len(named & set(content)) >= CODE_LIST_SHARE * len(content)


# Commands that run a named target: "make run" mentions the target "run".
_RUNNER = re.compile(
    r"^`?(?:make|gmake|just|task|rake|mage|npm run|yarn run|yarn|pnpm run|pnpm|bun run)\s+"
    r"(?P<target>[\w:./-]+)`?$"
)
# A task runner on its own ("Run `make` to build") names the tool, not one of its targets.
_RUNNER_ONLY = re.compile(r"^`?(?:make|gmake|just|task|rake|mage|npm|yarn|pnpm|bun)`?$")


_LITERAL = re.compile(r"""(["'`])([^"'`\n]+)\1""")


def _literal_on(name: str, quote: str) -> bool:
    """Whether the name is a whole string literal on a code line ("-f" in
    `add_argument("-f", "--file")`, or "a" in `short: 'a'` for "-a"), not just a word in it
    (a handler `handle_rename`). Same letters and case; dashes in front do not count."""
    key = name.strip(" `").lstrip("-")
    return bool(key) and any(
        m.group(2).strip().lstrip("-") == key for m in _LITERAL.finditer(quote)
    )


# A URL's path after a variable or a host: `$BASE/books`, `${API}/loans`, `http://h:3000/x`.
_URL_PATH = re.compile(r"(?:\$\{?\w+\}?|https?://[^/\s]+)(/[\w/:{}.\-]*)")

# Alternatives inside a name: `.(git|fd)ignore`.
_CHOICE = re.compile(r"\(([\w-]+(?:\|[\w-]+)+)\)")

# A flag written with its value: `--width=(columns)`, `--level=<depth>`, `-n NUM`.
_FLAG_VALUE = re.compile(
    r"(--?[A-Za-z0-9][\w\[\]-]*)(?:=\S+|\s+(?:<[^>]+>|\([^)]+\)|[A-Z][A-Z_]*))"
)

# Letters a doc marks as optional inside a name: `--colo[u]r`.
_OPTIONAL_LETTERS = re.compile(r"(?<=[A-Za-z])\[([a-z]{1,3})\](?=[A-Za-z-]|$|`)")


def match_fact(name: str, facts: list[Fact], context: str = "", section: str = "") -> Fact | None:
    """The fact a doc mention refers to (see `_match_name`). Items per package
    (`build (@pinboard/core)`) or per parent (`ai-docs --docs`) are also found by their bare
    name (`npm run build`, `--docs`): the one whose parent is the heading of the mention's
    `section` (`## ai-docs`), else whose package the mention's line (`context`) names
    (`-w @pinboard/server`), else the one nearest the repository's top (the root package's)."""
    scoped = [f for f in facts if f.package]
    if scoped and not any(identity(f.name) == identity(name) for f in facts):
        # The bare name first: other rules (a string on the item's own line) would take the
        # first package's `build` for every `build`.
        bare = _match_name(name, [Fact(f.type, f.bare, f.fields, f.evidence) for f in scoped])
        if bare is not None:
            candidates = [f for f in scoped if f.bare == bare.name]
            # The parent whose own section the mention is in (`--docs` under `## ai-docs`).
            under = [f for f in candidates if section and is_item_heading(f.package, section)]
            if len(under) == 1:
                return under[0]
            # The package the line names as a whole (`@pinboard/core`, not the `pinboard` in
            # it); the longest such name is the most specific.
            named = [
                f
                for f in candidates
                if re.search(rf"(?<![\w@/.-]){re.escape(f.package)}(?![\w/.-])", context, re.I)
            ]
            if named:
                return max(named, key=lambda f: len(f.package))
            return min(
                candidates,
                key=lambda f: min((e.file.count("/") for e in f.evidence), default=0),
            )
    return _match_name(name, facts)


# A query string after a path: `GET /cards?column=later` is the route `GET /cards`.
_QUERY = re.compile(r"(?<=[\w/}])\?[^\s`]*$")


def _match_name(name: str, facts: list[Fact]) -> Fact | None:
    if "/" in name and _QUERY.search(name.strip(" `")):
        return _match_name(_QUERY.sub("", name.strip(" `")), facts)
    found = _match_plain(name, facts)
    if found is None and (m := re.match(r"^(--?[\w-]+)=(\S+)$", name.strip(" `"))):
        # `--color=always` is the value `always` of `--color` (named `--color always`).
        found = _match_plain(f"{m.group(1)} {m.group(2)}", facts)
    if found is None and (shape := _route_shape(name)) is not None:
        # Docs name path parameters as they like (`{fcid}` for `{federationContextId}`,
        # `:id`): the one route of that method and path shape.
        same = [f for f in facts if _route_shape(f.name) == shape]
        if len(same) == 1:
            return same[0]
    return found


def _route_shape(name: str) -> str | None:
    """`GET /{fcid}/zones/{zoneId}` as `GET /{}/zones/{}`; None for a name that is no route."""
    m = re.match(r"^([A-Za-z]+)\s+(/\S*)$", name.strip(" `"))
    if m is None or m.group(1).upper() not in ROUTE_METHODS:
        return None
    return m.group(1).upper() + " " + re.sub(r"\{[\w-]*\}", "{}", braces(m.group(2)))


def _match_plain(name: str, facts: list[Fact]) -> Fact | None:
    """The fact a doc mention refers to: by name (also without a task runner or the
    program's name in front, so "make run" is the target "run" and "taskflow add" the command
    "add"), then by a looser form of the name when only one fact
    has it ("v1beta1.Federation" is "Federation"), then by a field value (an environment
    variable's value, a type's group), then as an alias written as a string on the fact's
    own definition line (`add_argument("-f", "--file")` makes "-f" the same flag as
    "--file")."""
    key = normalize_name(name)
    if not key:
        # A name made only of symbols (`{/.}`) is matched exactly.
        bare = name.strip(" `")
        return next((f for f in facts if f.name.strip(" `") == bare), None) if bare else None
    choice = _CHOICE.search(name)
    if choice:
        # `.(git|fd)ignore` is `.gitignore` or `.fdignore`: the one the code has.
        for option in choice.group(1).split("|"):
            hit = match_fact(name[: choice.start()] + option + name[choice.end() :], facts)
            if hit is not None:
                return hit
    bundle = re.fullmatch(r"-([A-Za-z0-9]{2,4})", name.strip(" `"))
    if bundle and not any(identity(f.name) == identity(name) for f in facts):
        # `-HI` is `-H` and `-I` together: the first of them, when each is a known flag.
        hits = [match_fact(f"-{c}", facts) for c in bundle.group(1)]
        if all(h is not None for h in hits):
            return hits[0]
    valued = _FLAG_VALUE.fullmatch(name.strip(" `"))
    if valued:
        # `--width=(columns)`, `--level=<depth>`, `--sort FIELD`: the flag with its value.
        return match_fact(valued.group(1), facts)
    optional = _OPTIONAL_LETTERS.search(name)
    if optional:
        # `--colo[u]r` is `--color` or `--colour`, whichever the code has.
        for form in (_OPTIONAL_LETTERS.sub("", name), _OPTIONAL_LETTERS.sub(r"\1", name)):
            hit = match_fact(form, facts)
            if hit is not None:
                return hit
    if name.strip(" `").startswith("-") and any(f.name.startswith("-") for f in facts):
        # Where items are named with their dashes (flags), "--limit" is never the dashless
        # "limit" (a positional argument): renaming --limit to --max must leave it unknown.
        facts = [f for f in facts if f.name.startswith("-")]
    # The same form first ("category" is the argument, not the flag "--category"), then
    # without the dashes (a JS option named "all" written as "--all").
    for same in (identity, normalize_name):
        for fact in facts:
            if same(fact.name) == same(name):
                return fact
    # Only when it points at one fact: "POST /notes" and "GET /notes" share their last part.
    # Only for one-word names (a qualified name): "DELETE /notes" is not "GET /notes".
    loose = [f for f in facts if " " not in name.strip() + f.name and same_value(f.name, name)]
    if len(loose) == 1:
        return loose[0]
    runner = _RUNNER.match(name.strip())
    if runner:
        target = normalize_name(runner.group("target"))
        for fact in facts:
            if normalize_name(fact.name) == target:
                return fact
    # A command written after the program's name ("taskflow add", "ledger budget set"): the
    # words after the first ones name the item. Not for paths ("GET /notes" is one name).
    words = name.strip(" `").split()
    if len(words) > 1 and "/" not in name:
        for start in range(1, len(words)):
            rest = identity(" ".join(words[start:]))
            hits = [f for f in facts if identity(f.name) == rest]
            if hits:
                return hits[0]
    # A field value names its item only when no other item has it: `recipes`, the parent of
    # `recipes learn`, `recipes check` and `recipes list`, is none of them.
    valued_hits = [
        f for f in facts if any(len(v) >= 3 and normalize_name(v) == key for v in f.fields.values())
    ]
    if len(valued_hits) == 1:
        return valued_hits[0]
    for fact in facts:
        if any(_literal_on(name, ev.quote) for ev in fact.evidence):
            return fact
    # The negated form of a flag (`--no-release-draft` for `releaseDraft`, `--no-color` for
    # `--color`): argument parsers such as meow, yargs, commander and argparse's
    # BooleanOptionalAction accept it for every boolean flag.
    # Also after the command it belongs to (`init --no-local` is `init --local`).
    negated = re.match(r"^((?:\S+ )*)--no-(.+)$", name.strip(" `"))
    if negated:
        found = match_fact(f"{negated.group(1)}--{negated.group(2)}", facts)
        if found is not None:
            return found
    # A URL of a route (`$BASE/books`, `http://localhost:3000/books`, `/books`) in an example:
    # the route with that path, when the code has one ("METHOD /path" names).
    url = _URL_PATH.fullmatch(name.strip(" `\"'"))
    if url:
        path = url.group(1).rstrip("/") or "/"
        hits = [f for f in facts if f.name.split()[-1].rstrip("/") == path]
        if hits:
            return hits[0]
    # A short flag set on the item's own lines below its definition (`.short("m")`), or a
    # field that holds exactly this flag (fd's `print0` with `short: -0`).
    if name.strip(" `").startswith("-"):
        flag = name.strip(" `")
        hits = [f for f in facts if flag in {str(v).strip() for v in f.fields.values()}]
        if len(hits) == 1:
            return hits[0]
        bare = flag.lstrip("-")
        sharing = [f for f in facts if bare in {a.lstrip("-") for a in f.aliases}]
        if sharing:
            # Flags of different subcommands may share a short form (logq's `-n` is `--limit`
            # on search and `--lines` on tail): the flag exists either way; the first by name,
            # so the choice is stable.
            return min(sharing, key=lambda hit: hit.name)
    return None


# The detail of a "not documented" finding whose kind no doc is mapped to: `docnevis
# generate` writes pages for such kinds.
UNMAPPED = "no doc is mapped to this kind"


@dataclass
class Finding:
    kind: FindingKind
    fact_type: str
    names: list[str]
    doc: str | None = None
    first: int = 0
    last: int = 0
    block: BlockKind | None = None
    # For incomplete lists: the facts the block does name.
    listed: list[str] = field(default_factory=list)
    detail: str = ""
    # True when the finding involves something that changed in the code (with --from).
    from_change: bool = False
    # Names in `names` that are new since the commit being compared with.
    new: list[str] = field(default_factory=list)
    # True when `docnevis update --write` fixes this (it is inside a managed region).
    fixable: bool = False
    # Why this was accepted as is by a merged "no change needed" decision ("" = still open).
    accepted: str = ""
    # Why the AI left this for a person ("needs_person": it cannot tell what replaced an old
    # name), remembered while the text is unchanged. The finding stays open.
    person: str = ""
    # For a name the change removed: the item's new name, when it was renamed.
    renamed_to: str = ""
    # Other lines of the block that name it too (reported once per block).
    also: list[int] = field(default_factory=list)
    # For an incomplete list split into sections: the headings of its parts.
    sections: list[str] = field(default_factory=list)
    # For an incomplete list of one group of items (the flags of one subcommand): the field
    # and value they share, "command: search".
    group: str = ""

    @property
    def where(self) -> str:
        if self.doc is None:
            return "(no doc)"
        lines = f"{self.first}" if self.first == self.last else f"{self.first}-{self.last}"
        return f"{self.doc}:{lines}"


def renamed_to(fact_type: str, name: str, renames: dict[tuple[str, str], Fact]) -> str:
    """The new name of a renamed item that a doc still calls `name` ("" if none)."""
    new = renames.get((fact_type, identity(name)))
    if new is None:
        loose = [
            f
            for (t, k), f in renames.items()
            if t == fact_type and k.lstrip("-") == normalize_name(name)
        ]
        new = loose[0] if len(loose) == 1 else None
    return new.name if new is not None else ""


# Share of a list's items that must start with an item's name for the list to be a list of
# those items (eza's `- **-a**, **--all**: ...`), not one that mentions some in passing.
ITEMS_LEAD = 0.8


def _items_lead(lines: list[str], block: Block, known: list[Fact], fmt: Format) -> bool:
    """Whether most items of a list block start with the name of a known item."""
    entries, leading = _leaders(lines, block, known, fmt)
    return entries > 0 and len(leading) >= ITEMS_LEAD * entries


def _lead(lines: list[str], block: Block, known: list[Fact], fmt: Format = "md") -> bool:
    """Whether most entries of a list or table start with an item: list items, or table rows
    by their first cell (the header and separator left out)."""
    entries, leading = _leaders(lines, block, known, fmt)
    return entries > 0 and len(leading) >= ITEMS_LEAD * entries


def _leaders(
    lines: list[str], block: Block, known: list[Fact], fmt: Format = "md"
) -> tuple[int, list[Fact]]:
    """How many entries a list or table has, and the items that start them: the first word of
    a list item, the first cell of a table row (whose first name leads it when it holds
    several: ``apps`` / ``app_paths``)."""
    leading: list[Fact] = []
    if block.kind == "list":
        entries = 0
        for line in lines[block.first - 1 : block.last]:
            if not is_list_item(line, fmt):
                continue
            entries += 1
            text = line.strip()[len(list_marker(line, fmt)) :].lstrip(" *_`")
            first = re.match(r"[^\s,:;()`*]+", text)
            if first and (hit := match_fact(first.group(0), known)) is not None:
                leading.append(hit)
        return entries, leading
    firsts = _first_cells(lines[block.first - 1 : block.last], fmt)
    for cell in firsts:
        if not cell:
            continue
        hit = match_fact(cell, known) or match_fact(_CELL_NAMES.split(cell)[0].strip(" `*"), known)
        if hit is not None:
            leading.append(hit)
    return len(firsts), leading


_CELL_NAMES = re.compile(r"[\s`]*[/,][\s`]*")


def _first_cells(body: list[str], fmt: Format) -> list[str]:
    """The first cell of every row of a table in any form (Markdown pipes, a reST list-table,
    grid or simple table, an AsciiDoc table), header left out."""
    table = parse_table(fmt, body)
    if table is not None:
        return [row[0].strip(" `*") for row in table.rows if row]
    rows = [line.strip() for line in body if line.strip()]
    rows = [r for r in rows[1:] if not re.fullmatch(r"\|?[\s:|-]+\|?", r)]
    return [r.strip("|").split("|")[0].strip(" `*") for r in rows]


# A code span that is a file path (`target/release/logq`, `src/cli.rs`), not an item.
# One word with folders or a file extension; `GET /books` and `/books` are routes, not paths.
_PATH_SPAN = re.compile(r"^(?!/)[\w.-]+(?:/[\w.-]*)+$|^[\w-]+\.[A-Za-z]\w{0,4}$")


def item_mentions(text: str, fmt: Format) -> str:
    """The parts of a doc that name items as items: code spans that are not file paths, and
    table rows. Plain sentences do not count: "Search, count and follow log files" is not a
    list of the `search` and `count` commands, and `target/release/logq` names no `target`."""
    spans = [s for s in code_spans(text) if not _PATH_SPAN.search(s.strip())]
    lines = text.splitlines()
    rows = [
        line
        for b in split_blocks(lines, fmt)
        if b.kind == "table"
        for line in lines[b.first - 1 : b.last]
    ]
    return "\n".join([*spans, *rows])


def named_items(doc: str, lines: list[str], items: list[Fact]) -> list[str]:
    """The items a doc names as items: in code spans that are not paths, or as the first cell
    of a table row. Plain sentences do not count."""
    text = "\n".join(lines)
    cells = [s for s in code_spans(text) if not _PATH_SPAN.search(s.strip())]
    for b in split_blocks(lines, doc_format(doc)):
        if b.kind == "table":
            cells += _first_cells(lines[b.first - 1 : b.last], doc_format(doc))
    # A flag is not an item of the same word without dashes (`--fail-on` is no Action input
    # `fail-on`, `--batch` no setting `batch`), and the other way round.
    return sorted(
        {
            f.name
            for c in cells
            if (f := match_fact(c, items)) is not None
            and c.strip(" `").startswith("-") == f.bare.strip(" `").startswith("-")
        }
    )


def named_kinds(
    config: Config, facts: FactSet, doc: str, lines: list[str], skip: set[str]
) -> dict[str, list[str]]:
    """The kinds (not in `skip`) a doc names at least MIN_LIST_ITEMS items of, with them."""
    found = {}
    for kind in config.fact_types:
        if kind not in skip:
            named = named_items(doc, lines, facts.of_type(kind))
            if len(named) >= MIN_LIST_ITEMS:
                found[kind] = named
    return found


def built_references(config: Config, doc_lines: dict[str, list[str]]) -> dict[str, list[str]]:
    """Mapped docs with a command-line reference written from the code at build time, and the
    kinds each is mapped to: those kinds count as documented there."""
    kinds: dict[str, set[str]] = defaultdict(set)
    for m in config.mappings:
        kinds[m.docs].update(m.facts)
    return {
        doc: sorted(kinds[doc])
        for doc in sorted(kinds)
        if doc in doc_lines and kinds[doc] and built_reference("\n".join(doc_lines[doc]))
    }


def unmapped_mentions(
    config: Config, facts: FactSet, doc_lines: dict[str, list[str]]
) -> list[tuple[str, str, list[str]]]:
    """Docs that name items of a kind they are not mapped to, so a check never reads them for
    it: (doc, kind, names) where at least MIN_LIST_ITEMS items of that kind are named as items
    (the Rust sample's usage page lists the search flags, but is mapped only to output
    formats, levels and exit codes)."""
    mapped: dict[str, set[str]] = defaultdict(set)
    for m in config.mappings:
        mapped[m.docs].update(m.facts)
    return [
        (doc, kind, names)
        for doc, kinds in mapped.items()
        if doc in doc_lines
        for kind, names in named_kinds(config, facts, doc, doc_lines[doc], kinds).items()
    ]


def _sectioned_lists(
    doc: str,
    fact_type: str,
    lines: list[str],
    parts: list[tuple[Block, dict[tuple[str, str], Fact]]],
    known: list[Fact],
    added: set[tuple[str, str]],
) -> list[Finding]:
    """One list split into sections: lists of a kind under sibling headings (eza's display,
    filtering and long view options), none naming half the items alone, that together do.
    An item none of them names is left out of the whole list; the finding spans every part,
    so a fix can put the item in the section it belongs to."""
    heads = headings(lines, doc_format(doc))

    def above(line: int) -> Heading | None:
        before = [h for h in heads if h.end < line]
        return before[-1] if before else None

    def level_above(line: int) -> int:
        h = above(line)
        return h.level if h else 0

    groups: list[list[tuple[Block, dict[tuple[str, str], Fact]]]] = []
    for part in parts:
        if groups:
            prev = groups[-1][-1][0]
            between = [h for h in heads if prev.last < h.start and h.end < part[0].first]
            level = level_above(prev.first)
            # The next section only: a part three sections further on (the Rust sample's global
            # flags under "Overview", the search flags under "Levels and matching") is another
            # list, not the rest of this one.
            if level and len(between) <= 1 and all(h.level == level for h in between):
                groups[-1].append(part)
                continue
        groups.append([part])
    findings: list[Finding] = []
    for group in groups:
        if len(group) < 2:
            continue
        matched = {k: f for _, m in group for k, f in m.items()}
        if 2 * len(matched) < len(known):
            continue
        missing = [f for f in known if f.key not in matched]
        if not missing:
            continue
        first, last = group[0][0].first, group[-1][0].last
        sections = list(dict.fromkeys(h.text for b, _ in group if (h := above(b.first))))
        findings.append(
            Finding(
                "incomplete",
                fact_type,
                [f.name for f in missing],
                doc,
                first,
                last,
                "list",
                listed=sorted(f.name for f in matched.values()),
                from_change=any(f.key in added for f in missing),
                new=[f.name for f in missing if f.key in added],
                sections=sections,
            )
        )
    return findings


def _mapped_pairs(config: Config) -> list[tuple[str, str]]:
    return sorted({(m.docs, ft) for m in config.mappings for ft in m.facts})


@dataclass
class _Change:
    """What the change being checked did to the facts (all empty for a check from scratch)."""

    added: set[tuple[str, str]] = field(default_factory=set)
    removed: set[tuple[str, str]] = field(default_factory=set)  # (type, normalized name)
    changed: dict[tuple[str, str], FactChange] = field(default_factory=dict)
    renames: dict[tuple[str, str], Fact] = field(default_factory=dict)
    # Names docs give that the kind's files spell but no item has: (doc, kind) -> names.
    unread: dict[tuple[str, str], set[str]] = field(default_factory=dict)

    @classmethod
    def of(cls, diff: FactDiff | None) -> _Change:
        if diff is None:
            return cls()
        return cls(
            {f.key for f in diff.added},
            {(f.type, normalize_name(f.name)) for f in diff.removed},
            {c.after.key: c for c in diff.changed},
            diff.renames(),
        )


# A name with a placeholder in it stands for many names: `DOCNEVIS_PROVIDER_<NAME>_<SETTING>`,
# `New<Op>Request`, `*_types.go`, `{id}` alone is not one (routes have it).
_PATTERN_NAME = re.compile(r"<[A-Za-z_][\w-]*>|\*")


def doc_patterns(lines: list[str]) -> list[re.Pattern[str]]:
    """The name patterns a doc writes in code (`DOCNEVIS_PROVIDER_<NAME>_<SETTING>`), as regular
    expressions a name made from them matches: each `<placeholder>` stands for a word."""
    out = []
    for span in code_spans("\n".join(lines)):
        name = span.strip()
        if _PLACEHOLDER.search(name) and not re.search(r"\s", name):
            parts = _PLACEHOLDER.split(name)
            out.append(re.compile(r"\w+?".join(re.escape(p) for p in parts)))
    return out


_PLACEHOLDER = re.compile(r"<[A-Za-z_][\w-]*>")


def _block_findings(
    doc: str,
    fact_type: str,
    block: Block,
    block_claims: list[Claim],
    known: list[Fact],
    change: _Change,
    in_code: Callable[[str, str], bool | str] | None,
    lines: list[str],
    others: set[str] | frozenset[str] = frozenset(),
) -> tuple[list[Finding], dict[tuple[str, str], Fact], bool]:
    """The findings of one block for one kind (changed items, names the code does not have,
    an incomplete list), the items it names, and whether it was judged as a list (complete or
    not: a list of all the search flags is one, and not a part of a longer list)."""
    findings: list[Finding] = []
    matched: dict[tuple[str, str], Fact] = {}
    # Once per block, not per doc: every place that still names a removed item needs its own
    # fix (a doc can list it in a paragraph and again in a later list).
    unknown_seen: dict[str, Finding] = {}
    heads = headings(lines, doc_format(doc))
    patterns = doc_patterns(lines)
    for claim in block_claims:
        above = [h for h in heads if h.line <= claim.line]
        section = above[-1].text if above else ""
        fact = match_fact(claim.name, known, claim.quote, section)
        if fact is None and _RUNNER_ONLY.match(claim.name.strip()):
            continue  # the tool itself, never an unknown item
        if fact is None and _PATTERN_NAME.search(claim.name):
            continue  # a pattern (`DOCNEVIS_PROVIDER_<NAME>_<SETTING>`), not one item
        if fact is None and any(p.fullmatch(claim.name.strip(" `")) for p in patterns):
            continue  # an example of a pattern the doc gives (`DOCNEVIS_PROVIDER_LOCAL_BASE_URL`)
        if fact is None and any(
            f.package and identity(f.package) == identity(claim.name) for f in known
        ):
            continue  # the parent of items (`recipes` of `recipes learn`), not an item
        if fact is None and identity(claim.name) in others:
            continue  # an item of another kind this doc is checked for
        gone = (fact_type, normalize_name(claim.name)) in change.removed
        where = in_code(fact_type, claim.name) if fact is None and in_code and not gone else ""
        if where:
            # The code has it, just not as an item of this kind; or, in the kind's own files,
            # the reading missed it (worth a note: the recipe reproduces the miss, so the
            # agreement test cannot).
            if where is True or where == "kind":
                change.unread.setdefault((doc, fact_type), set()).add(claim.name.strip(" `"))
            continue
        if fact is not None:
            matched[fact.key] = fact
            diff = change.changed.get(fact.key)
            if diff is not None:
                detail = ", ".join(f"{k}: {a!r} -> {b!r}" for k, (a, b) in diff.fields.items())
                findings.append(
                    Finding(
                        "changed",
                        fact_type,
                        [fact.name],
                        doc,
                        claim.line,
                        claim.line,
                        block.kind,
                        detail=detail,
                        from_change=True,
                    )
                )
        elif normalize_name(claim.name) in unknown_seen:
            seen = unknown_seen[normalize_name(claim.name)]
            if claim.line != seen.first and claim.line not in seen.also:
                seen.also.append(claim.line)
        else:
            unknown_seen[normalize_name(claim.name)] = Finding(
                "unknown",
                fact_type,
                [claim.name],
                doc,
                claim.line,
                claim.line,
                block.kind,
                detail=claim.quote,
                from_change=gone,
                renamed_to=renamed_to(fact_type, claim.name, change.renames),
            )
            findings.append(unknown_seen[normalize_name(claim.name)])
    is_list = len(matched) >= MIN_LIST_ITEMS and 2 * len(matched) >= len(known)
    if is_list and block.kind == "code":
        is_list = _code_is_list(lines, block, block_claims)
    kind = block.kind
    if kind == "list" and _one_entry(lines, block, block_claims, doc_format(doc)):
        # Every name sits in one entry ("builds a `Library` (`{ loanDays: 14, maxLoans: 5 }`,
        # with no `dataFile`)"): a sentence inside a list, judged as text, not as a list.
        kind = "prose"
    missing = [f for f in known if f.key not in matched]
    group = ""
    # A code block that is a list (fd's `fd -h` output: one option per line) can be the list
    # of one group as well; its items lead their lines.
    # Items on lines of their own: one example command naming three options is no list.
    code_list = (
        block.kind == "code"
        and len({c.line for c in block_claims}) >= MIN_LIST_ITEMS
        and _code_is_list(lines, block, block_claims)
    )
    if code_list or (
        block.kind in ("list", "table")
        and len(matched) >= MIN_LIST_ITEMS
        and _lead(lines, block, known, doc_format(doc))
    ):
        # A list of one group (the flags of the `search` subcommand): its items lead its
        # entries, all of them share a field value, and it names at least half of that group.
        # It is that group's list even when it names half of the whole kind (5 of 10 flags):
        # flags of other commands are not missing from it. One entry naming a few "such as"
        # examples is not such a list. The group is the leading items' (a description cell
        # that names a key of another level does not change what the table lists).
        leading = (
            list(matched.values())
            if code_list
            else _leaders(lines, block, known, doc_format(doc))[1]
        )
        named = list({f.key: f for f in leading}.values())
        # Yes/no marks count too (`short_help: yes`, the options `fd -h` shows), but only after
        # any other shared value.
        found = _shared_group(named, known) or _shared_group(named, known, booleans=True)
        if found is not None:
            group, members = found
            is_list = 2 * len(matched) >= len(members)
            missing = [f for f in members if f.key not in matched]
    elif is_list and missing and len(matched) >= MIN_LIST_ITEMS:
        # Any text that names one whole group (all three priorities, `kind: priority`) is
        # about that group: the other groups' items (the columns) are not missing from it.
        found = _shared_group(list(matched.values()), known)
        boolean = _shared_group(list(matched.values()), known, booleans=True)
        if (found is not None and all(f.key in matched for f in found[1])) or _about_other_groups(
            list(matched.values()), missing, known
        ):
            missing = []
        elif boolean is not None and found is None:
            # Every item it names is marked the same way (fd's `-h` block: the options with
            # `short_help: yes`): it lists that group, and only that group's items are missing.
            group, members = boolean
            missing = [f for f in members if f.key not in matched]
    elif not is_list and len(matched) >= MIN_LIST_ITEMS:
        # Text that named every member of a group before this change ("a priority: `low`,
        # `normal` or `high`") leaves out the member the change added (`urgent`). Only new
        # ones: a sentence of a few examples from a group stays as it was.
        found = _shared_group(list(matched.values()), known)
        if found is not None:
            group, members = found
            new = [f for f in members if f.key not in matched and f.key in change.added]
            if new and all(f.key in matched or f.key in change.added for f in members):
                is_list, missing = True, new
                kind = "prose" if block.kind not in ("list", "table") else kind
    if is_list and missing:
        findings.append(
            Finding(
                "incomplete",
                fact_type,
                [f.name for f in missing],
                doc,
                block.first,
                block.last,
                kind,
                listed=sorted(f.name for f in matched.values()),
                from_change=any(f.key in change.added for f in missing),
                new=[f.name for f in missing if f.key in change.added],
                group=group,
            )
        )
    return findings, matched, is_list


def _one_entry(lines: list[str], block: Block, claims: list[Claim], fmt: Format) -> bool:
    """Whether every name a list block mentions is in one of its entries (an entry runs from
    its marker to the next one)."""
    starts = [n for n in range(block.first, block.last + 1) if is_list_item(lines[n - 1], fmt)]
    if len(starts) < 2:
        return False
    entries = {max((s for s in starts if s <= c.line), default=block.first) for c in claims}
    return len(entries) == 1


def _about_other_groups(named: list[Fact], missing: list[Fact], known: list[Fact]) -> bool:
    """Whether every item a text leaves out belongs to groups it never names: pipx's "a tool
    table may set `suffix`, `apps`, ..." leaves out the `project` table's keys, which are
    another part of the manifest. A group field has a few values shared by several items
    (not a description); the groups the text names may hold at most three quarters of the
    kind, so a list of 6 of 7 resources that share an API group still leaves out the 7th."""

    def value(fact: Fact, name: str) -> str:
        return " ".join(str(fact.fields.get(name, "")).split()).lower()

    for name in sorted({k for f in known for k in f.fields if k != "name"}):
        values = {value(f, name) for f in known}
        if not 2 <= len(values) <= max(2, len(known) // 2):
            continue
        touched = {value(f, name) for f in named}
        if any(value(f, name) in touched for f in missing):
            continue
        members = [f for f in known if value(f, name) in touched]
        if 4 * len(members) <= 3 * len(known):
            return True
    return False


# Field values that say nothing about which group an item is in.
_PLACEHOLDER_VALUES = {"", "-", "none", "n/a", "na", "true", "false", "yes", "no", "0", '""'}


# Yes/no values: a group only for the whole-kind list check (`short_help: yes`, the options
# a README's `fd -h` block lists), never on their own.
_BOOLEAN_VALUES = {"true", "false", "yes", "no"}


def _shared_group(
    named: list[Fact], known: list[Fact], *, booleans: bool = False
) -> tuple[str, list[Fact]] | None:
    """The group a list's items all belong to: a field whose value they share (`command:
    search`), with every item of the kind that has it; the smallest such group, and only one
    of at most three quarters of the kind (any size for items with no value). None when they
    share nothing but placeholders."""

    def value(fact: Fact, name: str) -> str:
        return " ".join(str(fact.fields.get(name, "")).split()).lower()

    best: tuple[str, list[Fact]] | None = None
    # Every field of the kind: an item without one (a top-level command has no `parent`) has
    # it empty.
    fields = {k for f in known for k in f.fields if k != "name"}
    for name in sorted(fields):
        counts = Counter(value(f, name) for f in named)
        shared, count = counts.most_common(1)[0]
        # Yes/no marks are read by AI and can slip (fd's `--type`, marked hidden because of its
        # `hide_possible_values`): one or two listed items with the other mark (at most a
        # tenth) still belong to the group they are listed with.
        slips = max(1, len(named) // 10) if booleans and shared in _BOOLEAN_VALUES else 0
        if len(named) - count > slips:
            continue
        if booleans and shared in _BOOLEAN_VALUES:
            pass
        elif shared in _PLACEHOLDER_VALUES and not (
            # No value can be a group of its own where other items have one: commands without
            # a parent are the top-level commands.
            shared == "" and any(value(f, name) not in _PLACEHOLDER_VALUES for f in known)
        ):
            continue
        members = [f for f in known if value(f, name) == shared]
        members += [f for f in named if value(f, name) != shared]  # listed, read as the other
        if len(members) >= len(known):
            continue
        # A group is a real part of the kind, at most three quarters of it: 6 of 7 resources
        # share their API group, and a list of those 6 is the list of all resources. Items with no
        # value (top-level commands, no parent) can be most of the kind.
        if shared and 4 * len(members) > 3 * len(known):
            continue
        if best is None or len(members) < len(best[1]):
            best = (f"{name}: {shared}", members)
    return best


def analyze(
    config: Config,
    facts: FactSet,
    claims: ClaimSet,
    doc_lines: dict[str, list[str]],
    diff: FactDiff | None = None,
    in_code: Callable[[str, str], bool | str] | None = None,
    unread: dict[tuple[str, str], list[str]] | None = None,
) -> list[Finding]:
    """`in_code(fact_type, name)`: whether the files that kind looks in still spell the name
    (a Makefile variable added with `+=` that the facts do not count as a target): such a
    mention is not "not in the code", unless the change removed an item of that name. With
    `unread`, those names are given back per (doc, kind): the reading may have missed them."""
    change = _Change.of(diff)
    added = change.added
    findings: list[Finding] = []
    mentioned: dict[str, set[tuple[str, str]]] = defaultdict(set)

    for doc, fact_type in _mapped_pairs(config):
        if doc not in doc_lines or is_history_doc(doc):
            continue
        known = facts.of_type(fact_type)
        # Items of the other kinds this doc is checked for: `DOCNEVIS_VERSION`, a variable of
        # the install script, is not a missing environment variable of the program.
        others = {
            identity(f.name)
            for in_doc, other in _mapped_pairs(config)
            if in_doc == doc and other != fact_type
            for f in facts.of_type(other)
        }
        blocks = split_blocks(doc_lines[doc], doc_format(doc))
        by_block: dict[Block, list[Claim]] = defaultdict(list)
        for claim in claims.for_doc(doc, fact_type):
            block = next(
                (b for b in blocks if b.contains(claim.line)),
                Block(claim.line, claim.line, "prose"),
            )
            by_block[block].append(claim)

        parts: list[tuple[Block, dict[tuple[str, str], Fact]]] = []
        for block, block_claims in sorted(by_block.items(), key=lambda kv: kv[0].first):
            found, matched, is_list = _block_findings(
                doc, fact_type, block, block_claims, known, change, in_code, doc_lines[doc], others
            )
            findings += found
            mentioned[fact_type].update(matched)
            if (
                not is_list
                and block.kind == "list"
                and len(matched) >= MIN_LIST_ITEMS
                and _items_lead(doc_lines[doc], block, known, doc_format(doc))
            ):
                parts.append((block, matched))
        findings += _sectioned_lists(doc, fact_type, doc_lines[doc], parts, known, added)

    findings = _without_kept_out(findings, config, facts)

    for doc, fact_type in _mapped_pairs(config):
        if doc not in doc_lines:
            continue
        missing, sibs = without_section(doc_lines[doc], facts.of_type(fact_type), doc_format(doc))
        for fact in missing:
            findings.append(
                Finding(
                    "missing_section",
                    fact_type,
                    [fact.name],
                    doc,
                    sibs[-1].line,
                    sibs[-1].line,
                    "heading",
                    listed=[h.text for h in sibs],
                    from_change=fact.key in added,
                    new=[fact.name] if fact.key in added else [],
                )
            )

    # A doc whose command-line reference is written from the code when the docs are built
    # (pipx's `.. sphinx_argparse_cli::`) documents every item of the kinds it is mapped to.
    for kinds in built_references(config, doc_lines).values():
        for fact_type in kinds:
            mentioned[fact_type].update(f.key for f in facts.of_type(fact_type))

    # Every fact type counts, including ones no doc is mapped to: their facts are documented
    # nowhere, which is exactly what a repository without docs looks like.
    mapped = {t for m in config.mappings for t in m.facts}
    for fact_type in sorted(config.fact_types):
        ft = config.fact_types[fact_type]
        never = [
            f
            for f in facts.of_type(fact_type)
            if f.key not in mentioned[fact_type] and not ft.kept_out(f.fields)
        ]
        if never:
            findings.append(
                Finding(
                    "undocumented",
                    fact_type,
                    [f.name for f in never],
                    detail="" if fact_type in mapped else UNMAPPED,
                    from_change=any(f.key in added for f in never),
                    new=[f.name for f in never if f.key in added],
                )
            )
    if unread is not None:
        unread.update({key: sorted(names) for key, names in change.unread.items()})
    return findings


def _without_kept_out(findings: list[Finding], config: Config, facts: FactSet) -> list[Finding]:
    """Items meant to stay out of the docs (`keep_out_of_docs`) are never missing from a
    list either."""
    out = []
    for f in findings:
        ft = config.fact_types.get(f.fact_type)
        if f.kind != "incomplete" or ft is None or not ft.keep_out_of_docs:
            out.append(f)
            continue
        by_name = {x.name: x for x in facts.of_type(f.fact_type)}
        names = [n for n in f.names if n not in by_name or not ft.kept_out(by_name[n].fields)]
        if names == f.names:
            out.append(f)
        elif names:
            out.append(replace(f, names=names, new=[n for n in f.new if n in names]))
    return out


def only_changes(findings: list[Finding]) -> list[Finding]:
    """Findings caused by the code change being checked (for PR checks). An item no doc
    mentions is reported only when the change added it: the other undocumented items were
    so before the change (fd's 22 options hidden from `fd -h` are not this PR's business)."""
    out = []
    for f in findings:
        if not f.from_change:
            continue
        if f.kind in ("undocumented", "incomplete") and f.new:
            # Only what the change added: a list's older gaps are not this change's business.
            f = replace(f, names=list(f.new))
        out.append(f)
    return out


def removed_mentions(
    config: Config,
    diff: FactDiff | None,
    facts: FactSet,
    doc_lines: dict[str, list[str]],
    skip: set[str] | None = None,
) -> list[Finding]:
    """Places that still name an item the change removed, in docs that no mapping has read
    for that kind of item (a README naming a flag where only commands are mapped to it).
    Found by exact search (code-formatted or identifier-like names, see `exact_mentions`),
    so a plain word is never taken for the item. Generated sections and generated files
    (`skip`) are left out: they are rebuilt anyway."""
    if diff is None or not diff.removed:
        return []
    mapped = set(_mapped_pairs(config))
    renames = diff.renames()
    gone_by_type: dict[str, list[Fact]] = defaultdict(list)
    for fact in diff.removed:
        if fact.key not in {f.key for f in facts.of_type(fact.type)}:
            gone_by_type[fact.type].append(fact)
    findings = []
    for doc, lines in sorted(doc_lines.items()):
        if doc in (skip or set()) or is_history_doc(doc):
            continue
        regions, _ = find_regions(lines)
        generated = {n for r in regions for n in range(r.begin, r.end + 1)}
        blocks = split_blocks(lines, doc_format(doc))
        text = "\n".join(lines)
        for fact_type, gone in sorted(gone_by_type.items()):
            if (doc, fact_type) in mapped:
                continue  # read and compared in full by `analyze`
            seen: dict[tuple[int, str], Finding] = {}
            for claim in exact_mentions(doc, fact_type, text, gone, loose=False):
                if claim.line in generated:
                    continue
                block = next(
                    (b for b in blocks if b.contains(claim.line)),
                    Block(claim.line, claim.line, "prose"),
                )
                key = (block.first, identity(claim.name))
                if key in seen:  # once per block, like `analyze`
                    if claim.line not in (seen[key].first, *seen[key].also):
                        seen[key].also.append(claim.line)
                    continue
                seen[key] = Finding(
                    "unknown",
                    fact_type,
                    [claim.name],
                    doc,
                    claim.line,
                    claim.line,
                    block.kind,
                    detail=claim.quote,
                    from_change=True,
                    renamed_to=renamed_to(fact_type, claim.name, renames),
                )
                findings.append(seen[key])
    return findings


def add_managed(
    findings: list[Finding], updates: list[DocUpdate], changed_types: set[str] | None = None
) -> list[Finding]:
    """Add a finding per out-of-date managed region, and mark findings inside managed regions
    as fixable by `docnevis update`. A region counts as caused by the change being checked
    when a finding inside it does, or when facts of its kind were added, removed or changed.
    An up-to-date region documents every fact of its kind: findings of that kind inside it,
    and "not documented" findings for that kind, are dropped."""
    result = list(findings)
    covered: set[str] = set()
    # Fact type -> names an out-of-date region of that kind already shows.
    shown: dict[str, set[str]] = {}
    for update in updates:
        for region in update.regions:
            inside = [
                f
                for f in result
                if f.doc == update.doc and region.begin < f.first and f.last < region.end
            ]
            built_from = update.region_types.get(region.id)
            # A section built from one kind of fact is not a list of another kind (a flags
            # table with a "command" column is not a list of commands).
            other = [
                f
                for f in inside
                if f.kind == "incomplete" and built_from not in (None, f.fact_type)
            ]
            result = [f for f in result if f not in other]
            inside = [f for f in inside if f not in other]
            if region.id not in update.changed and built_from is not None:
                # Up to date, it lists exactly the facts of its kind (it is rendered from
                # them), so findings of that kind inside it misread its layout (a route shown
                # as separate Method and Path columns), and none of those facts is undocumented.
                own = [f for f in inside if f.fact_type == built_from]
                result = [f for f in result if f not in own]
                inside = [f for f in inside if f not in own]
                covered.add(built_from)
            elif built_from is not None:
                # Out of date: of its kind, only what its current text does not show yet is
                # missing (the text may split a name across columns).
                names = update.region_shows.get(region.id, set())
                shows = {identity(n) for n in names}
                shown.setdefault(built_from, set()).update(shows)
                for f in [
                    f for f in inside if f.kind == "incomplete" and f.fact_type == built_from
                ]:
                    f.names = [n for n in f.names if identity(n) not in shows]
                    f.new = [n for n in f.new if identity(n) not in shows]
                    listed = {identity(n): n for n in [*f.listed, *names]}
                    f.listed = sorted(listed.values())
                    if not f.names:
                        result.remove(f)
                        inside.remove(f)
            for f in inside:
                f.fixable = region.id in update.changed
            if region.id in update.changed:
                result.append(
                    Finding(
                        "managed",
                        "",
                        [region.id],
                        update.doc,
                        region.begin,
                        region.end,
                        fixable=True,
                        from_change=any(f.from_change for f in inside)
                        or built_from in (changed_types or set()),
                    )
                )
    final = []
    for f in result:
        if f.kind == "undocumented":
            if f.fact_type in covered:
                continue
            seen = shown.get(f.fact_type, set())
            f.names = [n for n in f.names if identity(n) not in seen]
            f.new = [n for n in f.new if identity(n) not in seen]
            if not f.names:
                continue
        final.append(f)
    return final


def suggest_path(pattern: str, files: list[str]) -> str | None:
    """A likely new spelling of a file pattern that matches nothing: the same file name in
    another folder, or the closest existing folder (`internal/note/**` after the folder
    became internal/notes)."""
    static = re.split(r"[*?\[]", pattern, maxsplit=1)[0]
    rest = pattern[len(static) :]
    if not rest:  # a plain file path
        name = static.rsplit("/", 1)[-1]
        same = sorted(f for f in files if f.rsplit("/", 1)[-1] == name)
        if len(same) == 1:
            return same[0]
        close = difflib.get_close_matches(static, files, n=1, cutoff=0.8)
        return close[0] if close else None
    folder = static.rstrip("/")
    if not folder:
        return None
    folders = {f.rsplit("/", 1)[0] for f in files if "/" in f}
    parents = {"/".join(d.split("/")[:i]) for d in folders for i in range(1, d.count("/") + 2)}
    close = difflib.get_close_matches(folder, sorted(parents), n=1, cutoff=0.8)
    if not close:
        return None
    return close[0] + ("/" if static.endswith("/") else "") + rest


def config_findings(
    config: Config, files: list[str], matching: Callable[[list[str]], list[str]]
) -> tuple[list[Finding], set[str]]:
    """Fact types whose `look_in` patterns match no file: the config points at moved or
    deleted files. Their facts cannot be read, so other findings about them would be wrong
    (every documented item would look removed); they are reported as one config finding."""
    findings: list[Finding] = []
    blind: set[str] = set()
    for name, ft in sorted(config.fact_types.items()):
        if matching(ft.look_in):
            continue
        blind.add(name)
        hints = []
        for pattern in ft.look_in:
            new = suggest_path(pattern, files)
            if new:
                hints.append(f"`{pattern}` is maybe `{new}` now")
        findings.append(
            Finding("config", name, list(ft.look_in), detail="; ".join(hints), from_change=True)
        )
    return findings, blind
