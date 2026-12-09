"""AI readings kept in the repository, so every machine reads the same code the same way.

The AI does not answer the same way twice. A local answer cache hides that on one machine,
but a CI runner starts empty, and docs would change back and forth between runs. So DocNevis
keeps what the AI read in `.docnevis/readings.json` (in the docs repository, next to the sync
state; a docs PR carries it, so it changes only when people merge):

- files: the verified facts the AI read from one version of a file (by content hash, reading
  prompt, model and fact type). An unchanged file is never read again.
- fields: field values the AI wrote for one item (a description, say), tied to a fingerprint
  of the item's own lines of code. When a file changes, items whose lines did not change keep
  their values word for word.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePath, PurePosixPath
from typing import Any

from docnevis.config import STATE_DIR
from docnevis.formats import FormatError, Migration, broken, upgrade
from docnevis.read.evidence import exact_name, names_item
from docnevis.read.facts import Evidence, Fact, FactSet, identity, swap_name
from docnevis.textfile import write_text
from docnevis.words import plural

# A path inside the repository: written with / on every system.
READINGS_FILE = PurePosixPath(STATE_DIR) / "readings.json"
# Format 2 (2026-11-18): one line per fact, value and quoted doc line (a changed item is a
# one-line diff in a docs PR), without what an entry already says (a fact's own name in its
# fields, the file in each quote) and with each quoted doc line once, not once per name.
READINGS_VERSION = 2
_IF_DELETED = (
    "then reads the code and docs again (paid AI calls), and the AI may word table values "
    "differently"
)
# An item's lines run from its definition to the next item of the same kind, at most this many.
MAX_WINDOW_LINES = 40


def digest(*parts: str) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8", errors="replace"))
        h.update(b"\0")
    return h.hexdigest()[:16]


def _fact_to_dict(fact: Fact) -> dict[str, Any]:
    return {
        "name": fact.name,
        "fields": dict(sorted(fact.fields.items())),
        "evidence": [{"file": e.file, "line": e.line, "quote": e.quote} for e in fact.evidence],
    }


def _fact_from_dict(fact_type: str, item: dict[str, Any]) -> Fact:
    return Fact(
        fact_type,
        str(item["name"]),
        {str(k): str(v) for k, v in item.get("fields", {}).items()},
        [Evidence(str(e["file"]), int(e["line"]), str(e["quote"])) for e in item["evidence"]],
    )


@dataclass
class Readings:
    # (file, fact type) -> (key, facts). The key covers the file's content and how it was read.
    files: dict[tuple[str, str], tuple[str, list[dict[str, Any]]]] = field(default_factory=dict)
    # (fact type, normalized name) -> (name, window fingerprint, field values).
    values: dict[tuple[str, str], tuple[str, str, dict[str, str]]] = field(default_factory=dict)
    # (doc, fact type) -> (key, mentions). The key covers the doc's text, the reading prompt,
    # the model, the fact type and the names it was told about.
    docs: dict[tuple[str, str], tuple[str, list[dict[str, Any]]]] = field(default_factory=dict)
    # What DocNevis last wrote in each generated part, to tell a person's edit from its own
    # output: "doc#region" -> the section's text, "ai:path" -> a fingerprint (or text) of a
    # generated file or AGENTS.md section ("ai:AGENTS.md#agents-facts").
    written: dict[str, str] = field(default_factory=dict)
    # Stored values moved to a new fingerprint this run (an earlier way of computing it).
    moved: int = 0
    # The model that makes new code and doc readings (set by each reading of the code).
    read_with: str = ""
    # --reread: only readings made with the current model count.
    reread: bool = False
    _read_with_before: str = ""
    # Earlier models whose readings are still kept (as loaded): after a model change, a file
    # or doc is read with the new model only when it changes (or with --reread), so a new
    # model costs nothing up front and changes no stored reading by surprise.
    _read_before_loaded: list[str] = field(default_factory=list)
    _used_models: set[str] = field(default_factory=set)
    _migrated: bool = False  # read in an older format (written in the current one)
    _stored_entries: int = 0  # code and doc readings in the file as loaded
    _reused: int = 0  # of those, used again this run
    _used_files: set[tuple[str, str]] = field(default_factory=set)
    _used_written: set[str] = field(default_factory=set)
    _used_values: set[tuple[str, str]] = field(default_factory=set)
    _used_docs: set[tuple[str, str]] = field(default_factory=set)
    _loaded: str = ""
    _loaded_docs: str = "[]"  # no doc readings (as `_docs_json` writes it)

    # --- which models' readings count ---------------------------------------------------

    def models(self, current: str) -> list[str]:
        """The models whose stored readings may be used: the current one, then (unless
        --reread) the earlier ones still kept."""
        if self.reread:
            return [current]
        earlier = [self._read_with_before, *self._read_before_loaded]
        return list(dict.fromkeys([current, *(m for m in earlier if m)]))

    def keys(self, current: str, key_for: Callable[[str], str]) -> dict[str, str]:
        """A stored-reading key for each model whose readings count -> that model."""
        return {key_for(model): model for model in reversed(self.models(current))}

    def _hit(self, stored_key: str, wanted: str | Mapping[str, str]) -> bool:
        if isinstance(wanted, str):
            return stored_key == wanted
        if stored_key not in wanted:
            return False
        self._used_models.add(wanted[stored_key])
        return True

    @property
    def read_with_before(self) -> str:
        """The model the stored readings were made with, as loaded."""
        return self._read_with_before

    @property
    def model_changed(self) -> bool:
        """The reading model is not the one the stored readings were made with."""
        return bool(self._read_with_before and self.read_with != self._read_with_before)

    # --- whole-file readings -------------------------------------------------------------

    def file_facts(
        self, path: str, fact_type: str, key: str | Mapping[str, str]
    ) -> list[Fact] | None:
        entry = self.files.get((path, fact_type))
        if entry is None or not self._hit(entry[0], key):
            return None
        self._reused += 1
        return [_fact_from_dict(fact_type, item) for item in entry[1]]

    def put_file(self, path: str, fact_type: str, key: str, facts: list[Fact]) -> None:
        items = sorted((_fact_to_dict(f) for f in facts), key=lambda d: str(d["name"]).lower())
        self.files[(path, fact_type)] = (key, items)

    def stored_values(
        self, path: str, fact_type: str, key: str | Mapping[str, str]
    ) -> dict[str, dict[str, str]] | None:
        """Field values the AI filled in for the recipe's items of one file version."""
        entry = self.files.get((path, fact_type + "#fields"))
        if entry is None or not self._hit(entry[0], key):
            return None
        self._reused += 1
        return {
            identity(str(item["name"])): {str(k): str(v) for k, v in item["fields"].items()}
            for item in entry[1]
        }

    def put_values(
        self, path: str, fact_type: str, key: str, values: dict[str, dict[str, str]]
    ) -> None:
        items = [
            {"name": name, "fields": dict(sorted(v.items()))} for name, v in sorted(values.items())
        ]
        self.files[(path, fact_type + "#fields")] = (key, items)

    def use_file(self, path: str, fact_type: str) -> None:
        self._used_files.add((path, fact_type))

    # --- doc readings (mentions of facts in the docs) -------------------------------------

    def doc_mentions(
        self, doc: str, fact_type: str, key: str | Mapping[str, str]
    ) -> list[dict[str, Any]] | None:
        entry = self.docs.get((doc, fact_type))
        if entry is None or not self._hit(entry[0], key):
            return None
        self._reused += 1
        self._used_docs.add((doc, fact_type))
        return list(entry[1])

    def put_doc(self, doc: str, fact_type: str, key: str, mentions: list[dict[str, Any]]) -> None:
        items = sorted(mentions, key=lambda m: (int(m["line"]), str(m["name"])))
        self.docs[(doc, fact_type)] = (key, items)
        self._used_docs.add((doc, fact_type))

    # --- per-item field values -----------------------------------------------------------

    def stable_values(
        self, fact: Fact, ai_fields: set[str], window: str, *, remember: bool
    ) -> None:
        """Give the fact the stored values when its lines did not change; otherwise keep the
        new values and (when remembering) store them."""
        key = fact.key
        stored = self.values.get(key)
        if stored is not None and stored[1] == window:
            for name in ai_fields:
                if name in stored[2]:
                    fact.fields[name] = stored[2][name]
        if not remember:
            return
        kept = dict(stored[2]) if stored is not None and stored[1] == window else {}
        for name in ai_fields:
            kept.setdefault(name, fact.fields.get(name, ""))
        self.values[key] = (fact.display, window, kept)
        self._used_values.add(key)

    def refingerprint(self, fact: Fact, before: str, now: str) -> None:
        """Values stored under an item's fingerprint as an earlier version computed it
        (`before`) move to the current one (`now`), word for word."""
        key = fact.key
        stored = self.values.get(key)
        if stored is not None and stored[1] == before and before != now:
            self.values[key] = (stored[0], now, stored[2])
            self.moved += 1

    def removed_names(self, current: set[str], types: set[str] | None = None) -> set[str]:
        """Names of items that had stored values (real facts of an earlier run) and that the
        code no longer has (`current` holds the identities read now). Names the AI
        cross-check found but recipes ignore are not counted: they were never facts. Only
        kinds read now count (`types`): a kind whose files are all gone is unknown, so its
        items are not taken for removed."""
        return {
            name
            for (fact_type, _), (name, _, _) in self.values.items()
            if (types is None or fact_type in types) and identity(name) not in current
        } - {""}

    def gone_items(self, current: set[str], types: set[str]) -> dict[str, list[str]]:
        """Kind -> stored names the code no longer has, as `removed_names`."""
        result: dict[str, list[str]] = {}
        for (fact_type, _), (name, _, _) in sorted(self.values.items()):
            if fact_type in types and name and identity(name) not in current:
                result.setdefault(fact_type, []).append(name)
        return result

    def renamed(self, fact: Fact, old: str, as_old: str, window: str) -> bool:
        """Take over the stored values of `old` (gone from the code) for `fact` when the
        fingerprint of its own lines with the name put back to `old` (`as_old`) is the one
        stored for `old`: the item was renamed, so its description stays word for word (the
        old name in the values becomes the new one). `window` is the new fingerprint.
        Nothing happens if `fact` has stored values of its own."""
        key = fact.key
        stored = self.values.get(Fact(fact.type, old, scope=fact.scope).key)
        if key in self.values or stored is None or stored[1] != as_old:
            return False
        fields = {k: swap_name(v, old, fact.name) for k, v in stored[2].items()}
        self.values[key] = (fact.display, window, fields)
        return True

    def forget_stale(self, fact: Fact, removed: set[str]) -> None:
        """Drop only this item's stored values that name a removed item; the others stay
        word for word."""
        key = fact.key
        stored = self.values.get(key)
        if stored is None or not removed:
            return
        kept = {k: v for k, v in stored[2].items() if not mentions_any({"": {k: v}}, removed)}
        if kept != stored[2]:
            self.values[key] = (stored[0], stored[1], kept)

    def forget(self, fact: Fact) -> None:
        """Drop an item's stored values, so the next ones are kept (`--refresh`)."""
        self.values.pop(fact.key, None)

    # --- what DocNevis wrote ---------------------------------------------------------------

    def put_written(self, key: str, text: str) -> None:
        self.written[key] = text
        self._used_written.add(key)

    # --- storage --------------------------------------------------------------------------

    def to_json(self) -> str:
        return _dump(self._data())

    def _data(self) -> dict[str, Any]:
        """Only what the last reading used, so entries of removed or changed code and docs go
        away. Each part is pruned only by a reading of that part (a run that reads code but
        not the docs keeps the doc readings)."""
        files = [
            {"file": path, "type": fact_type, "key": key, "facts": _compact(facts, path)}
            for (path, fact_type), (key, facts) in sorted(self.files.items())
            if not self._used_files or (path, fact_type) in self._used_files
        ]
        values = [
            {"type": fact_type, "name": name, "window": window, "fields": dict(sorted(v.items()))}
            for (fact_type, norm), (name, window, v) in sorted(self.values.items())
            if not self._used_values or (fact_type, norm) in self._used_values
        ]
        docs = [
            {"doc": doc, "type": fact_type, "key": key, "lines": _by_line(mentions)}
            for (doc, fact_type), (key, mentions) in sorted(self.docs.items())
            if not self._used_docs or (doc, fact_type) in self._used_docs
        ]
        data: dict[str, Any] = {"version": READINGS_VERSION}
        if self.read_with:
            data["read_with"] = self.read_with
        if before := self._models_kept():
            data["read_before"] = before
        data |= {"files": files, "values": values}
        if docs:
            data["docs"] = docs
        # Pruned per part too: a run that wrote only the AI docs keeps what the docs had.
        parts = {_written_part(k) for k in self._used_written}
        written = {
            k: v
            for k, v in sorted(self.written.items())
            if _written_part(k) not in parts or k in self._used_written
        }
        if written:
            data["written"] = written
        return data

    def _models_kept(self) -> list[str]:
        """Earlier models whose readings are still kept: after a reading of the code, those
        it used; else the ones the file had (a run that only wrote the AI docs, say)."""
        if self.read_with == self._read_with_before and not self._used_models:
            return list(self._read_before_loaded)
        return sorted(m for m in self._used_models if m != self.read_with)

    @property
    def changed(self) -> bool:
        return self.to_json() != self._loaded

    @property
    def docs_changed(self) -> bool:
        """The stored readings of the docs changed: a doc, or the names it is compared with,
        changed since they were stored. Worth a docs PR on its own: until they are stored,
        every run reads those docs with AI again, and may read them a little differently."""
        return self._docs_json() != self._loaded_docs

    def _docs_json(self) -> str:
        return json.dumps(self._data().get("docs", []), sort_keys=True)

    def summary(self) -> list[str]:
        """What a docs PR should say about changes to the stored readings that no doc change
        explains."""
        notes = []
        before, now = self._read_with_before, self.read_with
        kept = self._models_kept()
        if before and now and before != now and kept and self.changed:
            notes.append(
                f"`{READINGS_FILE}`: the reading model is now {now} (it was {before}). Code "
                f"and docs that changed were read with {now}; the rest keep their readings from "
                f"{', '.join(kept)}, so nothing was read again just because the model changed. "
                f"`docnevis run --reread` reads everything with {now}."
            )
        elif self._stored_entries and not self._reused and self.changed:
            if before and now and before != now:
                why = f"the code and docs were read again with {now} (they were read with {before})"
            else:
                why = (
                    "the code and docs were read again (a different model, or a new version of "
                    "DocNevis's reading prompts)"
                )
            notes.append(
                f"`{READINGS_FILE}`: {why}. The stored readings are replaced; values the docs "
                "show stay tied to the code, so their wording does not change because of it."
            )
        elif self.docs_changed:
            notes.append(
                f"`{READINGS_FILE}`: the docs, or the items they are compared with, changed "
                "since their readings were stored. Storing the new readings lets later runs "
                "read the docs the same way, without AI."
            )
        if self._migrated:
            notes.append(
                f"`{READINGS_FILE}` is now in format {READINGS_VERSION} (a newer DocNevis): one "
                "line per item, shorter. No reading changed."
            )
        if self.moved:
            notes.append(
                f"`{READINGS_FILE}`: stored values of {plural(self.moved, 'item')} moved to a new "
                "fingerprint (how DocNevis ties them to their code changed); their wording "
                "does not change."
            )
        return notes

    @classmethod
    def from_json(cls, text: str, path: PurePath | str = READINGS_FILE) -> Readings:
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as e:
            raise FormatError(broken(path, text, e, f"DocNevis {_IF_DELETED}")) from e
        migrated = isinstance(raw, dict) and raw.get("version", 1) != READINGS_VERSION
        data = upgrade(raw, path=path, current=READINGS_VERSION, migrations=MIGRATIONS)
        result = cls._from_data(data)
        if migrated:
            result._loaded = ""  # written in the current format by the next run that writes
            result._migrated = True
        return result

    @classmethod
    def _from_data(cls, data: dict[str, Any]) -> Readings:
        result = cls()
        for item in data.get("files", []):
            path = str(item["file"])
            result.files[(path, str(item["type"]))] = (
                str(item["key"]),
                _expand(item.get("facts", []), path),
            )
        for item in data.get("docs", []):
            result.docs[(str(item["doc"]), str(item["type"]))] = (
                str(item["key"]),
                _per_name(item.get("lines", [])),
            )
        result.written = {str(k): str(v) for k, v in data.get("written", {}).items()}
        result.read_with = result._read_with_before = str(data.get("read_with", ""))
        result._read_before_loaded = [str(m) for m in data.get("read_before", []) if str(m)]
        result._stored_entries = len(result.files) + len(result.docs)
        for item in data.get("values", []):
            name = str(item["name"])
            result.values[(str(item["type"]), identity(name))] = (
                name,
                str(item["window"]),
                {str(k): str(v) for k, v in item.get("fields", {}).items()},
            )
        result._loaded = result.to_json()
        result._loaded_docs = result._docs_json()
        return result

    @classmethod
    def load(cls, root: Path) -> Readings:
        path = root / READINGS_FILE
        if not path.is_file():
            result = cls()
            result._loaded = result.to_json()
            result._loaded_docs = result._docs_json()
            return result
        return cls.from_json(path.read_text(encoding="utf-8"), path)

    def save(self, root: Path) -> Path:
        path = root / READINGS_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text(path, self.to_json())
        return path


def _written_part(key: str) -> str:
    return "ai" if key.startswith("ai:") else "docs"


_COMMENT_STARTS = ("//", "#", "/*", "*", "--", ";", '"""', "'''")
_BRACKETS = ")]}{"


def _indent(line: str) -> int:
    expanded = line.expandtabs(4)
    return len(expanded) - len(expanded.lstrip())


def block(lines: list[str], start: int, floor: int, ceiling: int) -> list[str]:
    """The lines of the item defined on `start` (0-based): its line, the lines indented deeper
    than it (its body, plus brackets at its own depth), and the comments right above it.
    Never before `floor` or from `ceiling` on (the neighbouring items)."""
    base = _indent(lines[start])
    end = start + 1
    while end < ceiling and end - start < MAX_WINDOW_LINES:
        text = lines[end].strip()
        depth = _indent(lines[end])
        if not text or depth > base or (depth == base and text[0] in _BRACKETS):
            end += 1
            continue
        break
    while end > start + 1 and not lines[end - 1].strip():
        end -= 1
    begin = start
    while begin > floor:
        if lines[begin - 1].strip().startswith(_COMMENT_STARTS):
            begin -= 1
            continue
        opened = _attribute_start(lines, begin - 1, floor)
        if opened is None:
            break
        begin = opened
    return lines[begin:end]


# The first line of an attribute or decorator over several lines: Rust's `#[clap(`, a
# Python or Java `@option(`, C#'s `[Option(`.
_ATTRIBUTE_OPEN = re.compile(r"^(#!?\[|@[A-Za-z_][\w.]*\s*\(|\[[A-Za-z_][\w.]*\s*\()")
ATTRIBUTE_LINES = 20


def _attribute_start(lines: list[str], last: int, floor: int) -> int | None:
    """Where the attribute that ends on line `last` (0-based) starts, when it does: the
    lines from an opening `#[clap(` down to `last` with no blank line between (fd's
    `#[clap(long = "print0", short = '0', ...)]` over eight lines above `null_separator`)."""
    if not lines[last].strip().endswith((")]", ")", "]")):
        return None
    for n in range(last, max(floor, last - ATTRIBUTE_LINES) - 1, -1):
        text = lines[n].strip()
        if not text:
            return None
        if _ATTRIBUTE_OPEN.match(text):
            return n
    return None


def own_lines(facts: list[Fact], path: str, text: str) -> dict[str, list[str]]:
    """Each fact's own lines in one file (see `block`), by identity."""
    lines = text.splitlines()

    def own(fact: Fact) -> list[int]:
        return [e.line - 1 for e in fact.evidence if e.file == path and 1 <= e.line <= len(lines)]

    starts = sorted({n for f in facts for n in own(f)})
    result = {}
    for fact in facts:
        if not own(fact):
            continue
        start = min(own(fact))
        before = [n for n in starts if n < start]
        after = [n for n in starts if n > start]
        floor = before[-1] + 1 if before else 0
        ceiling = after[0] if after else len(lines)
        result[identity(fact.name)] = block(lines, start, floor, ceiling)
    return result


# A short name an item's own lines declare: `.short("m")`, `short: 'a'`, `short='x'`,
# `short: Some(b'w')` (eza), a
# string with dashes ("-f" in `add_argument("-f", "--file")`), or the shorthand of a Go flag
# (`StringP("output", "o", ...)`, `StringVarP(&out, "output", "o", ...)`). Not any
# one-letter string: `possible_values(["f", "x"])`.
_SHORT = (
    re.compile(r"""(?i)\bshort\w*\s*[(:=]\s*(?:Some\(\s*)?b?(["'])(-?[A-Za-z0-9@])\1"""),
    re.compile(r"""(["'])(-{1,2}[A-Za-z][\w-]*)\1"""),
    re.compile(r'\b\w+P\(\s*(?:&?[\w.]+\s*,\s*)?"[^"]+",\s*"([A-Za-z])"'),
)


_LONG_FLAG = re.compile(r"""["'](--[A-Za-z][\w-]*)["']""")

# clap's bare `short` (`#[arg(short, long)]`): the short form is the field name's first letter.
_BARE_SHORT = re.compile(r"#\[(?:arg|clap)\((?:[^\]]*[,(\s])?short\b(?!\s*[(=:])")

# A short and a long flag side by side in help text: `-w, --width COLS`.
_HELP_PAIR = re.compile(r"(?<![\w-])(-[A-Za-z0-9@]),\s*(--[A-Za-z][\w-]*)")

# A long name or alias an item's own lines declare without dashes (clap: `long = "print0"`
# on the field `null_separator`, `alias = "dereference"`, `alias("maxdepth")`).
_LONG_NAME = re.compile(
    r"""\b(?:long|(?:visible_)?alias(?:es)?)\s*[(=:]\s*\[?\s*["']([A-Za-z][\w-]*)["']"""
)


def prefer_long_flags(facts: FactSet) -> None:
    """Name a flag read only by its short form (`-c`) by the one long form its definition
    line gives (`add_argument("-c", "--category")` is the flag `--category`); the short form
    stays an alias. Where the long form is an item of its own too (a usage that lists `-h` and
    `--help`), both stay as they are."""
    renamed = False
    names = {(f.type, identity(f.name)) for f in facts.facts.values()}
    for fact in list(facts.facts.values()):
        short = fact.name.strip(" `")
        if not re.fullmatch(r"-[A-Za-z0-9]", short):
            continue
        longs = {m for ev in fact.evidence for m in _LONG_FLAG.findall(ev.quote)}
        if len(longs) == 1 and (fact.type, identity(next(iter(longs)))) not in names:
            fact.name = longs.pop()
            if "name" in fact.fields:
                fact.fields["name"] = fact.name
            fact.aliases.add(short)
            renamed = True
    if renamed:
        items = list(facts.facts.values())
        facts.facts.clear()
        for fact in items:
            facts.add(fact)


def note_aliases(facts: FactSet, text_of: Callable[[str], str | None]) -> None:
    """Record each fact's short names written on its own lines (`.short("m")` below
    `Arg::with_name("min-runs")`, `short: 'a'` in an option's object), so a doc mention of
    `-m` is that flag, not an unknown one. Matched only for mentions written as flags."""
    by_file: dict[str, list[Fact]] = {}
    for fact in (f for kind in facts.types() for f in facts.of_type(kind)):
        for ev in fact.evidence:
            by_file.setdefault(ev.file, []).append(fact)
    for path, items in by_file.items():
        text = text_of(path)
        if text is None:
            continue
        kinds: dict[str, list[Fact]] = {}
        for fact in items:
            kinds.setdefault(fact.type, []).append(fact)
        all_lines = text.splitlines()
        for same_kind in kinds.values():
            for key, lines in own_lines(same_kind, path, text).items():
                fact = next(f for f in same_kind if identity(f.name) == key)
                lines = lines + _down_to_declaration(fact, path, all_lines)
                for line in lines:
                    for pattern in _SHORT:
                        for m in pattern.finditer(line):
                            alias = m.group(m.lastindex or 0)
                            if alias.lstrip("-") != fact.name.strip(" `").lstrip("-"):
                                fact.aliases.add(alias)
                    if _BARE_SHORT.search(line):
                        bare = fact.name.strip(" `").lstrip("-")
                        if len(bare) > 1 and bare[0].isalnum():
                            fact.aliases.add(bare[0])
                    for m in _HELP_PAIR.finditer(line):
                        # `-w, --width COLS` in help text: only for the item that long flag is.
                        if identity(m.group(2).lstrip("-")) == identity(
                            fact.name.strip(" `").lstrip("-")
                        ):
                            fact.aliases.add(m.group(1))
                    for m in _LONG_NAME.finditer(line):
                        if identity(m.group(1)) != identity(fact.name.strip(" `").lstrip("-")):
                            fact.aliases.add("--" + m.group(1))


_COMMENT_OR_ATTRIBUTE = re.compile(r"^\s*(?://|#|/\*|\*|@)")


def _down_to_declaration(fact: Fact, path: str, lines: list[str]) -> list[str]:
    """When an item is proved by a comment or attribute line above it (a doc comment a recipe
    starts its match at), the lines below it down to its declaration: `#[arg(short, long)]`
    under `/// Match the text in any case.` belongs to `ignore_case`."""
    out: list[str] = []
    for ev in fact.evidence:
        if ev.file != path or not 1 <= ev.line <= len(lines):
            continue
        if not _COMMENT_OR_ATTRIBUTE.match(lines[ev.line - 1]):
            continue
        for line in lines[ev.line : ev.line + 12]:
            out.append(line)
            if not _COMMENT_OR_ATTRIBUTE.match(line):
                break  # the declaration itself
    return out


def windows(facts: list[Fact], path: str, text: str) -> dict[str, str]:
    """A fingerprint per fact of its own lines in one file (see `block`), so editing one item,
    or adding one next to it, does not count as a change to the others."""
    names = {identity(f.name): f.name for f in facts}
    return {key: digest(names[key], *lines) for key, lines in own_lines(facts, path, text).items()}


def writes_name(name: str, line: str) -> bool:
    """Whether a line of code writes the item's name itself: same letters and case, not inside
    a longer identifier, and not as a member of something else. `kv_get(...)` is not the
    command GET, and `manager.list(...)` is not the command list, but `top.add_argument(...)`
    is about the command top."""
    bare = name.strip(" `")
    if not bare:
        return False
    for m in re.finditer(rf"(?<![\w-]){re.escape(bare)}(?![\w-])", line):
        if not line[: m.start()].endswith((".", "->", "::")):
            return True
    return False


def mention_lines(
    facts: list[Fact], text: str, *, legacy: bool = False, unquoted: bool = False
) -> dict[str, list[str]]:
    """Per item (by identity), the lines of a file that name it and no other of these items
    (`top.add_argument("-n", "--count", default=3)` for the command `top`), which the AI is
    shown with the item and may draw on; lines that name several (`.PHONY: all test`) are
    lists, not about one item.

    An item whose name the code does not write at its definition (the output format `text`
    from the variant `Text`, a route `GET /books`) is named only in quotes (`"text"` in
    `fn name()`): a bare `text` is some variable (`let text = render(...)` in a test).

    For moving values stored under earlier rules: `legacy`, the rule before 2026-11-12 (any
    case, members too); `unquoted`, the rule before 2026-12-01 (bare names count for every
    item)."""
    named: dict[int, list[Fact]] = {}
    lines = text.splitlines()
    for fact in facts:
        words = [w.lower().strip("-`") for w in fact.name.split() if w.strip("-`")]
        quoted_only = not legacy and not unquoted and _derived_name(fact)
        for n, line in enumerate(lines):
            low = line.lower()
            if not words or not all(w in low for w in words):
                continue
            if legacy:
                hit = names_item(fact.name, line)
            elif quoted_only:
                hit = _quotes_name(fact.name, line)
            else:
                hit = writes_name(fact.name, line)
            if hit:
                named.setdefault(n, []).append(fact)
    result: dict[str, list[str]] = {}
    for n, items in sorted(named.items()):
        if len(items) == 1:
            result.setdefault(identity(items[0].name), []).append(lines[n].strip())
    return result


def _derived_name(fact: Fact) -> bool:
    """Whether the code does not write the item's name at its definition (it was built from
    the code: `text` from `Text`, `GET /books` from `app.get("/books"`)."""
    quotes = [ev.quote for ev in fact.evidence if ev.quote]
    return bool(quotes) and not any(writes_name(fact.name, q) for q in quotes)


def _quotes_name(name: str, line: str) -> bool:
    """Whether a line writes the name as a whole quoted string: `"text"`, `'search'`."""
    bare = name.strip(" `")
    return bool(bare) and re.search(rf"""(["']){re.escape(bare)}\1""", line) is not None


def windows_as(name: str, lines: list[str], old: str) -> list[str]:
    """Fingerprints the item's lines could have had under its old name: with every mention
    swapped back, or only one line (its definition `remove: {` while the body still calls
    `manager.remove(...)`). A fingerprint matches only the exact old text, so trying several
    is safe."""
    swapped = [swap_name(line, name, old) for line in lines]
    options = [swapped] + [
        [*lines[:i], swapped[i], *lines[i + 1 :]]
        for i in range(len(lines))
        if swapped[i] != lines[i]
    ]
    return list(dict.fromkeys(digest(old, *option) for option in options))


def mentions_any(values: dict[str, dict[str, str]], names: set[str]) -> bool:
    """Whether any field value names one of `names`, spelled exactly as the item is (a value
    that refers to an item copies its name): the word "id" in "the given id" is not the
    field `ID`, and "limit" is not the flag `--limit`."""
    if not names:
        return False
    texts = [v for fields in values.values() for v in fields.values() if v]
    return any(exact_name(name, text) for name in names for text in texts)


# --- format 2 -----------------------------------------------------------------------------


def _compact(facts: list[dict[str, Any]], path: str) -> list[dict[str, Any]]:
    """Facts as stored: without their own name in the fields, nor the file in quotes from it."""
    out = []
    for fact in facts:
        item = dict(fact)
        if "evidence" not in item:  # a fill answer: names and values only
            out.append(item)
            continue
        if "fields" in item:
            item["fields"] = {
                k: v for k, v in item["fields"].items() if k != "name" or v != item["name"]
            }
        if "evidence" in item:
            item["evidence"] = [
                {k: v for k, v in e.items() if k != "file" or v != path} for e in item["evidence"]
            ]
        out.append(item)
    return out


def _expand(facts: list[dict[str, Any]], path: str) -> list[dict[str, Any]]:
    """Facts as used: what _compact left out, back."""
    out = []
    for fact in facts:
        item = dict(fact)
        if "evidence" in item:
            item["fields"] = {"name": item["name"], **item.get("fields", {})}
            item["evidence"] = [{"file": path, **e} for e in item["evidence"]]
        out.append(item)
    return out


def _by_line(mentions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Doc mentions as stored: each quoted line once, with the names on it."""
    lines: dict[tuple[int, str], list[str]] = {}
    for m in mentions:
        lines.setdefault((int(m["line"]), str(m["quote"])), []).append(str(m["name"]))
    return [
        {"line": line, "names": sorted(set(names)), "quote": quote}
        for (line, quote), names in sorted(lines.items())
    ]


def _per_name(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        (
            {"line": int(entry["line"]), "name": str(name), "quote": str(entry["quote"])}
            for entry in lines
            for name in entry["names"]
        ),
        key=lambda m: (int(m["line"]), str(m["name"])),
    )


def _one_to_two(data: dict[str, Any]) -> dict[str, Any]:
    """Format 1 (an indented file with full entries) to format 2."""
    files = [
        {**item, "facts": _compact(item.get("facts", []), str(item["file"]))}
        for item in data.get("files", [])
    ]
    docs = [
        {k: v for k, v in item.items() if k != "mentions"} | {"lines": _by_line(item["mentions"])}
        for item in data.get("docs", [])
    ]
    return {**data, "files": files, "docs": docs}


MIGRATIONS: dict[int, Migration] = {1: _one_to_two}


def _line(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _dump(data: dict[str, Any]) -> str:
    """JSON with one line per fact, value, quoted doc line and written part."""
    parts = []
    for key, value in data.items():
        if key in ("files", "docs"):
            inner = "facts" if key == "files" else "lines"
            entries = []
            for entry in value:
                head = _line({k: v for k, v in entry.items() if k != inner})[:-1]
                rows = ",\n".join("   " + _line(item) for item in entry[inner])
                entries.append(
                    f'  {head}, "{inner}": [\n{rows}\n  ]}}'
                    if rows
                    else f'  {head}, "{inner}": []}}'
                )
            parts.append(
                f' "{key}": [\n' + ",\n".join(entries) + "\n ]" if entries else f' "{key}": []'
            )
        elif key == "values":
            rows = ",\n".join("  " + _line(item) for item in value)
            parts.append(f' "values": [\n{rows}\n ]' if rows else ' "values": []')
        elif key == "written":
            rows = ",\n".join(f"  {_line(k)}: {_line(v)}" for k, v in value.items())
            parts.append(f' "written": {{\n{rows}\n }}')
        else:
            parts.append(f" {_line(key)}: {_line(value)}")
    return "{\n" + ",\n".join(parts) + "\n}\n"
