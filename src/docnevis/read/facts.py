"""Facts read from code: what they are, how they are stored, and how two sets differ."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from docnevis.textfile import write_text

FACTS_VERSION = 1


def normalize_name(value: str) -> str:
    """Identity used to match facts and mentions: lowercase letters and digits only.

    "AvailabilityZone", "Availability Zone" and "availability_zone" all become the same key.
    """
    return re.sub(r"[^a-z0-9]", "", value.lower())


def identity(name: str) -> str:
    """What makes two items of one kind the same item: the normalized name, plus a leading
    dash when the name has one, so the flag "--limit" and the argument "limit" stay two items
    (normalize_name alone merges them)."""
    key = normalize_name(name)
    if not key and name.strip(" `"):
        # A name made only of symbols (fd's placeholders `{}`, `{/.}`) is itself: normalized,
        # every such name would be the same empty key.
        return "=" + name.strip(" `")
    return "-" + key if key and name.strip(" `").startswith("-") else key


def _core(value: str) -> str:
    """A value without decoration or a package/module prefix: "&v1beta1.Zone{}" -> "Zone"."""
    stripped = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", value)
    return re.split(r"\.|::|/|\\", stripped)[-1]


def same_value(a: str, b: str) -> bool:
    """Whether two field values mean the same thing.

    Models sometimes write a qualified name one time and a bare name the next
    ("v1beta1.Federation" vs "Federation"); that is not a real change. Version-like values
    are compared in full, so "1.2" and "2.2" stay different.
    """
    if normalize_name(a) == normalize_name(b):
        return True
    core_a, core_b = _core(a), _core(b)
    return (
        len(core_a) >= 3
        and not core_a.replace(".", "").isdigit()
        and normalize_name(core_a) == normalize_name(core_b)
    )


@dataclass(frozen=True, order=True)
class Evidence:
    file: str
    line: int
    quote: str


@dataclass
class Fact:
    type: str
    name: str
    fields: dict[str, str] = field(default_factory=dict)
    evidence: list[Evidence] = field(default_factory=list)
    # Fields the AI wrote (a description) rather than a recipe copying them from the code:
    # their wording differs between readings, so a difference there is not a code change.
    filled: set[str] = field(default_factory=set, compare=False, repr=False)
    # Other names the code gives it on its own lines (the "m" of `.short("m")` under a flag
    # `min-runs`), so a doc that writes `-m` means this item. Found after reading, not stored.
    aliases: set[str] = field(default_factory=set, compare=False, repr=False)
    # The package it belongs to, for a kind with `scope: package` (two `build` scripts of two
    # packages are two items). While reading, the name is the code's (`build`) and the scope
    # is apart; after reading the name takes it in (`build (@pinboard/core)`), see
    # `take_scope`. Either way the item's key is the same.
    scope: str = field(default="", compare=False, repr=False)
    # The package, kept after `take_scope` so a doc's bare `build` can still find it; or, for
    # a kind scoped by a field, that field's value written in front (`interpreter list`).
    package: str = field(default="", compare=False, repr=False)
    prefixed: bool = field(default=False, compare=False, repr=False)

    @property
    def display(self) -> str:
        """The name with its package, as docs and reports show it."""
        return f"{self.name} ({self.scope})" if self.scope else self.name

    @property
    def key(self) -> tuple[str, str]:
        return (self.type, identity(self.display))

    def take_scope(self) -> None:
        """Write the package into the name, once reading is done."""
        if self.scope:
            self.package = self.scope
            self.name = self.display
            if "name" in self.fields:
                self.fields["name"] = self.name
            self.scope = ""

    def qualify(self, field_name: str) -> None:
        """For a kind scoped by a field (`scope: parent`): the field's value goes in front of
        the name, so `list` under `interpreter` is the item `interpreter list`, apart from the
        top-level `list`. Items without a value keep their name."""
        value = " ".join(str(self.fields.get(field_name, "")).split())
        if self.prefixed or normalize_name(value) in ("", "none", "na"):
            return
        self.package, self.prefixed = value, True
        self.name = f"{value} {self.name}"
        if "name" in self.fields:
            self.fields["name"] = self.name

    @property
    def bare(self) -> str:
        """The name without its package (`build` of `build (@pinboard/core)`) or the value in
        front of it (`list` of `interpreter list`)."""
        if self.prefixed and self.name.startswith(f"{self.package} "):
            return self.name[len(self.package) + 1 :]
        suffix = f" ({self.package})"
        return (
            self.name[: -len(suffix)] if self.package and self.name.endswith(suffix) else self.name
        )

    def merge(self, other: Fact) -> None:
        """Fold in the same fact found elsewhere (another file, or another part of a file)."""
        for name, value in other.fields.items():
            if value and not self.fields.get(name):
                self.fields[name] = value
        for ev in other.evidence:
            if ev not in self.evidence:
                self.evidence.append(ev)
        self.evidence.sort()
        self.filled |= other.filled


@dataclass
class FactSet:
    facts: dict[tuple[str, str], Fact] = field(default_factory=dict)
    # Where these facts come from: a commit, or None for the working tree.
    commit: str | None = None

    def add(self, fact: Fact) -> None:
        existing = self.facts.get(fact.key)
        if existing is None:
            self.facts[fact.key] = fact
        else:
            existing.merge(fact)

    def of_type(self, fact_type: str) -> list[Fact]:
        return sorted(
            (f for f in self.facts.values() if f.type == fact_type), key=lambda f: f.name.lower()
        )

    def types(self) -> list[str]:
        return sorted({f.type for f in self.facts.values()})

    def without_files(self, files: set[str]) -> FactSet:
        """Facts whose evidence comes only from other files (used to re-read changed files)."""
        kept = FactSet(commit=self.commit)
        for fact in self.facts.values():
            evidence = [e for e in fact.evidence if e.file not in files]
            if evidence:
                kept.add(
                    Fact(
                        fact.type,
                        fact.name,
                        dict(fact.fields),
                        evidence,
                        set(fact.filled),
                        scope=fact.scope,
                        package=fact.package,
                        prefixed=fact.prefixed,
                    )
                )
        return kept

    def to_json(self) -> str:
        data: dict[str, Any] = {
            "version": FACTS_VERSION,
            "commit": self.commit,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "facts": [
                {
                    "type": f.type,
                    "name": f.name,
                    "fields": f.fields,
                    "evidence": [asdict(e) for e in f.evidence],
                }
                for f in sorted(self.facts.values(), key=lambda f: (f.type, f.name.lower()))
            ],
        }
        return json.dumps(data, indent=2, ensure_ascii=False) + "\n"

    @classmethod
    def from_json(cls, text: str, path: Path | str = "facts.json") -> FactSet:
        from docnevis.formats import FormatError, broken, upgrade

        try:
            raw = json.loads(text)
        except json.JSONDecodeError as e:
            again = "run `docnevis read` to make it again"
            raise FormatError(broken(path, text, e, again)) from e
        data = upgrade(raw, path=path, current=FACTS_VERSION, migrations={})
        result = cls(commit=data.get("commit"))
        for item in data.get("facts", []):
            result.add(
                Fact(
                    type=item["type"],
                    name=item["name"],
                    fields=dict(item.get("fields", {})),
                    evidence=[Evidence(**e) for e in item.get("evidence", [])],
                )
            )
        return result

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text(path, self.to_json())

    @classmethod
    def load(cls, path: Path) -> FactSet:
        return cls.from_json(path.read_text(encoding="utf-8"), path)


@dataclass
class FactChange:
    before: Fact
    after: Fact
    # Field name -> (old value, new value).
    fields: dict[str, tuple[str, str]]


@dataclass
class FactDiff:
    added: list[Fact] = field(default_factory=list)
    removed: list[Fact] = field(default_factory=list)
    changed: list[FactChange] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not (self.added or self.removed or self.changed)

    def types(self) -> set[str]:
        touched = {f.type for f in self.added} | {f.type for f in self.removed}
        return touched | {c.after.type for c in self.changed}

    def renames(self) -> dict[tuple[str, str], Fact]:
        """Removed items that were renamed: (type, identity of the old name) -> the new
        item. An added item is the new name of a removed one when its defining line, with
        the new name put back to the old, is the old item's line (`{"MOVE", 2, 2, ...}` was
        `{"RENAME", 2, 2, ...}`). Each item pairs with at most one other."""
        result: dict[tuple[str, str], Fact] = {}
        used: set[tuple[str, str]] = set()
        for old in self.removed:
            if not old.evidence:
                continue
            was = _squash_space(old.evidence[0].quote)
            for new in self.added:
                if new.type != old.type or new.key in used or not new.evidence:
                    continue
                if _squash_space(swap_name(new.evidence[0].quote, new.name, old.name)) == was:
                    result[old.key] = new
                    used.add(new.key)
                    break
        return result


def swap_name(text: str, name: str, other: str) -> str:
    """The text with every whole mention of `name` written as `other`."""
    pattern = rf"(?<![\w-]){re.escape(name.strip())}(?![\w-])"
    return re.sub(pattern, lambda _: other.strip(), text)


def _squash_space(text: str) -> str:
    return " ".join(text.split())


def diff_facts(before: FactSet, after: FactSet) -> FactDiff:
    result = FactDiff()
    for key, fact in sorted(after.facts.items()):
        old = before.facts.get(key)
        if old is None:
            result.added.append(fact)
            continue
        # Only what the code says exactly: the AI's wording of a field is not a change.
        wording = fact.filled | old.filled
        changed = {
            name: (old.fields.get(name, ""), value)
            for name, value in fact.fields.items()
            if name not in wording
            and value
            and old.fields.get(name)
            and not same_value(value, old.fields[name])
        }
        if changed:
            result.changed.append(FactChange(old, fact, changed))
    result.removed = [f for key, f in sorted(before.facts.items()) if key not in after.facts]
    return result
