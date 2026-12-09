"""Recipes: search rules the AI writes once, then DocNevis runs on every commit without AI.

A recipe is data, not code: a file glob and a regular expression whose named groups become
fact fields. It is accepted only if it reproduces the AI's verified facts exactly (see
`learn.py`), and it runs with a time limit so a bad pattern cannot hang a CI job.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import regex
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from docnevis.config import STATE_DIR, ConfigError, problem_lines
from docnevis.formats import read_yaml
from docnevis.llm.redact import redact
from docnevis.read.evidence import Checked, braces, check
from docnevis.read.facts import Evidence, Fact, same_value
from docnevis.repo import glob_match
from docnevis.textfile import write_text

# A path inside the repository: written with / on every system.
RECIPES_FILE = PurePosixPath(STATE_DIR) / "recipes.yml"
RECIPES_VERSION = 1
# Seconds a recipe may spend on one file before it is treated as failed.
MATCH_TIMEOUT = 2.0


class RecipeError(ConfigError):
    pass


class Recipe(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fact_type: str
    glob: str
    # Named groups become fields; a group called "name" is required.
    pattern: str
    # Field -> regex: drop a match whose field fully matches it (e.g. {name: ".*List"}).
    exclude: dict[str, str] = Field(default_factory=dict)
    # The name built from groups when the code spells it in parts: "{method|upper} {path}"
    # for `app.get("/books", ...)` is the route GET /books. Empty: the name group is the name.
    name_format: str = ""
    # Other fields built the same way: {command: "{group} {cmd}"} when the code writes a
    # subcommand's parent and name apart (`@recipes_app.command("learn")` is `recipes learn`).
    field_formats: dict[str, str] = Field(default_factory=dict)
    written_by: str = ""
    # How the recipe was checked: commit, number of facts it reproduced, date.
    verified: dict[str, Any] = Field(default_factory=dict)

    def compiled(self) -> Any:
        try:
            compiled = regex.compile(self.pattern, regex.MULTILINE)
        except regex.error as e:
            raise RecipeError(
                f"{self.fact_type}: invalid pattern: {e}. Fix it in {RECIPES_FILE}, or learn it "
                f"again: docnevis recipes learn --type {self.fact_type}"
            ) from e
        for name, how in self.field_formats.items():
            missing = [g for g in _format_groups(how) if g not in compiled.groupindex]
            if missing:
                raise RecipeError(
                    f"{self.fact_type}: field_formats for {name} uses {', '.join(missing)}, "
                    f"which the pattern does not capture. Fix it in {RECIPES_FILE}, or learn it "
                    f"again: docnevis recipes learn --type {self.fact_type}"
                )
        if self.name_format:
            unknown = [g for g in _format_groups(self.name_format) if g not in compiled.groupindex]
            if unknown:
                raise RecipeError(
                    f"{self.fact_type}: name_format uses {', '.join(unknown)}, which the pattern "
                    f"does not capture. Fix it in {RECIPES_FILE}, or learn it again: docnevis "
                    f"recipes learn --type {self.fact_type}"
                )
            return compiled
        if "name" not in compiled.groupindex:
            raise RecipeError(
                f"{self.fact_type}: the pattern has no (?P<name>...) group. Add one in "
                f"{RECIPES_FILE}, or learn it again: docnevis recipes learn --type {self.fact_type}"
            )
        return compiled

    def covers(self, path: str) -> bool:
        return glob_match(self.glob, path)


class RecipeBook(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = RECIPES_VERSION
    recipes: list[Recipe] = Field(default_factory=list)
    # Fact type -> files the agreement test also covered although no recipe reads them: the
    # AI found nothing there that the recipes do not already find elsewhere (e.g. a module
    # whose public names a package's index file re-exports). They are read as "no facts",
    # without AI, so their reading cannot change from run to run.
    no_facts: dict[str, list[str]] = Field(default_factory=dict)

    def for_type(self, fact_type: str) -> list[Recipe]:
        return [r for r in self.recipes if r.fact_type == fact_type]

    def covering(self, fact_type: str, path: str) -> list[Recipe]:
        return [r for r in self.for_type(fact_type) if r.covers(path)]

    def covers(self, fact_type: str, path: str) -> bool:
        """Whether recipes read this file for this fact type (possibly as "no facts")."""
        return bool(self.covering(fact_type, path)) or path in self.no_facts.get(fact_type, [])

    def replace_type(
        self, fact_type: str, recipes: list[Recipe], no_facts: list[str] | None = None
    ) -> None:
        # In the old recipes' place, so a re-learned recipe shows as a change, not a move.
        at = next((i for i, r in enumerate(self.recipes) if r.fact_type == fact_type), None)
        others = [r for r in self.recipes if r.fact_type != fact_type]
        at = len(others) if at is None else at
        self.recipes = others[:at] + recipes + others[at:]
        self.no_facts.pop(fact_type, None)
        if no_facts:
            self.no_facts[fact_type] = sorted(no_facts)

    @classmethod
    def load(cls, root: Path) -> RecipeBook:
        path = root / RECIPES_FILE
        data = read_yaml(
            path,
            current=RECIPES_VERSION,
            if_deleted=(
                "the files its recipes covered are then read by AI again; re-learn them with "
                "`docnevis recipes learn`"
            ),
        )
        if data is None:
            return cls()
        try:
            return cls.model_validate(data)
        except ValidationError as e:
            lines = [f"{path} is not valid:", *problem_lines(e)]
            lines.append(
                "Fix these in the file, or delete it and learn the recipes again "
                "(`docnevis recipes learn`)."
            )
            raise RecipeError("\n".join(lines)) from e

    def save(self, root: Path) -> Path:
        path = root / RECIPES_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        header = (
            "# DocNevis recipes: search rules written by AI and accepted only after they\n"
            "# reproduced the AI's verified facts exactly.\n"
            "# Re-learn with `docnevis recipes learn`.\n"
        )
        data = self.model_dump(mode="json")
        if not data["no_facts"]:
            del data["no_facts"]
        for recipe in data["recipes"]:
            # Only where they are used: older files stay as they are.
            for key in ("name_format", "field_formats"):
                if not recipe.get(key):
                    recipe.pop(key, None)
        # Never wrapped: a pattern split over lines is hard to review.
        text = yaml.safe_dump(data, sort_keys=False, width=1_000_000)
        write_text(path, header + text)
        return path


_QUOTES = ('"', "'", "`")


def _value(m: Any, group: str, text: str) -> str:
    """A captured value. An empty capture between two matching quotes is an empty string
    in the code (`default=""`), shown as "" so it does not read as unknown."""
    value = (m.group(group) or "").strip()
    start, end = m.start(group), m.end(group)
    if not value and start > 0 and start == end and end < len(text):
        before, after = text[start - 1], text[end]
        if before in _QUOTES and before == after:
            return before * 2
    return value


def apply_recipe(recipe: Recipe, path: str, text: str, fields: list[str]) -> list[Fact]:
    """Run one recipe on one file. Every match must still pass the evidence check."""
    compiled = recipe.compiled()
    excludes = {f: regex.compile(p) for f, p in recipe.exclude.items()}
    lines = text.splitlines()
    facts = []
    try:
        matches = list(compiled.finditer(text, timeout=MATCH_TIMEOUT))
    except TimeoutError as e:
        raise RecipeError(
            f"{recipe.fact_type}: pattern took too long on {path}. Learn it again: docnevis "
            f"recipes learn --type {recipe.fact_type}"
        ) from e
    for m in matches:
        groups = {k: _value(m, k, text) for k in m.groupdict()}
        for field_name, how in recipe.field_formats.items():
            if all(groups.get(g) for g in _format_groups(how)):
                groups[field_name] = _format_name(how, groups)
        if recipe.name_format:
            # Built from parts the pattern captured from the code itself: every part must be
            # there; the evidence is the line where the match starts.
            parts = _format_groups(recipe.name_format)
            if not all(groups.get(g) for g in parts):
                continue
            name = _format_name(recipe.name_format, groups)
            groups["name"] = name
        else:
            name = groups.get("name", "")
        if not name:
            continue
        if any(p.fullmatch(groups.get(f, ""), timeout=MATCH_TIMEOUT) for f, p in excludes.items()):
            continue
        start = m.start() if recipe.name_format else m.start("name")
        line = text.count("\n", 0, start) + 1
        quote = lines[line - 1].strip() if line <= len(lines) else name
        if recipe.name_format:
            result: Any = Checked(line, quote)
        else:
            result = check(name, quote, line, lines)
        if not isinstance(result, Checked):
            continue
        # Values go into generated tables and readings.json: never a secret, even when the
        # code assigns one (a default token, a password in an example).
        values = {f: redact(groups.get(f, ""))[0] for f in fields if f in groups}
        values["name"] = name
        facts.append(
            Fact(recipe.fact_type, name, values, [Evidence(path, result.line, result.quote)])
        )
    return facts


_FORMAT_PART = re.compile(r"\{(\w+)(?:\|(upper|lower|kebab|braces))?\}")
# A word boundary inside an identifier: `ShowStats`, `show_stats`, `HTTPServer`.
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def kebab(value: str) -> str:
    """An identifier as a command line writes it: `ShowStats` and `show_stats` are
    `show-stats` (clap's subcommand and flag names)."""
    return "-".join(w for w in re.split(r"[\s_-]+", _CAMEL.sub(" ", value)) if w).lower()


def _format_groups(name_format: str) -> list[str]:
    return [m.group(1) for m in _FORMAT_PART.finditer(name_format)]


def _format_name(name_format: str, groups: dict[str, str]) -> str:
    def part(m: re.Match[str]) -> str:
        value = " ".join(groups.get(m.group(1), "").split())
        how = m.group(2)
        if how == "kebab":
            return kebab(value)
        if how == "braces":
            return braces(value)
        return value.upper() if how == "upper" else value.lower() if how else value

    return _FORMAT_PART.sub(part, name_format)


def _reads_alike(a: str, b: str) -> bool:
    """Names written the same way, but for case, dashes and underscores, and how many spaces:
    `GET /books` and `get  /books`, `show-stats` and `ShowStats`; not `get( "/books` (which
    normalizes to the same key), nor `recipes_learn` for `recipes learn` (a space is a word
    break users see)."""

    def plain(name: str) -> str:
        return " ".join(re.sub(r"[_-]+", "", name).lower().split())

    return plain(a) == plain(b)


def apply_recipes(
    recipes: list[Recipe],
    path: str,
    text: str,
    fields: list[str],
    scope_field: str | None = None,
) -> list[Fact]:
    """The facts of one file. With `scope_field` (a kind scoped by a field, `parent`), each
    name takes that field's value in front before same-named items merge: `list` and
    `interpreter list` stay two items."""
    found: dict[str, Fact] = {}
    for recipe in recipes:
        for fact in apply_recipe(recipe, path, text, fields):
            if scope_field:
                fact.qualify(scope_field)
            key = fact.key[1]
            if key in found:
                found[key].merge(fact)
            else:
                found[key] = fact
    return list(found.values())


@dataclass
class Agreement:
    missing: list[str] = field(default_factory=list)
    extra: list[str] = field(default_factory=list)
    mismatched: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    # Where each extra item was found ("file:line: the line"), for the recipe writer, who may
    # have seen only excerpts of a big file.
    extra_at: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.mismatched or self.errors)

    def summary(self) -> str:
        parts = []
        if self.missing:
            parts.append("missing: " + ", ".join(self.missing))
        if self.extra:
            parts.append("extra: " + ", ".join(self.extra))
        if self.mismatched:
            parts.append("wrong fields: " + "; ".join(self.mismatched))
        if self.errors:
            parts.append("errors: " + "; ".join(self.errors))
        return " | ".join(parts) or "exact match"


def compare(found: list[Fact], expected: list[Fact]) -> Agreement:
    """Recipe facts against the AI's verified facts, by name and by captured field values."""
    result = Agreement()
    # By key: per-package items (`build` of two packages) are told apart by their package.
    want = {f.key[1]: f for f in expected}
    got = {f.key[1]: f for f in found}
    result.missing = sorted(want[k].display for k in want.keys() - got.keys())
    result.extra = sorted(got[k].display for k in got.keys() - want.keys())
    result.extra_at = sorted(
        f"{got[k].display}: {e.file}:{e.line}: {e.quote.strip()[:200]}"
        for k in got.keys() - want.keys()
        for e in got[k].evidence[:1]
    )
    for key in sorted(want.keys() & got.keys()):
        if not _reads_alike(got[key].display, want[key].display):
            result.mismatched.append(
                f"{want[key].name}: the name reads {got[key].name!r}; capture it as the code "
                "writes it, or build it from parts with name_format"
            )
        for name, value in got[key].fields.items():
            expected_value = want[key].fields.get(name, "")
            if (
                name != "name"
                and value
                and expected_value
                and not same_value(value, expected_value)
            ):
                result.mismatched.append(
                    f"{want[key].name}.{name}: expected {expected_value!r}, got {value!r}"
                )
    return result
