"""Guardrail 5: the AI writes recipes, and DocNevis accepts them only if they reproduce the
AI's verified facts exactly (nothing missing, nothing extra, same field values)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from docnevis.config import FactType
from docnevis.llm.base import estimate_tokens
from docnevis.llm.router import Router
from docnevis.read.code import TextSource
from docnevis.read.facts import Fact
from docnevis.read.recipes import Agreement, Recipe, RecipeError, apply_recipes, compare

PROMPT_VERSION = "recipes-v6"
MAX_ATTEMPTS = 3
PROMPT_MARGIN_TOKENS = 4_000
# A file bigger than this (often generated code) is shown as excerpts around the expected
# facts: the recipe is still tested on the whole file, and a retry says where any extra
# match is. Showing all of it would make every try cost the whole file.
EXCERPT_OVER_TOKENS = 12_000
EXCERPT_BEFORE, EXCERPT_AFTER = 12, 8
EXCERPT_HEAD = 30

SYSTEM = """\
You write search rules ("recipes") for DocNevis. A recipe finds facts of one kind in source
files without AI, so it must be exact.

A recipe has:
- glob: repo-relative glob (`**` spans directories) for the files it reads. It must only
  match files from the list you are given.
- pattern: a regular expression (Python `regex` module syntax; MULTILINE is on, so ^ and $
  match at line ends). It must contain a named group (?P<name>...) for the fact's name, and
  may capture these fields as named groups: {fields}.
- exclude: optional list of {{field, pattern}}; a match is dropped when that field fully
  matches the pattern (for example name ending in "List").
- name_format: optional; when the code writes a name in parts, the name built from captured
  groups, `{{group}}` or `{{group|upper}}` / `{{group|lower}}` / `{{group|kebab}}` /
  `{{group|braces}}`: "{{method|upper}} {{path}}" for `app.get("/books", ...)`, the route
  GET /books; "{{name|kebab}}" for a command written ShowStats in the code and show-stats on
  the command line; "{{path|braces}}" writes path parameters `:id` or `<int:id>` as `{{id}}`.
  Then no (?P<name>...) group is needed.
  Leave it empty when one group captures the name as the expected facts write it.
- field_formats: optional list of {{field, format}}: a field built from captured groups the
  same way, when the code writes it in parts ("{{group}} {{cmd}}" for a subcommand's
  parent and name, written apart as `@recipes_app.command("learn")`).

Running all recipes on all given files must produce exactly the expected facts: every
expected fact, nothing else (also no facts in files that have none), and the same values for
the fields you capture. Leave out a field rather than capture it wrongly.

Rules:
- Anchor patterns on syntax (keywords, markers, declarations), never on the expected names.
  Recipes must also find facts added to the code later. Never list the expected names.
- Keep patterns simple and fast. No nested repetition such as (a+)+.
- Use several recipes when facts appear in different kinds of files."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "recipes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "glob": {"type": "string"},
                    "pattern": {"type": "string"},
                    "name_format": {"type": "string"},
                    "field_formats": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "field": {"type": "string"},
                                "format": {"type": "string"},
                            },
                            "required": ["field", "format"],
                            "additionalProperties": False,
                        },
                    },
                    "exclude": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "field": {"type": "string"},
                                "pattern": {"type": "string"},
                            },
                            "required": ["field", "pattern"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["glob", "pattern", "name_format", "field_formats", "exclude"],
                "additionalProperties": False,
            },
        },
        "note": {"type": "string"},
    },
    "required": ["recipes", "note"],
    "additionalProperties": False,
}


def run_recipes(
    recipes: list[Recipe],
    files: list[str],
    text_of: TextSource,
    fields: list[str],
    scope_of: Callable[[str], str] | None = None,
    scope_field: str | None = None,
) -> tuple[list[Fact], list[str]]:
    """Facts the recipes find in the files they cover, and any recipe errors. With
    `scope_of` (a kind per package), each fact gets the package of its file."""
    found: dict[str, Fact] = {}
    errors: list[str] = []
    for path in files:
        covering = [r for r in recipes if r.covers(path)]
        if not covering:
            continue
        try:
            facts = apply_recipes(covering, path, text_of(path), fields, scope_field)
        except RecipeError as e:
            errors.append(str(e))
            continue
        for fact in facts:
            if scope_of is not None:
                fact.scope = scope_of(path)
            key = fact.key[1]
            if key in found:
                found[key].merge(fact)
            else:
                found[key] = fact
    return list(found.values()), errors


def check_recipes(
    recipes: list[Recipe],
    expected: list[Fact],
    files: list[str],
    text_of: TextSource,
    fields: list[str],
    scope_of: Callable[[str], str] | None = None,
    scope_field: str | None = None,
) -> Agreement:
    """The agreement test, plus the rules that keep recipes general and inside their files."""
    agreement = Agreement()
    names = [f.name for f in expected]
    for recipe in recipes:
        try:
            recipe.compiled()
        except RecipeError as e:
            agreement.errors.append(str(e))
        if not any(recipe.covers(p) for p in files):
            agreement.errors.append(f"glob {recipe.glob!r} matches none of the given files")
        hard_coded = [n for n in names if len(n) > 3 and n in recipe.pattern]
        if len(hard_coded) >= 2:
            agreement.errors.append(
                f"pattern lists expected names ({', '.join(hard_coded[:3])}); anchor on syntax"
            )
    if agreement.errors:
        return agreement
    found, errors = run_recipes(recipes, files, text_of, fields, scope_of, scope_field)
    result = compare(found, expected)
    result.errors = errors
    return result


def _prompt(
    name: str,
    fact_type: FactType,
    expected: list[Fact],
    files: list[str],
    text_of: TextSource,
    budget: int,
) -> str:
    facts = [
        {
            # The name as the code writes it: per-package items (`build (@pinboard/core)`)
            # are named with their package only after reading.
            "name": f.bare,
            "fields": {k: (f.bare if k == "name" else v) for k, v in f.fields.items()},
            "where": [f"{e.file}:{e.line}" for e in f.evidence],
            "quote": f.evidence[0].quote if f.evidence else "",
        }
        for f in expected
    ]
    head = (
        f"Kind: {name}\nWhat it is: {fact_type.describe}\n"
        f"Fields: {', '.join(fact_type.fields)}\n\n"
        f"Files ({len(files)}):\n" + "\n".join(files) + "\n\n"
        f"Expected facts ({len(expected)}):\n{json.dumps(facts, indent=1)}\n"
    )
    used = estimate_tokens(head)
    lines_of: dict[str, set[int]] = {}
    for f in expected:
        for e in f.evidence:
            lines_of.setdefault(e.file, set()).add(e.line)
    with_facts = set(lines_of)
    ordered = [p for p in files if p in with_facts] + [p for p in files if p not in with_facts]
    shown = []
    for path in ordered:
        text = text_of(path)
        if estimate_tokens(text) > EXCERPT_OVER_TOKENS:
            text = _excerpts(text, lines_of.get(path, set()))
        cost = estimate_tokens(text) + 50
        if used + cost > budget:
            continue
        shown.append(f"### {path}\n````\n{text}\n````")
        used += cost
    note = "" if len(shown) == len(files) else f"\n({len(files) - len(shown)} files not shown.)"
    return head + "\nFile contents:\n\n" + "\n\n".join(shown) + note


def _excerpts(text: str, lines: set[int]) -> str:
    """A big file as its first lines and the lines around the expected facts, each part
    under the line numbers it has in the file."""
    all_lines = text.split("\n")
    total = len(all_lines)
    keep = set(range(1, min(EXCERPT_HEAD, total) + 1))
    for line in lines:
        keep |= set(range(max(1, line - EXCERPT_BEFORE), min(total, line + EXCERPT_AFTER) + 1))
    runs: list[list[int]] = []
    for n in sorted(keep):
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return (
        f"(Excerpts of a {total:,}-line file: its first lines and the lines around the "
        "expected facts. Recipes are tested on the whole file.)\n"
        + "\n".join(_part(all_lines, start, end) for start, end in runs)
    )


def _part(lines: list[str], start: int, end: int) -> str:
    return f"[lines {start}-{end}]\n" + "\n".join(lines[start - 1 : end])


@dataclass
class LearnResult:
    fact_type: str
    recipes: list[Recipe]
    agreement: Agreement
    attempts: int
    note: str = ""
    # Files of the fact type that no recipe reads; once accepted, they are known to add no
    # facts (see RecipeBook.no_facts).
    no_facts: list[str] = field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return bool(self.recipes) and self.agreement.ok


def learn_recipes(
    router: Router,
    name: str,
    fact_type: FactType,
    expected: list[Fact],
    files: list[str],
    text_of: TextSource,
    *,
    commit: str | None = None,
    attempts: int = MAX_ATTEMPTS,
    scope_of: Callable[[str], str] | None = None,
) -> LearnResult:
    """Ask for recipes, test them, and retry with the differences as feedback."""
    fields = list(dict.fromkeys(["name", *fact_type.fields]))
    budget = router.input_budget("rules") - PROMPT_MARGIN_TOKENS
    prompt = _prompt(name, fact_type, expected, files, text_of, budget)
    system = SYSTEM.format(fields=", ".join(fields))
    feedback = ""
    last = LearnResult(name, [], Agreement(errors=["no attempt made"]), 0)
    for attempt in range(1, attempts + 1):
        response = router.complete(
            "rules",
            prompt + feedback,
            system=system,
            json_schema=SCHEMA,
            prompt_version=PROMPT_VERSION,
        )
        data = response.data or {}
        recipes = [
            Recipe(
                fact_type=name,
                glob=str(r.get("glob", "")),
                pattern=str(r.get("pattern", "")),
                exclude={str(x["field"]): str(x["pattern"]) for x in r.get("exclude", [])},
                name_format=str(r.get("name_format", "")),
                field_formats={
                    str(x["field"]): str(x["format"]) for x in r.get("field_formats", [])
                },
                written_by=response.model,
            )
            for r in data.get("recipes", [])
        ]
        agreement = (
            check_recipes(
                recipes, expected, files, text_of, fields, scope_of, fact_type.scope_field
            )
            if recipes
            else Agreement(errors=["no recipes returned"])
        )
        last = LearnResult(name, recipes, agreement, attempt, str(data.get("note", "")))
        if agreement.ok:
            stamp = datetime.now(UTC).date().isoformat()
            for recipe in recipes:
                recipe.verified = {"commit": commit, "facts": len(expected), "date": stamp}
            last.no_facts = [p for p in files if not any(r.covers(p) for r in recipes)]
            return last
        tried = json.dumps(
            [
                {
                    "glob": r.glob,
                    "pattern": r.pattern,
                    "name_format": r.name_format,
                    "exclude": r.exclude,
                }
                for r in recipes
            ],
            indent=1,
        )
        where = (
            "\nWhere the extra items were found:\n" + "\n".join(agreement.extra_at[:30])
            if agreement.extra_at
            else ""
        )
        feedback = (
            f"\n\nAttempt {attempt} failed the test.\nYour recipes:\n{tried}\n"
            f"Result: {agreement.summary()}{where}\nFix the recipes and answer again."
        )
    return last
