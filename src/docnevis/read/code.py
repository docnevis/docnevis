"""Read source files into facts with AI, keeping only facts whose evidence checks out."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import combinations
from typing import Any

from docnevis.config import FactType
from docnevis.llm.base import BadAnswer, LLMError, estimate_tokens
from docnevis.llm.router import Router, ask
from docnevis.read.chunks import Chunk, number_lines, split_file
from docnevis.read.evidence import Checked, check
from docnevis.read.facts import Evidence, Fact, FactSet, identity, normalize_name, swap_name
from docnevis.read.packages import Packages
from docnevis.read.paths import resolve
from docnevis.read.readings import (
    Readings,
    block,
    digest,
    mention_lines,
    mentions_any,
    own_lines,
    windows,
    windows_as,
    writes_name,
)
from docnevis.read.recipes import RecipeBook, RecipeError, apply_recipes
from docnevis.refresh import Refresh
from docnevis.repo import glob_match
from docnevis.write.grounding import commentary, ungrounded_links, words

PROMPT_VERSION = "read-code-v6"
# The reading prompt version stored values were first asked under: part of every value's
# fingerprint. Frozen, so a change to the reading prompt does not reword every AI-written
# table value (values are asked by the fill prompt, FILL_PROMPT_VERSION).
VALUES_READ_VERSION = "read-code-v5"
# Room kept free in each request for the instructions and the request framing.
INSTRUCTION_TOKENS = 1_500

SYSTEM = """\
You read source code for DocNevis and report facts of one kind.

Kind: {name}
What to find: {describe}
Fields to fill: {fields}

Rules:
- Report every {name} that the shown lines define, and nothing else. If there is none,
  return an empty list.
- fields.name: the item's complete name, written as "What to find" says (a route as
  `GET /books/{{id}}`, a key by its full dotted path); when it says nothing about names,
  the exact identifier as written in the code. Never a shortened form.
- fields: copy values from the code. Write names as plain identifiers, without package or
  module prefixes and without punctuation (write Widget, not v1.Widget or &Widget{{}}).
- When the item has no such thing (a command that takes no arguments), write "none". When
  the field does not apply to this item (a default for a build target), write "n/a". When
  the code sets the value to an empty string, write "" (two double quotes). Use an empty
  string only when the shown lines do not say.
- line: the line number from the left margin where the fact is defined.
- quote: copy one line (or a few consecutive lines) exactly as written, without the line
  number and the "|" margin. The quote must contain the fact's name, or the line where
  its last part is written when the code builds the name from parts (a route's method and
  path, a key under its parent keys, a constant joined to a prefix).
- Do not guess. Report only what the shown lines prove."""

ProgressFn = Callable[[int, int, str], None]
TextSource = Callable[[str], str]


def fact_schema(fact_type: FactType) -> dict[str, Any]:
    fields = list(dict.fromkeys(["name", *fact_type.fields]))
    return {
        "type": "object",
        "properties": {
            "facts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "fields": {
                            "type": "object",
                            "properties": {f: {"type": "string"} for f in fields},
                            "required": fields,
                            "additionalProperties": False,
                        },
                        "line": {"type": "integer"},
                        "quote": {"type": "string"},
                    },
                    "required": ["fields", "line", "quote"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["facts"],
        "additionalProperties": False,
    }


def system_prompt(name: str, fact_type: FactType) -> str:
    fields = describe_fields(fact_type, list(dict.fromkeys(["name", *fact_type.fields])))
    return SYSTEM.format(name=name, describe=fact_type.describe, fields=fields)


@dataclass(frozen=True)
class Rejected:
    file: str
    fact_type: str
    name: str
    quote: str
    reason: str


@dataclass(frozen=True)
class RecipeConflict:
    """Recipes and the AI read one changed file differently (or a recipe failed on it)."""

    file: str
    fact_type: str
    error: str = ""
    # (name, quoted line) of items only the AI found, and only the recipes found.
    ai_only: tuple[tuple[str, str], ...] = ()
    recipe_only: tuple[tuple[str, str], ...] = ()
    # Values the recipe cuts short.
    cut: str = ""

    @property
    def detail(self) -> str:
        parts = [self.error] if self.error else []
        if self.ai_only:
            parts.append("only the AI found " + ", ".join(n for n, _ in self.ai_only))
        if self.recipe_only:
            parts.append("only the recipe found " + ", ".join(n for n, _ in self.recipe_only))
        if self.cut:
            parts.append(self.cut)
        return "; ".join(parts)

    def about_change(self, old_text: str | None) -> RecipeConflict | None:
        """Only the items on lines this change wrote: an item whose line was already in the
        file before (`old_text`) was read the same way by the accepted recipe then, so a
        difference there is the AI reading unchanged code differently, not a sign that the
        recipe is out of date. None when nothing is left."""
        if old_text is None:
            return self
        before = _squash(old_text)

        def new_line(item: tuple[str, str]) -> bool:
            return not item[1].strip() or _squash(item[1]) not in before

        ai_only = tuple(i for i in self.ai_only if new_line(i))
        recipe_only = tuple(i for i in self.recipe_only if new_line(i))
        if not (self.error or ai_only or recipe_only or self.cut):
            return None
        return replace(self, ai_only=ai_only, recipe_only=recipe_only)


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class ReadReport:
    files: int = 0
    parts: int = 0
    # Files read (for at least one fact type) by recipes instead of AI.
    recipe_files: int = 0
    # Files whose AI reading was reused from the stored readings.
    stored_files: int = 0
    # Files where recipes and AI disagreed (the recipes' facts were used).
    conflicts: list[RecipeConflict] = field(default_factory=list)
    # Parts read a second time because some facts failed the evidence check.
    retries: int = 0
    rejected: list[Rejected] = field(default_factory=list)
    # Requests whose answers could not be used, even when asked again (what was not read).
    unanswered: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Job:
    fact_type: str
    chunk: Chunk


def types_for(path: str, fact_types: dict[str, FactType]) -> list[str]:
    return [n for n, ft in fact_types.items() if any(glob_match(g, path) for g in ft.look_in)]


def plan_jobs(
    router: Router,
    files: list[str],
    text_of: TextSource,
    fact_types: dict[str, FactType],
    skip: Callable[[str, str], bool] | None = None,
) -> list[Job]:
    """One job per (fact type, part of a file). Every matched file is read in full, except
    (file, fact type) pairs that `skip` says recipes handle."""
    jobs = []
    for path in files:
        names = [n for n in types_for(path, fact_types) if not (skip and skip(path, n))]
        if not names:
            continue
        text = text_of(path)
        for name in names:
            overhead = estimate_tokens(system_prompt(name, fact_types[name])) + INSTRUCTION_TOKENS
            budget = max(500, router.input_budget("read") - overhead)
            jobs += [Job(name, chunk) for chunk in split_file(path, text, budget)]
    return jobs


def _verify(job: Job, raw: dict[str, Any], lines: list[str]) -> tuple[list[Fact], list[Rejected]]:
    kept, rejected = [], []
    for item in raw.get("facts", []):
        values = {
            k: clean_value(str(v), job.chunk.text) for k, v in (item.get("fields") or {}).items()
        }
        name = values.get("name", "")
        quote = str(item.get("quote", ""))
        result = check(name, quote, int(item.get("line") or 0), lines)
        if isinstance(result, Checked):
            evidence = Evidence(job.chunk.path, result.line, result.quote)
            kept.append(Fact(job.fact_type, name, values, [evidence]))
        else:
            rejected.append(Rejected(job.chunk.path, job.fact_type, name, quote, result))
    return kept, rejected


def _retry_prompt(prompt: str, rejected: list[Rejected]) -> str:
    """The same request again, with the reasons the first answer's items were rejected."""
    problems = "\n".join(f"- {r.name!r} (quote {r.quote!r}): {r.reason}" for r in rejected)
    return (
        f"{prompt}\n\n"
        "Your previous answer had items that failed the check against the file:\n"
        f"{problems}\n\n"
        "Answer again with the complete list. Fix these items if the shown lines "
        "support them (exact full name, exact quote, correct line), or leave them out."
    )


def ask_verified[T](
    router: Router,
    prompt: str,
    options: dict[str, Any],
    verify: Callable[[dict[str, Any]], tuple[list[T], list[Rejected]]],
) -> tuple[list[T], list[Rejected], bool]:
    """Ask the reading model, check every item against the file, and retry once with the
    reasons when something fails. Returns the kept items, the rejected ones, and whether a
    retry happened. Rejected items are never kept."""
    response, bad = ask(router, "read", prompt, **options)
    if response is None:
        # A reading is never skipped: the facts would look removed. Asked once more, then
        # the run stops with the reason.
        retry_prompt = f"{prompt}\n\nYour previous answer was rejected: {bad}."
        try:
            response = router.complete("read", retry_prompt, **options)
        except BadAnswer as e:
            raise LLMError(
                f"{e} (asked twice). A reading cannot be skipped, so the run stops; run it "
                "again, or route `read` to a stronger model."
            ) from e
        kept, rejected = verify(response.data or {})
        return kept, rejected, True
    kept, rejected = verify(response.data or {})
    if not rejected:
        return kept, rejected, False
    retry, _ = ask(router, "read", _retry_prompt(prompt, rejected), **options)
    if retry is None:
        # The answer to the retry could not be used (cut off, not JSON): what the first
        # answer proved stands, and what it did not prove stays rejected.
        return kept, rejected, True
    kept, rejected = verify(retry.data or {})
    return kept, rejected, True


def stored_key(model: str, fact_type: FactType, text: str) -> str:
    """What a stored AI reading of a file depends on: the file, the prompt, model and kind."""
    # A field scope (`parent`) changes the items' names, so it is part of the key; other
    # kinds keep the key they had.
    scoped = (f"scope:{fact_type.scope_field}",) if fact_type.scope_field else ()
    return digest(PROMPT_VERSION, model, fact_type.describe, *fact_type.fields, *scoped, text)


def read_code(
    router: Router,
    files: list[str],
    text_of: TextSource,
    fact_types: dict[str, FactType],
    *,
    recipes: RecipeBook | None = None,
    verify: set[str] | None = None,
    readings: Readings | None = None,
    remember: bool = True,
    repo_files: set[str] | None = None,
    refresh: Refresh | None = None,
    on_progress: ProgressFn | None = None,
) -> tuple[FactSet, ReadReport]:
    """Read every file that a fact type looks in and verify each fact.

    Where accepted recipes cover a (file, fact type), they find the facts without AI. The AI
    reads a file when no recipe covers it, when it changed (`verify`, a cross-check), or when
    the recipes do not capture every field of the fact type (to fill in, say, descriptions).
    With `readings`, a file version the AI already read is not read again, and an item whose
    own lines did not change keeps its field values word for word, so runs on any machine give
    the same docs. `remember=False` uses the readings without changing them (old versions).

    Where recipes cover a file, the recipes decide which items exist: the AI neither drops one
    (that would be a false "not in the code" finding) nor adds one (its extra names proved to
    be noise, such as a helper function read as a command-line option). Fields the recipes do
    not capture are filled by a targeted request that lists the recipe's items. On changed
    files the AI's own reading is compared with the recipes, and differences are reported so a
    person can re-learn the recipe."""
    verify = verify or set()
    if readings is not None and remember:
        readings.read_with = router.route("read").model
    report = ReadReport()
    model = router.route("read").model
    packages = Packages(repo_files or set(files), _readable(text_of))

    def scope_of(path: str, fact_type: str) -> str:
        return packages.of(path) if fact_types[fact_type].scope == "package" else ""

    recipe_facts, broken = _by_recipes(recipes, files, text_of, fact_types, report)
    for pair, found in star_exports(files, text_of, fact_types, repo_files or set(files)).items():
        # Not a name the kind has already (any file): names that differ only in case are one
        # item here (`LoanStatus` and `loanStatus`), and must not mix their fields.
        known = {
            identity(f.name) for (_, t), fs in recipe_facts.items() if t == pair[1] for f in fs
        }
        recipe_facts.setdefault(pair, []).extend(f for f in found if identity(f.name) not in known)
    stored: dict[tuple[str, str], list[Fact]] = {}

    def skip(path: str, name: str) -> bool:
        pair = (path, name)
        if pair in recipe_facts and path not in verify:
            return True  # recipes find the items; fields are filled below
        if readings is not None and not (refresh and refresh.file(path)):
            # A reading by an earlier model still counts for an unchanged file (unless --reread).
            text = text_of(path)
            keys = readings.keys(model, lambda m: stored_key(m, fact_types[name], text))
            hit = readings.file_facts(path, name, keys)
            if hit is not None:
                stored[pair] = hit
                if remember:
                    readings.use_file(path, name)
                return True
        return False

    jobs = plan_jobs(router, files, text_of, fact_types, skip=skip)
    fills = _plan_fills(
        router,
        fact_types,
        recipe_facts,
        text_of,
        model,
        readings,
        files,
        repo_files or set(files),
        refresh,
    )
    report.files = len({j.chunk.path for j in jobs} | {p for p, _ in recipe_facts | stored})
    report.recipe_files = len({p for p, _ in recipe_facts})
    report.stored_files = len({p for p, _ in stored} | {f.pair[0] for f in fills if f.stored})
    total = len(jobs) + sum(len(f.chunks) for f in fills if f.stored is None)
    ai_facts, fresh = _read_parts(
        router, jobs, stored, text_of, fact_types, refresh, report, on_progress, total
    )
    # Items that existed when values were stored but are gone now: a stored value naming one
    # is stale ("applies to: list, count" after `count` was removed), so it is asked again.
    removed: set[str] = set()
    gone: dict[str, list[str]] = {}
    if readings is not None and remember:
        current = {
            Fact(pair[1], f.name, scope=scope_of(*pair)).key[1]
            for source in (recipe_facts, ai_facts)
            for pair, found in source.items()
            for f in found
        }
        # Only a reading of the current code covers every file; a reading of old versions
        # (remember=False) sees a few files and would take everything else for removed.
        read_types = {t for path in files for t in types_for(path, fact_types)}
        removed = readings.removed_names(current, read_types)
        gone = readings.gone_items(current, read_types)
    for fill in fills:
        if fill.stored is not None and mentions_any(fill.stored, removed):
            fill.stored = None
    if readings is not None:
        _ask_only_needed(
            fills,
            recipe_facts,
            ai_facts,
            readings,
            text_of,
            fact_types,
            refresh,
            removed,
            gone,
            scope_of,
        )
    report.parts = total = len(jobs) + sum(len(f.chunks) for f in fills if f.stored is None)
    filled, unfilled = _ask_fills(
        router, fills, fact_types, readings, remember, report, on_progress, len(jobs), total
    )
    if readings is not None and remember:
        for pair in fresh:
            new_key = stored_key(model, fact_types[pair[1]], text_of(pair[0]))
            readings.put_file(pair[0], pair[1], new_key, _merged(ai_facts[pair]))
            readings.use_file(*pair)
    facts, origin = _combine(
        recipe_facts, ai_facts, filled, broken, verify, fact_types, report, scope_of
    )
    if readings is not None:
        _keep_values(
            facts,
            origin,
            fills,
            readings,
            text_of,
            fact_types,
            refresh,
            removed,
            gone,
            remember=remember,
            unfilled=unfilled,
            scope_of=scope_of,
        )
    return facts, report


def _readable(text_of: TextSource) -> Callable[[str], str]:
    """A text source for manifests, which may be missing from a version (an old one)."""

    def read(path: str) -> str:
        try:
            return text_of(path)
        except (KeyError, OSError, UnicodeDecodeError):
            return ""

    return read


# `export * from "./types.js"`: a module re-exported whole (JavaScript and TypeScript).
_STAR_EXPORT = re.compile(r"""^\s*export\s+\*\s+from\s+["']([^"']+)["']""", re.M)
# A name a module exports where it is declared, or in an `export { a, b as c }` list.
_EXPORT_DECLARED = re.compile(
    r"^export\s+(?:declare\s+)?(?:default\s+)?(?:abstract\s+)?(?:async\s+)?"
    r"(?:const|let|var|function\*?|class|interface|type|enum)\s+([A-Za-z_$][\w$]*)"
)
_EXPORT_LIST = re.compile(r"^export\s+(?:type\s+)?\{([^}]*)\}(?!\s*from)")


def _exported(text: str) -> list[tuple[int, str, str]]:
    """The names a module exports itself: (line, name, the line)."""
    found = []
    for n, line in enumerate(text.splitlines(), 1):
        declared = _EXPORT_DECLARED.match(line)
        if declared:
            found.append((n, declared.group(1), line.strip()))
            continue
        listed = _EXPORT_LIST.match(line)
        if listed:
            for part in listed.group(1).split(","):
                name = part.split(" as ")[-1].strip().removeprefix("type ").strip()
                if re.fullmatch(r"[A-Za-z_$][\w$]*", name):
                    found.append((n, name, line.strip()))
    return found


def star_exports(
    files: list[str],
    text_of: TextSource,
    fact_types: dict[str, FactType],
    repo_files: set[str],
) -> dict[tuple[str, str], list[Fact]]:
    """Items a kind about exports gets from `export * from "./types.js"` in a file it reads:
    the names the re-exported module exports (and the modules it re-exports in turn), each
    proved by its own export line there. The file that re-exports them never names them, so
    neither the AI nor a recipe could find them. Other fields are filled as for any item.

    The chains start from every file of the kind in the repository, not only from `files`:
    a reading of some files (the old versions of a change's files) gets the re-exported
    items of a file it reads (`src/types.ts`) also when the file that re-exports them
    (`src/index.ts`) is not among them. Items are kept where the re-exported file or the
    file the chain starts from is one of `files`."""
    out: dict[tuple[str, str], list[Fact]] = {}
    reading = set(files)
    kinds = [n for n, ft in fact_types.items() if re.search(r"\bexport", ft.describe, re.I)]
    for name in kinds:
        look_in = fact_types[name].look_in
        starts = sorted(f for f in reading | repo_files if any(glob_match(g, f) for g in look_in))
        todo = [(f, f) for f in starts]
        seen = set(starts)
        while todo:
            path, start = todo.pop()
            try:
                text = text_of(path)
            except (OSError, KeyError, UnicodeDecodeError):
                continue
            for spec in _STAR_EXPORT.findall(text):
                target = resolve(spec, path, repo_files | reading)
                if target is None or target in seen:
                    continue
                seen.add(target)
                todo.append((target, start))
                if target not in reading and start not in reading:
                    continue
                try:
                    target_text = text_of(target)
                except (OSError, KeyError, UnicodeDecodeError):
                    continue
                facts = out.setdefault((target, name), [])
                for line, item, quote in _exported(target_text):
                    if all(identity(f.name) != identity(item) for f in facts):
                        facts.append(
                            Fact(name, item, {"name": item}, [Evidence(target, line, quote)])
                        )
    return out


def _by_recipes(
    recipes: RecipeBook | None,
    files: list[str],
    text_of: TextSource,
    fact_types: dict[str, FactType],
    report: ReadReport,
) -> tuple[dict[tuple[str, str], list[Fact]], set[tuple[str, str]]]:
    """The items recipes find, per (file, fact type), and the pairs whose recipe failed (a
    conflict is reported; the AI reads them instead)."""
    found: dict[tuple[str, str], list[Fact]] = {}
    broken: set[tuple[str, str]] = set()
    if recipes is None:
        return found, broken
    all_fields = {n: list(dict.fromkeys(["name", *ft.fields])) for n, ft in fact_types.items()}
    for path in files:
        for name in types_for(path, fact_types):
            covering = recipes.covering(name, path)
            if not covering:
                if recipes.covers(name, path):
                    found[(path, name)] = []  # checked to hold no facts
                continue
            try:
                found[(path, name)] = apply_recipes(
                    covering, path, text_of(path), all_fields[name], fact_types[name].scope_field
                )
            except RecipeError as e:
                broken.add((path, name))
                report.conflicts.append(RecipeConflict(path, name, error=str(e)))
    return found, broken


def _read_parts(
    router: Router,
    jobs: list[Job],
    stored: dict[tuple[str, str], list[Fact]],
    text_of: TextSource,
    fact_types: dict[str, FactType],
    refresh: Refresh | None,
    report: ReadReport,
    on_progress: ProgressFn | None,
    total: int,
) -> tuple[dict[tuple[str, str], list[Fact]], set[tuple[str, str]]]:
    """The AI's reading of every part (with stored readings already in), and the (file, fact
    type) pairs read fresh this run."""
    ai_facts: dict[tuple[str, str], list[Fact]] = {pair: list(f) for pair, f in stored.items()}
    room: dict[int, int] = {}  # per AI fact (by id): lines its part shows after it
    fresh: set[tuple[str, str]] = set()
    lines_of = {path: text_of(path).splitlines() for path in {j.chunk.path for j in jobs}}

    def read_part(job: Job) -> tuple[list[Fact], list[Rejected], bool]:
        ft = fact_types[job.fact_type]
        path = job.chunk.path
        prompt = f"File: {job.chunk.label}\n\n{job.chunk.text}"
        options: dict[str, Any] = {
            "system": system_prompt(job.fact_type, ft),
            "json_schema": fact_schema(ft),
            "prompt_version": PROMPT_VERSION,
        }
        with router.fresh() if refresh and refresh.file(path) else nullcontext():
            return ask_verified(
                router, prompt, options, partial(_verify, job, lines=lines_of[path])
            )

    def progress(n: int, job: Job) -> None:
        if on_progress:
            on_progress(n, total, f"{job.fact_type}: {job.chunk.label}")

    # Parts are read side by side; their answers are used in order, as if read one by one.
    answers = router.map("read", jobs, read_part, on_done=progress)
    for job, answer in zip(jobs, answers, strict=True):
        if isinstance(answer, Exception):
            raise answer
        kept, rejected, retried = answer
        report.retries += retried
        report.rejected += rejected
        if field := fact_types[job.fact_type].scope_field:
            for fact in kept:
                fact.qualify(field)  # `interpreter list`, apart from the top-level `list`
        ai_facts.setdefault((job.chunk.path, job.fact_type), []).extend(kept)
        for fact in kept:
            room[id(fact)] = job.chunk.last - fact.evidence[0].line
        fresh.add((job.chunk.path, job.fact_type))
    # An item found in two parts (the overlap) takes its fields first from the part that shows
    # the most lines after it, where its definition is not cut off at the part's end.
    for found in ai_facts.values():
        found.sort(key=lambda f: -room.get(id(f), 0))
    return ai_facts, fresh


FillAsk = tuple["Fill", Chunk, list[Fact], list[str] | None]


def _ask_fills(
    router: Router,
    fills: list[Fill],
    fact_types: dict[str, FactType],
    readings: Readings | None,
    remember: bool,
    report: ReadReport,
    on_progress: ProgressFn | None,
    done: int,
    total: int,
) -> tuple[dict[tuple[str, str], dict[str, dict[str, str]]], set[tuple[str, str]]]:
    """The field values of every fill (stored, or asked now), and the (file, fact type) pairs
    whose fill had no usable answer (not stored, so the next run asks again)."""
    filled: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    unfilled: set[tuple[str, str]] = set()
    # Every fill request of every file, side by side; their answers used in order.
    asks: list[FillAsk] = [
        (fill, chunk, items, extra)
        for fill in fills
        if fill.stored is None
        for chunk, items, extra in fill.chunks
    ]

    def ask_fill(ask: FillAsk) -> dict[str, dict[str, str]] | None:
        fill, chunk, items, extra = ask
        with router.fresh() if fill.fresh else nullcontext():
            return _fill(router, fact_types[fill.pair[1]], fill, chunk, items, extra)

    def fill_progress(n: int, ask: FillAsk) -> None:
        if on_progress:
            on_progress(done + n, total, f"{ask[0].pair[1]} details: {ask[1].label}")

    # Filled values are kept word for word until the item's code changes: asked of the model
    # that writes the recipes, not the small reading model.
    with router.careful():
        fill_answers = iter(router.map("read", asks, ask_fill, on_done=fill_progress))
    for fill in fills:
        if fill.stored is not None:
            filled[fill.pair] = fill.stored
        else:
            values: dict[str, dict[str, str]] = {}
            for chunk, _, _ in fill.chunks:
                got = next(fill_answers)
                if isinstance(got, Exception):
                    raise got
                if got is None:
                    # Not stored, so the next run asks again; items keep their stored values.
                    unfilled.add(fill.pair)
                    report.unanswered.append(
                        f"{chunk.label}: the details of {fill.pair[1]} items (the model's "
                        "answers could not be used)"
                    )
                    continue
                for item_key, item_values in got.items():
                    merged = values.setdefault(item_key, {})
                    for field_name, value in item_values.items():
                        if value and not merged.get(field_name):
                            merged[field_name] = value
            filled[fill.pair] = values
            if readings is not None and remember and fill.pair not in unfilled:
                readings.put_values(*fill.pair, fill.key, values)
        if readings is not None and remember:
            readings.use_file(fill.pair[0], fill.pair[1] + FILL_SUFFIX)
    return filled, unfilled


def _combine(
    recipe_facts: dict[tuple[str, str], list[Fact]],
    ai_facts: dict[tuple[str, str], list[Fact]],
    filled: dict[tuple[str, str], dict[str, dict[str, str]]],
    broken: set[tuple[str, str]],
    verify: set[str],
    fact_types: dict[str, FactType],
    report: ReadReport,
    scope_of: Callable[[str, str], str] = lambda path, fact_type: "",
) -> tuple[FactSet, dict[tuple[str, str], tuple[str, set[str]]]]:
    """The facts: the recipes' items with the filled fields, and the AI's items where no
    recipe covers the file. Also, per fact, the file that defines it and the fields the AI
    wrote there. On changed files the AI's reading is compared with the recipes."""
    facts = FactSet()
    origin: dict[tuple[str, str], tuple[str, set[str]]] = {}

    def add(fact: Fact, path: str, ai_fields: set[str]) -> None:
        fact.filled |= ai_fields
        # Per package (`scope: package`): the same name in two packages is two items.
        fact.scope = scope_of(path, fact.type)
        facts.add(fact)
        if ai_fields and fact.key not in origin:
            origin[fact.key] = (path, ai_fields)

    for pair, found in recipe_facts.items():
        if pair[0] in verify and pair not in broken and pair in ai_facts:
            ai_found = _merged(ai_facts[pair])
            # Worth a note: disagreements on which items exist, and values the recipe cuts
            # short (a Make recipe of several lines read as its first one). Other field
            # differences are the AI's wording ("date" for `_date_argument`), not errors.
            ai_only, recipe_only = _only(ai_found, found)
            cut = _cut_short(found, ai_found)
            if ai_only or recipe_only or cut:
                report.conflicts.append(
                    RecipeConflict(
                        pair[0], pair[1], ai_only=ai_only, recipe_only=recipe_only, cut=cut
                    )
                )
        details = filled.get(pair, {})
        for fact in found:
            empty = _empty_fields(fact, fact_types[pair[1]])
            for field_name, value in details.get(identity(fact.name), {}).items():
                if field_name in empty and value:
                    fact.fields[field_name] = value
            # Even when the AI gave nothing for this item, its stored values still apply.
            add(fact, pair[0], empty)
    for pair, found in ai_facts.items():
        if pair in recipe_facts:
            continue  # only compared above
        for fact in _merged(found):
            add(fact, pair[0], set(fact.fields) - {"name"})
    return facts, origin


# Put in the AI-written fields of a trial run: a field that keeps it had no stored value.
_UNSET = "\x00unset"


def _ask_only_needed(
    fills: list[Fill],
    recipe_facts: dict[tuple[str, str], list[Fact]],
    ai_facts: dict[tuple[str, str], list[Fact]],
    readings: Readings,
    text_of: TextSource,
    fact_types: dict[str, FactType],
    refresh: Refresh | None,
    removed: set[str],
    gone: dict[str, list[str]],
    scope_of: Callable[[str, str], str],
) -> None:
    """Fill requests ask only about items whose values are not stored for their current code.
    The others keep their stored values word for word anyway (`_keep_values`), so asking
    about them only cost money: when one command of fd's cli.rs changed, every option was
    asked again. Found by a trial of `_keep_values` on copies, so it is the same rule."""
    asking = [f for f in fills if f.stored is None and f.chunks]
    if not asking:
        return
    trial_recipes = copy.deepcopy(recipe_facts)
    facts, origin = _combine(
        trial_recipes,
        copy.deepcopy(ai_facts),
        {},
        set(),
        set(),
        fact_types,
        ReadReport(),
        scope_of,
    )
    for key, (_, ai_fields) in origin.items():
        for name in ai_fields:
            facts.facts[key].fields[name] = _UNSET
    _keep_values(
        facts,
        origin,
        fills,
        copy.deepcopy(readings),
        text_of,
        fact_types,
        refresh,
        removed,
        gone,
        remember=False,
        unfilled=set(),
        scope_of=scope_of,
    )
    for fill in asking:
        # Through the fact set: an item found in two files is one fact there.
        needed = {
            identity(f.name)
            for f in trial_recipes.get(fill.pair, [])
            if (fact := facts.facts.get(f.key)) is None or _UNSET in fact.fields.values()
        }
        fill.chunks = [
            (chunk, kept, extra)
            for chunk, items, extra in fill.chunks
            if (kept := [f for f in items if identity(f.name) in needed])
        ]


def _keep_values(
    facts: FactSet,
    origin: dict[tuple[str, str], tuple[str, set[str]]],
    fills: list[Fill],
    readings: Readings,
    text_of: TextSource,
    fact_types: dict[str, FactType],
    refresh: Refresh | None,
    removed: set[str],
    gone: dict[str, list[str]],
    *,
    remember: bool,
    unfilled: set[tuple[str, str]],
    scope_of: Callable[[str, str], str] = lambda path, fact_type: "",
) -> None:
    """AI-written values stay word for word while an item's code is unchanged: each item's
    fingerprint (its own lines, the lines naming it, how it is asked, what is shown from other
    files) ties its stored values to it. Values stored under an older fingerprint rule move
    over as they are, renamed items keep theirs, and stale or refreshed ones are asked again."""
    shown_elsewhere = {
        Fact(fill.pair[1], name, scope=scope_of(*fill.pair)).key: text
        for fill in fills
        for name, text in fill.elsewhere.items()
    }
    # An item's own lines run to the next item of the same kind: a command's options,
    # defined inside its block, do not cut it short.
    by_kind: dict[tuple[str, str], list[Fact]] = {}
    for key, (path, _) in origin.items():
        by_kind.setdefault((path, key[0]), []).append(facts.facts[key])
    by_file: dict[str, list[Fact]] = {}
    for (path, _), group in by_kind.items():
        by_file.setdefault(path, []).extend(group)
    for (path, _), group in sorted(by_kind.items()):
        prints = windows(group, path, text_of(path))
        mentions = mention_lines(group, text_of(path))
        # Until 2026-11-12 other code's `kv_get(...)` counted as naming the command GET.
        older = mention_lines(group, text_of(path), legacy=True)
        # Until 2026-12-01 a bare `text` (a test's variable) counted as naming the output
        # format `text`, whose code writes `Text`.
        unquoted = mention_lines(group, text_of(path), unquoted=True)
        # Until 2026-11 the lines ran to the next item of any kind, and other lines naming
        # the item did not count; values stored then move to the new fingerprint as they
        # are (no rewording), see below.
        legacy = windows(by_file[path], path, text_of(path))
        own = own_lines(group, path, text_of(path)) if gone else {}
        for fact in group:
            window = prints.get(identity(fact.name))
            if window is None:
                continue
            ai_fields = origin[fact.key][1]
            # Values are written again when the item's own lines change, or other lines
            # naming it (its default set further down), the way they are asked for, or
            # what the AI is shown about the item from other files (its definition).
            how = _how_asked(fact_types[fact.type])
            seen = shown_elsewhere.get(fact.key)
            named = mentions.get(identity(fact.name), [])
            item_print = _item_print(window, how, seen, named)
            for was in {legacy.get(identity(fact.name)), window} - {None}:
                assert was is not None
                before = digest(was, how, seen) if seen else digest(was, how)
                readings.refingerprint(fact, before, item_print)
            for rule in (older, unquoted):
                earlier = rule.get(identity(fact.name), [])
                for before in _earlier_prints(window, how, seen, earlier, named):
                    readings.refingerprint(fact, before, item_print)
            if refresh and (refresh.item(fact.name) or refresh.file(path)):
                readings.forget(fact)  # its new values replace the stored ones
            else:
                _keep_renamed(fact, gone, own, how, seen, named, item_print, readings)
                readings.forget_stale(fact, removed)  # values naming removed items
            # Values the AI could not give this run are not stored as empty.
            keep = remember and (path, fact.type) not in unfilled
            readings.stable_values(fact, ai_fields, item_print, remember=keep)


def _keep_renamed(
    fact: Fact,
    gone: dict[str, list[str]],
    own: dict[str, list[str]],
    how: str,
    seen: str | None,
    named: list[str],
    item_print: str,
    readings: Readings,
) -> None:
    """A renamed item keeps its values (`rm` renamed to `remove`): its lines with the old
    name put back must give the fingerprint stored under the old name."""
    for old in gone.get(fact.type, []):
        then = swap_name(seen, fact.name, old) if seen else None
        before_lines = [swap_name(line, fact.name, old) for line in named]
        for was in windows_as(fact.name, own[identity(fact.name)], old):
            if readings.renamed(fact, old, _item_print(was, how, then, before_lines), item_print):
                return


def _earlier_prints(
    window: str, how: str, seen: str | None, earlier: list[str], named: list[str]
) -> list[str]:
    """Fingerprints the item's values may be stored under from the earlier mention rule. The
    lines only that rule counts (`kv_get(...)` for GET) may include some this very change
    added, so the print is also tried without each combination of them. A fingerprint matches
    only the exact old text, so trying several is safe."""
    if earlier == named:
        return []  # the same lines: the same fingerprint
    only_then = [i for i, line in enumerate(earlier) if line not in named]
    if len(only_then) <= 8:
        drops = [
            {i for b, i in enumerate(only_then) if mask >> b & 1}
            for mask in range(1 << len(only_then))
        ]
    else:
        # Many such lines (a test that names a `text` variable again and again): the change
        # added at most a few of them, so every way to leave out up to three is tried.
        drops = [set(), set(only_then)]
        drops += [set(c) for k in (1, 2, 3) for c in combinations(only_then, k)]
    return [
        _item_print(window, how, seen, [line for i, line in enumerate(earlier) if i not in drop])
        for drop in drops
    ]


def _item_print(window: str, how: str, seen: str | None, named: list[str]) -> str:
    """What an item's stored values are tied to: its own lines, the other lines naming it,
    how the values are asked for, and its definition shown from another file."""
    return digest(window, how, seen or "", "lines:" + digest(*named))


FILL_PROMPT_VERSION = "fill-fields-v5"

# Values that talk about the request instead of the code ("the shown lines do not state...").
# "Does not say" alone is not enough: "Days a loan runs when the request does not say" is a
# description; it must be the AI's input that does not say.
_META = re.compile(
    r"\b(shown lines|lines shown|not shown|is shown|"
    r"(?:code|lines?|files?|snippets?|excerpts?|sources?|context|definitions?|comments?)"
    r"(?: here| shown)? (?:does|do)(?: not|n['\u2019]t) (?:say|state|show)|"
    r"no specific (\w+ ){1,3}(is )?(shown|given|stated))\b",
    re.IGNORECASE,
)


def clean_value(value: str, shown: str | None = None) -> str:
    """A field value as docs can show it: an empty string instead of commentary about what
    the AI was shown, or of a value with a link or email address that `shown` (the text the
    AI read it from) does not have (invented, or written because the code asked for it)."""
    value = value.strip()
    if _META.search(value) or commentary(value):
        return ""
    if shown is not None and ungrounded_links(value, words(shown)):
        return ""
    return value


def _how_asked(fact_type: FactType) -> str:
    return digest(
        VALUES_READ_VERSION,
        FILL_PROMPT_VERSION,
        fact_type.describe,
        *(f"{k}={v}" for k, v in sorted(fact_type.field_help.items())),
    )


FILL_SUFFIX = "#fields"

FILL_SYSTEM = """\
You fill in details of items that DocNevis already found in source code.

Kind: {name}
What these items are: {describe}
Fields to fill: {fields}

Rules:
- Answer for every listed item, using its name exactly as listed. Do not add items.
- Use only the shown lines. Copy values the code states (a default, a flag, a type) as
  written. For a descriptive field, write one short plain sentence about what the item does.
- When the item has no such thing (a command that takes no arguments, prints nothing, an
  option with no short form), write "none". When the field does not apply to this item (a
  default for a build target), write "n/a". If the item's own definition is shown and the
  field is not part of it, that means "none", not unknown. When the code sets the value to
  an empty string, write "" (two double quotes).
- Use an empty string only when the item's definition is not in the shown lines. Never write
  about the lines you were shown or what they leave out: a value is read by people as
  documentation."""


@dataclass
class Fill:
    pair: tuple[str, str]
    fields: list[str]
    key: str
    # Requests: a part of the file, its items, and the definitions shown with them.
    chunks: list[tuple[Chunk, list[Fact], list[str]]]
    stored: dict[str, dict[str, str]] | None = None
    # Per item name: where else it is defined (another file of this fact type), as text.
    elsewhere: dict[str, str] = field(default_factory=dict)
    # Asked again past stored readings and the answer cache (`--refresh`).
    fresh: bool = False


# How much of a request the definitions from other files may take.
ELSEWHERE_SHARE = 0.25
_IMPORT_LINE = re.compile(r"\b(import|require|from|include|using|use)\b")


# Words that introduce a definition in common languages, before the defined name.
_DEFINES = (
    r"export|function|def|class|const|let|var|type|struct|enum|interface|fn|func|typedef|"
    r"define|module|trait|impl|record|static|public|async"
)


_FROM = re.compile(r"""\bfrom\s+["']([^"']+)["']""")


def _elsewhere(name: str, here: str, others: list[str], text_of: TextSource) -> str:
    """The item's own lines in another file: in the first file that names it outside imports,
    the line that defines it (a definition word before the name, such as `function run(`),
    else the first line naming it, with its body. For a name an index file re-exports, the
    definition holds the signature and the rest."""
    named = re.compile(rf"(?<![\w$]){re.escape(name)}(?![\w$])")
    defines = re.compile(rf"\b({_DEFINES})\b[^\n]*?(?<![\w$.]){re.escape(name)}(?![\w$])")
    for path in others:
        if path == here:
            continue
        try:
            lines = text_of(path).splitlines()
        except (OSError, KeyError, UnicodeDecodeError):
            continue  # not there in this version (a file the change added)
        hits = [
            n
            for n, line in enumerate(lines)
            if named.search(line) and not _IMPORT_LINE.search(line)
        ]
        if not hits:
            continue
        # Several definitions (a method `run` inside a table, a function `run`): the least
        # indented one is the top-level definition.
        defs = [h for h in hits if defines.search(lines[h])]
        n = (
            min(defs, key=lambda h: (len(lines[h]) - len(lines[h].lstrip()), h))
            if defs
            else hits[0]
        )
        own = block(lines, n, 0, len(lines))
        first = n + 1 - (len(own) - len(block(lines, n, n, len(lines))))
        numbered = "\n".join(number_lines(own, first))
        return f"{name} is defined in {path}:\n{numbered}"
    return ""


_NAME = re.compile(r"[A-Za-z_][\w$]{2,}")


def _related(fact: Fact, chunk: Chunk, lines: list[str]) -> dict[str, str]:
    """For a part of a split file: definitions, in other parts, of the names on the item's
    own lines (`handle_get` on the line of the command GET), as a whole read would see them.
    Only names defined once (a line with a definition word before the name)."""
    out: dict[str, str] = {}
    if chunk.total <= 1:
        return out
    for ev in fact.evidence:
        if ev.file != chunk.path or not 1 <= ev.line <= len(lines):
            continue
        for name in dict.fromkeys(_NAME.findall(lines[ev.line - 1])):
            if identity(name) == identity(fact.name):
                continue
            defines = re.compile(rf"\b({_DEFINES})\b[^\n]*?(?<![\w$.]){re.escape(name)}(?![\w$])")
            defs = [n for n, line in enumerate(lines) if defines.search(line)]
            if len(defs) != 1 or chunk.first <= defs[0] + 1 <= chunk.last:
                continue
            n = defs[0]
            if f"line {n + 1}" in out:
                continue  # that line is shown already, for a name before this one
            own = block(lines, n, n, len(lines))
            out[f"line {n + 1}"] = f"{name} (line {n + 1}):\n" + "\n".join(number_lines(own, n + 1))
    return out


# The most code shown for one item when the AI writes about it (lines).
ITEM_CODE_LINES = 80


def item_code(fact: Fact, text_of: TextSource, files: Sequence[str] = ()) -> str:
    """The code a writer needs to say what an item does: its own lines, the other lines of
    its file that name it (`latest.set_defaults(handler=command_latest)`), and the
    definitions those lines point to in the same file (`def command_latest(...)`, which
    returns False). Numbered, at most ITEM_CODE_LINES lines; "" without evidence. With the
    code's `files`, also where other files use it by its quoted name (`used_elsewhere`)."""
    ev = next((e for e in fact.evidence if e.line >= 1), None)
    if ev is None:
        return ""
    try:
        text = text_of(ev.file)
    except (KeyError, OSError):
        return ""
    lines = text.splitlines()
    if not 1 <= ev.line <= len(lines):
        return ""
    picked: dict[int, None] = {}
    own = block(lines, ev.line - 1, ev.line - 1, len(lines))
    picked.update({n: None for n in range(ev.line - 1, ev.line - 1 + len(own))})
    naming = [n for n, line in enumerate(lines) if writes_name(fact.name, line)]
    picked.update({n: None for n in naming[:6]})
    for n in list(picked):
        for name in dict.fromkeys(_NAME.findall(lines[n])):
            if identity(name) == identity(fact.name):
                continue
            defines = re.compile(rf"\b({_DEFINES})\b[^\n]*?(?<![\w$.]){re.escape(name)}(?![\w$])")
            defs = [m for m, line in enumerate(lines) if defines.search(line)]
            if len(defs) == 1:
                body = block(lines, defs[0], defs[0], len(lines))
                picked.update({m: None for m in range(defs[0], defs[0] + len(body))})
    shown: list[str] = []
    previous = None
    for n in sorted(picked)[:ITEM_CODE_LINES]:
        if previous is not None and n != previous + 1:
            shown.append("...")
        shown.append(f"{n + 1} | {lines[n]}")
        previous = n
    return "\n\n".join(
        [f"{ev.file}:\n" + "\n".join(shown), *used_elsewhere(fact, text_of, files, ev.file)]
    )


# The most code shown from other files that use an item (lines in all).
ELSEWHERE_LINES = 40
_NOT_CODE = re.compile(r"\.(?:md|mdx|rst|rest|adoc|asciidoc|asc|txt)$", re.IGNORECASE)
_TEST_FILE = re.compile(r"(?:^|/)(?:tests?|spec|__tests__)/|(?:^|/)test_|[._]test\.|\.spec\.")
_DEFINED_NAME = re.compile(rf"\b(?:{_DEFINES})\s+(?:\w+\s+)*?([A-Za-z_][\w$]*)\s*[(<:={{]")


def used_elsewhere(fact: Fact, text_of: TextSource, files: Sequence[str], own: str) -> list[str]:
    """Where other code files use an item by its quoted name (`os.environ.get("PIPX_OUTPUT")`
    in main.py, for a variable whose own file only lists it): each use with the definition
    around it, and the lines that call that definition (`default=_default_output()` under
    `"--output"`), so a writer can say what the item does. Docs and tests are left out."""
    quoted = re.compile(rf"""(["'`]){re.escape(fact.name)}\1""")
    out: list[str] = []
    used = 0
    for path in files:
        if path == own or _NOT_CODE.search(path) or _TEST_FILE.search(path):
            continue
        try:
            text = text_of(path)
        except (KeyError, OSError, UnicodeDecodeError):
            continue
        if fact.name not in text:
            continue
        lines = text.splitlines()
        uses = [n for n, line in enumerate(lines) if quoted.search(line)]
        picked: dict[int, None] = {}
        for n in uses[:2]:
            picked[n] = None
            start = _enclosing(lines, n)
            if start is None:
                continue
            body = block(lines, start, start, len(lines))[:25]
            picked.update({m: None for m in range(start, start + len(body))})
            defined = _DEFINED_NAME.search(lines[start])
            if defined is None:
                continue
            call = re.compile(rf"(?<![\w$]){re.escape(defined.group(1))}\s*\(")
            inside = range(start, start + len(body))
            calls = [m for m, line in enumerate(lines) if m not in inside and call.search(line)]
            for m in calls[:2]:
                picked.update({k: None for k in range(max(0, m - 3), m + 1)})
        if not picked:
            continue
        shown: list[str] = []
        previous = None
        for n in sorted(picked)[: ELSEWHERE_LINES - used]:
            if previous is not None and n != previous + 1:
                shown.append("...")
            shown.append(f"{n + 1} | {lines[n]}")
            previous = n
        used += len(shown)
        out.append(f"{path} (uses it):\n" + "\n".join(shown))
        if used >= ELSEWHERE_LINES or len(out) >= 2:
            break
    return out


def _enclosing(lines: list[str], n: int) -> int | None:
    """The line of the definition (function, method, class) that line `n` is inside."""
    depth = len(lines[n].expandtabs(4)) - len(lines[n].expandtabs(4).lstrip())
    for m in range(n - 1, -1, -1):
        line = lines[m].expandtabs(4)
        indent = len(line) - len(line.lstrip())
        if line.strip() and indent < depth:
            if re.search(rf"\b(?:{_DEFINES})\b", line):
                return m
            depth = indent
    return None


def _fit(text: str, room: int) -> str:
    """A definition cut to `room` tokens, keeping its first lines (the signature)."""
    if estimate_tokens(text) <= room:
        return text
    kept: list[str] = []
    for line in text.split("\n"):
        if estimate_tokens("\n".join([*kept, line])) > room - 10:
            break
        kept.append(line)
    return "\n".join([*kept, "    ... (cut here)"])


def _batches(
    chunk: Chunk, items: list[Fact], elsewhere: dict[str, str], lines: list[str], room: int
) -> list[tuple[Chunk, list[Fact], list[str]]]:
    """The items of one part as requests whose shown definitions fit `room` tokens: every
    item is asked with its definitions, in more requests when they do not all fit."""
    out: list[tuple[Chunk, list[Fact], list[str]]] = []
    batch: list[Fact] = []
    shown: dict[str, str] = {}
    used = 0
    for fact in items:
        pieces = {**({f"in {fact.name}": elsewhere[fact.name]} if fact.name in elsewhere else {})}
        pieces |= {k: _fit(v, room) for k, v in _related(fact, chunk, lines).items()}
        new = {k: v for k, v in pieces.items() if k not in shown}
        size = sum(estimate_tokens(v) for v in new.values())
        if batch and used + size > room:
            out.append((chunk, batch, list(shown.values())))
            batch, shown, used = [], {}, 0
            new = pieces
            size = sum(estimate_tokens(v) for v in new.values())
        batch.append(fact)
        shown |= new
        used += size
    if batch:
        out.append((chunk, batch, list(shown.values())))
    return out


def _empty_fields(fact: Fact, fact_type: FactType) -> set[str]:
    return {f for f in fact_type.fields if f != "name" and not fact.fields.get(f)}


def describe_fields(fact_type: FactType, fields: list[str]) -> str:
    return ", ".join(
        f"{f} ({fact_type.field_help[f]})" if f in fact_type.field_help else f for f in fields
    )


def _plan_fills(
    router: Router,
    fact_types: dict[str, FactType],
    recipe_facts: dict[tuple[str, str], list[Fact]],
    text_of: TextSource,
    model: str,
    readings: Readings | None,
    files: list[str],
    repo_files: set[str],
    refresh: Refresh | None = None,
) -> list[Fill]:
    """One targeted request per (file, fact type) whose recipes leave fields empty, per part of
    the file, listing the recipe's items in that part."""
    fills = []
    for pair, found in sorted(recipe_facts.items()):
        ft = fact_types[pair[1]]
        # Per item: whatever its recipe left empty (one file's recipes capture different
        # fields, e.g. a kind for functions but not for constants).
        missing = sorted({f for fact in found for f in _empty_fields(fact, ft)})
        found = [fact for fact in found if _empty_fields(fact, ft)]
        if not found:
            continue
        text = text_of(pair[0])
        listed = sorted(f"{f.name}@{e.line}" for f in found for e in f.evidence[:1])
        budget = max(500, router.input_budget("read") - INSTRUCTION_TOKENS)
        others = [p for p in files if pair[1] in types_for(p, fact_types)]
        elsewhere: dict[str, str] = {}
        # Definitions shown with the items take at most this share of a request; when they do
        # not all fit, the items are asked in several requests rather than without them.
        room = int(budget * ELSEWHERE_SHARE)
        for fact in found:
            # Only for an item defined elsewhere: its own fields name another file (a
            # re-export's module, maybe outside the fact type's files), or the line it was
            # found on is an import or re-export. An item defined where it was found needs
            # nothing more, and other files' mentions of it (tests) would only add noise.
            named = [
                t
                for v in fact.fields.values()
                if (t := resolve(v, pair[0], repo_files)) is not None
            ]
            reexport = any(_IMPORT_LINE.search(e.quote) for e in fact.evidence if e.file == pair[0])
            if not named and not reexport:
                continue
            if not named:
                # The module the re-export line names (`... from "./app.js"`, src/app.ts).
                named = [
                    t
                    for e in fact.evidence
                    if e.file == pair[0]
                    for spec in _FROM.findall(e.quote)
                    if (t := resolve(spec, pair[0], repo_files)) is not None
                ]
            found_text = _elsewhere(fact.name, pair[0], named or others, text_of)
            if found_text:
                elsewhere[fact.name] = _fit(found_text, room)

        asked = (
            ft.describe,
            *missing,
            *listed,
            text,
            *(f"{k}={v}" for k, v in sorted(ft.field_help.items())),
            *(elsewhere[k] for k in sorted(elsewhere)),
        )

        def fill_key(by: str, asked: tuple[str, ...] = asked) -> str:
            return digest(FILL_PROMPT_VERSION, by, *asked)

        key = fill_key(model)
        fill = Fill(pair, missing, key, [], elsewhere=elsewhere)
        fill.fresh = refresh is not None and (
            refresh.file(pair[0]) or any(refresh.item(f.name) for f in found)
        )
        if readings is not None and not fill.fresh:
            fill.stored = readings.stored_values(pair[0], pair[1], readings.keys(model, fill_key))
        # Planned even when a stored answer exists: it is asked again if it turns out stale.
        # Each item is asked about once, in the part that shows the most lines after it (in
        # an overlap, the part where its definition is not cut off at the end).
        chunks = split_file(pair[0], text, max(500, budget - room))
        best: dict[int, list[Fact]] = {}
        for fact in found:
            lines = [e.line for e in fact.evidence if e.file == pair[0]] or [
                e.line for e in fact.evidence
            ]
            holding = [
                (c.last - line, i)
                for i, c in enumerate(chunks)
                for line in lines
                if c.first <= line <= c.last
            ]
            if holding:
                best.setdefault(max(holding)[1], []).append(fact)
        lines_of = text.splitlines()
        for i, items in sorted(best.items()):
            fill.chunks += _batches(chunks[i], items, elsewhere, lines_of, room)
        fills.append(fill)
    return fills


def _lines(fact: Fact, chunk: Chunk) -> str:
    """Every line of the shown part where the item appears (an option defined under several
    commands), so values such as "applies to" can name them all."""
    lines = sorted(
        {
            e.line
            for e in fact.evidence
            if e.file == chunk.path and chunk.first <= e.line <= chunk.last
        }
    ) or [min(e.line for e in fact.evidence)]
    return ("line " if len(lines) == 1 else "lines ") + ", ".join(str(n) for n in lines)


def _fill(
    router: Router,
    fact_type: FactType,
    fill: Fill,
    chunk: Chunk,
    items: list[Fact],
    extra: list[str] | None = None,
) -> dict[str, dict[str, str]] | None:
    """The AI's values for the items, or None when no usable answer came (asked twice)."""
    listed = "\n".join(f"- {f.name} ({_lines(f, chunk)})" for f in items if f.evidence)
    schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "fields": {
                            "type": "object",
                            "properties": {f: {"type": "string"} for f in fill.fields},
                            "required": fill.fields,
                            "additionalProperties": False,
                        },
                    },
                    "required": ["name", "fields"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["items"],
        "additionalProperties": False,
    }
    system = FILL_SYSTEM.format(
        name=fill.pair[1],
        describe=fact_type.describe,
        fields=describe_fields(fact_type, fill.fields),
    )
    prompt = f"Items:\n{listed}\n\nFile: {chunk.label}\n\n{chunk.text}"
    extra = extra or []
    if extra:
        prompt += "\n\nWhere these items are defined (use these lines too):\n\n" + "\n\n".join(
            extra
        )
    data: dict[str, Any] | None = None
    for _ in range(2):
        response, bad = ask(
            router,
            "read",
            prompt,
            system=system,
            json_schema=schema,
            prompt_version=FILL_PROMPT_VERSION,
            max_tokens=fill_limit(items, fill.fields),
        )
        if response is not None:
            data = response.data or {}
            break
        prompt += f"\n\nYour previous answer was rejected: {bad}."
    if data is None:
        return None
    wanted = {identity(f.name) for f in items}
    shown = "\n".join([chunk.text, *(extra or [])])
    result: dict[str, dict[str, str]] = {}
    for item in data.get("items", []):
        key = identity(str(item.get("name", "")))
        if key in wanted:  # never an item the recipes did not find
            values = item.get("fields") or {}
            result[key] = {f: clean_value(str(values.get(f, "")), shown) for f in fill.fields}
    return result


def fill_limit(items: list[Fact], fields: list[str]) -> int:
    """Tokens a fill answer may take: a short value per field of each item."""
    return 400 + 150 * len(items) * max(1, len(fields))


def _cut_short(recipe: list[Fact], ai: list[Fact]) -> str:
    """Fields where the recipe's value is only the start of what the AI read."""
    by_name = {identity(f.name): f for f in ai}
    parts = []
    for fact in recipe:
        twin = by_name.get(identity(fact.name))
        if twin is None:
            continue
        for field_name, value in fact.fields.items():
            full = twin.fields.get(field_name, "")
            short, long = normalize_name(value), normalize_name(full)
            if field_name != "name" and short and long != short and long.startswith(short):
                parts.append(f"only the start of {fact.name}'s {field_name} ({full!r})")
    return ("the recipe captures " + "; ".join(parts)) if parts else ""


def _only(
    ai: list[Fact], recipe: list[Fact]
) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
    """Items only one side found, as (name, quoted line). One item named with and without
    its dashes ("skip_invalid" for "--skip-invalid") is the same item, not a difference."""

    def keyed(facts: list[Fact]) -> dict[str, Fact]:
        return {identity(f.name): f for f in facts}

    a, r = keyed(ai), keyed(recipe)
    a_left = {k: f for k, f in a.items() if k not in r}
    r_left = {k: f for k, f in r.items() if k not in a}
    loose = {normalize_name(f.name) for f in a_left.values()} & {
        normalize_name(f.name) for f in r_left.values()
    }

    def line(f: Fact) -> str:
        return " ".join(f.evidence[0].quote.split()) if f.evidence else ""

    # One item named by another of its names ("-n" for `add_argument("-n", "--max")`): the
    # only item each side has alone on that line.
    for quote in {line(f) for f in a_left.values()} & {line(f) for f in r_left.values()}:
        a_here = [f for f in a_left.values() if line(f) == quote]
        r_here = [f for f in r_left.values() if line(f) == quote]
        if quote and len(a_here) == len(r_here) == 1:
            loose |= {normalize_name(a_here[0].name), normalize_name(r_here[0].name)}

    def items(left: dict[str, Fact]) -> tuple[tuple[str, str], ...]:
        return tuple(
            (f.name, f.evidence[0].quote if f.evidence else "")
            for f in sorted(left.values(), key=lambda f: f.name)
            if normalize_name(f.name) not in loose
        )

    return items(a_left), items(r_left)


def _merged(facts: list[Fact]) -> list[Fact]:
    """The same fact found in several parts of a file counts once."""
    merged = FactSet()
    for fact in facts:
        merged.add(fact)
    return list(merged.facts.values())
