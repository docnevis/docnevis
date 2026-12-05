"""`docnevis read`: read the code into facts, from scratch or since a commit."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from docnevis.config import Config
from docnevis.llm.router import Router
from docnevis.localdir import LOCAL_DIR
from docnevis.read.code import ProgressFn, ReadReport, read_code
from docnevis.read.facts import FactDiff, FactSet, diff_facts
from docnevis.read.paths import normalize_paths
from docnevis.read.readings import Readings, note_aliases, prefer_long_flags
from docnevis.read.recipes import RecipeBook
from docnevis.read.valueformat import apply_formats
from docnevis.refresh import Refresh
from docnevis.repo import (
    Inventory,
    changed_since,
    file_at,
    glob_match,
    head_commit,
    resolve_commit,
)

# A path inside the repository: written with / on every system.
# Facts `read` saves to look at: in the local folder git ignores, not for committing.
FACTS_FILE = LOCAL_DIR / "facts.json"


class ReadError(Exception):
    pass


@dataclass
class ReadResult:
    mode: str
    current: FactSet
    report: ReadReport
    before: FactSet | None = None
    diff: FactDiff | None = None
    changed: list[str] = field(default_factory=list)


def _text_of(code: Inventory) -> Callable[[str], str | None]:
    files = set(code.files)
    return lambda path: code.read(path) if path in files else None


def _old_text_of(
    code: Inventory, sha: str, touched: list[str], old_texts: dict[str, str]
) -> Callable[[str], str]:
    """Files as they were at `sha`, for reading the old versions of a change's files: those
    files from `old_texts`, the others as they are now when the change left them alone (a
    definition or a re-export the old version points to), else from git. KeyError for a file
    that was not there."""
    now = _text_of(code)
    cache = dict(old_texts)
    changed = set(touched)

    def text(path: str) -> str:
        if path not in cache:
            found = file_at(code.root, sha, path) if path in changed else now(path)
            if found is None:
                raise KeyError(path)
            cache[path] = found
        return cache[path]

    return text


def _take_scopes(facts: FactSet) -> None:
    """Items of a per-package kind are named with their package from here on."""
    for fact in facts.facts.values():
        fact.take_scope()


def _globs(config: Config) -> list[str]:
    return [g for ft in config.fact_types.values() for g in ft.look_in]


def read_repo(
    router: Router,
    config: Config,
    code: Inventory,
    *,
    since: str | None = None,
    readings: Readings | None = None,
    refresh: Refresh | None = None,
    on_progress: ProgressFn | None = None,
) -> ReadResult:
    """Read every file a fact type looks in. With `since`, also read the changed files as
    they were at that commit, so the result includes exactly what changed. `readings` (the
    stored AI readings) are used for both, and updated from the current files only."""
    if not config.fact_types:
        raise ReadError("no fact_types in the config; run `docnevis init` first")
    globs = _globs(config)
    files = code.matching(globs)
    recipes = RecipeBook.load(code.root) if config.recipes.enabled else None
    if since is None:
        current, report = read_code(
            router,
            files,
            code.read,
            config.fact_types,
            recipes=recipes,
            readings=readings,
            repo_files=set(code.files),
            refresh=refresh,
            on_progress=on_progress,
        )
        current.commit = head_commit(code.root)
        normalize_paths(current, set(code.files))
        prefer_long_flags(current)
        note_aliases(current, _text_of(code))
        apply_formats(current, config.fact_types)
        _take_scopes(current)
        return ReadResult("from scratch", current, report)

    sha = resolve_commit(code.root, since)
    touched = changed_since(code.root, sha)
    changed = [p for p in touched if any(glob_match(g, p) for g in globs)]
    # Changed files are also read by AI and compared with the recipes.
    verify = set(changed) if config.recipes.verify_changed else set()
    current, report = read_code(
        router,
        files,
        code.read,
        config.fact_types,
        recipes=recipes,
        verify=verify,
        readings=readings,
        repo_files=set(code.files),
        refresh=refresh,
        on_progress=on_progress,
    )
    current.commit = head_commit(code.root)
    normalize_paths(current, set(code.files))
    prefer_long_flags(current)
    note_aliases(current, _text_of(code))
    apply_formats(current, config.fact_types)
    _take_scopes(current)
    # Files outside every look_in that hold the proof of items (the module `export *` names):
    # their changes change those items too.
    proving = {e.file for f in current.facts.values() for e in f.evidence}
    changed += [p for p in touched if p in proving and p not in changed]
    old_texts = {p: t for p in changed if (t := file_at(code.root, sha, p)) is not None}
    old, old_report = read_code(
        router,
        sorted(old_texts),
        _old_text_of(code, sha, touched, old_texts),
        config.fact_types,
        recipes=recipes,
        readings=readings,
        repo_files=set(code.files),
        remember=False,
        on_progress=on_progress,
    )
    normalize_paths(old, set(code.files) | set(old_texts))
    prefer_long_flags(old)
    note_aliases(old, lambda p: old_texts.get(p) or _text_of(code)(p))
    apply_formats(old, config.fact_types)
    _take_scopes(old)
    before = current.without_files(set(changed))
    before.commit = sha
    # A kind of fact whose files are all gone now (the config points at a moved folder) is
    # unknown, not removed: its items must not count as deleted from the code.
    blind = {name for name, ft in config.fact_types.items() if not code.matching(ft.look_in)}
    for fact in old.facts.values():
        if fact.type not in blind:
            before.add(fact)
    report.parts += old_report.parts
    report.rejected += old_report.rejected
    report.unanswered += old_report.unanswered
    report.conflicts = [
        kept
        for c in [*report.conflicts, *old_report.conflicts]
        if (kept := c.about_change(old_texts.get(c.file))) is not None
    ]
    return ReadResult(
        f"changes since {sha[:12]}",
        current,
        report,
        before=before,
        diff=diff_facts(before, current),
        changed=changed,
    )
