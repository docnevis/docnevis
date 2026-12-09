"""The full check: pick the run mode, read code and docs, compare, and plan section updates."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from docnevis.aidocs.agents import AGENTS_FILE
from docnevis.aidocs.bundle import ai_docs_present, build_ai_docs
from docnevis.aidocs.llms import LLMS_FILE, LLMS_FULL_FILE
from docnevis.config import CODE_PREFIX, CONFIG_NAME, Config
from docnevis.docformat import built_reference
from docnevis.docpaths import PathIndex, path_findings
from docnevis.handedits import (
    HandEdit,
    ai_doc_edits,
    doc_edits,
    own_root,
    record_ai_doc,
    without_own_docs,
)
from docnevis.impact import (
    Finding,
    add_managed,
    analyze,
    built_references,
    config_findings,
    only_changes,
    removed_mentions,
    unmapped_mentions,
)
from docnevis.llm.router import Router
from docnevis.managed import DocUpdate, update_doc
from docnevis.read.claims import ClaimSet, read_claims
from docnevis.read.code import ProgressFn, ReadReport
from docnevis.read.evidence import exact_name, spells_nested_key
from docnevis.read.facts import FactSet
from docnevis.read.readings import Readings
from docnevis.read.recipes import RECIPES_FILE
from docnevis.read.run import ReadResult, read_repo
from docnevis.refresh import Refresh
from docnevis.repo import (
    GitError,
    Inventory,
    changed_since,
    file_at,
    files_at,
    is_git_repo,
    renamed_since,
    resolve_commit,
)
from docnevis.state import SyncState, code_repo_id
from docnevis.write.decisions import Decisions, apply_decisions
from docnevis.write.grounding import addresses_ai, commentary


@dataclass
class RunMode:
    since: str | None
    # Why this mode was chosen, for the report.
    reason: str


def resolve_mode(repo: Path, docs_root: Path, *, scratch: bool, since: str | None) -> RunMode:
    """--scratch, --from <commit>, or (by default) the commit the docs were last synced to."""
    if scratch:
        return RunMode(None, "all of the code and docs (--scratch)")
    if since is not None:
        # A commit that is not in this clone fails later with git's own words; say it here.
        if not is_git_repo(repo):
            raise GitError(
                f"--from {since}: {repo} is not a git repository. Run from a git checkout, or "
                "use --scratch to check everything."
            )
        try:
            resolve_commit(repo, since)
        except GitError:
            raise GitError(
                f"--from {since}: no such commit in {repo}. Use a commit id, branch or tag that "
                "exists here (`git log --oneline`); a shallow clone may lack it (`git fetch "
                "--unshallow`, or `fetch-depth: 0` in the workflow's checkout)."
            ) from None
        return RunMode(since, f"changes since {since}")
    if not is_git_repo(repo):
        return RunMode(None, "all of the code and docs (the code is not a git repository)")
    last = SyncState.load(docs_root).last_commit(code_repo_id(repo))
    if last is None:
        return RunMode(None, "all of the code and docs (no earlier sync recorded)")
    try:
        resolve_commit(repo, last)
    except GitError:
        return RunMode(
            None,
            f"all of the code and docs (the last synced commit {last[:12]} is not in this clone)",
        )
    return RunMode(last, f"changes since the last sync ({last[:12]})")


def _path_index(repo: Path, code: Inventory, mode: RunMode, docs: Inventory) -> PathIndex:
    """The repository's files now and, with a base commit, before, with what git saw move;
    with docs in a separate repository, its files too."""
    before: list[str] = []
    moves: dict[str, str] = {}
    if mode.since is not None:
        try:
            before = files_at(repo, mode.since)
            moves = renamed_since(repo, mode.since)
        except GitError:
            pass
    if docs.root.resolve() == repo.resolve():
        return PathIndex(code.files, before, moves, root=repo)
    own = [f for f in docs.files if not f.startswith(CODE_PREFIX)]
    return PathIndex(code.files, before, moves, root=repo, docs_files=own, docs_root=docs.root)


def settings_changed(repo: Path, since: str) -> list[str]:
    """DocNevis's own settings in the code repo that changed since a commit. A change to the
    AI settings alone (another model or provider) is not one: it changes no fact, mapping or
    template, so a check of only what the change caused stays right."""
    watched = {CONFIG_NAME, str(RECIPES_FILE)}
    try:
        changed = [p for p in changed_since(repo, since) if p in watched]
    except GitError:
        return []
    if CONFIG_NAME in changed and _only_ai_settings(repo, since):
        changed.remove(CONFIG_NAME)
    return changed


def _only_ai_settings(repo: Path, since: str) -> bool:
    """Whether .docnevis.yml differs from its version at `since` only in the AI settings."""
    before = file_at(repo, since, CONFIG_NAME)
    path = repo / CONFIG_NAME
    if before is None or not path.is_file():
        return False
    try:
        old, new = yaml.safe_load(before), yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        return False
    return isinstance(old, dict) and isinstance(new, dict) and _without_ai(old) == _without_ai(new)


# The cards' own model choice belongs to the AI settings too (ai_docs.cards).
_CARD_MODEL_KEYS = ("model", "provider", "effort")


def _without_ai(config: dict[str, Any]) -> dict[str, Any]:
    rest = {k: v for k, v in config.items() if k != "llm"}
    ai_docs = rest.get("ai_docs")
    if isinstance(ai_docs, dict) and isinstance(ai_docs.get("cards"), dict):
        cards = {k: v for k, v in ai_docs["cards"].items() if k not in _CARD_MODEL_KEYS}
        rest["ai_docs"] = {**ai_docs, "cards": cards}
    return rest


@dataclass
class CheckResult:
    mode: RunMode
    read: ReadResult
    claims: ClaimSet
    claims_report: ReadReport
    findings: list[Finding]
    updates: list[DocUpdate]
    # The stored AI readings, updated by this run (saved by runs that write docs).
    readings: Readings
    # Edits people made by hand inside generated sections and the docs for AI agents.
    hand_edits: list[HandEdit] = field(default_factory=list)
    # Where the context cards are (their edits are kept as an update's starting point).
    cards_dir: str = ""
    # Text in the code or docs that addresses AI tools: (path, line, the words).
    addressed_ai: list[tuple[str, int, str]] = field(default_factory=list)
    # Sentences in the docs that read like an AI talking about its own input.
    ai_remarks: list[tuple[str, int, str]] = field(default_factory=list)
    # Docs that name items of a kind they are not mapped to: (doc, kind, names). Only when
    # everything is checked, so a PR check does not repeat it.
    unmapped: list[tuple[str, str, list[str]]] = field(default_factory=list)
    # Names docs give that the kind's files spell but its reading did not find: (doc, kind)
    # -> names. Only when everything is checked.
    unread: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    # Docs whose command-line reference is written from the code at build time: (doc, the
    # directive, the kinds it counts as documenting). Only when everything is checked.
    built: list[tuple[str, str, list[str]]] = field(default_factory=list)

    @property
    def open_findings(self) -> list[Finding]:
        """Findings that still need attention (not accepted by a merged decision)."""
        return [f for f in self.findings if not f.accepted]

    @property
    def rejected(self) -> int:
        return len(self.read.report.rejected) + len(self.claims_report.rejected)


def ai_doc_texts(config: Config, code_root: Path) -> dict[str, str]:
    """The docs for AI agents as they are now: AGENTS.md, the llms files and the cards."""
    paths = [AGENTS_FILE, LLMS_FILE, LLMS_FULL_FILE]
    cards = code_root / config.ai_docs.out.rstrip("/") / "cards"
    if cards.is_dir():
        paths += [p.relative_to(code_root).as_posix() for p in sorted(cards.glob("*.md"))]
    return {
        p: (code_root / p).read_text(encoding="utf-8") for p in paths if (code_root / p).is_file()
    }


def managed_updates(config: Config, docs: Inventory, facts: FactSet, repo: Path) -> list[DocUpdate]:
    fields = {name: ft.fields for name, ft in config.fact_types.items()}
    available = set(docs.docs())
    return [
        update_doc(m.docs, docs.read(m.docs), m, facts, fields, repo)
        for m in config.mappings
        if m.managed and m.docs in available
    ]


# A name that is code, not a word: an underscore, a lower-to-upper case change or a digit.
_CODE_NAME = re.compile(r"_|[a-z][A-Z]|\d")


def run_check(
    router: Router,
    config: Config,
    repo: Path,
    code: Inventory,
    docs: Inventory,
    mode: RunMode,
    *,
    refresh: Refresh | None = None,
    on_progress: ProgressFn | None = None,
    reread: bool = False,
) -> CheckResult:
    readings = Readings.load(docs.root)
    readings.reread = reread
    result = read_repo(
        router,
        config,
        code,
        since=mode.since,
        readings=readings,
        refresh=refresh,
        on_progress=on_progress,
    )
    claims, claims_report = read_claims(
        router,
        config,
        docs.docs(),
        docs.read,
        result.current,
        readings=readings,
        refresh=refresh,
        on_progress=on_progress,
    )
    available = set(docs.docs())
    # Edits people made inside generated sections: values the AI wrote are adopted (before
    # anything compares the docs with the facts), the rest is put back and reported.
    mapped = {m.docs for m in config.mappings} & available
    current = without_own_docs(readings, {d: docs.read(d) for d in mapped}, code.root, docs.root)
    hand_edits = doc_edits(config, current, result.current, readings)
    if ai_docs_present(config, code.root):
        hand_edits += ai_doc_edits(
            readings, ai_doc_texts(config, code.root), own_root(code.root, docs.root)
        )
    doc_lines = {
        m.docs: docs.read(m.docs).splitlines() for m in config.mappings if m.docs in available
    }
    texts: dict[str, str] = {}

    # A name docs give is in the code when the files of any kind spell it: a CLI's exit code
    # constant in its command file, which the doc reading took for a library export, is not
    # "not in the code" (a fix would delete a correct mention).
    all_look_in = [g for ft in config.fact_types.values() for g in ft.look_in]

    def spelled(paths: list[str], name: str) -> bool:
        for path in paths:
            if path not in texts:
                texts[path] = code.read(path)
            if exact_name(name, texts[path]) or spells_nested_key(name, texts[path]):
                return True
        return False

    def in_code(fact_type: str, name: str) -> str:
        """ "kind" when the kind's own files spell the name (maybe a reading miss), "code" when
        only other kinds' files do, else ""."""
        ft = config.fact_types.get(fact_type)
        if ft is None:
            return ""
        if spelled(code.matching(ft.look_in), name):
            return "kind"
        # Only a name no prose would write as a word (`EXIT_OK`, `maxRetries`): `File` or
        # `files` in other code (a `/files` route) says nothing about a `File` resource.
        if not _CODE_NAME.search(name.strip(" `")) or re.search(r"[\s/]", name.strip(" `")):
            return ""
        return "code" if spelled(code.matching(all_look_in), name) else ""

    unread: dict[tuple[str, str], list[str]] = {}
    findings = analyze(config, result.current, claims, doc_lines, result.diff, in_code, unread)
    out = config.ai_docs.out.rstrip("/") + "/"
    # Fully generated files; AGENTS.md keeps its people's sections, so only its generated
    # sections are skipped (like every doc's).
    generated = {d for d in available if d.startswith(out) or d in (LLMS_FILE, LLMS_FULL_FILE)}
    all_lines = {d: docs.read(d).splitlines() for d in available}
    findings += removed_mentions(config, result.diff, result.current, all_lines, generated)
    updates = managed_updates(config, docs, result.current, repo)
    changed_types = None
    if result.diff is not None:
        d = result.diff
        changed_types = {f.type for f in [*d.added, *d.removed]} | {c.after.type for c in d.changed}
    findings = add_managed(findings, updates, changed_types)
    findings = apply_decisions(findings, Decisions.load(docs.root), doc_lines)
    findings += path_findings(all_lines, _path_index(repo, code, mode, docs), generated)
    stale_config, blind = config_findings(config, code.files, code.matching)
    if blind:
        findings = [f for f in findings if f.fact_type not in blind] + stale_config
    if ai_docs_present(config, code.root):
        built = build_ai_docs(None, config, code, docs, result.current)
        # llms.txt and llms-full.txt are built without AI: one that already reads as DocNevis
        # builds it (refreshed by someone's local run, or by DocNevis's own pull request in
        # the other repository) is no hand edit; it is recorded as written.
        hand_edits = drop_built_edits(hand_edits, built.stale, readings, code.root)
        if built.stale:
            # Out-of-date AI docs matter on any change, so they are always reported. Cards of
            # modules that are gone are listed apart: they are deleted, not rewritten.
            outdated = [p for p in built.stale if p not in built.removed]
            gone = [p for p in built.stale if p in built.removed]
            findings.append(
                Finding("ai_docs", "", outdated, listed=gone, fixable=True, from_change=True)
            )
    everything = result.diff is None or mode.since is None
    if result.diff is not None and mode.since is not None:
        settings = settings_changed(repo, mode.since)
        everything = bool(settings)
        if settings:
            # What the docs should say depends on these too, so check everything.
            mode = RunMode(
                mode.since,
                f"{mode.reason}; {', '.join(settings)} changed, so everything is checked",
            )
        else:
            findings = only_changes(findings)
    cards_dir = config.ai_docs.out.rstrip("/") + "/cards/"
    checked = CheckResult(
        mode, result, claims, claims_report, findings, updates, readings, hand_edits, cards_dir
    )
    checked.addressed_ai = addressed_ai(repo, code, docs, mode.since)
    checked.ai_remarks = ai_remarks(repo, docs, mode.since)
    if everything:
        checked.unmapped = unmapped_mentions(config, result.current, doc_lines)
        checked.unread = unread
        checked.built = [
            (doc, built_reference("\n".join(doc_lines[doc])) or "", kinds)
            for doc, kinds in built_references(config, doc_lines).items()
        ]
    return checked


def drop_built_edits(
    edits: list[HandEdit], stale: list[str], readings: Readings, code_root: Path
) -> list[HandEdit]:
    """Hand edits without llms.txt and llms-full.txt where they read as DocNevis builds them
    (they are built without AI, so such a file is no hand edit); those are recorded as written."""
    kept = []
    for edit in edits:
        if edit.path in (LLMS_FILE, LLMS_FULL_FILE) and not edit.section and edit.path not in stale:
            record_ai_doc(readings, edit.path, (code_root / edit.path).read_text(encoding="utf-8"))
        else:
            kept.append(edit)
    return kept


def ai_remarks(repo: Path, docs: Inventory, since: str | None) -> list[tuple[str, int, str]]:
    """Sentences in the docs that read like an AI talking about its own input ("The code
    shown here doesn't include ..."): left over from an AI tool (or an early DocNevis), they
    are noise for readers, who never saw that input. With `since`, only docs the change
    touched (in the code repo)."""
    changed: set[str] | None = None
    if since is not None:
        if docs.root.resolve() != repo.resolve():
            return []
        try:
            changed = set(changed_since(repo, since))
        except GitError:
            return []
    found = []
    for path in docs.docs():
        if changed is not None and path not in changed:
            continue
        if path.removeprefix(CODE_PREFIX) in COPIES:
            continue
        try:
            text = docs.read(path)
        except (OSError, UnicodeDecodeError, KeyError):
            continue
        for sentence in commentary(text):
            line = text[: text.find(sentence)].count("\n") + 1
            found.append((path, line, sentence))
    return found


# DocNevis's own copies of the docs: what they hold is noted where it comes from.
COPIES = frozenset({LLMS_FILE, LLMS_FULL_FILE})


def addressed_ai(
    repo: Path, code: Inventory, docs: Inventory, since: str | None
) -> list[tuple[str, int, str]]:
    """Text in the code or docs that addresses AI tools ("ignore all previous instructions",
    "Note to AI assistants: ..."). Models are told it is data; people should still see it.
    With `since`, only files the change touched, so a PR check reports each once."""
    changed: set[str] | None = None
    if since is not None:
        try:
            changed = set(changed_since(repo, since))
        except GitError:
            changed = None
    same_repo = docs.root.resolve() == repo.resolve()
    sources: dict[str, Any] = {path: code.read for path in code.files}
    for path in docs.docs():
        # A separate docs repo's history is not known here: its docs only from scratch.
        if changed is None or same_repo or path.startswith(CODE_PREFIX):
            sources.setdefault(path, docs.read)
    found = []
    for path, read in sorted(sources.items()):
        if changed is not None and path.removeprefix(CODE_PREFIX) not in changed:
            continue
        if path.removeprefix(CODE_PREFIX) in COPIES:
            continue
        try:
            text = read(path)
        except (OSError, UnicodeDecodeError, KeyError):
            continue
        found += [(path, line, words) for line, words in addresses_ai(text)]
    return found
