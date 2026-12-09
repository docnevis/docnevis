"""All doc changes for one run: AI text edits, new sections, rebuilt generated sections, and
remembered decisions, combined into one set of files.

Order matters. AI edits come first because findings point at line numbers of the original
docs; new sections are inserted next; generated sections are rebuilt last, from the markers,
which works on any version of the text.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from docnevis.config import Config
from docnevis.docformat import heading_title
from docnevis.docpaths import fix_paths
from docnevis.impact import Finding
from docnevis.llm.router import Router
from docnevis.managed import DocUpdate, RegionChange, update_doc
from docnevis.read.code import TextSource
from docnevis.read.evidence import exact_name, has_whole_name, names_item
from docnevis.read.facts import Evidence, FactSet, normalize_name, swap_name
from docnevis.report import describe
from docnevis.words import plural
from docnevis.write.decisions import DECISIONS_FILE, Decision, Decisions
from docnevis.write.prose import ProseResult, fix_prose, partial_edits, record_partial_edits
from docnevis.write.sections import SectionsResult, add_sections


@dataclass
class Changes:
    # Path in the docs repo -> new content, only for files that change.
    files: dict[str, str] = field(default_factory=dict)
    prose: ProseResult = field(default_factory=ProseResult)
    sections: SectionsResult = field(default_factory=SectionsResult)
    updates: list[DocUpdate] = field(default_factory=list)
    decisions: Decisions = field(default_factory=Decisions)
    # Decisions that can never apply again (their text or item is gone), removed by this run.
    dropped_decisions: list[Decision] = field(default_factory=list)
    # Path mentions replaced because git saw the files move.
    paths: list[Finding] = field(default_factory=list)
    # Mentions of renamed items written with their new names, without AI.
    renames: list[Finding] = field(default_factory=list)
    # Open findings this run does not resolve (they still need a person).
    unresolved: list[Finding] = field(default_factory=list)
    # The findings the run started from (to name what a rebuilt section removes).
    findings: list[Finding] = field(default_factory=list)

    @property
    def doc_changes(self) -> list[str]:
        return sorted(p for p in self.files if p != str(DECISIONS_FILE))


def plan_changes(
    router: Router,
    config: Config,
    findings: list[Finding],
    docs_root: Path,
    doc_text: TextSource,
    doc_files: list[str],
    facts: FactSet,
    code_text: TextSource,
    repo_root: Path,
    *,
    ai: bool = True,
    sections: bool = True,
    managed: bool = True,
    project: set[str] | None = None,
    code_files: Sequence[str] = (),
) -> Changes:
    available = set(doc_files)
    mapped = {m.docs for m in config.mappings} & available
    names = mapped | {f.doc for f in findings if f.doc in available}
    original = {d: doc_text(d) for d in sorted(n for n in names if n)}
    changes = Changes(findings=findings)
    # Moved paths first: swapping a path keeps every line where it is, so the line numbers
    # the other fixes rely on stay right.
    moved = [f for f in findings if f.kind == "missing_path" and f.fixable and f.doc in original]
    decisions = Decisions.load(docs_root)
    before = decisions.to_json()
    earlier = list(decisions.items)  # the decisions merged before this run
    for doc in sorted({f.doc for f in moved if f.doc}):
        fixed = fix_paths(original[doc], [f for f in moved if f.doc == doc])
        if fixed != original[doc]:
            changes.paths += [f for f in moved if f.doc == doc]
            # A reviewed block whose only change is the new path keeps its decision.
            decisions.follow(doc, original[doc], fixed)
            original[doc] = fixed
    # Renamed items next, the same way: the old name written as the new one where the text
    # spells it exactly (`-n/--limit` becomes `-n/--max`); other mentions go to AI below.
    for f in findings:
        if f.kind != "unknown" or not f.renamed_to or f.fixable or f.accepted:
            continue
        if f.doc not in original:
            continue
        at = [f.first, *f.also]
        fixed = rename_on_lines(original[f.doc], at, f.names[0], f.renamed_to)
        if fixed != original[f.doc]:
            decisions.follow(f.doc, original[f.doc], fixed)
            original[f.doc] = fixed
            lines = fixed.split("\n")
            # Handled when no line still names it some other way ("limit" for `--limit`);
            # otherwise the AI fixes the rest of the block below.
            if not any(1 <= n <= len(lines) and names_item(f.names[0], lines[n - 1]) for n in at):
                changes.renames.append(f)
    unchanged = {d: doc_text(d) for d in original}
    done = {id(f) for f in changes.renames}
    findings_left = [f for f in findings if id(f) not in done]

    if ai:
        changes.prose = fix_prose(
            router,
            config,
            findings_left,
            original,
            facts,
            describe,
            code_text=code_text,
            code_files=code_files,
        )
        texts = changes.prose.texts
        for doc, fixed in texts.items():
            if doc in original and fixed != original[doc]:
                # Decisions about other kinds on the blocks the AI fixed stay theirs.
                edited = {e.finding.fact_type for e in changes.prose.applied() if e.doc == doc}
                decisions.follow(doc, original[doc], fixed, other_than=edited)
        changes.sections = (
            add_sections(router, config, findings_left, texts, facts, code_text, project=project)
            if sections
            else SectionsResult(texts=dict(texts))
        )
    else:
        changes.sections = SectionsResult(texts=dict(original))
    texts = dict(changes.sections.texts)

    if managed:
        fields = {name: ft.fields for name, ft in config.fact_types.items()}
        for mapping in config.mappings:
            if mapping.managed and mapping.docs in texts:
                # Custom templates live in the code repo, next to .docnevis.yml.
                update = update_doc(
                    mapping.docs, texts[mapping.docs], mapping, facts, fields, repo_root
                )
                changes.updates.append(update)
                texts[mapping.docs] = update.new

    for edit in changes.prose.edits:
        if edit.status == "no_change":
            decisions.add(edit.finding, original[edit.doc].splitlines(), edit.reason, edit.by)
        elif edit.person:
            # Remembered per finding (each of its own lines), so the next check finds it.
            for part in edit.parts or [edit.finding]:
                lines = original[edit.doc].splitlines()
                decisions.add(part, lines, edit.reason, edit.by, open=True)
    record_partial_edits(changes.prose, decisions)
    for section in changes.sections.sections:
        if section.status == "no_section":
            decisions.add_for_name(
                "missing_section", section.fact.type, section.fact.name, section.reason, section.by
            )
    dropped = decisions.prune(texts, available, facts)
    # Only decisions merged before count as "old decisions removed". One this run made and its
    # own edits then voided (the text it was about changed) is no decision at all: its finding
    # goes back to a person instead of being listed as reviewed.
    changes.dropped_decisions = [d for d in dropped if d in earlier]
    for d in dropped:
        if d not in earlier:
            for edit in changes.prose.edits:
                f = edit.finding
                if (
                    edit.status == "no_change"
                    and (f.doc, f.kind, f.fact_type) == (d.doc, d.kind, d.fact_type)
                    and tuple(sorted(normalize_name(n) for n in f.names)) == d.names
                ):
                    edit.status = "rejected"
                    edit.note = "its text was changed by another fix in this run"
    changes.decisions = decisions
    changes.files = {d: t for d, t in texts.items() if t != unchanged.get(d, original.get(d))}
    if decisions.to_json() != before:
        changes.files[str(DECISIONS_FILE)] = decisions.to_json()
    changes.unresolved = _unresolved(findings_left, changes, texts)
    return changes


def rename_on_lines(text: str, lines_at: list[int], old: str, new: str) -> str:
    """The text with `old` written as `new` on the given lines (1-based), wherever it is
    spelled exactly there; lines stay where they are."""
    lines = text.split("\n")
    for n in lines_at:
        if 1 <= n <= len(lines) and exact_name(old, lines[n - 1]):
            lines[n - 1] = swap_name(lines[n - 1], old, new)
    return "\n".join(lines)


def _unresolved(findings: list[Finding], changes: Changes, texts: dict[str, str]) -> list[Finding]:
    handled = {
        id(f)
        for e in changes.prose.edits
        if e.status in ("applied", "no_change")
        for f in (e.finding, *e.parts)
    }
    done_names = {
        (s.fact.type, s.fact.name)
        for s in changes.sections.sections
        if s.status in ("added", "no_section")
    }
    left = []
    for f in findings:
        if f.accepted or id(f) in handled or f.fixable:
            continue
        if f.kind == "missing_section" and all((f.fact_type, n) in done_names for n in f.names):
            continue
        if f.kind == "incomplete" and f.doc in texts:
            # Another fix of this run may have written the missing names into the same block
            # (fd: renaming `--ignore-contain` in the `fd -h` block adds `--ignore-containing`).
            lines = texts[f.doc].split("\n")
            block = "\n".join(lines[max(0, f.first - 4) : f.last + 3])
            names = [n for n in f.names if not has_whole_name(n, block)]
            if not names:
                continue
            if names != f.names:
                f = replace(f, names=names, new=[n for n in f.new if n in names])
        if f.kind == "undocumented":
            # Names a rebuilt section, a new section or an AI fix of this run now mentions
            # are documented (fd's `--count`, added to the README's `fd -h` block).
            names = [n for n in f.names if not any(has_whole_name(n, t) for t in texts.values())]
            if not names:
                continue
            if names != f.names:
                f = replace(f, names=names, new=[n for n in f.new if n in names])
        left.append(f)
    return left


# A link to a line of the code at the commit the docs were synced to (None: no link).
SourceLink = Callable[[str, int], str | None]


def _source(c: Evidence, link: SourceLink | None) -> str:
    text = f"`{c.file}:{c.line}`"
    url = link(c.file, c.line) if link is not None else None
    return f"[{text}]({url})" if url else text


def _names(names: list[str]) -> str:
    return ", ".join(f"`{n}`" for n in names)


def _region_lines(changes: Changes, update: DocUpdate, region: str) -> str:
    """What one rebuilt generated section changes, item by item."""
    change = update.region_changes.get(region, RegionChange())
    added = list(change.added)
    # Items the section names that no longer exist: from the check's findings inside it.
    span = next(
        (
            (f.first, f.last)
            for f in changes.findings
            if f.kind == "managed" and f.doc == update.doc and f.names == [region]
        ),
        None,
    )
    gone = [
        f
        for f in changes.findings
        if span is not None
        and f.kind == "unknown"
        and f.doc == update.doc
        and span[0] <= f.first <= span[1]
    ]
    parts = []
    renamed = [f for f in gone if f.renamed_to and f.renamed_to in added]
    for f in renamed:
        added.remove(f.renamed_to)
        parts.append(f"renames `{f.names[0]}` to `{f.renamed_to}`")
    if added:
        parts.insert(0, f"adds {_names(added)}")
    if change.changed:
        parts.append(f"updates {_names(change.changed)}")
    removed = [n for f in gone if f not in renamed for n in f.names]
    if removed:
        parts.append(f"removes {_names(removed)}")
    elif change.removed > len(renamed):
        parts.append(
            f"removes {plural(change.removed - len(renamed), 'row')} of items that no longer exist"
        )
    return "; ".join(parts) or "layout only, no item changed"


def _edit_diff(diff: str, limit: int = 12) -> list[str]:
    """An edit as a small diff block inside a list item."""
    lines = [
        line.rstrip("\n") for line in diff.splitlines() if not line.startswith(("---", "+++", "@@"))
    ]
    if not lines:
        return []
    more = len(lines) - limit
    lines = lines[:limit] + (
        [f"... {plural(more, 'more line')}, see the files changed"] if more > 0 else []
    )
    return ["", "  ```diff", *(f"  {line}" for line in lines), "  ```"]


def glance_markdown(
    changes: Changes, ai_updated: list[str], ai_removed: list[str], *, stopped: bool = False
) -> str:
    """The start of a docs PR description: what kind of change each part is, so a reviewer
    knows what to read closely (AI text) and what comes straight from the code."""
    out: list[str] = []
    rebuilt = [(u, r) for u in changes.updates for r in u.changed]
    fixed = []
    if rebuilt:
        names = sorted(
            {n for u, r in rebuilt for n in u.region_changes.get(r, RegionChange()).added}
        )
        adds = f" (adding {_names(names[:5])}{' and more' if len(names) > 5 else ''})"
        fixed.append(f"{plural(len(rebuilt), 'generated section')}{adds if names else ''}")
    if changes.paths:
        fixed.append(plural(len(changes.paths), "moved path"))
    if changes.renames:
        fixed.append(plural(len(changes.renames), "renamed item"))
    if fixed:
        out.append(f"- **From the code, no AI:** {', '.join(fixed)}.")
    applied, added = changes.prose.applied(), changes.sections.added()
    by_ai = []
    if applied:
        by_ai.append(f"{plural(len(applied), 'place')} in the text")
    if added:
        by_ai.append(plural(len(added), "new section"))
    if by_ai:
        out.append(
            f"- **Written by AI, read these:** {' and '.join(by_ai)}. Each was checked against "
            "the code; the sources are linked below."
        )
    reviewed = [e for e in changes.prose.edits if e.status == "no_change"] + [
        s for s in changes.sections.sections if s.status == "no_section"
    ]
    partial = partial_edits(changes.prose)
    if reviewed or partial:
        what = [plural(len(reviewed), '"no change needed" answer')] if reviewed else []
        if partial:
            verb = "leaves" if len(partial) == 1 else "leave"
            what.append(f"{plural(len(partial), 'list')} that {verb} items out on purpose")
        out.append(
            f"- **Decisions:** {' and '.join(what)}; merging records them, so they are not "
            "asked again."
        )
    ai = []
    if ai_updated:
        ai.append(f"{plural(len(ai_updated), 'file')} updated")
    if ai_removed:
        ai.append(f"{plural(len(ai_removed), 'old card')} removed")
    if ai:
        out.append(f"- **Docs for AI agents:** {', '.join(ai)}.")
    if not stopped:
        left = len(changes.unresolved)
        out.append(
            f"- **Still needs a person:** {plural(left, 'finding')}, listed below."
            if left
            else "- **Still needs a person:** nothing."
        )
    return "\n".join(out)


def summary_markdown(changes: Changes, link: SourceLink | None = None) -> str:
    """What a run changed, for the docs PR body. `link` turns a code line into a URL."""
    out: list[str] = []
    if changes.paths:
        out += ["### Paths updated (the files moved)", ""]
        out += [f"- `{f.where}`: `{f.names[0]}` is now `{f.detail}`" for f in changes.paths]
        out.append("")
    if changes.renames:
        out += ["### Renamed items updated", ""]
        out += [f"- `{f.where}`: `{f.names[0]}` is now `{f.renamed_to}`" for f in changes.renames]
        out.append("")
    rebuilt = [(u, r) for u in changes.updates for r in u.changed]
    if rebuilt:
        out += ["### Generated sections rebuilt from the code", ""]
        out += [f"- `{u.doc}`, `{r}`: {_region_lines(changes, u, r)}" for u, r in rebuilt]
        out.append("")
    applied = changes.prose.applied()
    if applied:
        out += ["### Text fixed by AI", ""]
        for e in applied:
            out.append(f"- `{e.finding.where}`: {describe(e.finding)}")
            if e.reason:
                out.append(f"  - Why: {e.reason}")
            if e.citations:
                out.append(f"  - Source: {', '.join(_source(c, link) for c in e.citations)}")
            out += _edit_diff(e.diff())
        out.append("")
    added = changes.sections.added()
    if added:
        out += ["### New sections written by AI", ""]
        for s in added:
            out.append(f'- `{s.doc}`: {heading_title(s.heading)} (after "{s.after}")')
            if s.citations:
                out.append(f"  - Source: {', '.join(_source(c, link) for c in s.citations)}")
        out.append("")
    reviewed = [e for e in changes.prose.edits if e.status == "no_change"] + [
        s for s in changes.sections.sections if s.status == "no_section"
    ]
    if reviewed:
        out += ['### Reviewed by AI as "no change needed"', ""]
        out.append("Merging this PR records these decisions in `.docnevis/decisions.json`.")
        out.append("")
        for item in reviewed:
            if hasattr(item, "finding"):
                out.append(f"- `{item.finding.where}`: {item.reason}")
            else:
                out.append(f"- {item.fact.type} `{item.fact.name}`: {item.reason}")
        out.append("")
    partial = partial_edits(changes.prose)
    if partial:
        out += ["### Left out on purpose", ""]
        out.append(
            "These lists were completed but leave some items out on purpose; merging records "
            "that in `.docnevis/decisions.json`."
        )
        out.append("")
        out += [f"- `{e.finding.where}`: {_names(left)}. {e.reason}" for e, left in partial]
        out.append("")
    if changes.dropped_decisions:
        out += ["### Old decisions removed", ""]
        out.append("Their text or item no longer exists, so they can never apply again.")
        out.append("")
        for d in changes.dropped_decisions:
            where = f"`{d.doc}`" if d.doc else f"{d.fact_type} `{', '.join(d.names)}`"
            out.append(f"- {where}: {d.reason}")
        out.append("")
    return "\n".join(out)
