"""Turn findings into a Markdown report (for people and PR checks) and JSON (for tools)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict

from docnevis.impact import UNMAPPED, Finding
from docnevis.words import joined, plural

TITLES = {
    "incomplete": "Incomplete list",
    "unknown": "Not in the code",
    "changed": "Changed in the code",
    "undocumented": "Not documented",
    "managed": "Generated section out of date",
    "missing_section": "Section missing",
    "ai_docs": "AI docs out of date",
    "config": "Config out of date",
    "missing_path": "Path not found",
}


def _and(words: list[str]) -> str:
    quoted = [f'"{w}"' for w in words]
    return ", ".join(quoted[:-1]) + " and " + quoted[-1] if len(quoted) > 1 else "".join(quoted)


def _names(names: list[str], new: list[str]) -> str:
    shown = [f"`{n}`" + (" (new)" if n in new else "") for n in names]
    return ", ".join(shown[:-1]) + " and " + shown[-1] if len(shown) > 1 else "".join(shown)


def describe(f: Finding) -> str:
    """One sentence explaining a finding."""
    t = f"`{f.fact_type}`"
    if f.kind == "incomplete":
        where = {"table": "table", "list": "list", "code": "code block"}.get(f.block or "", "text")
        hint = (
            ""
            if f.block in ("table", "list", "code")
            else " (in running text, so maybe on purpose)"
        )
        if f.sections:
            return (
                f"These lists (under {_and(f.sections)}) name {len(f.listed)} {t} items "
                f"together, but not {_names(f.names, f.new)}."
            )
        if f.group:
            field, _, value = f.group.partition(": ")
            return (
                f"This {where} names {len(f.listed)} {t} items with `{field}: {value}`, "
                f"but not {_names(f.names, f.new)}, which "
                f"{'has' if len(f.names) == 1 else 'have'} it too{hint}."
            )
        return (
            f"This {where} names {len(f.listed)} {t} items, but not {_names(f.names, f.new)}{hint}."
        )
    if f.kind == "unknown":
        text = f"Mentions {_names(f.names, [])} as a {t}, but the code has no such {t}."
        return text + (f" It was renamed to `{f.renamed_to}`." if f.renamed_to else "")
    if f.kind == "missing_section":
        return (
            f"{len(f.listed)} other {t} items have their own section here, but "
            f"{_names(f.names, f.new)} does not."
        )
    if f.kind == "missing_path":
        if f.fixable:
            return (
                f"Points to {_names(f.names, [])}, which moved to `{f.detail}`. Fixed by "
                "`docnevis run --mode write`."
            )
        hint = f" (maybe `{f.detail}`?)" if f.detail else ""
        return f"Points to {_names(f.names, [])}, which is not in the repository{hint}."
    if f.kind == "config":
        hint = f" ({f.detail})" if f.detail else ""
        return (
            f"{t} looks in {_names(f.names, [])}, which match no file now{hint}. Update its "
            f"`look_in` in `.docnevis.yml`, then run `docnevis recipes learn --type "
            f"{f.fact_type}`."
        )
    if f.kind == "ai_docs":
        parts = []
        if f.names:
            parts.append(f"{_names(f.names, [])} no longer match the code.")
        if f.listed:
            gone = (
                "its module is gone, so the card is deleted"
                if len(f.listed) == 1
                else "their modules are gone, so the cards are deleted"
            )
            parts.append(f"{_names(f.listed, [])}: {gone}.")
        return " ".join(
            [*parts, "Fixed by `docnevis ai-docs --write` or `docnevis run --mode write`."]
        )
    if f.kind == "managed":
        return f"The generated section `{f.names[0]}` no longer matches the code or settings."
    if f.kind == "changed":
        return f"Mentions {_names(f.names, [])}, which changed in the code ({f.detail})."
    if f.detail == UNMAPPED:
        return f"No doc covers {t} items yet: {_names(f.names, f.new)}."
    return f"None of the docs checked for {t} items mentions {_names(f.names, f.new)}."


def _accepted(findings: list[Finding]) -> list[str]:
    if not findings:
        return []
    out = ["", "### Accepted as is", ""]
    for f in sorted(findings, key=lambda f: (f.doc or "", f.first)):
        out.append(f"- `{f.where}`: {describe(f)} Reviewed: {f.accepted}")
    return out


def _notes(notes: list[str]) -> list[str]:
    return ["", "### Notes", "", *(f"- {n}" for n in notes)] if notes else []


_SHA = re.compile(r"\b([0-9a-f]{12})[0-9a-f]{28}\b")


def shorten_commits(mode: str) -> str:
    """The run mode, with commit ids shortened (40 characters say no more than 12)."""
    return _SHA.sub(r"\1", mode)


def _docs(findings: list[Finding]) -> str:
    docs = sorted({f.doc for f in findings if f.doc})
    shown = ", ".join(f"`{d}`" for d in docs[:3])
    return shown + (f" and {len(docs) - 3} more" if len(docs) > 3 else "")


def _added_by_rebuild(findings: list[Finding]) -> set[tuple[str, str]]:
    """Items a generated section adds when it is rebuilt: (kind, name)."""
    return {
        (f.fact_type, n) for f in findings if f.fixable and f.kind == "incomplete" for n in f.names
    }


def _added_by_ai(findings: list[Finding]) -> set[tuple[str, str]]:
    """Items an AI fix adds to a list or table of the text (not to prose, where leaving them
    out may be on purpose): (kind, name)."""
    return {
        (f.fact_type, n)
        for f in findings
        if f.kind == "incomplete" and not f.fixable and f.block not in (None, "prose")
        for n in f.names
    }


def _summary(findings: list[Finding], commands: bool = True) -> list[str]:
    """What needs doing, grouped by who does it, and the commands that do it."""
    added = _added_by_rebuild(findings)
    by_ai_added = _added_by_ai(findings)

    def _ai_documents(f: Finding) -> bool:
        # An item no doc names yet that an AI fix adds to a list is documented by that fix.
        return f.kind == "undocumented" and all(
            (f.fact_type, n) in added or (f.fact_type, n) in by_ai_added for n in f.names
        )

    def _rebuilt(f: Finding) -> bool:
        # Fixed from the code without AI: generated sections, the AI docs, moved paths, and
        # items that a rebuilt generated section will list (they are documented by it).
        if f.kind == "undocumented":
            return all((f.fact_type, n) in added for n in f.names)
        return f.kind in ("managed", "ai_docs") or f.fixable

    rebuilt = [f for f in findings if _rebuilt(f)]
    sections = [f for f in rebuilt if f.kind == "managed"]
    ai_docs = [f for f in rebuilt if f.kind == "ai_docs"]
    paths = [f for f in rebuilt if f.kind == "missing_path"]
    by_ai = [
        f
        for f in findings
        if not _rebuilt(f)
        and not f.person
        and f.kind in ("incomplete", "unknown", "changed", "missing_section")
    ]
    documented_by_ai = [f for f in findings if not _rebuilt(f) and _ai_documents(f)]
    person = [
        f for f in findings if not _rebuilt(f) and f not in by_ai and f not in documented_by_ai
    ]
    out = []
    parts = []
    if sections:
        names = sorted({n for _, n in added})
        adds = ", ".join(f"`{n}`" for n in names[:5])
        if len(names) > 5:
            adds += f" and {len(names) - 5} more"
        part = f"{plural(len(sections), 'generated section')} in {_docs(sections)}"
        parts.append(part + (f" (adding {adds})" if adds else ""))
    if ai_docs:
        files = sum(len(f.names) + len(f.listed) for f in ai_docs)
        parts.append(f"the docs for AI agents ({plural(files, 'file')})")
    if paths:
        parts.append(plural(len(paths), "moved path"))
    if parts:
        out.append(f"- **Rebuilt from the code, no AI needed:** {'; '.join(parts)}.")
    if by_ai:
        new = sum(f.kind == "missing_section" for f in by_ai)
        text = len(by_ai) - new
        what = []
        if text:
            places = [f for f in by_ai if f.kind != "missing_section"]
            place = f"{plural(text, 'place')} in the text of {_docs(places)}"
            names = sorted({n for f in documented_by_ai for n in f.names})
            if names:
                shown = ", ".join(f"`{n}`" for n in names[:5])
                shown += f" and {len(names) - 5} more" if len(names) > 5 else ""
                place += f", documenting {shown}"
            what.append(place)
        if new:
            what.append(plural(new, "new section"))
        out.append(f"- **AI can fix, for you to review:** {'; '.join(what)}.")
    if person:
        out.append(f"- **Needs a person:** {plural(len(person), 'finding')}, listed below.")
    if not commands:
        return out
    if rebuilt or by_ai:
        out += ["", "To make these changes, run `docnevis run --mode write` and review the diff."]
    if any(f.kind == "undocumented" and f.detail == UNMAPPED for f in person):
        out += [
            "",
            "To write pages for kinds of items no doc covers yet: `docnevis generate --write`.",
        ]
    return out


def _details(findings: list[Finding]) -> list[str]:
    out: list[str] = []
    docs = sorted({f.doc for f in findings if f.doc})
    for doc in docs:
        out += ["", f"### `{doc}`", ""]
        for f in sorted((f for f in findings if f.doc == doc), key=lambda f: f.first):
            lines = f"line {f.first}" if f.first == f.last else f"lines {f.first}-{f.last}"
            person = f" The AI left it for a person: {f.person}" if f.person else ""
            out.append(f"- **{TITLES[f.kind]}** ({lines}): {describe(f)}{person}")
    ai_docs = [f for f in findings if f.kind == "ai_docs"]
    if ai_docs:
        out += ["", "### Docs for AI agents", ""]
        out += [f"- {describe(f)}" for f in ai_docs]
    config = [f for f in findings if f.kind == "config"]
    if config:
        out += ["", "### Settings", ""]
        out += [f"- {describe(f)}" for f in config]
    undocumented = [f for f in findings if f.doc is None and f.kind not in ("ai_docs", "config")]
    if undocumented:
        out += ["", "### Not documented anywhere", ""]
        out += [f"- {describe(f)}" for f in undocumented]
    return out


def _folded(summary: str, lines: list[str]) -> list[str]:
    """Lines inside a folded block (GitHub shows the summary; a click shows the rest)."""
    return ["", "<details>", f"<summary>{summary}</summary>", *lines, "", "</details>"]


def to_markdown(
    findings: list[Finding],
    *,
    title: str,
    mode: str,
    notes: list[str] | None = None,
    commands: bool = True,
) -> str:
    """The report: what needs doing first, with the commands that do it (unless `commands`
    is false: a docs PR has already run them); every finding in a folded list below (pull
    request comments stay short)."""
    out = [f"## {title}", ""]
    accepted = [f for f in findings if f.accepted]
    findings = [f for f in findings if not f.accepted]
    checked = f"Checked: {shorten_commits(mode)}."
    if not findings:
        out += [checked, "", "No outdated docs found."]
        out += _accepted(accepted) + _notes(notes or [])
        return "\n".join(out) + "\n"
    docs = sorted({f.doc for f in findings if f.doc})
    where = f" in {joined([f'`{d}`' for d in docs], limit=3)}" if docs else ""
    out.append(f"**{plural(len(findings), 'finding')}{where}.** {checked}")
    out += ["", *_summary(findings, commands)]
    out += _folded(f"All {plural(len(findings), 'finding')}, by doc", _details(findings))
    if accepted:
        out += _folded(f"{len(accepted)} accepted as is (reviewed)", _accepted(accepted)[1:])
    out += _notes(notes or [])
    return "\n".join(out) + "\n"


def to_json(findings: list[Finding], *, mode: str, stopped: str | None = None) -> str:
    data: dict[str, object] = {"mode": mode, "findings": [asdict(f) for f in findings]}
    if stopped:
        data["stopped"] = stopped
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


# What to do after a run stopped at the cost or token limit.
STOPPED_HELP = (
    "The answers received so far are saved, so running again continues from where this run "
    "stopped and pays only for the rest. To finish in one run, raise "
    "`llm.budget.max_usd_per_run` (or `max_tokens_per_run`) in `.docnevis.yml`."
)


def stopped_markdown(reason: str, *, title: str, mode: str) -> str:
    """The report of a run that stopped at its limit while reading: no findings, since a
    partial reading would make items look removed."""
    return (
        f"## {title}\n\nChecked: {mode}.\n\n"
        f"**Stopped at the run's limit before the docs were fully checked** ({reason}). "
        f"No findings are reported from a partial reading.\n\n{STOPPED_HELP}\n"
    )
