"""Context cards: one short page per module for AI coding agents.

A card says what the module is for, its key files, what it exposes, how it works and what to
watch out for. It is written by AI from every file of the module (big modules are read in
parts and the notes merged), and every code-formatted name must be in that code. The card
stores a fingerprint of the module's files, so a card is only rewritten when its code changes.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from docnevis.aidocs.modules import ROOT, Module
from docnevis.init import split_to_fit
from docnevis.llm.base import estimate_tokens
from docnevis.llm.router import Router, ask
from docnevis.read.chunks import split_file
from docnevis.read.code import TextSource
from docnevis.read.evidence import exact_name, has_whole_name
from docnevis.read.facts import Fact, FactSet
from docnevis.write.edits import added_names, ask_edits
from docnevis.write.grounding import (
    commentary,
    fix_nested_quotes,
    ungrounded_names,
    without_commentary,
    without_names,
    words,
)

PROMPT_VERSION = "card-v1"
PROMPT_MARGIN_TOKENS = 4_000
_SOURCE = re.compile(r"^source:\s*([0-9a-f]+)\s*$", re.MULTILINE)
_MODULE = re.compile(r"^module:\s*(\S+?)/?\s*$", re.MULTILINE)
_PURPOSE = re.compile(r"^## Purpose\s*\n\s*\n(.+?)(?:\n\s*\n|\Z)", re.MULTILINE | re.DOTALL)

SYSTEM = """\
You write a context card: a short page that tells an AI coding agent what it needs to know
before changing one module of a codebase. You get every file of the module (or notes about
parts of it) and the facts DocNevis found in it.

Be concrete and brief. Only state what the code shows. Use code formatting only for names
that appear in the code shown.
- purpose: 1 to 2 sentences.
- key_files: the most important files of this module and their role (paths as given).
- public_surface: what other code uses from this module (functions, types, commands, routes).
- how_it_works: 2 to 5 sentences.
- gotchas: things that are easy to get wrong when changing this module (may be empty).
Stay under {max_tokens} tokens in total."""

NOTES_SYSTEM = """\
You read one part of a module's files and write notes for a context card that will be written
from all parts later: what these files do, what they expose, and anything easy to get wrong.
Only state what the code shows. Use code formatting only for names in the code shown."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "purpose": {"type": "string"},
        "key_files": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"file": {"type": "string"}, "role": {"type": "string"}},
                "required": ["file", "role"],
                "additionalProperties": False,
            },
        },
        "public_surface": {"type": "array", "items": {"type": "string"}},
        "how_it_works": {"type": "string"},
        "gotchas": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["purpose", "key_files", "public_surface", "how_it_works", "gotchas"],
    "additionalProperties": False,
}
NOTES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"notes": {"type": "string"}},
    "required": ["notes"],
    "additionalProperties": False,
}


def fingerprint(module: Module, text_of: TextSource) -> str:
    """Changes whenever a file of the module (or the card prompt) changes."""
    digest = hashlib.sha256(PROMPT_VERSION.encode())
    for path in module.files:
        digest.update(f"\0{path}\0".encode())
        digest.update(text_of(path).encode("utf-8", errors="replace"))
    return digest.hexdigest()[:16]


def card_path(out: str, module: Module) -> str:
    return f"{out.rstrip('/')}/cards/{module.slug}.md"


def card_source(text: str | None) -> str | None:
    m = _SOURCE.search(text or "")
    return m.group(1) if m else None


def card_module(text: str | None) -> str | None:
    """The folder a card was written for ("internal/note"), from its header."""
    m = _MODULE.search(text or "")
    return m.group(1) if m else None


def moved_card(module: Module, cards: dict[str, str]) -> str | None:
    """Of the cards whose modules are gone (path -> text), the one this module had before
    its folder was renamed: the card names at least half of the module's files at their old
    place (`tests/test_cli.py` for `test/test_cli.py`)."""
    if module.path == ROOT or not module.files:
        return None
    for path, text in sorted(cards.items()):
        old = card_module(text)
        if not old or old in (".", module.path):
            continue
        named = [
            f for f in module.files if f"{old}/{PurePosixPath(f).relative_to(module.path)}" in text
        ]
        if 2 * len(named) >= len(module.files):
            return path
    return None


def card_purpose(text: str) -> str:
    m = _PURPOSE.search(text)
    return " ".join(m.group(1).split()) if m else ""


@dataclass
class Card:
    module: Module
    path: str
    text: str | None  # None when no card could be written that passes the checks
    written: bool
    problems: list[str] = field(default_factory=list)


def _blocks(module: Module, text_of: TextSource) -> list[str]:
    return [f"### {p}\n````\n{text_of(p)}\n````" for p in module.files]


def _fitting_blocks(module: Module, text_of: TextSource, room: int) -> list[str]:
    """The module's files as blocks of at most `room` tokens: a file bigger than one request
    is cut into parts of whole lines, each labelled with its lines."""
    out = []
    for path in module.files:
        text = text_of(path)
        if estimate_tokens(text) + 50 <= room:
            out.append(f"### {path}\n````\n{text}\n````")
            continue
        for chunk in split_file(path, text, max(500, room - 50)):
            out.append(f"### {chunk.label}\n````\n{chunk.text}\n````")
    return out


def _module_facts(module: Module, facts: FactSet) -> list[Fact]:
    files = set(module.files)
    return [f for f in facts.facts.values() if any(e.file in files for e in f.evidence)]


def _facts_in(module: Module, facts: FactSet) -> list[dict[str, Any]]:
    return [{"type": f.type, "name": f.name} for f in _module_facts(module, facts)]


def _one_line(value: object) -> str:
    """A list item on one line. A line break inside one is almost always a format string's
    newline the model wrote out (`'klen vlen\n<key>'`), so it is written as \\n."""
    return str(value).strip().replace("\r\n", "\n").replace("\n", "\\n")


def render_card(module: Module, source: str, model: str, data: dict[str, Any]) -> str:
    files = set(module.files)
    lines = [
        "---",
        f"module: {module.title}",
        f"files: {len(module.files)}",
        f"source: {source}",
        f"generated_by: DocNevis ({model})",
        "---",
        "",
        f"# {module.title}",
        "",
        "## Purpose",
        "",
        str(data.get("purpose", "")).strip(),
        "",
    ]
    key = [k for k in data.get("key_files", []) if str(k.get("file", "")) in files]
    if key:
        lines += ["## Key files", ""]
        lines += [f"- `{k['file']}`: {_one_line(k.get('role', ''))}" for k in key]
        lines.append("")
    surface = [_one_line(s) for s in data.get("public_surface", []) if str(s).strip()]
    if surface:
        lines += ["## Public surface", "", *(f"- {s}" for s in surface), ""]
    how = str(data.get("how_it_works", "")).strip()
    if how:
        lines += ["## How it works", "", how, ""]
    gotchas = [_one_line(g) for g in data.get("gotchas", []) if str(g).strip()]
    if gotchas:
        lines += ["## Watch out for", "", *(f"- {g}" for g in gotchas), ""]
    return "\n".join(lines).rstrip("\n") + "\n"


KEEP_WORDING = (
    "Keep its wording where it is still correct. Change only what the code now shows "
    "differently and add what is new, so a reviewer sees just the real changes."
)


def _previous_body(previous: str | None) -> str:
    """The current card's text (none for a card made without AI: nothing to keep there)."""
    if not previous or "generated_by: DocNevis (without AI)" in previous:
        return ""
    return previous.split("---", 2)[-1].strip() if previous.startswith("---") else previous


def _keep_wording(previous: str | None) -> str:
    """The current card, to update rather than rewrite."""
    body = _previous_body(previous)
    if not body:
        return ""
    intro = "The current card, written for an earlier version of this code:"
    return f"\n\n{intro}\n\n{body}\n\n{KEEP_WORDING}"


def not_yet_named(previous: str | None, module_facts: list[Fact]) -> list[Fact]:
    """Items the current card covers in kind but not by name: of each kind of fact it names
    at least one of, the ones it leaves out (usually new ones). Told to keep its wording, the
    AI would otherwise leave such a card as it is."""
    body = _previous_body(previous)
    if not body:
        return []
    missing = []
    for kind in sorted({f.type for f in module_facts}):
        same = [f for f in module_facts if f.type == kind]
        named = [f for f in same if has_whole_name(f.name, body)]
        if named:
            missing += [f for f in same if f not in named]
    return missing


def change_hint(
    previous: str, removed: set[str] | None, renamed: dict[str, str] | None
) -> tuple[str, list[str]]:
    """What the code change did to items the current text names, for an update of that text:
    renamed items get their new name (so the text keeps what it says about them), removed ones
    are taken out ("No test covers count" after `count` was removed). Also the old names the
    new text must no longer contain."""
    moved = sorted((o, n) for o, n in (renamed or {}).items() if exact_name(o, previous))
    gone = sorted(n for n in (removed or set()) if exact_name(n, previous))
    hint = ""
    if moved:
        pairs = ", ".join(f"{o} -> {n}" for o, n in moved)
        hint += (
            f"\nThese were renamed in the code; write the new names and keep what the text "
            f"says about them: {pairs}."
        )
    if gone:
        hint += "\nThese no longer exist in the code; take them out: " + ", ".join(gone) + "."
    return hint, [o for o, _ in moved] + gone


def write_card(
    router: Router,
    module: Module,
    path: str,
    source: str,
    text_of: TextSource,
    facts: FactSet,
    max_tokens: int,
    project_words: set[str] | None = None,
    previous: str | None = None,
    removed: set[str] | None = None,
    moved_from: str | None = None,
    renamed: dict[str, str] | None = None,
) -> Card:
    budget = router.input_budget("cards") - PROMPT_MARGIN_TOKENS
    blocks = _blocks(module, text_of)
    facts_json = json.dumps(_facts_in(module, facts), indent=1)
    head = f"Module: {module.title}\nFiles: {', '.join(module.files)}\n\nFacts:\n{facts_json}\n\n"
    material = "\n\n".join(blocks)
    problems: list[str] = []
    if estimate_tokens(head + material) > budget:
        # Too big for one request: notes per part, then the card from all notes.
        body = _notes(router, module, text_of, head, budget, max_tokens, path, problems)
    else:
        body = "Code:\n\n" + material
    # Names from the module, its facts, and the project (file paths, build files).
    # What the module itself has (its files, their names, its facts), and the whole project.
    own = words(material) | words(facts_json) | words(" ".join(module.files))
    known = own | (project_words or set())
    required = not_yet_named(previous, _module_facts(module, facts))
    # Items the code change removed or renamed that the current card names.
    extra, gone = change_hint(_previous_body(previous), removed, renamed)
    if moved_from:
        extra += (
            f"\nThis module was the folder {moved_from}/ before and is {module.title} now; "
            "write its current paths."
        )
    if required:
        listed = ", ".join(f"{f.name} ({f.type})" for f in required)
        extra += (
            f"\nThe current card does not name these yet; add them where they belong: {listed}."
        )
    prompt = head + body + _keep_wording(previous) + extra
    system = SYSTEM.format(max_tokens=max_tokens)

    current = _previous_body(previous)
    # An update may keep a card that was already over its limit (it adds a line, say), but
    # not make it much longer: that is reported, not a reason to write it all again.
    allowed = max(max_tokens, estimate_tokens(current) + 100) if current else max_tokens

    def card_issues(text: str, limit: int = max_tokens) -> list[str]:
        body = text.split("---", 2)[-1]
        issues = []
        bad = ungrounded_names(body, known)
        if bad:
            issues.append(f"uses {', '.join(bad)}, which is not in the code")
        size = estimate_tokens(text)
        if size > limit:
            issues.append(f"too long ({size} tokens, limit {limit})")
        left_out = [f.name for f in required if not has_whole_name(f.name, text)]
        if left_out:
            issues.append(f"does not name {', '.join(left_out)}")
        kept_gone = [n for n in gone if exact_name(n, body)]
        if kept_gone:
            issues.append(f"still names {', '.join(kept_gone)}, which the code no longer has")
        remarks = commentary(body)
        if remarks:
            issues.append("talks about what it was shown instead of the code: " + " ".join(remarks))
        return issues

    if current:
        # An existing card is updated through edits, so what is still right stays word for
        # word; a card is written whole only when the edits do not pass the checks.
        update = ask_edits(
            router,
            "cards",
            head
            + body
            + "\n\nThe card below was written for an earlier version of this code."
            + extra,
            current,
            lambda text: (
                card_issues(_with_header(module, source, "", text), allowed)
                + _new_names(current, text, own)
            ),
            system=system,
            prompt_version=PROMPT_VERSION,
            keep=lambda name: name not in gone and bool(words(name)) and words(name) <= known,
        )
        if update.text is not None:
            text = _with_header(module, source, update.model, update.text)
            size = estimate_tokens(text)
            notes = [f"{path}: {p}" for p in update.problems]
            if size > max_tokens:
                notes.append(f"{path}: too long ({size} tokens, limit {max_tokens})")
            return Card(module, path, fix_nested_quotes(text), True, notes)
    issues: list[str] = []
    text = ""
    for attempt in range(2):
        response, note = ask(
            router,
            "cards",
            prompt,
            system=system,
            json_schema=SCHEMA,
            prompt_version=PROMPT_VERSION,
            max_tokens=2 * max_tokens + 500,
        )
        if response is None:
            issues = [note]
        else:
            text = render_card(module, source, response.model, response.data or {})
            issues = card_issues(text)
            if not issues:
                return Card(module, path, fix_nested_quotes(text), True)
        if attempt == 0:
            prompt += "\n\nYour previous card had problems: " + "; ".join(issues) + ". Fix them."
    problems += [f"{path}: {i}" for i in issues]
    return _last_resort(module, path, source, text, known, problems)


def _notes(
    router: Router,
    module: Module,
    text_of: TextSource,
    head: str,
    budget: int,
    max_tokens: int,
    path: str,
    problems: list[str],
) -> str:
    """Notes on each part of a module too big for one request, for the card to be written
    from (a part with no usable answer is reported and left empty)."""
    notes = []
    room = budget - estimate_tokens(head)
    for i, group in enumerate(split_to_fit(_fitting_blocks(module, text_of, room), room), 1):
        part = head + f"Part {i}:\n\n" + "\n\n".join(group)
        data: dict[str, Any] = {}
        for _ in range(2):
            response, rejected = ask(
                router,
                "cards",
                part,
                system=NOTES_SYSTEM,
                json_schema=NOTES_SCHEMA,
                prompt_version=PROMPT_VERSION,
                max_tokens=2 * max_tokens + 500,
            )
            if response is not None:
                data = response.data or {}
                break
            part += f"\n\nYour previous answer was rejected: {rejected}."
        if not data:
            problems.append(f"{path}: no notes for part {i} (the answers could not be used)")
        notes.append(f"Notes on part {i}:\n{data.get('notes', '')}")
    return "\n\n".join(notes)


def _last_resort(
    module: Module, path: str, source: str, text: str, known: set[str], problems: list[str]
) -> Card:
    """A card whose answers still had problems after the retry."""
    if not text:
        # No usable answer at all: the card stays as it is and is reported as out of date, so
        # the next run tries again.
        return Card(module, path, None, False, problems)
    bad = ungrounded_names(text.split("---", 2)[-1], known)
    if bad:
        # Never publish names the code does not have. Leave out the sentences that use them
        # (one shortened name should not cost the whole card); when that leaves no purpose or
        # still names one, write a plain card without AI instead. The AI tries again the next
        # time this module's code changes.
        trimmed = without_names(text, bad)
        if _purpose(trimmed) and not ungrounded_names(trimmed.split("---", 2)[-1], known):
            problems.append(f"{path}: left out the sentences naming {', '.join(bad)}")
            text = trimmed
        else:
            problems.append(f"{path}: written without AI (lists the files only)")
            return Card(module, path, plain_card(module, source), True, problems)
    # Kept and reported (too long, an item not named); sentences about the writer's own
    # input are dropped as a last resort.
    return Card(module, path, fix_nested_quotes(without_commentary(text)), True, problems)


def _purpose(text: str) -> str:
    """A card's purpose paragraph (empty when it has none)."""
    part = text.split("## Purpose", 1)[-1] if "## Purpose" in text else ""
    return part.split("\n## ", 1)[0].strip()


def _new_names(current: str, text: str, own: set[str]) -> list[str]:
    """What an update writes must come from the module's own code: a name that only exists
    elsewhere in the project (an old card, an llms file) is the update narrating a change
    ("the file no longer sets X"), not describing the code."""
    bad = added_names(current, text, own)
    if not bad:
        return []
    return [
        f"the edits name {', '.join(bad)}, which this module's code does not have; describe "
        "only what the code has now, not what changed"
    ]


def _with_header(module: Module, source: str, model: str, body: str) -> str:
    """A card's text from its body (from `# title` on) with a fresh header."""
    lines = [
        "---",
        f"module: {module.title}",
        f"files: {len(module.files)}",
        f"source: {source}",
        f"generated_by: DocNevis ({model})",
        "---",
    ]
    return "\n".join(lines) + "\n\n" + body.strip("\n") + "\n"


def plain_card(module: Module, source: str) -> str:
    """A card made without AI: the module's files, nothing that could be invented."""
    count = f"{len(module.files)} file" + ("" if len(module.files) == 1 else "s")
    lines = [
        "---",
        f"module: {module.title}",
        f"files: {len(module.files)}",
        f"source: {source}",
        "generated_by: DocNevis (without AI)",
        "---",
        "",
        f"# {module.title}",
        "",
        "## Purpose",
        "",
        f"Holds {count}. This card lists them only: the AI's description did not pass the check",
        "that every name it uses exists in the code.",
        "",
        "## Key files",
        "",
        *(f"- `{f}`" for f in module.files),
    ]
    return "\n".join(lines) + "\n"
