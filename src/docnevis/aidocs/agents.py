"""AGENTS.md: guidance for AI coding agents, kept in sync with the code.

DocNevis owns only the sections between its markers. Sections people wrote stay as they are.
The facts, layout and docs sections are rendered from facts and the file list (no AI); the
overview and the build/test commands are written by AI from the project's key files, and every
command must be found in those files. Their begin markers carry a fingerprint of what the AI
was shown (`source=...`), so they are rewritten only when the key files or facts change, not
reworded on every run.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import PurePosixPath
from typing import Any

from docnevis.aidocs.cards import change_hint
from docnevis.aidocs.modules import Module
from docnevis.config import CODE_PREFIX, Config
from docnevis.headings import headings
from docnevis.init import KEY_FILES
from docnevis.llm.base import estimate_tokens
from docnevis.llm.router import Router, ask
from docnevis.managed import BEGIN, find_regions, region_block, set_regions
from docnevis.read.facts import FactSet
from docnevis.repo import Inventory, glob_match
from docnevis.write.edits import added_names, ask_edits
from docnevis.write.grounding import (
    TOOL_WORDS,
    commentary,
    fix_nested_quotes,
    project_words,
    ungrounded_names,
    without_commentary,
    words,
)

PROMPT_VERSION = "agents-md-v1"
AI_REGIONS = ("agents-overview", "agents-commands")
_SOURCE = re.compile(r"\bsource=([0-9a-f]+)")
AGENTS_FILE = "AGENTS.md"
CLAUDE_FILE = "CLAUDE.md"
CLAUDE_IMPORT = "@AGENTS.md"
# Files whose contents show how the project is built, tested and run.
BUILD_FILES = (
    *KEY_FILES,
    ".github/workflows/*.yml",
    ".github/workflows/*.yaml",
    "tox.ini",
    "noxfile.py",
    "justfile",
    "Taskfile.yml",
    "CMakeLists.txt",
    "meson.build",
)
MATERIAL_SHARE = 0.6

SYSTEM = """\
You write part of AGENTS.md, the file AI coding agents read first in a repository. You get the
project's key files (README, build files, CI workflows) and a summary of what the code defines.

Return:
- overview: 3 to 6 sentences on what the project is, what it does and how it is organized.
  Only what the material shows. Use code formatting only for names found in the material.
- commands: the commands a contributor runs to set up, build, test, lint, format and run the
  project. Copy each command from the material (README, Makefile, package scripts, CI
  workflows, pyproject). Do not invent commands; if the material shows none for a purpose,
  leave it out. purpose: a few words."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "overview": {"type": "string"},
        "commands": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"command": {"type": "string"}, "purpose": {"type": "string"}},
                "required": ["command", "purpose"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["overview", "commands"],
    "additionalProperties": False,
}

SECTIONS = (
    ("agents-overview", "Overview"),
    ("agents-commands", "Commands"),
    ("agents-layout", "Layout"),
    ("agents-facts", "What the code defines"),
    ("agents-docs", "Documentation"),
    ("agents-rules", "Working with the docs"),
)

INTRO = (
    "Guidance for AI coding agents working in this repository. Sections between `docnevis`\n"
    "markers are generated from the code by DocNevis and updated when the code changes; edit\n"
    "the text outside them freely."
)


def without_generated(text: str) -> str:
    """A file without the content of DocNevis's generated sections. They repeat facts the
    overview gets anyway, and leaving them out means a rebuilt table does not count as a
    change to the key files (which would reword the overview)."""
    lines = text.split("\n")
    regions, problems = find_regions(lines)
    if problems:
        return text
    for region in sorted(regions, key=lambda r: r.begin, reverse=True):
        del lines[region.begin - 1 : region.end]
    return "\n".join(lines)


def _material(code: Inventory, budget: int) -> str:
    files = [f for f in code.files if any(glob_match(p, f) for p in BUILD_FILES)]
    parts, used = [], 0
    for path in files:
        text = without_generated(code.read(path))
        cost = estimate_tokens(text) + 20
        if used + cost > budget:
            text = text[: max(0, int((budget - used) * 3.5))]
            cost = estimate_tokens(text) + 20
        if not text:
            continue
        parts.append(f"### {path}\n````\n{text}\n````")
        used += cost
    return "\n\n".join(parts)


def _facts_summary(config: Config, facts: FactSet) -> dict[str, Any]:
    return {
        name: {
            "describe": ft.describe,
            "count": len(facts.of_type(name)),
            "examples": [f.name for f in facts.of_type(name)[:15]],
        }
        for name, ft in config.fact_types.items()
    }


def _doc_title(path: str, text: str) -> str:
    heads = headings(text, PurePosixPath(path).suffix or ".md")
    return heads[0].strip() if heads else path


def render_sections(
    config: Config,
    facts: FactSet,
    modules: list[Module],
    docs: Inventory,
    doc_link: Any,
    overview: str,
    commands: list[tuple[str, str]],
    cards: dict[str, str] | None = None,
    blind: set[str] | None = None,
) -> dict[str, list[str]]:
    """The generated sections of AGENTS.md. `blind`: kinds of facts whose `look_in` matches
    no file now, said as such instead of "(none)"."""
    bodies: dict[str, list[str]] = {
        "agents-overview": overview.strip().splitlines() or ["(not available yet)"],
        "agents-commands": [f"- `{c}`: {p}" for c, p in commands] or ["(none found)"],
    }
    layout = []
    for m in modules:
        count = f"{len(m.files)} file" + ("" if len(m.files) == 1 else "s")
        line = f"- `{m.title}` ({count}{', top level' if m.path == '.' else ''})"
        if cards and m.slug in cards:
            line += f": {cards[m.slug]}"
        layout.append(line)
    bodies["agents-layout"] = layout or ["(no code files)"]
    fact_lines = []
    for name, ft in config.fact_types.items():
        items = facts.of_type(name)
        # AGENTS.md is in the code repo: a doc kept there is named by its own path.
        documented = [m.docs.removeprefix(CODE_PREFIX) for m in config.mappings if name in m.facts]
        where = f" Documented in {', '.join(f'`{d}`' for d in documented)}." if documented else ""
        names = ", ".join(f"`{f.name}`" for f in items) or (
            "(not read: its `look_in` in `.docnevis.yml` matches no file)"
            if name in (blind or set())
            else "(none)"
        )
        fact_lines.append(f"- **{name}** ({len(items)}): {ft.describe}{where}")
        fact_lines.append(f"  {names}")
    bodies["agents-facts"] = fact_lines or ["(no fact types configured)"]
    doc_lines = [
        f"- [{_doc_title(d.removeprefix(CODE_PREFIX), docs.read(d))}]({doc_link(d)})"
        for d in sorted({m.docs for m in config.mappings} & set(docs.docs()))
    ]
    bodies["agents-docs"] = doc_lines or ["(no docs mapped yet)"]
    bodies["agents-rules"] = [
        "- Sections between `docnevis:begin` and `docnevis:end` markers, in these docs and in",
        "  this file, are generated. Change the code or `.docnevis.yml`, not the generated text.",
        "- After changing code, run `docnevis check` to see which docs it made outdated, and",
        "  `docnevis run --mode write` to update them.",
        '- `.docnevis/decisions.json` records parts of the docs reviewed as "no change needed".',
    ]
    return bodies


def _ai_prompt(
    router: Router, config: Config, code: Inventory, facts: FactSet
) -> tuple[str, str, str]:
    budget = int(router.input_budget("write") * MATERIAL_SHARE)
    material = _material(code, budget)
    summary = json.dumps(_facts_summary(config, facts), indent=1)
    prompt = f"Key files:\n\n{material or '(none)'}\n\nWhat the code defines:\n{summary}"
    return prompt, material, summary


def ai_parts_source(router: Router, config: Config, code: Inventory, facts: FactSet) -> str:
    """Changes whenever what the AI is shown for the overview and commands changes."""
    prompt, _, _ = _ai_prompt(router, config, code, facts)
    return hashlib.sha256(f"{PROMPT_VERSION}\0{prompt}".encode()).hexdigest()[:16]


def region_source(text: str | None, region_id: str) -> str | None:
    """The fingerprint stored on a region's begin marker, if any."""
    for line in (text or "").split("\n"):
        begin = BEGIN.search(line)
        if begin and begin.group(1) == region_id:
            found = _SOURCE.search(line)
            return found.group(1) if found else None
    return None


def set_region_source(text: str, region_id: str, source: str) -> str:
    lines = text.split("\n")
    for n, line in enumerate(lines):
        begin = BEGIN.search(line)
        if begin and begin.group(1) == region_id:
            lines[n] = f"<!-- docnevis:begin id={region_id} source={source} -->"
    return "\n".join(lines)


def current_ai_parts(existing: str | None) -> str:
    """The overview and commands an AGENTS.md has now, as text for the next rewrite."""
    if not existing:
        return ""
    lines = existing.split("\n")
    regions, problems = find_regions(lines)
    if problems:
        return ""
    parts = []
    for region in regions:
        if region.id in AI_REGIONS:
            body = "\n".join(region.body(lines)).strip()
            if body and not body.startswith("(not"):
                parts.append(f"{region.id.removeprefix('agents-').capitalize()}:\n{body}")
    return "\n\n".join(parts)


def write_ai_parts(
    router: Router,
    config: Config,
    code: Inventory,
    facts: FactSet,
    previous: str = "",
    removed: set[str] | None = None,
    renamed: dict[str, str] | None = None,
) -> tuple[str, list[tuple[str, str]], list[str]]:
    """Overview and commands from AI, keeping only what the key files support. With the
    current text (`previous`), the AI updates it instead of rewriting it."""
    prompt, material, summary = _ai_prompt(router, config, code, facts)
    known = words(material) | words(summary) | words(" ".join(code.files))
    # Commands may use what the build files say and the names the code defines (e.g. --help).
    in_files = known | TOOL_WORDS

    def found(command: str) -> bool:
        # Copied from the material, or made only of words the material and file list contain.
        return command in material or all(w in in_files or len(w) == 1 for w in words(command))

    if previous:
        hint, gone = change_hint(previous, removed, renamed)
        in_project = known | project_words(code)

        def parts_issues(text: str) -> list[str]:
            overview, _ = parse_ai_parts(text)
            issues = []
            if not overview:
                issues.append("the overview is empty")
            bad = ungrounded_names(overview, in_project)
            if bad:
                issues.append(f"the overview uses {', '.join(bad)}, which is not in the key files")
            # What the edits wrote must come from the key files and facts themselves, not from
            # elsewhere in the project (narrating what changed).
            new = added_names(previous, text, known)
            if new and not bad:
                issues.append(
                    f"the edits name {', '.join(new)}, which the key files and facts do not "
                    "have; describe only what they have now, not what changed"
                )
            remarks = commentary(overview)
            if remarks:
                issues.append("talks about what it was shown: " + " ".join(remarks))
            still = [n for n in gone if n in text]
            if still:
                issues.append(f"still names {', '.join(still)}")
            return issues

        # The current text is updated through edits, so what is still right stays word for
        # word; it is written whole only when the edits do not pass the checks.
        update = ask_edits(
            router,
            "write",
            prompt
            + "\n\nThe overview and commands below were written for earlier key files."
            + hint,
            previous,
            parts_issues,
            system=SYSTEM,
            prompt_version=PROMPT_VERSION,
            keep=lambda name: name not in gone and bool(words(name)) and words(name) <= in_project,
        )
        if update.text is not None:
            overview, listed = parse_ai_parts(update.text)
            listed = list(dict.fromkeys(listed))
            # A command the key files no longer show is dropped (and reported), as below.
            commands = [(c, p) for c, p in listed if found(c)]
            gone_commands = [
                f"command `{c}` (not found in the key files)" for c, _ in listed if not found(c)
            ]
            notes = [f"AGENTS.md: {p}" for p in update.problems]
            return fix_nested_quotes(overview), commands, gone_commands + notes
        prompt += (
            "\n\nThe current overview and commands, written for earlier key files:\n\n"
            f"{previous}\n\nKeep their wording where it is still correct. Change only what the "
            "key files and facts now show differently and add what is new, so a reviewer sees "
            "just the real changes."
        )
        prompt += hint
    data: dict[str, Any] = {}
    for _ in range(2):
        response, bad_answer = ask(
            router,
            "write",
            prompt,
            system=SYSTEM,
            json_schema=SCHEMA,
            prompt_version=PROMPT_VERSION,
            max_tokens=AI_PARTS_TOKENS,
        )
        if response is not None:
            data = response.data or {}
            break
        prompt += f"\n\nYour previous answer was rejected: {bad_answer}."
    if not data:
        raise UnusableAnswer("the model's answers for the overview and commands could not be used")
    dropped = []
    # Sentences about the writer's own input are never documentation.
    overview = fix_nested_quotes(without_commentary(str(data.get("overview", "")))).strip()
    bad = ungrounded_names(overview, known | project_words(code))
    if bad:
        dropped.append(f"overview (used {', '.join(bad)}, which is not in the key files)")
        overview = ""
    commands = []
    for item in data.get("commands", []):
        command, purpose = (
            str(item.get("command", "")).strip(),
            str(item.get("purpose", "")).strip(),
        )
        if not command:
            continue
        if not found(command):
            dropped.append(f"command `{command}` (not found in the key files)")
            continue
        commands.append((command, purpose))
    return overview, commands, dropped


# Tokens an answer with the overview and commands may take (a few sentences and a short list).
AI_PARTS_TOKENS = 3000


class UnusableAnswer(Exception):
    """No usable answer for the overview and commands: they stay as they are this run."""


_COMMAND_LINE = re.compile(r"^- `(.+?)`: ?(.*)$")


def parse_ai_parts(text: str) -> tuple[str, list[tuple[str, str]]]:
    """The overview and commands from their text form (see `current_ai_parts`)."""
    overview_lines: list[str] = []
    commands: list[tuple[str, str]] = []
    part = ""
    for line in text.split("\n"):
        if line.strip() in ("Overview:", "Commands:"):
            part = line.strip()
            continue
        if part == "Overview:":
            overview_lines.append(line)
        elif part == "Commands:" and (m := _COMMAND_LINE.match(line.strip())):
            commands.append((m.group(1), m.group(2).strip()))
    return "\n".join(overview_lines).strip(), commands


def build_agents_md(
    existing: str | None,
    bodies: dict[str, list[str]],
) -> tuple[str, list[str]]:
    """New AGENTS.md text: regions replaced, missing regions appended, human text kept."""
    if existing is None:
        lines = ["# AGENTS.md", "", INTRO, ""]
        for region_id, title in SECTIONS:
            body = bodies.get(region_id, ["(not written yet; run `docnevis ai-docs --write`)"])
            lines += [f"## {title}", "", *region_block(region_id, body), ""]
        return "\n".join(lines).rstrip("\n") + "\n", []
    text, missing, problems = set_regions(existing, bodies)
    if problems:
        return existing, problems
    if missing:
        extra = ["", "## Generated by DocNevis", ""]
        for region_id, title in SECTIONS:
            if region_id in missing:
                extra += [f"### {title}", "", *region_block(region_id, bodies[region_id]), ""]
        text = text.rstrip("\n") + "\n" + "\n".join(extra).rstrip("\n") + "\n"
    return text, []


def build_claude_md(existing: str | None) -> str | None:
    """CLAUDE.md that imports AGENTS.md, or None when it already does."""
    if existing is None:
        intro = "Project guidance for Claude Code lives in AGENTS.md:"
        return f"# CLAUDE.md\n\n{intro}\n\n{CLAUDE_IMPORT}\n"
    if any(line.strip() == CLAUDE_IMPORT for line in existing.splitlines()):
        return None
    return existing.rstrip("\n") + f"\n\n{CLAUDE_IMPORT}\n"
