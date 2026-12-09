"""`docnevis init`: let the AI propose fact types and doc mappings for a repository."""

from __future__ import annotations

import json
import os
import re
import textwrap
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

from docnevis.config import (
    CODE_PREFIX,
    CodeConfig,
    Config,
    DocsConfig,
    FactType,
    LLMConfig,
    Mapping,
    ProviderType,
    default_llm,
    dump_config,
)
from docnevis.docformat import is_history_doc
from docnevis.headings import headings
from docnevis.llm.base import CHARS_PER_TOKEN, ProviderUnavailable, estimate_tokens
from docnevis.llm.local import OllamaProvider
from docnevis.llm.router import Router
from docnevis.read.packages import Packages
from docnevis.repo import DocsView, Inventory, ScanSettings
from docnevis.textfile import write_text

ClaudeChoice = Literal["auto", "api", "none"]

PROMPT_VERSION = "init-v13"
KEY_FILES = (
    "README.md",
    "README.rst",
    "README.adoc",
    "README",
    "CONTRIBUTING.md",
    "CONTRIBUTING.rst",
    "CONTRIBUTING.adoc",
    "go.mod",
    "package.json",
    "pyproject.toml",
    "setup.py",
    "Cargo.toml",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "Makefile",
    # Task runners and build-tool task lists (cargo aliases).
    ".cargo/config.toml",
    "justfile",
    "Justfile",
    "Taskfile.yml",
    "PROJECT",
    "Chart.yaml",
    "Dockerfile",
)
# Key files only give context; the facts come from the file list, which is never clipped.
KEY_FILE_CHARS = 20_000
# Lock files list dependencies, not what the project defines: never in the code outline.
LOCK_FILES = {
    "Cargo.lock",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "uv.lock",
    "Pipfile.lock",
    "go.sum",
    "composer.lock",
    "Gemfile.lock",
}
# A line of the code outline: a declaration (any common language), an attribute or
# annotation (`#[arg(long)]`, `@app.get`, `// +kubebuilder:...`), or a line with a string that
# looks like a flag, a route or an environment variable read.
_MODIFIERS = (
    r"(?:(?:pub(?:\([^)]*\))?|export|public|private|protected|internal|static|async|abstract|"
    r"final|sealed|default|declare|unsafe|extern)\s+)*"
)
_OUTLINE = re.compile(
    # Declarations, followed by a name (so YAML's `type: x` is not one).
    r"^\s{0,8}" + _MODIFIERS + r"(?:fn|def|class|struct|enum|trait|impl|interface|type|func|"
    r"module|record|typedef|function|package|object|mod)\s+[\w<]"
    # Variables only at the top level (local ones inside functions are noise).
    r"|^" + _MODIFIERS + r"(?:const|let|var|val)\s+\w"
    r"|^\s*(?:#\[|#!\[|@[A-Za-z]|//\s*\+)"
    r"|[\"']--?[A-Za-z][\w-]*[\"']|[\"']/[\w{}:/.-]*[\"']"
    r"|\b(?:getenv|environ|env::var|process\.env|os\.Getenv|System\.getenv)\b"
    # A quoted SCREAMING_SNAKE name is usually an environment variable or a setting key.
    r"|[\"'][A-Z][A-Z0-9]*_[A-Z0-9_]+[\"']"
)
# A comment line (doc comments too): kept when it is right above an outline line, since it
# says what the declaration is for.
_COMMENT = re.compile(r"^\s*(?://|#(?!\[)|/\*|\*|--|\"\"\")")
# Longest outline line shown; the rest of a long line is not needed to see what it defines.
OUTLINE_LINE_CHARS = 160
# Room kept free in every prompt for the instructions and the answer's bookkeeping.
PROMPT_MARGIN_TOKENS = 2_000

_INTRO = """\
You configure DocNevis, a tool that keeps documentation in sync with code.

DocNevis extracts "facts" from source code: things the code defines that documentation
usually lists or describes, and that make docs outdated when they change. Examples:
Kubernetes resources and their controllers, REST API routes, CLI commands and flags,
configuration options, environment variables, public modules or components, database tables.
"""

_FACT_TYPE_RULES = """\
   - name: short snake_case name, e.g. k8s_resource, api_route, cli_flag.
   - describe: one sentence a model can follow to find these facts in a file. When the code
     can mark items as not for users (hidden or internal flags, deprecated aliases, test-only
     commands), say to leave those out: docs are not meant to list them. Also say how an
     item is named: as users write it in docs and on the command line (a flag as `--fail-on`,
     not the parameter or variable that holds it; a route as `GET /books`; a setting by the
     key written in the config file).
   - fields: the attributes to record for each fact (always include "name"). Something
     docs name on its own (in a list, a tree, a table row or a heading of its own), such as
     the controller that reconciles each resource, is a kind of its own with its own
     look_in, not a field of another kind: only items can be listed, generated and checked.
     When the code marks some items of a kind in a way docs follow, add a field for that
     mark: options shown in the short help (clap `hide_short_help`, a `-h` listing in the
     README) or only in the long one, public or internal, stable or experimental. Docs that
     list only one of those groups are then checked against that group.
   - keep_out_of_docs: for such a mark, the field and value of the items the docs leave out
     on purpose (field "short_help", value "no": options hidden from the short help), so
     they are never reported as not documented. Empty when the docs are meant to cover all.
   - field_help: for each field whose meaning the name does not make clear, what to record
     (e.g. field "kind", meaning "target or variable"; field "default", meaning "the value
     used when the user sets nothing"). Leave out obvious fields.
   - formats: for each field whose values users write differently from the code, how:
     kebab, lower or upper. clap turns the enum variant `ShowStats` into the subcommand or
     value `show-stats` (name: kebab), and a default written `OutputFormat::Text` is typed
     `text` (default: kebab). "oneline" for a field read from text wrapped over several
     source lines, such as a docstring or help text (description: oneline). Leave it empty
     when users write values as the code does.
   - scope: "package" when the kind's files lie in several packages of a monorepo and the
     same name means a different item in each (every package's `build` script); or the name
     of one of its fields whose value tells apart items of the same name in one file, such as
     the parent command of nested subcommands (field "parent": `pipx list` and
     `pipx interpreter list` are two commands); else "". The scope field's value goes in front
     of the name, so it must be a word users write there (a parent command), never a section,
     file or category (`(top level)`, `llm.providers`): for those, use a plain field. Not for
     things that are one item wherever they are read (an environment variable two packages
     read).
   - look_in: repo-relative glob patterns (`**` spans directories) for the files that
     define these facts. Only use paths that appear in the input. Prefer narrow globs.
   - why: one short sentence on why docs need these facts kept up to date."""

_MAPPING_RULES = """\
   For each documentation file that describes some fact types, list them. Use doc paths
   exactly as shown. Skip docs that describe none. A path that starts with `code:` is a
   doc kept in the code repository (the other docs are in a repository of their own), such
   as the code's README: map it like the others.
   - why: one short sentence."""

SYSTEM = f"""{_INTRO}
Given an overview of a repository and its documentation, propose:
1. fact_types: the 2 to 12 most useful kinds of facts for THIS repository.
{_FACT_TYPE_RULES}
2. mappings:
{_MAPPING_RULES}

Only propose what the overview supports: a kind of fact needs items the code outline or the
key files show. A file name alone is not enough (a config.rs may read environment variables,
not a configuration file; a query.rs may filter by fixed options, not parse a query language).
Do not invent paths."""

SYSTEM_PART = f"""{_INTRO}
The repository is too big for one request, so you see its file list in parts. You get the
repository context and ONE part of the file list. Propose fact_types for the files in this
part. Other parts are handled separately and merged later, so it is fine to return few or none.
{_FACT_TYPE_RULES}

A kind of fact needs items the code outline or the key files show; a file name alone is not
enough. Do not invent paths."""

SYSTEM_MERGE = f"""{_INTRO}
Fact types were proposed separately for different parts of a large repository. Merge them
into the final list of the 2 to 12 most useful fact types:
- merge duplicates and near-duplicates (the same kind of fact) into one,
- combine their look_in globs, copying globs exactly as given (do not invent new paths),
- drop kinds of facts that documentation would rarely describe.
{_FACT_TYPE_RULES}"""

SYSTEM_MAP = f"""{_INTRO}
You get the fact types DocNevis will track and ONE part of the repository's documentation
(file paths with their headings). Map the documentation in this part to fact types.
{_MAPPING_RULES}

Only use fact type names from the list. Do not invent paths."""

_FACT_TYPES_PROP: dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "describe": {"type": "string"},
            "fields": {"type": "array", "items": {"type": "string"}},
            "field_help": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"field": {"type": "string"}, "meaning": {"type": "string"}},
                    "required": ["field", "meaning"],
                    "additionalProperties": False,
                },
            },
            "formats": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "field": {"type": "string"},
                        "format": {
                            "type": "string",
                            "enum": ["kebab", "lower", "upper", "oneline"],
                        },
                    },
                    "required": ["field", "format"],
                    "additionalProperties": False,
                },
            },
            "scope": {"type": "string"},
            "keep_out_of_docs": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"field": {"type": "string"}, "value": {"type": "string"}},
                    "required": ["field", "value"],
                    "additionalProperties": False,
                },
            },
            "look_in": {"type": "array", "items": {"type": "string"}},
            "why": {"type": "string"},
        },
        "required": [
            "name",
            "describe",
            "fields",
            "field_help",
            "formats",
            "scope",
            "keep_out_of_docs",
            "look_in",
            "why",
        ],
        "additionalProperties": False,
    },
}
_MAPPINGS_PROP: dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "docs": {"type": "string"},
            "facts": {"type": "array", "items": {"type": "string"}},
            "why": {"type": "string"},
        },
        "required": ["docs", "facts", "why"],
        "additionalProperties": False,
    },
}


def _object_schema(**props: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }


PROPOSAL_SCHEMA = _object_schema(fact_types=_FACT_TYPES_PROP, mappings=_MAPPINGS_PROP)
FACT_TYPES_SCHEMA = _object_schema(fact_types=_FACT_TYPES_PROP)
MAPPINGS_SCHEMA = _object_schema(mappings=_MAPPINGS_PROP)


def repo_context(code: Inventory, budget_tokens: int) -> str:
    """Folder structure, file types and key project files.

    The folder tree is shown as deep as fits in a quarter of the budget, so the model always
    sees every top-level folder even in a huge repository.
    """
    tree_lines: list[str] = []
    for depth in (3, 2, 1):
        tree_lines = [f"{d} {n}" for d, n in code.tree(depth=depth).items()]
        if estimate_tokens(sum(len(line) + 1 for line in tree_lines)) <= budget_tokens // 4:
            break
    out = ["# Code repository", f"{len(code.files)} files.", "", "## Folders (file counts)"]
    out += tree_lines
    out += ["", "## File types"]
    out += [f"{ext} {n}" for ext, n in code.extension_counts().most_common(25)]
    out += ["", "## Key files"]
    present = [name for name in KEY_FILES if name in code.files]
    # Key files share at most a quarter of the budget, so the file list always has room.
    share = int(budget_tokens / 4 * CHARS_PER_TOKEN) // max(1, len(present))
    limit = min(KEY_FILE_CHARS, share)
    for name in present:
        text = code.read(name)
        clipped = text[:limit]
        note = "\n[... rest of this file not shown]" if len(text) > limit else ""
        out += [f"### {name}", "```", clipped + note, "```"]
    # The outline shares another quarter: what the code defines, so kinds of facts come from
    # the code, not from file names.
    outline = code_outline(code, budget_tokens // 4, skip=set(present))
    if outline:
        out += ["", "## Code outline", OUTLINE_INTRO, "", outline]
    return "\n".join(out)


OUTLINE_INTRO = (
    "Per code file: its declarations, attributes and annotations, and lines with strings that "
    "look like flags, routes or environment variables (not the whole code)."
)


def code_outline(code: Inventory, budget_tokens: int, skip: set[str] | None = None) -> str:
    """What each code file defines, as its outline lines (see `_OUTLINE`), within the budget.
    When everything does not fit, every file keeps its first lines (the same number for all),
    with a note of how many more it has; no file is left out while there is room for it."""
    outlines: list[tuple[str, list[str]]] = []
    for path in code.files:
        name = path.rsplit("/", 1)[-1]
        if code.is_doc(path) or path in (skip or set()) or name in LOCK_FILES:
            continue
        if path.startswith(".docnevis/") or path == ".docnevis.yml":
            continue  # DocNevis's own files
        try:
            text = code.read(path)
        except (OSError, UnicodeDecodeError):
            continue
        lines: list[str] = []
        comment = ""
        for line in text.splitlines():
            if _OUTLINE.search(line):
                if comment:
                    lines.append(comment[:OUTLINE_LINE_CHARS])
                lines.append(line.rstrip()[:OUTLINE_LINE_CHARS])
                comment = ""
            elif _COMMENT.match(line):
                comment = line.rstrip()  # the last comment line before the next declaration
            elif line.strip():
                comment = ""
        if lines:
            outlines.append((path, lines))
    if not outlines:
        return ""
    room = int(budget_tokens * CHARS_PER_TOKEN)

    def render(per_file: int) -> str:
        parts = []
        for path, lines in outlines:
            shown = lines[:per_file]
            more = len(lines) - len(shown)
            parts.append(f"### {path}")
            parts += shown
            if more:
                parts.append(f"[... {more} more]")
        return "\n".join(parts)

    most = max(len(lines) for _, lines in outlines)
    per_file = most
    text = render(per_file)
    while len(text) > room and per_file > 1:
        per_file = max(1, per_file * 2 // 3)
        text = render(per_file)
    if len(text) > room:
        # Even one line per file is too much: as many files as fit, then a note.
        text = text[:room].rsplit("\n### ", 1)[0] + "\n[... more files not shown]"
    return text


# Files for AI agents, which DocNevis builds from the docs (`docnevis ai-docs`): never docs
# to map, even when a person started them.
AGENT_FILES = {"AGENTS.md", "CLAUDE.md"}
# Text that marks a file DocNevis wrote (llms files, context cards).
_OWN_MARKS = ("generated by DocNevis from the docs", "generated_by: DocNevis")


def human_docs(docs: Inventory) -> list[str]:
    """The docs a config can map: not the files for AI agents DocNevis writes or builds."""
    out = []
    for rel in docs.docs():
        if rel in AGENT_FILES or rel.rsplit("/", 1)[-1] in AGENT_FILES or is_history_doc(rel):
            continue  # files for AI agents; changelogs, which record the past
        if any(mark in docs.read(rel)[:2000] for mark in _OWN_MARKS):
            continue
        out.append(rel)
    return out


def doc_blocks(docs: Inventory) -> list[str]:
    """One block per documentation file: its path and all its headings."""
    return [
        "\n".join([f"## {rel}", *headings(docs.read(rel), Path(rel).suffix)])
        for rel in human_docs(docs)
    ]


def split_to_fit(items: list[str], budget_tokens: int) -> list[list[str]]:
    """Group items in order so each group fits the budget. An oversized item gets its own."""
    groups: list[list[str]] = []
    current: list[str] = []
    used = 0
    for item in items:
        size = estimate_tokens(len(item) + 1)
        if current and used + size > budget_tokens:
            groups.append(current)
            current, used = [], 0
        current.append(item)
        used += size
    if current:
        groups.append(current)
    return groups


def build_overview(code: Inventory, docs: Inventory, budget_tokens: int = 10**9) -> str:
    """Everything in one prompt: context, every file path, every doc with its headings."""
    parts = [repo_context(code, budget_tokens), "", "## File paths", *code.files]
    parts += ["", "# Documentation", "", *doc_blocks(docs)]
    return "\n".join(parts)


def _snake(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return s if s and s[0].isalpha() else f"fact_{s}" if s else ""


@dataclass
class Proposal:
    fact_types: dict[str, FactType] = field(default_factory=dict)
    mappings: list[Mapping] = field(default_factory=list)
    # How many code files each fact type's globs match.
    matches: dict[str, int] = field(default_factory=dict)
    dropped: list[str] = field(default_factory=list)
    # How many model calls the proposal took.
    calls: int = 0
    # Why each choice was made, in the AI's words: fact type or doc path -> one sentence.
    why: dict[str, str] = field(default_factory=dict)


def check_proposal(raw: dict[str, Any], code: Inventory, docs: Inventory) -> Proposal:
    """Keep only what the repository proves: globs must match files, docs must exist."""
    result = Proposal()
    for item in raw.get("fact_types", []):
        name = _snake(str(item.get("name", "")))
        if not name or name in result.fact_types:
            result.dropped.append(f"fact type {item.get('name')!r}: empty or duplicate name")
            continue
        globs = []
        for pattern in dict.fromkeys(str(p) for p in item.get("look_in", [])):
            if code.matching([pattern]):
                globs.append(pattern)
            else:
                result.dropped.append(f"{name}: glob {pattern!r} matches no file")
        if not globs:
            result.dropped.append(f"fact type {name!r}: none of its globs match a file")
            continue
        fields = list(
            dict.fromkeys(str(f).strip() for f in item.get("fields", []) if str(f).strip())
        )
        if "name" not in fields:
            fields.insert(0, "name")
        help_ = {
            str(h.get("field", "")).strip(): str(h.get("meaning", "")).strip()
            for h in item.get("field_help", [])
            if isinstance(h, dict)
        }
        formats = {
            str(h.get("field", "")).strip(): str(h.get("format", "")).strip()
            for h in item.get("formats", [])
            if isinstance(h, dict)
        }
        result.fact_types[name] = FactType(
            describe=str(item.get("describe", "")).strip(),
            fields=fields,
            look_in=globs,
            field_help={f: m for f, m in help_.items() if f in fields and m},
            formats={
                f: how  # type: ignore[misc]
                for f, how in formats.items()
                if f in fields and how in ("kebab", "lower", "upper", "oneline")
            },
            scope=_scope(str(item.get("scope", "")).strip(), fields, code, globs),
            keep_out_of_docs=_kept_out(item.get("keep_out_of_docs", []), fields),
        )
        result.matches[name] = len(code.matching(globs))
        if reason := str(item.get("why", "")).strip():
            result.why[name] = reason

    doc_files = set(docs.docs())
    mappable = set(human_docs(docs))
    for item in raw.get("mappings", []):
        path = str(item.get("docs", "")).removeprefix("./")
        if path not in doc_files:
            result.dropped.append(f"mapping {path!r}: no such documentation file")
            continue
        if path not in mappable:
            result.dropped.append(f"mapping {path!r}: a file for AI agents (`docnevis ai-docs`)")
            continue
        facts = [
            n for n in (_snake(str(f)) for f in item.get("facts", [])) if n in result.fact_types
        ]
        if not facts:
            result.dropped.append(f"mapping {path!r}: none of its fact types were kept")
            continue
        if (reason := str(item.get("why", "")).strip()) and path not in result.why:
            result.why[path] = reason
        existing = next((m for m in result.mappings if m.docs == path), None)
        if existing is not None:
            existing.facts = list(dict.fromkeys([*existing.facts, *facts]))
        else:
            result.mappings.append(Mapping(docs=path, facts=list(dict.fromkeys(facts))))
    return result


def _kept_out(raw: Any, fields: list[str]) -> dict[str, str | bool | list[str | bool]]:
    """The proposed field values of items meant to stay out of the docs, for its fields."""
    out: dict[str, list[str | bool]] = {}
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        field, value = str(item.get("field", "")).strip(), str(item.get("value", "")).strip()
        if field in fields and field != "name" and value:
            out.setdefault(field, []).append(value)
    return {f: v[0] if len(v) == 1 else v for f, v in out.items()}


def _scope(scope: str, fields: list[str], code: Inventory, globs: list[str]) -> str | None:
    """The proposed scope, if it fits: per package only where the kind's files really lie in
    several packages; a field only when the kind has it."""
    if scope == "package":
        return scope if len(_packages_of(code, globs)) > 1 else None
    return scope if scope in fields and scope != "name" else None


def _packages_of(code: Inventory, globs: list[str]) -> set[str]:
    """The packages the files a kind looks in belong to (see read.packages)."""
    packages = Packages(set(code.files), code.read)
    return {packages.of(path) for path in code.matching(globs)}


def ollama_running(base_url: str = "http://localhost:11434") -> bool:
    try:
        OllamaProvider("local", base_url, timeout=3).list_models()
    except (ProviderUnavailable, OSError, ValueError):
        return False
    return True


def detect_llm(claude: ClaudeChoice = "auto", local: bool | None = None) -> LLMConfig:
    """Build an llm section from what is available on this machine."""
    provider: ProviderType | None = None if claude == "none" else "anthropic"
    if local is None:
        # With a Claude key set, Claude does everything: a GitHub runner can reach it, and a
        # laptop's CPU is slow for local models. Ollama is chosen by itself only without one.
        has_key = any(os.environ.get(v) for v in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"))
        use_local = not (provider and has_key) and ollama_running()
    else:
        use_local = local
    if provider is None and not use_local:
        raise ValueError(
            "no AI available. Set ANTHROPIC_API_KEY (or run `ant auth login`) for Claude, or "
            "start Ollama (`ollama serve`) for local models, then run init again; --no-ai "
            "writes a config without AI."
        )
    return default_llm(claude_provider=provider, local=use_local)


def _ask(router: Router, prompt: str, system: str, schema: dict[str, Any]) -> tuple[Any, str]:
    response = router.complete(
        "rules", prompt, system=system, json_schema=schema, prompt_version=PROMPT_VERSION
    )
    return response.data or {}, response.model


def propose(router: Router, code: Inventory, docs: Inventory) -> tuple[Proposal, str]:
    """Ask the AI for fact types and mappings, showing it every file and every doc.

    A repository that fits in one request gets one call. A bigger one is read in parts:
    one call per part of the file list, one call to merge the results, and one call per
    part of the documentation to map docs to the merged fact types.
    """
    budget = router.input_budget("rules") - PROMPT_MARGIN_TOKENS
    overview = build_overview(code, docs, budget)
    if estimate_tokens(overview) <= budget:
        raw, model = _ask(router, overview, SYSTEM, PROPOSAL_SCHEMA)
        proposal = check_proposal(raw, code, docs)
        proposal.calls = 1
        return proposal, model

    calls = 0
    context = repo_context(code, budget)
    room = max(budget - estimate_tokens(context), budget // 4)
    path_groups = split_to_fit(code.files, room)
    candidates: list[Any] = []
    model = ""
    for i, group in enumerate(path_groups, 1):
        prompt = "\n".join([context, "", f"## File paths (part {i} of {len(path_groups)})", *group])
        raw, model = _ask(router, prompt, SYSTEM_PART, FACT_TYPES_SCHEMA)
        candidates += raw.get("fact_types", [])
        calls += 1

    merge_prompt = "\n".join(
        [context, "", "## Proposed fact types", json.dumps(candidates, indent=1)]
    )
    raw, model = _ask(router, merge_prompt, SYSTEM_MERGE, FACT_TYPES_SCHEMA)
    fact_types = raw.get("fact_types", [])
    calls += 1

    facts_text = "## Fact types\n" + json.dumps(
        [{"name": f.get("name"), "describe": f.get("describe")} for f in fact_types], indent=1
    )
    mappings: list[Any] = []
    doc_room = max(budget - estimate_tokens(facts_text), budget // 4)
    doc_groups = split_to_fit(doc_blocks(docs), doc_room)
    for i, group in enumerate(doc_groups, 1):
        prompt = "\n".join([facts_text, "", f"# Documentation (part {i} of {len(doc_groups)})"])
        raw, model = _ask(router, prompt + "\n" + "\n".join(group), SYSTEM_MAP, MAPPINGS_SCHEMA)
        mappings += raw.get("mappings", [])
        calls += 1

    proposal = check_proposal({"fact_types": fact_types, "mappings": mappings}, code, docs)
    proposal.calls = calls
    return proposal, model


def make_config(
    llm: LLMConfig,
    proposal: Proposal,
    *,
    docs_repo: str = ".",
    docs_root: str = "docs/",
    settings: ScanSettings | None = None,
) -> Config:
    settings = settings or ScanSettings()
    return Config(
        code=CodeConfig(max_file_bytes=settings.max_file_bytes),
        docs=DocsConfig(
            repo=docs_repo,
            root=docs_root,
            extensions=list(settings.doc_extensions),
            include=list(settings.doc_include),
        ),
        llm=llm,
        fact_types=proposal.fact_types,
        mappings=proposal.mappings,
    )


def guess_docs_root(docs: Inventory) -> str:
    return "docs/" if any(f.startswith("docs/") for f in docs.docs()) else "./"


def render(config: Config, generated_by: str, why: dict[str, str] | None = None) -> str:
    """The config file, with why each fact type, mapping and generated section was chosen
    as a comment above it."""
    header = (
        "# DocNevis configuration.\n"
        f"# Generated by `docnevis init` on {date.today().isoformat()} ({generated_by}).\n"
        "# Review it: the AI proposed fact_types and mappings, and DocNevis kept only those\n"
        "# whose globs match real files and whose docs exist.\n\n"
    )
    return header + _with_reasons(dump_config(config), why or {})


def _comment(indent: str, text: str) -> list[str]:
    return [f"{indent}# {line}" for line in textwrap.wrap(text, 88 - len(indent))]


def _with_reasons(text: str, why: dict[str, str]) -> str:
    """Comments above the lines that start a fact type (`  name:` under fact_types), a
    mapping (`- docs: path`) or a generated section (`- id: region`)."""
    out: list[str] = []
    section = ""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line and not line.startswith(" "):
            section = line.split(":", 1)[0]
        if section == "fact_types" and (m := re.match(r"^  ([A-Za-z0-9_]+):\s*$", line)):
            out += _comment("  ", why.get(m.group(1), ""))
        elif m := re.match(r"^(\s*)- docs: (.+?)\s*$", line):
            path = m.group(2).strip("'\"")
            # A doc kept in the code repository (`in: code` on the next line) is named
            # "code:<path>" while init runs.
            if i + 1 < len(lines) and re.match(r"^\s+in: code\s*$", lines[i + 1]):
                path = CODE_PREFIX + path
            out += _comment(m.group(1), why.get(path, ""))
        elif m := re.match(r"^(\s*)- id: (.+?)\s*$", line):
            out += _comment(m.group(1), why.get("#" + m.group(2).strip("'\""), ""))
        out.append(line)
    return "\n".join(out)


def write_config(path: Path, text: str, *, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists (use --force to replace it)")
    write_text(path, text)


def docs_inventory(code: Inventory, docs_path: Path | None) -> Inventory:
    if docs_path is None or docs_path.resolve() == code.root:
        return code
    return Inventory.scan(docs_path, code.settings)


def init_docs(code: Inventory, docs_path: Path | None) -> Inventory:
    """The docs `init` may map: with docs in a repository of their own, also the docs kept
    next to the code (its README, a docs folder), named "code:<path>" and written to the
    config as `in: code` mappings."""
    docs = docs_inventory(code, docs_path)
    if docs.root == code.root:
        return docs
    return DocsView.join(docs, code, human_docs(code), CODE_PREFIX)


def docs_view(config: Config, code: Inventory, docs_path: Path | None) -> tuple[Config, Inventory]:
    """The config and the docs of a run. With docs in a separate repository, mappings marked
    `in: code` (a README next to the code) are read from the code repository, named
    "code:<path>" (see `Config.with_code_docs`)."""
    docs = docs_inventory(code, docs_path)
    if docs.root == code.root:
        return config, docs
    in_code = [m.docs for m in config.mappings if m.in_repo == "code"]
    return config.with_code_docs(), DocsView.join(docs, code, in_code, CODE_PREFIX)


def scan_settings(config: Config) -> ScanSettings:
    return ScanSettings.create(
        max_file_bytes=config.code.max_file_bytes,
        doc_extensions=config.docs.extensions,
        doc_include=config.docs.include,
    )
