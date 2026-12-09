"""Write docs for code that has none: plan pages, write prose from the code, and build reference
sections from facts as managed regions so they stay up to date.

Every fact type that no doc covers gets a page. Reference tables and lists are rendered from
facts (no AI), so every fact is documented; prose is written by AI from the code and may only
use names found in the material it was shown.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from docnevis.config import CODE_PREFIX, Column, Config, ManagedRegion, Mapping
from docnevis.docformat import (
    FORMAT_NAMES,
    Format,
    Heading,
    built_reference,
    doc_format,
    heading_lines,
    region_markers,
    render_heading,
)
from docnevis.formats import read_json
from docnevis.impact import analyze, item_mentions, named_kinds
from docnevis.init import human_docs, repo_context
from docnevis.llm.base import estimate_tokens
from docnevis.llm.router import Router, ask
from docnevis.managed import render_region
from docnevis.read.claims import read_claims
from docnevis.read.evidence import has_whole_name
from docnevis.read.facts import FactSet
from docnevis.repo import Inventory
from docnevis.write.grounding import (
    commentary,
    fix_nested_quotes,
    project_words,
    ungrounded_names,
    without_commentary,
    words,
)

PLAN_VERSION = "plan-docs-v3"
PAGE_VERSION = "write-page-v1"
PROMPT_MARGIN_TOKENS = 6_000
EXCERPT_LINES = 40

PLAN_SYSTEM = """\
You plan the documentation of a software project that has little or none. You get an
overview of the code and the kinds of facts DocNevis found in it, with their names.

Propose a small set of {format} pages that a new user and a new contributor would need.
- Every fact type listed must belong to at least one page (fact_types), and each page needs a
  reference section for each of its fact types: kind "reference" with that fact_type, a
  template ("table" or "list"), and for tables the columns (header, field) from the fields
  given. References are generated from the code and kept up to date automatically.
- Add "prose" sections (overview, usage, how it works) where they help; "about" says what
  each should cover and names the files it is written from, as exact paths from the overview
  (the writer is shown those files and the code of the page's facts, nothing else).
- Paths: README{suffix} (only if it does not exist yet) or files under docs/ ending in
  {suffix}. Do not use existing paths. One page per topic; no more pages than needed.
- summary: the page's first sentence, as its readers see it. For a README, what the project
  is ("kvstore is a small key-value store in C."); for another page, what it gives the reader
  ("Every subcommand and option, with its arguments and defaults."). Never a list of the
  page's contents ("What kvstore is, how to build it, and how to run it.")."""

PAGE_SYSTEM = """\
You write one page of a project's documentation from its code. You get the page plan, the
facts on this page, and the code that defines them.

Write each prose section listed: clear, accurate, and short. Describe only what the code
shown supports. Use code formatting only for names that appear in the code or facts shown.
Do not write the reference sections (tables and lists); they are generated. Do not repeat
the section heading in the body. Write in {format}."""

PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "pages": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "title": {"type": "string"},
                    "summary": {"type": "string"},
                    "fact_types": {"type": "array", "items": {"type": "string"}},
                    "sections": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "heading": {"type": "string"},
                                "kind": {"type": "string", "enum": ["prose", "reference"]},
                                "about": {"type": "string"},
                                "fact_type": {"type": "string"},
                                "template": {"type": "string", "enum": ["table", "list", ""]},
                                "columns": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "header": {"type": "string"},
                                            "field": {"type": "string"},
                                        },
                                        "required": ["header", "field"],
                                        "additionalProperties": False,
                                    },
                                },
                            },
                            "required": [
                                "heading",
                                "kind",
                                "about",
                                "fact_type",
                                "template",
                                "columns",
                            ],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["path", "title", "summary", "fact_types", "sections"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["pages"],
    "additionalProperties": False,
}

PAGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "sections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"heading": {"type": "string"}, "body": {"type": "string"}},
                "required": ["heading", "body"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["sections"],
    "additionalProperties": False,
}

_SLUG = re.compile(r"[^a-z0-9]+")

SectionStatus = Literal["written", "generated", "dropped"]


@dataclass
class PageSection:
    heading: str
    kind: Literal["prose", "reference"]
    about: str = ""
    fact_type: str = ""
    template: str = "table"
    columns: list[tuple[str, str]] = field(default_factory=list)
    body: str = ""
    status: SectionStatus = "written"
    note: str = ""


@dataclass
class Page:
    path: str
    title: str
    summary: str
    fact_types: list[str]
    sections: list[PageSection]
    text: str = ""
    regions: list[ManagedRegion] = field(default_factory=list)


@dataclass
class GenerateResult:
    # True when the pages follow the layout `docnevis init` saved.
    from_layout: bool = False
    pages: list[Page] = field(default_factory=list)
    mappings: list[Mapping] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    target_types: list[str] = field(default_factory=list)


def undocumented_types(config: Config, facts: FactSet, docs: Inventory | None = None) -> list[str]:
    """Fact types that have facts and no doc covers: no doc is mapped to them, or (with
    `docs`) the docs mapped to them name none of their items (a stub README `init` mapped
    to the routes, which lists none of them)."""
    covered: set[str] = set()
    for m in config.mappings:
        for t in m.facts:
            if docs is None or t in covered:
                covered.add(t)
                continue
            try:
                text = docs.read(m.docs)
            except (OSError, KeyError, UnicodeDecodeError):
                continue
            if built_reference(text):
                covered.add(t)
                continue
            where = item_mentions(text, doc_format(m.docs))
            if any(has_whole_name(f.name, where) for f in facts.of_type(t)):
                covered.add(t)
    return [t for t in config.fact_types if t not in covered and facts.of_type(t)]


def _slug(text: str) -> str:
    return _SLUG.sub("-", text.lower()).strip("-") or "section"


SUFFIXES: dict[Format, str] = {"md": ".md", "rst": ".rst", "adoc": ".adoc"}


def project_format(docs: Inventory) -> Format:
    """The format most of the project's docs use (Markdown when it has none), so new pages
    match them. Files for AI agents (AGENTS.md, cards, llms files) are always Markdown and do
    not count."""
    counts: dict[Format, int] = {}
    for path in human_docs(docs):
        if path.startswith(CODE_PREFIX) or PurePosixPath(path).suffix.lower() == ".txt":
            continue
        fmt = doc_format(path)
        counts[fmt] = counts.get(fmt, 0) + 1
    return max(counts, key=lambda f: (counts[f], f == "md"), default="md")


# A page summary that lists the page's contents ("What kvstore is, how to build it, ...",
# "Project overview, installation, quick start and ...") instead of opening the page.
_CONTENTS = re.compile(r"^(?:what\b[^.]*\bis\b[^.]*,|(?:project |an? )?overview\b[^.]*,)", re.I)


def _check_plan(
    raw: dict[str, Any],
    config: Config,
    targets: list[str],
    existing: set[str],
    fmt: Format = "md",
) -> tuple[list[Page], list[str]]:
    pages: list[Page] = []
    problems: list[str] = []
    for item in raw.get("pages", []):
        path = str(item.get("path", "")).strip().removeprefix("./")
        pure = PurePosixPath(path)
        if path in existing or any(p.path == path for p in pages):
            problems.append(f"{path}: already exists")
            continue
        suffix = SUFFIXES[fmt]
        if pure.suffix != suffix or ".." in pure.parts or pure.is_absolute():
            problems.append(f"{path}: must be a relative {suffix} path")
            continue
        if path != f"README{suffix}" and pure.parts[0] != "docs":
            problems.append(f"{path}: must be README{suffix} or under docs/")
            continue
        types = [t for t in item.get("fact_types", []) if t in targets]
        sections = []
        for s in item.get("sections", []):
            kind: Literal["prose", "reference"] = (
                "reference" if s.get("kind") == "reference" else "prose"
            )
            fact_type = str(s.get("fact_type", ""))
            if kind == "reference" and fact_type not in types:
                problems.append(
                    f"{path}: reference section for unknown or off-page type {fact_type!r}"
                )
                continue
            fields = [
                "name",
                "display",
                *(config.fact_types[fact_type].fields if fact_type else []),
            ]
            columns = [
                (str(c["header"]), str(c["field"]))
                for c in s.get("columns", [])
                if str(c.get("field")) in fields
            ]
            sections.append(
                PageSection(
                    heading=str(s.get("heading", "")).strip() or fact_type or "Overview",
                    kind=kind,
                    about=str(s.get("about", "")),
                    fact_type=fact_type,
                    template=str(s.get("template") or "table"),
                    columns=columns,
                    status="generated" if kind == "reference" else "written",
                )
            )
        for t in types:
            if not any(s.kind == "reference" and s.fact_type == t for s in sections):
                sections.append(
                    PageSection(
                        t.replace("_", " ").title(), "reference", fact_type=t, status="generated"
                    )
                )
        if not types:
            problems.append(f"{path}: covers none of the undocumented fact types")
            continue
        summary = str(item.get("summary", "")).strip()
        if _CONTENTS.match(summary):
            # A list of the page's contents is not an opening sentence; left out if it stays.
            problems.append(
                f"summary: {path}'s summary lists what the page covers ({summary!r}); write its "
                "first sentence as readers see it"
            )
            summary = ""
        pages.append(
            Page(
                path,
                str(item.get("title", "")).strip() or path,
                summary,
                types,
                sections,
            )
        )
    covered = {t for p in pages for t in p.fact_types}
    missing = [t for t in targets if t not in covered]
    if missing:
        problems.append(f"no page covers: {', '.join(missing)}")
    return pages, problems


# The page plan `docnevis init` proposed and showed, in the docs repo; `generate` follows it.
# A path inside the repository: written with / on every system.
LAYOUT_FILE = PurePosixPath(".docnevis") / "layout.json"
LAYOUT_VERSION = 1


def layout_json(pages: list[Page]) -> str:
    """A page plan as `docnevis init` saves it (the plan's own answer format)."""
    data = {
        "version": LAYOUT_VERSION,
        "pages": [
            {
                "path": p.path,
                "title": p.title,
                "summary": p.summary,
                "fact_types": p.fact_types,
                "sections": [
                    {
                        "heading": s.heading,
                        "kind": s.kind,
                        "about": s.about,
                        "fact_type": s.fact_type,
                        "template": s.template,
                        "columns": [{"header": h, "field": f} for h, f in s.columns],
                    }
                    for s in p.sections
                ],
            }
            for p in pages
        ],
    }
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def load_layout(docs_root: Path) -> dict[str, Any] | None:
    return read_json(
        docs_root / LAYOUT_FILE,
        current=LAYOUT_VERSION,
        if_deleted="`docnevis generate` plans the pages again",
    )


def plan_pages(
    router: Router,
    config: Config,
    code: Inventory,
    facts: FactSet,
    targets: list[str],
    existing: set[str],
    fmt: Format = "md",
) -> tuple[list[Page], list[str]]:
    budget = router.input_budget("write") - PROMPT_MARGIN_TOKENS
    kinds = {
        t: {
            "describe": config.fact_types[t].describe,
            "fields": config.fact_types[t].fields,
            "names": [f.name for f in facts.of_type(t)],
        }
        for t in targets
    }
    prompt = (
        repo_context(code, budget // 2)
        + "\n\n# Fact types without docs\n"
        + json.dumps(kinds, indent=1)
        + "\n\n# Existing docs\n"
        + ("\n".join(sorted(existing)) or "(none)")
    )
    options: dict[str, Any] = {
        "system": PLAN_SYSTEM.format(format=FORMAT_NAMES[fmt], suffix=SUFFIXES[fmt]),
        "json_schema": PLAN_SCHEMA,
        "prompt_version": PLAN_VERSION,
    }
    problems: list[str] = []
    pages: list[Page] = []
    for attempt in range(2):
        response, bad = ask(router, "write", prompt, **options)
        if response is None:
            pages, problems = [], [bad]
        else:
            pages, problems = _check_plan(response.data or {}, config, targets, existing, fmt)
        if not problems:
            return pages, []
        if attempt == 0:
            prompt += (
                "\n\nYour previous plan had problems:\n- " + "\n- ".join(problems) + "\nFix them."
            )
    return pages, problems


def _excerpts(page: Page, facts: FactSet, code: Inventory, budget: int) -> str:
    """The code that defines the page's facts: whole files when they fit, else windows."""
    files: dict[str, list[int]] = {}
    for t in page.fact_types:
        for fact in facts.of_type(t):
            for ev in fact.evidence[:1]:
                files.setdefault(ev.file, []).append(ev.line)
    # Files the plan names for its prose ("how storage.py finds the default file"): shown
    # too, or the writer could only say it was not shown them.
    plan = " ".join([page.summary, *(s.about for s in page.sections if s.kind == "prose")])
    names: dict[str, list[str]] = {}
    for path in code.files:
        names.setdefault(PurePosixPath(path).name, []).append(path)
    for path in code.files:
        base = PurePosixPath(path).name
        named = re.search(rf"(?<![\w/.-]){re.escape(path)}(?![\w/-])", plan) or (
            len(names[base]) == 1
            and "." in base
            and re.search(rf"(?<![\w/.-]){re.escape(base)}(?![\w-])", plan)
        )
        if named and path not in files:
            files[path] = [1]
    parts, used = [], 0
    for path, lines in sorted(files.items()):
        text = code.read(path)
        cost = estimate_tokens(text)
        if used + cost <= budget:
            parts.append(f"### {path}\n````\n{text}\n````")
            used += cost
            continue
        all_lines = text.splitlines()
        windows = []
        for line in sorted(set(lines)):
            lo, hi = max(1, line - EXCERPT_LINES // 4), min(len(all_lines), line + EXCERPT_LINES)
            windows.append(f"lines {lo}-{hi}:\n" + "\n".join(all_lines[lo - 1 : hi]))
        chunk = f"### {path}\n````\n" + "\n...\n".join(windows) + "\n````"
        if used + estimate_tokens(chunk) <= budget:
            parts.append(chunk)
            used += estimate_tokens(chunk)
    return "\n\n".join(parts)


def _render_reference(
    section: PageSection, page: Page, facts: FactSet, config: Config, root: Path
) -> tuple[list[str], ManagedRegion]:
    region = ManagedRegion(
        id=f"{_slug(PurePosixPath(page.path).stem)}-{_slug(section.fact_type)}",
        fact_type=section.fact_type,
        template=section.template if section.template in ("table", "list") else "table",
        columns=[
            Column(
                header=h,
                value="`{{ name }}`"
                if f == "name"
                else "{{ display }}"
                if f == "display"
                else f"{{{{ fields.{f} }}}}",
            )
            for h, f in section.columns
        ],
        order="name",
    )
    fmt = doc_format(page.path)
    body = render_region(
        region,
        facts.of_type(section.fact_type),
        config.fact_types[section.fact_type].fields,
        [],
        {},
        root,
        fmt,
    )
    begin, end = region_markers(fmt, region.id)
    return [begin, *body, end], region


def _render_page(page: Page, facts: FactSet, config: Config, root: Path) -> str:
    """The page in its format: the title, the summary, then each section that was kept."""
    fmt = doc_format(page.path)
    title_style = Heading(0, 1, "", style="/=") if fmt == "rst" else None
    section_style = Heading(0, 2, "", style="-") if fmt == "rst" else None
    lines = [*render_heading(fmt, title_style, 1, page.title), ""]
    if page.summary:
        lines += [page.summary, ""]
    page.regions = []
    for section in page.sections:
        if section.status == "dropped":
            continue
        lines += [*render_heading(fmt, section_style, 2, section.heading), ""]
        if section.kind == "reference":
            block, region = _render_reference(section, page, facts, config, root)
            page.regions.append(region)
            lines += [*block, ""]
        else:
            lines += [*section.body.splitlines(), ""]
    return "\n".join(lines).rstrip("\n") + "\n"


def write_page(router: Router, config: Config, page: Page, facts: FactSet, code: Inventory) -> Page:
    budget = router.input_budget("write") - PROMPT_MARGIN_TOKENS
    material = _excerpts(page, facts, code, budget)
    page_facts = {
        t: [{"name": f.name, "fields": f.fields} for f in facts.of_type(t)] for t in page.fact_types
    }
    prose = [s for s in page.sections if s.kind == "prose"]
    if prose:
        plan = {
            "path": page.path,
            "title": page.title,
            "summary": page.summary,
            "sections": [{"heading": s.heading, "about": s.about} for s in prose],
        }
        prompt = (
            f"Page plan:\n{json.dumps(plan, indent=1)}\n\n"
            f"Facts:\n{json.dumps(page_facts, indent=1)}\n\nCode:\n\n{material}"
        )
        material_words = (
            words(material)
            | words(json.dumps(page_facts))
            | words(" ".join(code.files))
            | words(page.title + " " + page.summary)
            | project_words(code)
        )
        options: dict[str, Any] = {
            "system": PAGE_SYSTEM.format(format=FORMAT_NAMES[doc_format(page.path)]),
            "json_schema": PAGE_SCHEMA,
            "prompt_version": PAGE_VERSION,
        }
        problems: dict[str, list[str]] = {}
        bodies: dict[str, str] = {}
        for attempt in range(2):
            response, bad = ask(router, "write", prompt, **options)
            if response is None:
                bodies = {}
                if attempt == 0:
                    prompt += f"\n\nYour previous answer was rejected: {bad}."
                    continue
                break
            bodies = {
                str(s["heading"]).strip(): str(s["body"]).strip()
                for s in (response.data or {}).get("sections", [])
            }
            problems = {
                sec.heading: ungrounded_names(bodies.get(sec.heading, ""), material_words)
                for sec in prose
            }
            problems = {h: spans for h, spans in problems.items() if spans}
            remarks = {
                sec.heading: commentary(bodies.get(sec.heading, ""))
                for sec in prose
                if commentary(bodies.get(sec.heading, ""))
            }
            if (not problems and not remarks) or attempt == 1:
                break
            feedback = ""
            if problems:
                listing = "\n".join(f"- {h}: {', '.join(spans)}" for h, spans in problems.items())
                feedback += (
                    "\n\nSome code-formatted text is not in the code you were shown:\n"
                    f"{listing}\nRemove it or replace it with what the code really has."
                )
            if remarks:
                listing = "\n".join(f"- {h}: {' '.join(r)}" for h, r in remarks.items())
                feedback += (
                    "\n\nThese sentences talk about what you were shown instead of the "
                    f"project; readers never saw it:\n{listing}\nLeave them out."
                )
            prompt += feedback + "\nAnswer again with all sections."
        for section in prose:
            body = bodies.get(section.heading, "")
            if not body:
                section.status, section.note = "dropped", "no text was written"
            elif section.heading in problems:
                section.status = "dropped"
                spans = ", ".join(problems[section.heading])
                section.note = f"used {spans}, which is not in the code it was shown"
            else:
                # Last resort after the retry: drop sentences about the writer's own input.
                section.body = fix_nested_quotes(without_commentary(body))
    page.text = _render_page(page, facts, config, code.root)
    return page


def generate_docs(
    router: Router,
    config: Config,
    code: Inventory,
    docs: Inventory,
    facts: FactSet,
    *,
    recheck: bool = True,
) -> GenerateResult:
    targets = undocumented_types(config, facts, docs)
    result = GenerateResult(target_types=targets)
    if not targets:
        return result
    existing = set(docs.files)
    fmt = project_format(docs)
    pages: list[Page] = []
    saved = load_layout(docs.root)
    if saved is not None:
        # The layout `docnevis init` showed: followed while it still fits. Kinds its pages do
        # not cover (a page left out in init's review, a kind added since) are planned below.
        pages, problems = _check_plan(saved, config, targets, existing, fmt)
        # A summary written as a list of contents is just left out of a saved page.
        problems = [p for p in problems if not p.startswith(("no page covers", "summary:"))]
        if problems:
            result.problems.append(
                f"The saved layout ({LAYOUT_FILE}) no longer fits ({'; '.join(problems)}); "
                "the pages were planned again."
            )
            pages = []
        else:
            result.from_layout = True
    covered = {t for p in pages for t in p.fact_types}
    rest = [t for t in targets if t not in covered]
    if rest:
        taken = existing | {p.path for p in pages}
        more, problems = plan_pages(router, config, code, facts, rest, taken, fmt)
        pages += more
        result.problems += problems
    for page in pages:
        write_page(router, config, page, facts, code)
        result.pages.append(page)
        result.mappings.append(_mapping(page, config, facts))
    if recheck:
        _recheck(router, config, result, facts, code.root)
    return result


def _recheck(
    router: Router, config: Config, result: GenerateResult, facts: FactSet, root: Path
) -> None:
    """Re-read the new pages; drop a prose section that names something the code lacks."""
    checked = config.model_copy(update={"mappings": [*config.mappings, *result.mappings]})
    texts = {p.path: p.text for p in result.pages}
    claims, _ = read_claims(router, checked, list(texts), texts.__getitem__, facts)
    findings = analyze(checked, facts, claims, {k: v.splitlines() for k, v in texts.items()})
    for page in result.pages:
        bad = [f for f in findings if f.kind == "unknown" and f.doc == page.path]
        if not bad:
            continue
        lines = page.text.splitlines()
        heads = [h for h in heading_lines(lines, doc_format(page.path)) if h.level == 2]
        for f in bad:
            above = [h for h in heads if h.line <= f.first]
            heading = above[-1].text if above else ""
            for section in page.sections:
                if section.kind == "prose" and section.heading.strip() == heading:
                    section.status = "dropped"
                    section.note = f"the re-check found {', '.join(f.names)}, which the code lacks"
        page.text = _render_page(page, facts, config, root)
    result.mappings = [_mapping(p, config, facts) for p in result.pages]


def _mapping(page: Page, config: Config, facts: FactSet) -> Mapping:
    """A new page's mapping: the kinds it was written for, and every other kind it names
    items of (a usage page that lists the search flags), so checks read it for those too."""
    extra = named_kinds(config, facts, page.path, page.text.splitlines(), set(page.fact_types))
    return Mapping(docs=page.path, facts=[*page.fact_types, *extra], managed=page.regions)
