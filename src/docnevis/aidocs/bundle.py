"""Build all docs for AI agents for a repository, and tell which ones are out of date."""

from __future__ import annotations

import os
import re
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from docnevis.aidocs.agents import (
    AGENTS_FILE,
    AI_REGIONS,
    CLAUDE_FILE,
    UnusableAnswer,
    ai_parts_source,
    build_agents_md,
    build_claude_md,
    current_ai_parts,
    region_source,
    render_sections,
    set_region_source,
    write_ai_parts,
)
from docnevis.aidocs.cards import (
    Card,
    card_module,
    card_path,
    card_purpose,
    card_source,
    fingerprint,
    moved_card,
    write_card,
)
from docnevis.aidocs.llms import (
    LLMS_FILE,
    LLMS_FULL_FILE,
    Entry,
    build_llms_full,
    build_llms_txt,
    first_paragraph,
    owned,
    plain,
    short,
    title_of,
)
from docnevis.aidocs.modules import Module, code_files, detect_modules
from docnevis.config import CODE_PREFIX, STATE_DIR, Config, cards_route
from docnevis.docformat import doc_format
from docnevis.llm.base import BudgetExceeded
from docnevis.llm.router import Router
from docnevis.managed import find_regions
from docnevis.read.facts import FactSet
from docnevis.refresh import Refresh
from docnevis.repo import Inventory
from docnevis.workflow import branch_of
from docnevis.write.grounding import project_words

GENERATED_FILES = (AGENTS_FILE, CLAUDE_FILE, "llms.txt", "llms-full.txt")


@dataclass
class AIDocsResult:
    # Path in the code repo -> new content, only for files that change.
    files: dict[str, str] = field(default_factory=dict)
    # Every file the bundle covers, changed or not.
    covered: list[str] = field(default_factory=list)
    # Files that are missing or out of date (in a check, they may not be rebuilt).
    stale: list[str] = field(default_factory=list)
    # Generated files to delete (cards of modules that no longer exist).
    removed: list[str] = field(default_factory=list)
    # Module slug -> card purpose, for AGENTS.md and llms.txt.
    purposes: dict[str, str] = field(default_factory=dict)
    dropped: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    modules: list[Module] = field(default_factory=list)


def doc_link(config: Config, code_root: Path, docs_root: Path) -> Any:
    """How to link a doc from the code repo: a relative path, or a URL to the docs repo."""
    repo = config.docs.repo
    if repo in (".", "") or docs_root.resolve() == code_root.resolve():
        return lambda path: path
    url = repo if re.match(r"^https?://", repo) else f"https://{repo}"
    if re.match(r"^https://(github\.com|gitlab\.com)/", url):
        branch = branch_of(config.docs, docs_root)
        return lambda path: f"{url.rstrip('/')}/blob/{branch}/{path}"
    # Links always use forward slashes (os.path.relpath gives `..\\docs` on Windows).
    rel = Path(os.path.relpath(docs_root, code_root)).as_posix()
    return lambda path: str(PurePosixPath(rel) / path)


def ai_docs_present(config: Config, code_root: Path) -> bool:
    """Whether a repo uses DocNevis's AI docs (created once with `docnevis ai-docs --write`).
    Checks and runs keep them current only then, so they never appear uninvited."""
    agents = code_root / AGENTS_FILE
    if agents.is_file() and "docnevis:begin id=agents-" in agents.read_text(encoding="utf-8"):
        return True
    llms = code_root / LLMS_FILE
    if llms.is_file() and owned(llms.read_text(encoding="utf-8")):
        return True
    return (code_root / config.ai_docs.out.rstrip("/") / "cards").is_dir()


def ai_code_files(config: Config, code: Inventory) -> list[str]:
    out = config.ai_docs.out.rstrip("/")
    return code_files(code, [out, *GENERATED_FILES, ".docnevis.yml", STATE_DIR])


def build_ai_docs(
    router: Router | None,
    config: Config,
    code: Inventory,
    docs: Inventory,
    facts: FactSet,
    refresh: Refresh | None = None,
    removed: set[str] | None = None,
    renamed: dict[str, str] | None = None,
) -> AIDocsResult:
    """With router None, only the parts that need no AI are refreshed (for checks). With
    `refresh`, the named cards and AGENTS.md parts are written again from scratch, past the
    stored fingerprints and the answer cache."""
    settings = config.ai_docs
    result = AIDocsResult()
    result.modules = detect_modules(ai_code_files(config, code), settings.cards.max_module_files)
    docs_link = doc_link(config, code.root, docs.root)

    def link(path: str) -> str:
        # Docs kept in the code repo ("code:README.md") are next to the AI docs.
        return path.removeprefix(CODE_PREFIX) if path.startswith(CODE_PREFIX) else docs_link(path)

    blind = {name for name, ft in config.fact_types.items() if not code.matching(ft.look_in)}

    def current(path: str) -> str | None:
        target = code.root / path
        return target.read_text(encoding="utf-8") if target.is_file() else None

    if settings.cards.enabled:
        route = cards_route(config)
        if router is not None and route is not None:
            router.config.route["cards"] = route
        _add_cards(router, config, code, facts, result, current, refresh, removed, renamed)

    if settings.agents_md:
        result.covered.append(AGENTS_FILE)
        existing = current(AGENTS_FILE)
        ai_parts = None
        source = None
        if router is not None:
            # Rewritten only when what the AI would be shown changed, so a run without the
            # answer cache (a fresh CI runner) does not reword them.
            source = ai_parts_source(router, config, code, facts)
            again = refresh is not None and refresh.agents()
            if (
                again
                or existing is None
                or any(region_source(existing, r) != source for r in AI_REGIONS)
            ):
                try:
                    # Asked again: from scratch, so a wrong answer is not carried over.
                    previous = "" if again else current_ai_parts(existing)
                    with router.fresh() if again else nullcontext():
                        ai_parts = write_ai_parts(
                            router,
                            config,
                            code,
                            facts,
                            previous=previous,
                            removed=removed,
                            renamed=renamed,
                        )
                except (BudgetExceeded, UnusableAnswer) as e:
                    result.problems.append(f"{AGENTS_FILE}: overview and commands not updated: {e}")
        if ai_parts is not None:
            overview, commands, dropped = ai_parts
            # Notes about the update itself ("AGENTS.md: ...") are problems; the rest are
            # commands left out.
            mine = f"{AGENTS_FILE}: "
            result.problems += [d for d in dropped if d.startswith(mine)]
            result.dropped += [d for d in dropped if not d.startswith(mine)]
            notes = _layout_notes(result, settings.out)
            bodies = render_sections(
                config, facts, result.modules, docs, link, overview, commands, notes, blind
            )
        else:
            notes = _layout_notes(result, settings.out)
            bodies = render_sections(
                config, facts, result.modules, docs, link, "", [], notes, blind
            )
            for key in ("agents-overview", "agents-commands"):
                bodies.pop(key)
        if existing is None and router is None:
            result.stale.append(AGENTS_FILE)  # missing; writing it needs AI
        else:
            text, problems = build_agents_md(existing, bodies)
            result.problems += [f"{AGENTS_FILE}: {p}" for p in problems]
            if ai_parts is not None and source is not None and not problems:
                for region_id in AI_REGIONS:
                    text = set_region_source(text, region_id, source)
            if text != existing:
                result.files[AGENTS_FILE] = text
        if settings.claude_md:
            result.covered.append(CLAUDE_FILE)
            claude = build_claude_md(current(CLAUDE_FILE))
            if claude is not None:
                result.files[CLAUDE_FILE] = claude
    if settings.llms_txt or settings.llms_full:
        agents_text = result.files.get(AGENTS_FILE) or current(AGENTS_FILE)
        _add_llms(result, config, code, docs, link, agents_text, current)
    result.stale += [p for p in [*result.files, *result.removed] if p not in result.stale]
    return result


def _layout_notes(result: AIDocsResult, out: str) -> dict[str, str]:
    notes = {}
    for m in result.modules:
        purpose = result.purposes.get(m.slug)
        if purpose:
            notes[m.slug] = f"{short(purpose)} ([card]({card_path(out, m)}))"
    return notes


def _add_cards(
    router: Router | None,
    config: Config,
    code: Inventory,
    facts: FactSet,
    result: AIDocsResult,
    current: Any,
    refresh: Refresh | None = None,
    removed: set[str] | None = None,
    renamed: dict[str, str] | None = None,
) -> None:
    settings = config.ai_docs
    wanted = {card_path(settings.out, m) for m in result.modules}
    project = project_words(code)
    stopped = False
    cards_dir = code.root / settings.out.rstrip("/") / "cards"
    # Cards of modules that are gone: a renamed folder's card is the start of its new card.
    orphans = {
        rel: text
        for old in (sorted(cards_dir.glob("*.md")) if cards_dir.is_dir() else [])
        if (rel := old.relative_to(code.root).as_posix()) not in wanted
        and card_source(text := old.read_text(encoding="utf-8"))
    }
    # First, in order, what each module needs (a renamed folder's card is claimed here).
    todo: list[tuple[Module, str, str, str | None, str | None, bool]] = []
    for module in result.modules:
        path = card_path(settings.out, module)
        result.covered.append(path)
        existing = current(path)
        moved_from = None
        if existing is None and (was := moved_card(module, orphans)) is not None:
            existing = orphans.pop(was)
            moved_from = card_module(existing)
        source = fingerprint(module, code.read)
        again = router is not None and refresh is not None and refresh.card(module, path)
        if (
            existing is not None
            and moved_from is None
            and card_source(existing) == source
            and not again
        ):
            result.purposes[module.slug] = card_purpose(existing)
            continue
        if router is None:
            result.stale.append(path)
            if existing is not None:
                result.purposes[module.slug] = card_purpose(existing)
            continue
        todo.append((module, path, source, existing, moved_from, again))

    def write(job: tuple[Module, str, str, str | None, str | None, bool]) -> Card:
        module, path, source, existing, moved_from, again = job
        assert router is not None
        # Asked again: from scratch and past the answer cache.
        with router.fresh() if again else nullcontext():
            return write_card(
                router,
                module,
                path,
                source,
                code.read,
                facts,
                settings.cards.max_tokens,
                project,
                previous=None if again else existing,
                removed=removed,
                moved_from=moved_from,
                renamed=renamed,
            )

    # Then the cards are written side by side, and used in the order of the modules.
    written = router.map("cards", todo, write) if router is not None else []
    for (module, path, *_), card in zip(todo, written, strict=True):
        if isinstance(card, BudgetExceeded):
            # Keep the cards written; the rest are listed as out of date.
            if not stopped:
                result.problems.append(
                    f"stopped writing cards: {card}. Raise llm.budget.max_usd_per_run and run again"
                )
            stopped = True
            result.stale.append(path)
            continue
        if isinstance(card, Exception):
            raise card
        result.problems += card.problems
        if card.text is None:
            result.dropped.append(f"{path} (no card passed the checks)")
            result.stale.append(path)
            continue
        result.files[path] = card.text
        result.purposes[module.slug] = card_purpose(card.text)
    if cards_dir.is_dir():
        for old in sorted(cards_dir.glob("*.md")):
            rel = old.relative_to(code.root).as_posix()
            if rel not in wanted and card_source(old.read_text(encoding="utf-8")):
                result.removed.append(rel)


READMES = ("README.md", "README.rst", "README.adoc", "README")


def project_name(code: Inventory) -> str:
    """The README's title, or the repository folder's name."""
    for readme in READMES:
        if readme in code.files:
            title = title_of(readme, code.read(readme))
            if title != readme:
                return title
    return code.root.name


def _summary(code: Inventory, agents_text: str | None) -> str:
    for readme in READMES:
        if readme in code.files:
            paragraph = first_paragraph(code.read(readme), doc_format(readme))
            if paragraph:
                return short(paragraph)
    if agents_text:
        regions, _ = find_regions(agents_text.split("\n"))
        overview = next((r for r in regions if r.id == "agents-overview"), None)
        if overview:
            return short(plain(" ".join(overview.body(agents_text.split("\n")))))
    return ""


def human_docs(config: Config, code: Inventory, docs: Inventory) -> list[tuple[str, str]]:
    """(path, text) of the human docs, READMEs first. When docs live apart, docs kept in the
    code repo are named "code:<path>", and the code repo's README is always among them."""
    out = config.ai_docs.out.rstrip("/") + "/"
    found = [
        (d, docs.read(d)) for d in docs.docs() if d not in GENERATED_FILES and not d.startswith(out)
    ]
    name = next((r for r in READMES if r in code.files), "README.md")
    readme = CODE_PREFIX + name
    separate = docs.root.resolve() != code.root.resolve()
    if separate and name in code.files and all(d != readme for d, _ in found):
        found.append((readme, code.read(name)))
    order = {readme: 0, **{r: 1 for r in READMES}}
    return sorted(found, key=lambda item: (order.get(item[0], 2), item[0]))


def _add_llms(
    result: AIDocsResult,
    config: Config,
    code: Inventory,
    docs: Inventory,
    link: Any,
    agents_text: str | None,
    current: Any,
) -> None:
    settings = config.ai_docs
    name = project_name(code)
    pages = human_docs(config, code, docs)

    entries = [
        Entry(title_of(p, t), link(p), short(first_paragraph(t, doc_format(p)))) for p, t in pages
    ]
    agent_entries = []
    if agents_text is not None:
        agent_entries.append(
            Entry(
                "AGENTS.md", AGENTS_FILE, "Guidance for AI coding agents: commands, layout, facts."
            )
        )
    card_texts = []
    for module in result.modules:
        path = card_path(settings.out, module)
        text = result.files.get(path) or current(path)
        if text:
            purpose = result.purposes.get(module.slug, "")
            agent_entries.append(Entry(f"{module.title} (context card)", path, short(purpose)))
            card_texts.append((path, text.split("---", 2)[-1].lstrip("\n")))
    sections = [("Docs", entries), ("For AI agents", agent_entries)]
    wanted: list[tuple[str, str]] = []
    if settings.llms_txt:
        wanted.append((LLMS_FILE, build_llms_txt(name, _summary(code, agents_text), sections)))
    if settings.llms_full:
        # Named as linked: the docs repo's pages by URL when it is separate.
        named = [(link(p), t) for p, t in pages]
        full_docs = [*named, *([(AGENTS_FILE, agents_text)] if agents_text else []), *card_texts]
        wanted.append((LLMS_FULL_FILE, build_llms_full(name, full_docs)))
    for path, text in wanted:
        result.covered.append(path)
        existing = current(path)
        if not owned(existing):
            result.problems.append(f"{path}: exists and was not made by DocNevis; left as it is")
            continue
        if text != existing:
            result.files[path] = text
