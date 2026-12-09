"""The `docnevis` command."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.progress import Progress
from rich.syntax import Syntax
from rich.table import Table

from docnevis import __version__
from docnevis.actioncheck import (
    ACTION,
    Check,
    GhError,
    check_github,
    check_workflow,
    find_workflows,
)
from docnevis.aidocs.bundle import ai_docs_present, build_ai_docs
from docnevis.annotations import commands, finding_annotations, relative_to
from docnevis.config import (
    CODE_PREFIX,
    CONFIG_NAME,
    Config,
    ConfigError,
    FactType,
    LLMConfig,
    Mapping,
    RouteConfig,
    add_mappings,
    apply_env_overrides,
    cards_route,
    default_llm,
    dump_config,
    find_config,
    load_config,
    parse_config,
    removed_settings,
)
from docnevis.deliver import (
    REPORT_MARKER,
    DeliveryError,
    PullRequest,
    branch_for,
    open_docs_pr,
    proposal_key,
)
from docnevis.estimate import ASSUMPTIONS, estimate_run, format_duration
from docnevis.handedits import (
    ai_doc_edits,
    doc_edits,
    own_root,
    record_ai_doc,
    record_doc,
    without_own_docs,
)
from docnevis.handedits import markdown as hand_markdown
from docnevis.impact import Finding
from docnevis.init import (
    PROMPT_MARGIN_TOKENS as INIT_MARGIN_TOKENS,
)
from docnevis.init import (
    ClaudeChoice,
    Proposal,
    detect_llm,
    docs_view,
    guess_docs_root,
    init_docs,
    make_config,
    propose,
    render,
    scan_settings,
    write_config,
)
from docnevis.initsections import (
    SectionsProposal,
    add_markers,
    apply_sections,
    propose_sections,
)
from docnevis.llm.anthropic import BATCH_PRICE, AnthropicProvider
from docnevis.llm.base import BudgetExceeded, LLMError, MissingCredentials, ProviderUnavailable
from docnevis.llm.local import OllamaProvider
from docnevis.llm.plugins import PluginError, plugin
from docnevis.llm.router import CallLog, Router, build_provider
from docnevis.localdir import LOCAL_DIR, mark_local
from docnevis.managed import DocUpdate, RegionError, find_regions
from docnevis.pipeline import (
    CheckResult,
    ai_doc_texts,
    managed_updates,
    resolve_mode,
    run_check,
)
from docnevis.read.claims import read_claims
from docnevis.read.code import ReadReport, read_code
from docnevis.read.facts import Evidence, Fact, FactDiff, FactSet, diff_facts
from docnevis.read.learn import MAX_ATTEMPTS, check_recipes, learn_recipes
from docnevis.read.packages import Packages
from docnevis.read.readings import READINGS_FILE, Readings
from docnevis.read.recipes import RECIPES_FILE, RecipeBook, RecipeError
from docnevis.read.run import FACTS_FILE, ReadError, read_repo
from docnevis.refresh import Refresh
from docnevis.repo import (
    DEFAULT_DOC_EXTENSIONS,
    DocsView,
    GitError,
    Inventory,
    Overlay,
    ScanSettings,
    head_commit,
    is_ancestor,
    resolve_commit,
)
from docnevis.report import STOPPED_HELP, describe, stopped_markdown, to_json, to_markdown
from docnevis.review import Ask, review_pages, review_proposal, review_sections, short
from docnevis.state import STATE_FILE, SyncState, code_repo_id
from docnevis.textfile import write_text
from docnevis.words import ai_use, dollars, joined, plural, shown_path
from docnevis.workflow import (
    DEPENDABOT_FILE,
    WORKFLOW_FILE,
    WorkflowPlan,
    branch_of,
    github_slug,
    plan_workflow,
)
from docnevis.write.apply import (
    Changes,
    SourceLink,
    glance_markdown,
    plan_changes,
    summary_markdown,
)
from docnevis.write.decisions import DECISIONS_FILE
from docnevis.write.generate import (
    LAYOUT_FILE,
    Page,
    generate_docs,
    layout_json,
    plan_pages,
    project_format,
)
from docnevis.write.grounding import project_words
from docnevis.write.prose import ProseResult
from docnevis.write.sections import SectionsResult

app = typer.Typer(
    help="DocNevis: AI-maintained documentation that follows your code.",
    no_args_is_help=True,
    add_completion=False,
)
# `name` in a message is a command, a file or a name from the code: shown in color, without
# the backticks (which only Markdown would hide).
_CODE_SPAN = re.compile(r"`([^`\n]+)`")


class _Console(Console):
    def print(self, *objects: Any, **kwargs: Any) -> None:
        shown = [
            _CODE_SPAN.sub(r"[bold cyan]\1[/bold cyan]", o) if isinstance(o, str) else o
            for o in objects
        ]
        super().print(*shown, **kwargs)


out = _Console()
err = _Console(stderr=True)


# A backslash before a `[` that does not look like markup (`#\[arg` in a recipe pattern):
# rich would drop it, so it is doubled; `escape` handles the markup-like ones.
_BACKSLASH_BRACKET = re.compile(r"(\\+)(?=\[(?![a-z#/@][^[]*?\]))")


def esc(value: object) -> str:
    """Text from the code, the docs or the AI, shown as it is: `[arg(...)]` is not markup."""
    return escape(_BACKSLASH_BRACKET.sub(lambda m: m.group(1) * 2, str(value)))


RepoArg = Annotated[
    Path,
    typer.Argument(exists=True, file_okay=False, resolve_path=True, help="Code repository."),
]


def _dollars(amount: float) -> str:
    """$0.43, or $0.0149 for amounts below a cent (a small run is not "$0.00")."""
    return f"${amount:.4f}" if 0 < amount < 0.01 else f"${amount:.2f}"


def _ai_summary(router: Router, started: float | None = None, dropped: int = 0) -> str:
    """The dim last line of a command: AI calls, answers reused, cost and time."""
    log = router.log
    seconds = None if started is None else time.monotonic() - started
    text = ai_use(
        log.calls, log.cache_hits, router.budget.spent.cost_usd, seconds, log.retries, dropped
    )
    return f"[dim]{esc(text)}[/dim]"


def _model(route: RouteConfig) -> str:
    """'claude-haiku-5-5', or 'qwen3.5:4b (local)' when the provider's name adds something."""
    name = f"[bold]{esc(route.model)}[/bold]"
    if route.provider.lower() in route.model.lower():
        return name
    return f"{name} ({esc(route.provider)})"


def _from_cache(log: CallLog) -> str:
    """'N from cache', and how many calls were made again after a temporary error."""
    again = f", {log.retries} asked again" if log.retries else ""
    return f"{log.cache_hits} from cache{again}"


ISSUES_URL = "https://github.com/docnevis/docnevis/issues"
# Errors whose messages say what to do, wherever they surface.
OWN_ERRORS = (
    ConfigError,
    LLMError,
    GitError,
    ReadError,
    DeliveryError,
    RegionError,
    PluginError,
    GhError,
)


def entry() -> None:
    """The `docnevis` command: the app, with a clear message instead of a traceback for an
    error no command expected (DOCNEVIS_DEBUG=1 shows the traceback)."""
    _printable_output()
    try:
        # Named, not taken from argv[0]: the single program starts Python with `-c`, which
        # would show as "Usage: -c" in every help text.
        app(prog_name="docnevis")
    except KeyboardInterrupt:
        err.print("\nStopped. The AI answers received so far are saved; running again reuses them.")
        sys.exit(130)
    except Exception as e:  # the last place to turn an error into a message
        if os.environ.get("DOCNEVIS_DEBUG"):
            raise
        err.print(f"[red]error:[/red] {esc(unexpected(e))}")
        sys.exit(1)


def _printable_output() -> None:
    """A console that cannot show a character (a Windows console in cp1252, for the arrows
    and names in docs) gets a `?` for it instead of a crash."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            with contextlib.suppress(ValueError, OSError):
                reconfigure(errors="replace")


def unexpected(e: BaseException) -> str:
    """The message for an error no command expected."""
    if isinstance(e, OWN_ERRORS):
        return str(e)  # DocNevis's own errors say what to do
    if isinstance(e, PermissionError):
        return f"{e}. Check that you may read and write there, and run again."
    if isinstance(e, FileNotFoundError):
        return f"{e}. Check the path and run again."
    if isinstance(e, OSError):
        return f"{e}. Run again; if it repeats, check the disk and the paths."
    return (
        f"DocNevis stopped on an unexpected error ({type(e).__name__}: {e}). This is a bug: "
        f"run again with DOCNEVIS_DEBUG=1 to see where it happened, and report it at "
        f"{ISSUES_URL} with that output (leave out keys and private code)."
    )


# Exit code when an AI provider has no credentials at all: the Action passes such a pull request
# check with a notice (Dependabot's and forks' pull requests get no repository secrets).
NO_CREDENTIALS_EXIT = 4


def _fail(message: str | BaseException) -> typer.Exit:
    err.print(f"[red]error:[/red] {esc(str(message))}")
    return typer.Exit(NO_CREDENTIALS_EXIT if isinstance(message, MissingCredentials) else 1)


def _load(repo: Path) -> tuple[Config, Path | None]:
    path = find_config(repo)
    if path is None:
        return Config(llm=default_llm()), None
    config = load_config(path)
    if removed := removed_settings(path):
        names = ", ".join(f"`{n}`" for n in removed)
        out.print(
            f"[yellow]Note: {esc(path.name)} has {esc(names)}, which DocNevis no longer uses; "
            "delete those lines.[/yellow]"
        )
    return config, path


def _report_too_big(*inventories: Inventory) -> None:
    skipped = sorted({f for inv in inventories for f in inv.too_big})
    if skipped:
        out.print(
            f"[yellow]Skipped {plural(len(skipped), 'file')} over the size limit "
            f"(code.max_file_bytes):[/yellow] "
            + esc(", ".join(skipped[:10]))
            + (" ..." if len(skipped) > 10 else "")
        )


def _version(value: bool) -> None:
    if value:
        out.print(f"docnevis {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version, is_eager=True, help="Show the version."),
    ] = False,
) -> None:
    pass


def _print_proposal(proposal: Proposal, tables: bool = True) -> None:
    """The proposal; without `tables` only what was dropped (the review lists the rest)."""
    if not tables:
        _print_dropped(proposal)
        return
    table = Table(title="Kinds of items to keep in sync", show_lines=False)
    table.add_column("kind")
    table.add_column("files", justify="right")
    table.add_column("read from")
    table.add_column("why the docs need it")
    for name, ft in proposal.fact_types.items():
        why = proposal.why.get(name) or ft.describe
        table.add_row(
            esc(name), str(proposal.matches[name]), esc("\n".join(ft.look_in)), esc(short(why))
        )
    out.print(table)
    if proposal.mappings:
        mt = Table(title="Docs to keep in sync")
        mt.add_column("doc")
        mt.add_column("kinds of items")
        for m in proposal.mappings:
            mt.add_row(esc(m.docs), esc(", ".join(m.facts)))
        out.print(mt)
    _print_dropped(proposal)


def _print_dropped(proposal: Proposal) -> None:
    if proposal.dropped:
        out.print("[yellow]Dropped (not supported by the repository):[/yellow]")
        for note in proposal.dropped:
            out.print(f"  - {esc(note)}")


@app.command()
def init(
    repo: RepoArg = Path("."),
    docs: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            file_okay=False,
            resolve_path=True,
            help="Local checkout of the docs, when they live in a separate repository.",
        ),
    ] = None,
    docs_repo: Annotated[
        str | None,
        typer.Option(help="Where the docs repository lives, as written to the config (URL)."),
    ] = None,
    claude: Annotated[
        str,
        typer.Option(help="How to reach Claude: auto, api (API key), none."),
    ] = "auto",
    local: Annotated[
        bool | None,
        typer.Option(
            "--local/--no-local",
            help="Use local models via Ollama (default: only if no Claude key is set and Ollama "
            "is running).",
        ),
    ] = None,
    no_ai: Annotated[
        bool, typer.Option("--no-ai", help="Write a config without asking the AI.")
    ] = False,
    max_input_tokens: Annotated[
        int | None,
        typer.Option(help="Largest input per AI request; bigger repos are read in parts."),
    ] = None,
    max_file_bytes: Annotated[
        int | None,
        typer.Option(help="Skip files bigger than this many bytes (default: no limit)."),
    ] = None,
    doc_ext: Annotated[
        list[str] | None,
        typer.Option(
            "--doc-ext",
            help="Extra file extension that counts as documentation, e.g. .html (repeatable).",
        ),
    ] = None,
    doc_include: Annotated[
        list[str] | None,
        typer.Option(
            "--doc-include",
            help="Glob whose files count as documentation, e.g. 'wiki/**' (repeatable).",
        ),
    ] = None,
    force: Annotated[bool, typer.Option(help="Replace an existing config.")] = False,
    dry_run: Annotated[bool, typer.Option(help="Print the config instead of writing it.")] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Accept everything proposed without asking (scripts)."),
    ] = False,
    workflow: Annotated[
        bool,
        typer.Option(
            "--workflow/--no-workflow",
            help=f"Also add the GitHub workflow ({WORKFLOW_FILE}) that runs DocNevis.",
        ),
    ] = True,
) -> None:
    """Propose a .docnevis.yml for a repository (the AI suggests what to keep in sync), mark
    the tables and lists in the docs that it can keep up to date, and plan pages for what no
    doc covers. It asks before writing anything (--yes accepts everything)."""
    if claude not in ("auto", "api", "none"):
        raise _fail("--claude must be one of: auto, api, none")
    target = repo / CONFIG_NAME
    if target.exists() and not force and not dry_run:
        raise _fail(f"{target} already exists (use --force to replace it)")
    asking = not (yes or dry_run or no_ai)
    if asking and not _can_ask():
        # Before any AI call: init writes the config and marks docs, which needs a yes.
        raise _fail(
            "init asks before it writes the config and marks your docs, and there is no "
            "terminal to ask in. Pass --yes to accept everything, or --dry-run to only see it."
        )
    ask: Ask | None = _ask_in_terminal if asking else None
    try:
        llm = detect_llm(claude_choice(claude), local)
        if max_input_tokens is not None:
            llm.route["rules"].max_input_tokens = max_input_tokens
        settings = ScanSettings.create(
            max_file_bytes=max_file_bytes,
            doc_extensions=[*DEFAULT_DOC_EXTENSIONS, *(doc_ext or [])],
            doc_include=doc_include or [],
        )
        code_inv = Inventory.scan(repo, settings)
        docs_inv = init_docs(code_inv, docs)
        _report_too_big(code_inv, docs_inv)
        if docs_repo is None:
            docs_repo = "." if docs is None else str(docs)
        router: Router | None = None
        proposal, generated_by = Proposal(), "without AI"
        if not no_ai:
            router, proposal, generated_by = _init_propose(llm, repo, code_inv, docs_inv, ask)
        kept = _keep_old_sections(target, proposal, docs_inv) if force else []
        sections = SectionsProposal()
        if router is not None and proposal.fact_types:
            sections = _init_sections(router, proposal, docs_inv, kept, ask)
        config = make_config(
            llm,
            proposal,
            docs_repo=docs_repo,
            docs_root=guess_docs_root(docs_inv),
            settings=settings,
        )
        pages = _init_pages(router, config, code_inv, docs_inv, ask) if router else []
        text = render(config, generated_by, proposal.why)
        flow = _init_workflow(repo, config, docs, docs_repo) if workflow else WorkflowPlan()
        if not workflow:
            flow.skipped = "--no-workflow"
        if asking and not _init_confirm(target, flow, sections, pages):
            out.print("Nothing written.")
            return
        if dry_run:
            # Plain echo: rich would wrap long lines and break the YAML.
            typer.echo(text)
            if flow.text:
                typer.echo(f"# --- {flow.path} ---\n{flow.text}")
            if flow.dependabot:
                typer.echo(f"# --- {DEPENDABOT_FILE} ---\n{flow.dependabot}")
            if sections.sections or pages:
                out.print("[dim]--dry-run: no doc markers or layout written.[/dim]")
            return
        write_config(target, text, force=force)
        for doc in sorted({s.doc for s in sections.sections}):
            write_text(docs_inv.path(doc), add_markers(doc, docs_inv.read(doc), sections.sections))
        if pages:
            _write_file(docs_inv.root / LAYOUT_FILE, layout_json(pages))
        if flow.text:
            _write_file(repo / flow.path, flow.text)
        if flow.dependabot:
            _write_file(repo / DEPENDABOT_FILE, flow.dependabot)
    except (ValueError, LLMError, ConfigError, GitError, FileExistsError) as e:
        raise _fail(e) from e
    _init_next_steps(target, flow, sections, pages)


def _init_propose(
    llm: LLMConfig, repo: Path, code_inv: Inventory, docs_inv: Inventory, ask: Ask | None
) -> tuple[Router, Proposal, str]:
    """The AI's proposal: kinds of items and the docs mapped to them, reviewed when asking."""
    route = llm.route["rules"]
    out.print(f"Asking {_model(route)} to study the repo...")
    # The environment may switch a provider (DOCNEVIS_PROVIDER_<NAME>_TYPE), as for every
    # other command; the config written stays as proposed.
    used = apply_env_overrides({"llm": llm.model_dump(mode="json")})["llm"]
    router = Router(LLMConfig.model_validate(used), repo)
    proposal, model = propose(router, code_inv, docs_inv)
    studied = plural(len(code_inv.files), "file")
    out.print(f"Studied {studied} in {plural(proposal.calls, 'AI call')}.")
    _print_proposal(proposal, tables=ask is None)
    if ask is not None:
        review_proposal(ask, proposal)
    return router, proposal, f"proposed by {model}"


def _init_sections(
    router: Router, proposal: Proposal, docs_inv: Inventory, kept: list[str], ask: Ask | None
) -> SectionsProposal:
    """The tables and lists in the mapped docs that DocNevis can keep up to date."""
    texts = {m.docs: docs_inv.read(m.docs) for m in proposal.mappings}
    budget = router.input_budget("rules") - INIT_MARGIN_TOKENS
    out.print("Looking for tables and lists in the docs that could be generated...")
    sections = propose_sections(router, proposal.fact_types, proposal.mappings, texts, budget)
    _print_init_sections(sections, kept, show_table=ask is None)
    if ask is not None:
        review_sections(ask, sections)
    apply_sections(sections, proposal.fact_types, proposal.mappings)
    proposal.why.update({"#" + s.region.id: s.why for s in sections.sections if s.why})
    return sections


def _init_pages(
    router: Router, config: Config, code_inv: Inventory, docs_inv: Inventory, ask: Ask | None
) -> list[Page]:
    """Pages for the kinds of items no doc covers, reviewed when asking."""
    mapped = {t for m in config.mappings for t in m.facts}
    targets = [t for t in config.fact_types if t not in mapped]
    if not targets:
        return []
    out.print(f"Planning pages for the kinds no doc covers ({esc(', '.join(targets))})...")
    pages, problems = plan_pages(
        router,
        config,
        code_inv,
        FactSet(),
        targets,
        set(docs_inv.files),
        project_format(docs_inv),
    )
    for problem in problems:
        out.print(f"[yellow]Layout: {esc(problem)}[/yellow]")
    _print_layout(pages)
    return review_pages(ask, pages) if ask is not None else pages


def _init_workflow(repo: Path, config: Config, docs: Path | None, docs_repo: str) -> WorkflowPlan:
    """The GitHub workflow to add, or why none is."""
    slug = github_slug(docs_repo) if docs is not None else None
    if docs is not None and slug is None:
        flow = WorkflowPlan(skipped=f"the docs repository ({docs_repo}) is not on GitHub")
    else:
        flow = plan_workflow(repo, config, slug)
    if flow.skipped:
        out.print(f"No GitHub workflow added: {esc(flow.skipped)}.")
    return flow


def _init_confirm(
    target: Path, flow: WorkflowPlan, sections: SectionsProposal, pages: list[Page]
) -> bool:
    """One question naming everything init would write."""
    what = [f"write {target.name}"]
    if flow.text:
        what.append(f"add {flow.path}")
    if flow.dependabot:
        what.append(f"add {DEPENDABOT_FILE}")
    if sections.sections:
        count = len({s.doc for s in sections.sections})
        what.append(f"mark {plural(len(sections.sections), 'section')} in {plural(count, 'doc')}")
    if pages:
        what.append(f"save the layout of {plural(len(pages), 'new page')}")
    return bool(typer.confirm(", ".join(what).capitalize() + "?", default=True))


def _init_next_steps(
    target: Path, flow: WorkflowPlan, sections: SectionsProposal, pages: list[Page]
) -> None:
    out.print(f"[green]Wrote {esc(shown_path(target))}.[/green]")
    if flow.text:
        out.print(f"Added `{flow.path}`: checks pull requests and opens docs pull requests.")
    if flow.dependabot:
        out.print(f"Added `{DEPENDABOT_FILE}`: new DocNevis releases come as pull requests.")
    if flow.dependabot_note:
        out.print(esc(flow.dependabot_note))
    if sections.sections:
        docs_marked = joined(sorted({s.doc for s in sections.sections}))
        out.print(
            f"Marked {plural(len(sections.sections), 'section')} in {esc(docs_marked)} to be "
            "generated from the code. The text stays as it is until the first "
            "`docnevis run --mode write`."
        )
    if pages:
        out.print(f"Saved the plan of {plural(len(pages), 'new page')} to `{LAYOUT_FILE}`.")
    steps = [
        "`docnevis recipes learn`: from then on the code is read exactly and for free",
        "`docnevis check`: what is out of date now",
    ]
    if pages:
        steps.append("`docnevis generate --write`: writes the planned pages")
    github = []
    if flow.text:
        github = [f"`gh secret set {esc(s)}`" for s in flow.secrets]
        github.append(
            'Settings > Actions > General: tick "Allow GitHub Actions to create and approve '
            'pull requests"'
        )
        github.append("`docnevis doctor` checks both")
        steps.append("On GitHub, before the workflow's first run:")
    out.print("\nNext steps:")
    for i, step in enumerate(steps, 1):
        out.print(f"  {i}. {step}")
    for line in github:
        out.print(f"     - {line}")


def _can_ask() -> bool:
    """Whether a person can answer questions (a terminal on stdin)."""
    return sys.stdin.isatty()


def _ask_in_terminal(question: str) -> str:
    return str(typer.prompt(question, default="", show_default=False))


def _keep_old_sections(target: Path, proposal: Proposal, docs: Inventory) -> list[str]:
    """Generated sections of the config being replaced whose markers are still in their docs
    and whose kind is still proposed: kept, so a new config does not orphan them."""
    if not target.is_file():
        return []
    try:
        old = load_config(target)
    except ConfigError:
        return []
    kept: list[str] = []
    # Docs in a repository of their own: those kept next to the code are named "code:...".
    for mapping in (old.with_code_docs() if isinstance(docs, DocsView) else old).mappings:
        if not mapping.managed or mapping.docs not in set(docs.docs()):
            continue
        regions, problems = find_regions(docs.read(mapping.docs).split("\n"))
        present = {r.id for r in regions} if not problems else set()
        for region in mapping.managed:
            kind = region.fact_type or mapping.facts[0]
            if region.id not in present or kind not in proposal.fact_types:
                continue
            new = next((m for m in proposal.mappings if m.docs == mapping.docs), None)
            if new is None:
                new = Mapping(docs=mapping.docs, facts=[kind])
                proposal.mappings.append(new)
            if kind not in new.facts:
                new.facts.append(kind)
            if all(r.id != region.id for r in new.managed):
                new.managed.append(region.model_copy(update={"fact_type": kind}))
                kept.append(f"{mapping.docs}: {region.id}")
    return kept


def _print_init_sections(
    proposal: SectionsProposal, kept: list[str], show_table: bool = True
) -> None:
    if kept:
        out.print("Generated sections kept from the old config: " + esc(", ".join(kept)))
    if proposal.sections and show_table:
        table = Table(title="Tables and lists to generate from the code")
        table.add_column("doc")
        table.add_column("lines")
        table.add_column("kind")
        table.add_column("why")
        for s in proposal.sections:
            table.add_row(
                esc(s.doc),
                f"{s.first}-{s.last}",
                esc(f"{s.region.fact_type} ({s.region.template})"),
                esc(s.why),
            )
        out.print(table)
    if proposal.dropped:
        out.print("[yellow]Not proposed as generated sections:[/yellow]")
        for note in proposal.dropped:
            out.print(f"  - {esc(note)}")


def _print_layout(pages: list[Page]) -> None:
    for page in pages:
        out.print(f"\n[bold]{esc(page.path)}[/bold] (new): {esc(page.title)}")
        if page.summary:
            out.print(f"  {esc(page.summary)}")
        for s in page.sections:
            what = f"generated {s.template} of {s.fact_type}" if s.kind == "reference" else s.about
            out.print(f"  - {esc(s.heading)}: {esc(what)}")


def claude_choice(value: str) -> ClaudeChoice:
    if value == "api":
        return "api"
    if value == "none":
        return "none"
    return "auto"


@app.command()
def estimate(
    repo: RepoArg = Path("."),
    since: Annotated[
        str | None,
        typer.Option(
            "--from", help="Only count changes since this commit (default: from scratch)."
        ),
    ] = None,
    docs: Annotated[
        Path | None,
        typer.Option(
            exists=True, file_okay=False, resolve_path=True, help="Local checkout of the docs."
        ),
    ] = None,
    reread: Annotated[
        bool,
        typer.Option("--reread", help="Count a run with --reread (everything read again)."),
    ] = False,
    batch: BatchOpt = False,
) -> None:
    """Show how many AI calls a reading run would make, and what it would cost."""
    try:
        config, path = _load(repo)
        code_inv = Inventory.scan(repo, scan_settings(config))
        config, docs_inv = docs_view(config, code_inv, docs)
        _report_too_big(code_inv, docs_inv)
        result = estimate_run(config, code_inv, docs_inv, since=since, reread=reread)
    except (ConfigError, GitError) as e:
        raise _fail(e) from e

    if path is None:
        out.print(f"[yellow]No {CONFIG_NAME} found; using defaults for the whole repo.[/yellow]")
    table = Table(title=f"Estimate ({result.mode})")
    for col in ("step", "model", "calls", "time", "cost"):
        table.add_column(col, justify="right" if col in ("calls", "time", "cost") else "left")
    total = 0.0
    total_seconds = 0.0
    list_priced = False
    for t in result.tasks:
        route = cards_route(config) if t.task == "cards" else config.llm.route.get(t.task)
        if route is None:
            table.add_row(esc(t.what), "[red]no route[/red]", str(t.calls))
            continue
        provider = config.llm.providers[route.provider]
        kind = provider.type
        cost = t.cost(route.model, provider.type)
        batched = (batch or config.llm.batch) and kind == "anthropic" and t.calls > 1
        if batched:
            cost *= BATCH_PRICE
        seconds = t.seconds(provider)
        if not t.optional:
            total += cost
            total_seconds += 0 if batched else seconds
        extra = plugin(kind)
        if extra is not None and extra.list_price:
            list_priced = True
            cost_text = f"{dollars(cost)}*"
        elif kind == "ollama" or (cost == 0 and kind != "anthropic" and extra is None):
            cost_text = "free (local)"
        else:
            cost_text = dollars(cost)
        if t.optional:
            cost_text = f"[dim]({cost_text}, not in total)[/dim]"
        table.add_row(
            esc(t.what),
            esc(route.model),
            str(t.calls),
            "batch" if batched else format_duration(seconds),
            cost_text,
        )
    out.print(table)
    if total == 0 and total_seconds == 0:
        out.print("Total: [bold]$0[/bold]: nothing to ask the AI.")
    else:
        out.print(
            f"Total: [bold]{dollars(total)}[/bold], about "
            f"[bold]{format_duration(total_seconds)}[/bold]"
        )
    out.print(
        "[dim]A run that writes also re-reads the docs it changes and asks the write model for "
        "the fixes its findings need; those depend on what it finds, so they are not "
        "counted here.[/dim]"
    )
    if batch or config.llm.batch:
        out.print(
            "Batched steps are billed at half price; a batch usually ends within an hour (at "
            "most 24 hours), and its time is not in the total above."
        )
    limit = config.llm.budget.max_usd_per_run
    if limit is not None and total > limit:
        out.print(
            f"[yellow]Above the per-run limit (${limit:.2f}). Raise llm.budget.max_usd_per_run "
            "or route reading to a local model.[/yellow]"
        )
    if list_priced:
        out.print("* List-price equivalent: this provider bills no calls, but it has limits.")
    out.print(f"[dim]Assumptions: {ASSUMPTIONS}[/dim]")


@app.command()
def doctor(
    repo: RepoArg = Path("."),
    ping: Annotated[
        bool, typer.Option(help="Also send one tiny request through each route (costs a little).")
    ] = False,
    github: Annotated[
        bool,
        typer.Option(
            "--github/--no-github",
            help="Also check the repository's Actions settings and secrets on GitHub (with gh).",
        ),
    ] = True,
) -> None:
    """Check the config, that every configured AI provider is reachable, and the GitHub
    Action setup (workflow file, permissions, secrets)."""
    try:
        config, path = _load(repo)
    except ConfigError as e:
        raise _fail(e) from e
    out.print(f"Config: {esc(path or 'none (defaults; run `docnevis init`)')}")
    out.print(f"Privacy: {esc(config.llm.privacy)}")
    problems = 0
    for name, cfg in config.llm.providers.items():
        ok, note = _check_provider(name, config)
        problems += not ok
        mark = "[green]ok[/green]" if ok else "[red]problem[/red]"
        out.print(f"  {mark}  {esc(name)} ({esc(cfg.type)}): {esc(note)}")
    if ping:
        router = Router(config.llm, repo, use_cache=False)
        for task, route in config.llm.route.items():
            try:
                if task == "embed":
                    router.embed(["ping"])
                else:
                    router.complete(task, "Reply with the single word: pong", max_tokens=64)
                out.print(f"  [green]ok[/green]  {esc(task)} -> {esc(route.model)}")
            except LLMError as e:
                problems += 1
                out.print(f"  [red]problem[/red]  {esc(task)} -> {esc(route.model)}: {esc(e)}")
    problems += _doctor_action(repo, path, github)
    if problems:
        raise typer.Exit(1)


_MARKS = {
    "ok": "[green]ok[/green]",
    "note": "[yellow]note[/yellow]",
    "problem": "[red]problem[/red]",
}


def _gh_api(path: str) -> object:
    """`gh api <path>` as JSON; GhError with GitHub's message when it fails."""
    try:
        done = subprocess.run(
            ["gh", "api", path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise GhError(str(e)) from e
    if done.returncode != 0:
        message = (done.stderr or done.stdout).strip().splitlines()
        raise GhError(message[-1] if message else f"gh exited with {done.returncode}")
    return json.loads(done.stdout or "null")


def _doctor_action(repo: Path, config_path: Path | None, github: bool) -> int:
    """The GitHub Action part of `doctor`: the number of problems found."""
    workflows, checks = find_workflows(repo)
    out.print("GitHub Action:")
    if not workflows and not checks:
        out.print(
            f"  {_MARKS['note']}  no workflow in .github/workflows uses {ACTION} (the README's "
            "GitHub Action section has one to copy)."
        )
        return 0
    repo_id = code_repo_id(repo)
    slug = repo_id.removeprefix("github.com/") if repo_id.startswith("github.com/") else None
    for wf in workflows:
        checks += check_workflow(wf, repo, config_path)
        if not github:
            continue
        if slug is None:
            checks.append(
                Check("note", "GitHub settings not checked: origin is not on github.com.")
            )
        elif shutil.which("gh") is None:
            checks.append(
                Check(
                    "note", "GitHub settings and secrets not checked: the gh CLI is not installed."
                )
            )
        else:
            checks += check_github(wf, slug, _gh_api)
    for check in checks:
        out.print(f"  {_MARKS[check.level]}  {esc(check.text)}")
    return sum(c.level == "problem" for c in checks)


def _check_provider(name: str, config: Config) -> tuple[bool, str]:
    cfg = config.llm.providers[name]
    models = [r.model for r in config.llm.route.values() if r.provider == name]
    extra = plugin(cfg.type)
    if extra is not None and extra.check is not None:
        return extra.check(cfg)  # a plugin checks its own setup without a model call
    provider = build_provider(name, cfg)
    if config.llm.privacy == "local-only" and not provider.is_local:
        # Not even a model list is asked for: local-only means no connection outside.
        where = cfg.base_url or provider.kind
        return False, f"{where} is outside this machine and network; llm.privacy is local-only"
    if isinstance(provider, AnthropicProvider):
        try:
            provider.client  # noqa: B018  # building the client is the credentials check
        except ProviderUnavailable as e:
            return False, str(e)
        return True, "credentials found"
    if isinstance(provider, OllamaProvider):
        try:
            available = provider.list_models()
        except ProviderUnavailable as e:
            return False, f"{e} (is Ollama running? `systemctl status ollama`)"
        missing = [m for m in models if m not in available and f"{m}:latest" not in available]
        if missing:
            return False, "missing models: " + ", ".join(missing) + " (run `ollama pull <model>`)"
        return True, f"{len(available)} models available"
    return True, f"{cfg.base_url} (not checked; use --ping)"


def _print_conflicts(report: ReadReport) -> None:
    for c in report.conflicts:
        out.print(
            f"[yellow]Recipe for {esc(c.fact_type)} disagrees with AI on {esc(c.file)} "
            f"({esc(c.detail)}); the recipe's facts were used. If the recipe is out of date: "
            f"docnevis recipes learn --type {esc(c.fact_type)}[/yellow]"
        )


def _print_facts(facts: FactSet) -> None:
    for fact_type in facts.types():
        items = facts.of_type(fact_type)
        out.print(
            f"[bold]{esc(fact_type)}[/bold] ({len(items)}): "
            + esc(", ".join(f.name for f in items))
        )


def _print_diff(diff: FactDiff) -> None:
    if diff.empty:
        out.print("No facts changed.")
        return
    for fact in diff.added:
        out.print(f"  [green]+ {esc(fact.type)}[/green] {esc(fact.name)}")
    for fact in diff.removed:
        out.print(f"  [red]- {esc(fact.type)}[/red] {esc(fact.name)}")
    for change in diff.changed:
        detail = ", ".join(f"{k}: {a!r} -> {b!r}" for k, (a, b) in change.fields.items())
        out.print(
            f"  [yellow]~ {esc(change.after.type)}[/yellow] {esc(change.after.name)} "
            f"({esc(detail)})"
        )


@app.command()
def read(
    repo: RepoArg = Path("."),
    since: Annotated[
        str | None,
        typer.Option("--from", help="Also show what changed since this commit."),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--out", help=f"Where to save the facts (default: {FACTS_FILE})."),
    ] = None,
    verbose: Annotated[bool, typer.Option(help="List every rejected fact.")] = False,
    batch: BatchOpt = False,
) -> None:
    """Read the code into facts with AI. Every fact is checked against the file it cites."""
    started = time.monotonic()
    try:
        config, _ = _load(repo)
        config.llm.batch = config.llm.batch or batch
        code_inv = Inventory.scan(repo, scan_settings(config))
        _report_too_big(code_inv)
        router = Router(config.llm, repo)
        route = router.route("read")
        out.print(f"Reading with {_model(route)}...")
        with Progress(console=out, transient=True) as progress:
            task = progress.add_task("reading", total=None)

            def tick(done: int, total: int, label: str) -> None:
                progress.update(task, total=total, completed=done, description=label[:70])

            result = read_repo(
                router,
                config,
                code_inv,
                since=since,
                readings=Readings.load(repo),
                on_progress=tick,
            )
        if output is None:
            mark_local(repo / LOCAL_DIR)
        path = output or repo / FACTS_FILE
        result.current.save(path)
    except (ConfigError, ReadError, LLMError, GitError) as e:
        raise _fail(e) from e

    out.print(f"Mode: {esc(result.mode)}")
    _print_facts(result.current)
    if result.diff is not None:
        out.print(f"[bold]Changes[/bold] ({plural(len(result.changed), 'changed file')}):")
        _print_diff(result.diff)
    _print_conflicts(result.report)
    rejected = result.report.rejected
    if rejected:
        out.print(
            f"[yellow]{plural(len(rejected), 'item')} the AI named dropped: the quote given as "
            "proof is not in the code.[/yellow]"
        )
        for r in rejected if verbose else []:
            out.print(f"  {esc(r.file)}: {esc(r.fact_type)} {esc(repr(r.name))}: {esc(r.reason)}")
    by_recipes = f", {result.report.recipe_files} by recipes" if result.report.recipe_files else ""
    out.print(
        f"Read {plural(result.report.files, 'file')}{by_recipes}. Saved {esc(shown_path(path))}."
    )
    out.print(_ai_summary(router, started))


@app.command()
def diff(
    before: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Older facts file.")],
    after: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Newer facts file.")],
) -> None:
    """Compare two saved facts files."""
    _print_diff(diff_facts(FactSet.load(before), FactSet.load(after)))


DocsOpt = Annotated[
    Path | None,
    typer.Option(
        exists=True,
        file_okay=False,
        resolve_path=True,
        help="Local checkout of the docs, when they live in a separate repository.",
    ),
]
ScratchOpt = Annotated[
    bool, typer.Option("--scratch", help="Check everything, not just changes since the last sync.")
]
SinceOpt = Annotated[
    str | None, typer.Option("--from", help="Only check what changed since this commit.")
]
ReportOpt = Annotated[Path | None, typer.Option(help="Also write the report as Markdown here.")]
JsonOpt = Annotated[
    Path | None, typer.Option("--json", help="Also write the findings as JSON to this file.")
]
FailOpt = Annotated[
    str,
    typer.Option(
        help="Exit with code 1 when there are open findings (accepted ones do not count): "
        "never, any."
    ),
]
RefreshOpt = Annotated[
    list[str] | None,
    typer.Option(
        "--refresh",
        help="Ask the AI again, past stored answers: an item name, a code file or glob, a doc, "
        "a module or card, or AGENTS.md. Repeat for several.",
    ),
]


RereadOpt = Annotated[
    bool,
    typer.Option(
        "--reread",
        help="Read all code and docs again with the current reading model (after a model "
        "change, readings from the earlier model are kept until their file changes).",
    ),
]


BatchOpt = Annotated[
    bool,
    typer.Option(
        "--batch",
        help="Send the big steps as batches (Anthropic API: half price; results usually "
        "within an hour, at most 24 hours). For big runs from scratch.",
    ),
]


AnnotationsOpt = Annotated[
    bool,
    typer.Option(
        "--annotations",
        help="Also print GitHub annotations for the open findings, so each shows on its line "
        "in a pull request (the GitHub Action uses this).",
    ),
]


def _print_annotations(repo: Path, docs: Inventory, result: CheckResult) -> None:
    """GitHub workflow commands for the open findings, printed as plain lines (GitHub reads
    them from the step's output)."""
    workspace = Path(os.environ.get("GITHUB_WORKSPACE") or Path.cwd())
    rel = relative_to(workspace)

    def where(path: str) -> str:
        if path.startswith(CODE_PREFIX):
            return rel(repo / path.removeprefix(CODE_PREFIX))
        if path in docs.files:
            return rel(docs.root / path)
        return rel(repo / path)  # a code file (an item's definition)

    found = finding_annotations(result.findings, result.read.current, where)
    for line in commands(found):
        typer.echo(line)


def _refresh(targets: list[str] | None) -> Refresh | None:
    return Refresh(list(targets)) if targets else None


def _report_refresh(refresh: Refresh | None) -> None:
    if refresh is None:
        return
    for target in refresh.unmatched():
        out.print(
            f"[yellow]--refresh {esc(target)}: nothing matched it, so nothing was asked again"
            "[/yellow]"
        )


def _run_check(
    repo: Path,
    docs: Path | None,
    scratch: bool,
    since: str | None,
    refresh: Refresh | None = None,
    reread: bool = False,
    batch: bool = False,
) -> tuple[Config, Inventory, Router, CheckResult]:
    config, _ = _load(repo)
    config.llm.batch = config.llm.batch or batch
    code_inv = Inventory.scan(repo, scan_settings(config))
    config, docs_inv = docs_view(config, code_inv, docs)
    _report_too_big(code_inv, docs_inv)
    mode = resolve_mode(repo, docs_inv.root, scratch=scratch, since=since)
    router = Router(config.llm, repo)
    route = router.route("read")
    if not reread:
        _say_model_changed(config, code_inv, docs_inv, route.model)
    out.print(f"Checking {esc(mode.reason)}. Reading with {_model(route)}...")
    with Progress(console=out, transient=True) as progress:
        task = progress.add_task("reading", total=None)

        def tick(done: int, total: int, label: str) -> None:
            progress.update(task, total=total, completed=done, description=label[:70])

        try:
            result = run_check(
                router,
                config,
                repo,
                code_inv,
                docs_inv,
                mode,
                refresh=refresh,
                on_progress=tick,
                reread=reread,
            )
        except BudgetExceeded as e:
            raise RunStopped(str(e), mode.reason, router) from e
    _print_region_problems(result.updates)
    return config, docs_inv, router, result


def _say_model_changed(config: Config, code: Inventory, docs: Inventory, model: str) -> None:
    """Before reading: when the reading model is not the one the stored readings were made
    with, say what happens (nothing is read again just for that) and what --reread costs."""
    before = Readings.load(docs.root).read_with
    if not before or before == model:
        return
    out.print(
        f"[yellow]The reading model is now {esc(model)} (the stored readings were made with "
        f"{esc(before)}). Code and docs are read with {esc(model)} when they change; the rest "
        f"keep their "
        f"readings, so the change costs nothing now.[/yellow]"
    )
    try:
        reread = estimate_run(config, code, docs, reread=True)
    except (ConfigError, GitError):
        return
    route = config.llm.route.get("read")
    if route is None:
        return
    kind = config.llm.providers[route.provider].type
    reading = [t for t in reread.tasks if t.task == "read"]
    calls = sum(t.calls for t in reading)
    cost = sum(t.cost(route.model, kind) for t in reading)
    price = "free (local)" if cost == 0 else f"about ${cost:.2f}"
    out.print(
        f"[yellow]To read everything with {esc(model)} now: docnevis run --reread "
        f"({plural(calls, 'AI call')}, {price}).[/yellow]"
    )


# Exit code of a run that stopped at its cost or token limit before it was done.
STOPPED_EXIT = 3


class RunStopped(Exception):
    """The run reached its cost or token limit while reading the code or the docs."""

    def __init__(self, reason: str, mode: str, router: Router) -> None:
        super().__init__(reason)
        self.reason, self.mode, self.router = reason, mode, router


def _stopped(stop: RunStopped, *, report: Path | None, json_out: Path | None) -> typer.Exit:
    """Report a run that stopped while reading: the report and JSON say so (in CI they reach
    the job summary and the pull request comment), and the exit code is STOPPED_EXIT."""
    markdown = stopped_markdown(stop.reason, title="DocNevis report", mode=stop.mode)
    out.print(Markdown(markdown))
    if report is not None:
        write_text(report, f"{REPORT_MARKER}\n{markdown}")
    if json_out is not None:
        write_text(json_out, to_json([], mode=stop.mode, stopped=stop.reason))
    out.print(_ai_summary(stop.router))
    return typer.Exit(STOPPED_EXIT)


def _report_markdown(result: CheckResult, title: str, *, commands: bool = True) -> str:
    """The report of a check: findings, notes and hand edits."""
    notes = [
        f"The recipe for `{c.fact_type}` disagrees with AI on `{c.file}` ({c.detail}); the "
        f"recipe's facts were used. If the recipe is out of date, re-learn it with "
        f"`docnevis recipes learn --type {c.fact_type}`."
        for c in result.read.report.conflicts
    ]
    notes += [
        f"Not read this run: {what}. Stored values were kept; the next run asks again."
        for what in result.read.report.unanswered
    ]
    readings = result.readings
    if readings.model_changed and not readings.reread:
        notes.append(
            f"The reading model is now {readings.read_with} (stored readings were made with "
            f"{readings.read_with_before}). Code and docs are read with it when they change; "
            "the rest keep their readings. `docnevis run --reread` reads everything with it."
        )
    notes += [
        f'`{path}:{line}` has text that addresses AI tools ("{words}"). DocNevis treats it as '
        "data and does not follow it; check that it belongs there."
        for path, line, words in result.addressed_ai
    ]
    notes += [
        f'`{path}:{line}` reads like a remark an AI wrote about its own input ("{sentence}"). '
        "Readers never saw that input; consider removing it."
        for path, line, sentence in result.ai_remarks
    ]
    notes += [
        f"`{doc}` names {len(names)} `{kind}` items ({', '.join(f'`{n}`' for n in names)}) "
        f"but is not mapped to `{kind}`, so checks do not read it for them. To check them, "
        f"add `{kind}` to its `facts` in {CONFIG_NAME}."
        for doc, kind, names in result.unmapped
    ]
    notes += [
        f"`{doc}` names {', '.join(f'`{n}`' for n in names)}, which the `{kind}` files spell but "
        f"its reading did not find as items. If they are `{kind}` items, the reading missed "
        f"them: make the kind's `describe` say so and run `docnevis recipes learn --type {kind}`."
        for (doc, kind), names in sorted(result.unread.items())
    ]
    notes += [
        f"`{doc}` is written from the code when the docs are built (`{directive}`), so it "
        f"counts as documenting every {' and '.join(f'`{k}`' for k in kinds)} item. If it does "
        f"not list some of those kinds, take them out of its `facts` in {CONFIG_NAME}."
        for doc, directive, kinds in result.built
    ]
    markdown = to_markdown(
        result.findings, title=title, mode=result.mode.reason, notes=notes, commands=commands
    )
    if result.hand_edits:
        edits = hand_markdown(result.hand_edits, result.cards_dir)
        markdown = markdown.rstrip("\n") + "\n" + "\n".join(edits) + "\n"
    return markdown


def _finish(
    result: CheckResult,
    router: Router,
    started: float,
    *,
    report: Path | None,
    json_out: Path | None,
    title: str = "DocNevis report",
    commands: bool = True,
) -> str:
    markdown = _report_markdown(result, title, commands=commands)
    out.print(Markdown(markdown))
    if report is not None:
        write_text(report, f"{REPORT_MARKER}\n{markdown}")
    if json_out is not None:
        write_text(json_out, to_json(result.findings, mode=result.mode.reason))
    out.print(_ai_summary(router, started))
    return markdown


@app.command()
def check(
    repo: RepoArg = Path("."),
    docs: DocsOpt = None,
    scratch: ScratchOpt = False,
    since: SinceOpt = None,
    report: ReportOpt = None,
    json_out: JsonOpt = None,
    fail_on: FailOpt = "never",
    reread: RereadOpt = False,
    batch: BatchOpt = False,
    github_annotations: AnnotationsOpt = False,
) -> None:
    """Find docs that the code has made outdated or incomplete, and report them.

    By default only changes since the last sync are checked (everything, if there is none)."""
    if fail_on not in ("never", "any"):
        raise _fail("--fail-on must be one of: never, any")
    started = time.monotonic()
    try:
        _, docs_inv, router, result = _run_check(
            repo, docs, scratch, since, reread=reread, batch=batch
        )
    except RunStopped as stop:
        raise _stopped(stop, report=report, json_out=json_out) from None
    except (ConfigError, ReadError, LLMError, GitError) as e:
        raise _fail(e) from e
    _finish(result, router, started, report=report, json_out=json_out)
    if github_annotations:
        _print_annotations(repo, docs_inv, result)
    if result.open_findings and fail_on == "any":
        raise typer.Exit(1)


def _github(repo_id: str) -> str | None:
    """The web address of a code repo on github.com (None elsewhere)."""
    return f"https://{repo_id}" if repo_id.startswith("github.com/") else None


def _source_link(repo_id: str, commit: str | None) -> SourceLink | None:
    web = _github(repo_id)
    if web is None or commit is None:
        return None
    return lambda path, line: f"{web}/blob/{commit}/{path}#L{line}"


def _commit_of(repo: Path, ref: str | None) -> str | None:
    """The full id of the commit a run compared with (`HEAD~2` and short ids resolved)."""
    if ref is None:
        return None
    try:
        return resolve_commit(repo, ref)
    except GitError:
        return ref


def _pr_intro(repo_id: str, commit: str | None, since: str | None) -> str:
    """Which code the docs now match, with links on GitHub."""
    web = _github(repo_id)
    name = repo_id.removeprefix("github.com/")
    if commit is None:
        return f"DocNevis updated these docs to match `{name}` (working tree)."
    at = f"`{name}` at `{commit[:12]}`"
    if web:
        at = f"[{at}]({web}/commit/{commit})"
    text = f"DocNevis updated these docs to match {at}"
    if since == commit:
        text += ", for the changes not committed yet"
    elif since:
        changes = f"the code changes since `{since[:12]}`"
        if web:
            changes = f"[{changes}]({web}/compare/{since}...{commit})"
        text += f", for {changes}"
    else:
        text += ", checking all of the code"
    return text + "."


def _pr_body(
    intro: str, glance: str, summary: str, left: list[Finding], report: str, findings: int
) -> str:
    """A docs PR description: what kind of change each part is, then the changes with their
    reasons and sources, what still needs a person, and the check it answers (folded)."""
    parts = [REPORT_MARKER, intro, glance, summary]
    if left:
        parts.append(
            "\n".join(
                ["### Still needs a person", "", *(f"- `{f.where}`: {describe(f)}" for f in left)]
            )
        )
    parts.append(
        "\n".join(
            [
                "<details>",
                f"<summary>The check this PR answers ({plural(findings, 'finding')})</summary>",
                "",
                report.strip("\n"),
                "",
                "</details>",
            ]
        )
    )
    return "\n\n".join(p.strip("\n") for p in parts if p.strip()) + "\n"


@app.command()
def run(
    repo: RepoArg = Path("."),
    docs: DocsOpt = None,
    scratch: ScratchOpt = False,
    since: SinceOpt = None,
    mode: Annotated[
        str,
        typer.Option(
            help="report: only report. write: update the docs and the sync state locally. "
            "pr: commit them to a branch of the docs repo and open or update a pull request."
        ),
    ] = "report",
    ai_fixes: Annotated[
        bool,
        typer.Option(
            "--ai-fixes/--no-ai-fixes",
            help="In write and pr mode, also fix text and add sections with AI.",
        ),
    ] = True,
    report: ReportOpt = None,
    json_out: JsonOpt = None,
    fail_on: FailOpt = "never",
    refresh_targets: RefreshOpt = None,
    reread: RereadOpt = False,
    batch: BatchOpt = False,
    github_annotations: AnnotationsOpt = False,
) -> None:
    """Check the docs and, depending on --mode, fix them locally or in a docs pull request:
    generated sections rebuilt from the code, outdated text fixed and new sections written by
    AI, and the sync state recorded."""
    if mode not in ("report", "write", "pr"):
        raise _fail("--mode must be one of: report, write, pr")
    if fail_on not in ("never", "any"):
        raise _fail("--fail-on must be one of: never, any")
    started = time.monotonic()
    refresh = _refresh(refresh_targets)
    try:
        config, docs_inv, router, result = _run_check(
            repo, docs, scratch, since, refresh, reread=reread, batch=batch
        )
    except RunStopped as stop:
        raise _stopped(stop, report=report, json_out=json_out) from None
    except (ConfigError, ReadError, LLMError, GitError) as e:
        raise _fail(e) from e
    # A write or pr run makes the changes itself: its report does not tell to run it.
    _finish(result, router, started, report=report, json_out=json_out, commands=mode == "report")
    if github_annotations:
        _print_annotations(repo, docs_inv, result)
    if mode == "report":
        _report_refresh(refresh)
        if result.open_findings and fail_on == "any":
            raise typer.Exit(1)
        return

    code_inv = Inventory.scan(repo, scan_settings(config))
    changes = _plan_run_changes(router, config, result, docs_inv, code_inv, repo, ai_fixes)
    _print_prose(changes.prose)
    _print_sections(changes.sections)
    output = _RunOutput.split(changes, docs_inv, repo)
    if ai_docs_present(config, repo):
        _add_ai_docs(
            output,
            router if ai_fixes else None,
            config,
            result,
            changes,
            code_inv,
            docs_inv,
            refresh,
        )
    _store_docs_reading(router, config, result, docs_inv, changes)
    # What this run leaves in every generated part, so a later edit by a person is told from
    # DocNevis's own output.
    remembered = dict(result.readings.written)
    _record_written(result.readings, config, docs_inv, changes.files, output.ai_written)
    # It changes with the docs, except the first time DocNevis records it in a repo: that
    # alone is worth a PR too, or later hand edits could not be told from its own output.
    written_changed = result.readings.written != remembered
    commit = head_commit(repo)
    repo_id = code_repo_id(repo)
    # A run that stopped at its limit leaves the sync point where it was, so the next run
    # covers the same change and does the rest (the answers so far are in the cache).
    stopped = router.budget.stopped
    if commit is not None and not stopped:
        state = SyncState.load(docs_inv.root)
        state.record(repo_id, commit, result.read.current)
        output.files[str(STATE_FILE)] = state.to_json()
    if result.readings.changed:
        # What the AI read, so the next run (on any machine) reads it the same way.
        output.files[str(READINGS_FILE)] = result.readings.to_json()
    summary = _run_summary(changes, output, result, refresh, repo_id, commit, stopped)
    if mode == "write":
        _write_run(output, changes, docs_inv, repo, synced=bool(commit and not stopped))
    else:
        _deliver_run(
            output,
            changes,
            result,
            config,
            docs_inv,
            repo,
            repo_id,
            commit,
            stopped,
            summary,
            written_changed=written_changed,
        )
    _report_refresh(refresh)
    left = changes.unresolved
    if left:
        if stopped:
            out.print(f"{plural(len(left), 'finding')} not done this run (the next run continues):")
        else:
            need = "needs" if len(left) == 1 else "need"
            out.print(f"{plural(len(left), 'finding')} still {need} a person:")
        for f in left:
            out.print(f"  - {esc(f.where)}: {esc(describe(f))}")
    out.print(_ai_summary(router, started))
    if stopped:
        out.print(
            f"[yellow]Stopped at the run's limit ({esc(stopped)}). What was done is kept and the "
            f"sync point was not moved. {STOPPED_HELP}[/yellow]"
        )
        raise typer.Exit(STOPPED_EXIT)
    if left and fail_on == "any":
        raise typer.Exit(1)


@dataclass
class _RunOutput:
    """What a write or pr run writes: files of the docs repo, files of the code repo (with
    docs in a separate repo), cards to delete, and the AI docs it updated or covers."""

    files: dict[str, str]
    code_files: dict[str, str]
    same_docs: bool
    removed: list[str] = field(default_factory=list)
    ai_updated: list[str] = field(default_factory=list)
    ai_notes: list[str] = field(default_factory=list)
    ai_written: dict[str, str] = field(default_factory=dict)

    @classmethod
    def split(cls, changes: Changes, docs_inv: Inventory, repo: Path) -> _RunOutput:
        # AI docs live in the code repo; they go in the docs PR only when that is the same
        # repo. With the docs in a separate repo, docs kept in the code repo
        # ("code:README.md") are written there, with the AI docs, in a pull request on it.
        same = docs_inv.root.resolve() == repo.resolve()
        files = {p: t for p, t in changes.files.items() if same or not p.startswith(CODE_PREFIX)}
        code = {
            p.removeprefix(CODE_PREFIX): t
            for p, t in changes.files.items()
            if not same and p.startswith(CODE_PREFIX)
        }
        return cls(files, code, same)


def _plan_run_changes(
    router: Router,
    config: Config,
    result: CheckResult,
    docs_inv: Inventory,
    code_inv: Inventory,
    repo: Path,
    ai_fixes: bool,
) -> Changes:
    try:
        if ai_fixes:
            route = router.route("write")
            out.print(f"Fixing the docs with {_model(route)}...")
        return plan_changes(
            router,
            config,
            result.findings,
            docs_inv.root,
            docs_inv.read,
            docs_inv.docs(),
            result.read.current,
            code_inv.read,
            repo,
            project=project_words(code_inv),
            code_files=code_inv.files,
            ai=ai_fixes,
        )
    except (ConfigError, ReadError, LLMError, GitError) as e:
        raise _fail(e) from e


def _add_ai_docs(
    output: _RunOutput,
    router: Router | None,
    config: Config,
    result: CheckResult,
    changes: Changes,
    code_inv: Inventory,
    docs_inv: Inventory,
    refresh: Refresh | None,
) -> None:
    """The docs for AI agents, built from the docs as this run is about to write them (not as
    they were). In one repo the docs are also code files (the README feeds the overview)."""
    repo = code_inv.root
    try:
        new_docs = Overlay.over(docs_inv, changes.files)
        new_code = Overlay.over(code_inv, changes.files if output.same_docs else output.code_files)
        # What the code change removed or renamed, so AI docs drop or rename it instead of
        # rewording it.
        diff = result.read.diff
        renames = diff.renames() if diff is not None else {}
        gone_facts = diff.removed if diff is not None else []
        renamed = {f.name: renames[f.key].name for f in gone_facts if f.key in renames}
        gone = {f.name for f in gone_facts if f.key not in renames}
        ai = build_ai_docs(
            router, config, new_code, new_docs, result.read.current, refresh, gone, renamed
        )
    except LLMError as e:
        raise _fail(e) from e
    output.ai_notes = ai.problems + [f"left out: {note}" for note in ai.dropped]
    for note in output.ai_notes:
        out.print(f"[yellow]{esc(note)}[/yellow]")
    (output.files if output.same_docs else output.code_files).update(ai.files)
    output.removed = ai.removed
    output.ai_updated = sorted(ai.files)
    if ai.files or ai.removed:
        out.print(
            f"Docs for AI agents: {plural(len(ai.files), 'file')} updated, "
            f"{plural(len(ai.removed), 'card')} removed."
        )
    output.ai_written = {
        path: ai.files.get(path) or (repo / path).read_text(encoding="utf-8")
        for path in ai.covered
        if path not in ai.removed and (path in ai.files or (repo / path).is_file())
    }


def _store_docs_reading(
    router: Router, config: Config, result: CheckResult, docs_inv: Inventory, changes: Changes
) -> None:
    """The docs as this run writes them are read now and the reading stored with them, so once
    the docs PR is merged a run reads them from the stored readings: no AI calls, and the
    same findings on every machine (else every quiet run after it would read them again)."""
    written_docs = [p for p in changes.doc_changes if p in {m.docs for m in config.mappings}]
    if not written_docs:
        return
    try:
        read_claims(
            router,
            config,
            written_docs,
            Overlay.over(docs_inv, changes.files).read,
            result.read.current,
            readings=result.readings,
        )
    except LLMError as e:
        out.print(
            f"[yellow]The docs as written were not read ({esc(e)}); the next run reads them."
            "[/yellow]"
        )


def _run_summary(
    changes: Changes,
    output: _RunOutput,
    result: CheckResult,
    refresh: Refresh | None,
    repo_id: str,
    commit: str | None,
    stopped: str | None,
    *,
    ai_docs: bool = True,
) -> str:
    """What the run changed, for the docs PR body (without the docs for AI agents for the
    docs repository's PR when they go to the code repository's)."""
    parts = [
        summary_markdown(changes, _source_link(repo_id, commit)),
        _ai_docs_summary(output.ai_updated, output.removed, refresh, output.ai_notes)
        if ai_docs
        else "",
    ]
    if stopped:
        parts.insert(0, _stopped_summary(stopped, changes.unresolved))
    if str(READINGS_FILE) in output.files and (notes := result.readings.summary()):
        parts.append("\n".join(["### Stored readings", "", *(f"- {n}" for n in notes)]))
    # One blank line between the parts, so each heading starts a new block.
    return "\n\n".join(s.strip("\n") for s in parts if s.strip()) + "\n"


def _write_run(
    output: _RunOutput, changes: Changes, docs_inv: Inventory, repo: Path, *, synced: bool
) -> None:
    """`--mode write`: the files written in place."""
    for path, text in output.files.items():
        _write_file(docs_inv.path(path), text)
    for path, text in output.code_files.items():
        _write_file(repo / path, text)
    for path in output.removed:
        (repo / path).unlink(missing_ok=True)
    docs = changes.doc_changes
    parts = [joined([f"`{d}`" for d in docs], limit=3)] if docs else []
    if str(DECISIONS_FILE) in changes.files:
        parts.append(f"the reviewed decisions (`{DECISIONS_FILE}`)")
    if synced:
        parts.append(f"the sync point (`{STATE_FILE}`)")
    if not parts:
        out.print("No doc needed a change.")
        return
    where = shown_path(docs_inv.root)
    inside = "" if where == "." else f" in {esc(where)}"
    out.print(f"Updated {joined(parts)}{inside}.")


def _deliver_run(
    output: _RunOutput,
    changes: Changes,
    result: CheckResult,
    config: Config,
    docs_inv: Inventory,
    repo: Path,
    repo_id: str,
    commit: str | None,
    stopped: str | None,
    summary: str,
    *,
    written_changed: bool,
) -> None:
    """`--mode pr`: a docs PR, and with the docs in a separate repo a PR on the code repo."""
    files, removed, same_docs = output.files, output.removed, output.same_docs
    # The sync state and the readings alone are not worth a PR, unless they record hand edits
    # (merging the PR records them, so they are not reported again) or new readings of the
    # docs (until they are stored, every run reads those docs with AI again).
    machine = {str(STATE_FILE), str(READINGS_FILE)}
    readings = result.readings
    docs_changed = (
        bool(set(files) - machine)
        or bool(removed and same_docs)
        or bool(
            (result.hand_edits or written_changed or readings.moved or readings.docs_changed)
            and str(READINGS_FILE) in files
        )
    )
    code_changed = not same_docs and bool(output.code_files or removed)
    if not docs_changed and not code_changed:
        out.print("No doc needs changes, so no docs PR was opened.")
    short = commit[:12] if commit else "working tree"
    glance = glance_markdown(changes, output.ai_updated, removed, stopped=bool(stopped))
    if result.hand_edits:
        glance += (
            f"\n- **Hand edits:** {len(result.hand_edits)} found in generated parts "
            "(listed in the check below)."
        )
    body = _pr_body(
        _pr_intro(repo_id, commit, _commit_of(repo, result.mode.since)),
        glance,
        summary,
        [] if stopped else changes.unresolved,
        _report_markdown(result, "DocNevis report", commands=False),
        len(result.open_findings),
    )
    docs_body = body
    if not same_docs:
        # With the docs in their own repository, the docs for AI agents (and docs marked
        # `in: code`) go to a pull request on the code repository: this one only points there.
        docs_glance = glance_markdown(changes, [], [], stopped=bool(stopped))
        if output.ai_updated or removed:
            docs_glance += (
                "\n- **Docs for AI agents:** in the pull request on the code repository, "
                "where agents read them."
            )
        if result.hand_edits:
            docs_glance += (
                f"\n- **Hand edits:** {len(result.hand_edits)} found in generated parts "
                "(listed in the check below)."
            )
        docs_body = _pr_body(
            _pr_intro(repo_id, commit, _commit_of(repo, result.mode.since)),
            docs_glance,
            _run_summary(changes, output, result, None, repo_id, commit, stopped, ai_docs=False),
            [] if stopped else changes.unresolved,
            _report_markdown(result, "DocNevis report", commands=False),
            len(result.open_findings),
        )

    def newer(other: str) -> bool:
        # The PR was built from `other`: a run for an older commit leaves it alone.
        return commit is not None and is_ancestor(repo, commit, other)

    try:
        if docs_changed:
            pr = open_docs_pr(
                docs_inv.root,
                files,
                branch=branch_for(repo_id),
                base=branch_of(config.docs, docs_inv.root),
                title=f"docs: sync with {repo_id} at {short}",
                body=docs_body,
                labels=config.delivery.labels,
                # Old cards are in the docs repo only when it is the code repo.
                deleted=removed if same_docs else [],
                proposal=proposal_key(
                    {k: v for k, v in files.items() if k not in machine},
                    removed if same_docs else [],
                ),
                source=commit or "",
                newer=newer,
            )
            _print_pr("docs PR", pr)
        if code_changed:
            # The docs kept next to the code: AI docs and docs marked `in: code`. The token
            # for this repo is the workflow's own (the docs token may not reach it).
            pr = open_docs_pr(
                repo,
                output.code_files,
                branch=branch_for(repo_id),
                base=branch_of(config.code, repo),
                title=f"docs: sync AI docs and code-repo docs at {short}",
                body=body,
                labels=config.delivery.labels,
                deleted=removed,
                token=os.environ.get("DOCNEVIS_CODE_TOKEN") or None,
                proposal=proposal_key(output.code_files, removed),
                source=commit or "",
                newer=newer,
            )
            _print_pr("code repo PR", pr)
    except DeliveryError as e:
        raise _fail(e) from e


def _stopped_summary(reason: str, left: list[Finding]) -> str:
    """The part of a docs PR summary for a run that stopped at its limit."""
    lines = [
        "### Stopped at the run's limit",
        "",
        f"This run reached its limit ({reason}) before it was done. The changes below were "
        f"made and checked; {plural(len(left), 'finding')} not done (listed in the report). "
        "The sync point was not moved, so the next run continues with them. " + STOPPED_HELP,
    ]
    return "\n".join(lines)


def _ai_docs_summary(
    updated: list[str],
    removed: list[str],
    refresh: Refresh | None,
    notes: list[str] | None = None,
) -> str:
    """The AI docs part of a docs PR summary: what changed, what a reviewer should know about
    it (a name an update took out, a card that did not pass), and what was asked again."""
    out_lines: list[str] = []
    if updated or removed:
        out_lines += ["### Docs for AI agents updated", ""]
        out_lines += [f"- `{path}`" for path in updated]
        out_lines += [f"- `{path}` (removed: its module no longer exists)" for path in removed]
        out_lines.append("")
    if notes:
        out_lines += ["Notes on the docs for AI agents:", ""]
        out_lines += [f"- {note}" for note in notes]
        out_lines.append("")
    if refresh is not None and refresh.matched:
        out_lines += ["### Asked again (`--refresh`)", ""]
        out_lines.append(
            "These were written again from scratch, past the stored AI answers: "
            + ", ".join(f"`{t}`" for t in refresh.targets if t in refresh.matched)
            + "."
        )
        out_lines.append("")
    return "\n".join(out_lines)


def _record_written(
    readings: Readings,
    config: Config,
    docs_inv: Inventory,
    doc_files: dict[str, str],
    ai_texts: dict[str, str],
) -> None:
    """Remember the generated sections of the mapped docs as this run leaves them (its new
    text, or the current one), and the docs for AI agents."""
    available = set(docs_inv.docs()) | set(doc_files)
    for mapping in config.mappings:
        if mapping.managed and mapping.docs in available:
            text = doc_files.get(mapping.docs)
            record_doc(
                readings, mapping.docs, text if text is not None else docs_inv.read(mapping.docs)
            )
    for path, text in ai_texts.items():
        record_ai_doc(readings, path, text)


def _print_pr(what: str, pr: PullRequest | None) -> None:
    if pr is None:
        return
    if pr.stale:
        out.print(
            f"[yellow]No {what} update: a run for a newer commit already updated "
            f"{esc(pr.url or 'it')}.[/yellow]"
        )
        return
    if pr.declined:
        out.print(
            f"[yellow]No {what} opened: the same changes were proposed in {esc(pr.url)}, which was "
            "closed without merging. A different proposal (after new code changes) opens a "
            "new one.[/yellow]"
        )
        return
    out.print(f"{'Opened' if pr.created else 'Updated'} {what}: {esc(pr.url)}")
    if pr.kept_commits:
        out.print(
            f"  Built on top of {plural(pr.kept_commits, 'commit')} by people; their edits stay."
        )
    if pr.kept_files:
        out.print(
            "[yellow]  Their version was kept where both changed the same lines: "
            f"{esc(', '.join(pr.kept_files))}.[/yellow]"
        )


def _write_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text(path, text)


def _print_region_problems(updates: list[DocUpdate]) -> None:
    for u in updates:
        for problem in u.problems:
            out.print(f"[yellow]{esc(u.doc)}: {esc(problem)}[/yellow]")


@app.command()
def update(
    repo: RepoArg = Path("."),
    docs: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            file_okay=False,
            resolve_path=True,
            help="Local checkout of the docs, when they live in a separate repository.",
        ),
    ] = None,
    facts_file: Annotated[
        Path | None,
        typer.Option(
            "--facts", exists=True, dir_okay=False, help="Use saved facts instead of reading."
        ),
    ] = None,
    write: Annotated[bool, typer.Option(help="Write the changes to the doc files.")] = False,
    check_only: Annotated[
        bool, typer.Option("--check", help="Exit with code 1 if any section is out of date.")
    ] = False,
) -> None:
    """Rebuild the marked sections of docs (tables, lists, trees) from the code facts."""
    try:
        config, _ = _load(repo)
        code_inv = Inventory.scan(repo, scan_settings(config))
        config, docs_inv = docs_view(config, code_inv, docs)
        readings = Readings.load(docs_inv.root)
        if facts_file is not None:
            facts = FactSet.load(facts_file)
        else:
            router = Router(config.llm, repo)
            with Progress(console=out, transient=True) as progress:
                task = progress.add_task("reading", total=None)

                def tick(done: int, total: int, label: str) -> None:
                    progress.update(task, total=total, completed=done, description=label[:70])

                facts = read_repo(
                    router, config, code_inv, readings=readings, on_progress=tick
                ).current
        # Hand edits first: values the AI wrote are adopted before the sections are rebuilt.
        mapped = {m.docs for m in config.mappings} & set(docs_inv.docs())
        current = {d: docs_inv.read(d) for d in mapped}
        current = without_own_docs(readings, current, repo, docs_inv.root)
        edits = doc_edits(config, current, facts, readings)
        updates = managed_updates(config, docs_inv, facts, repo)
    except (ConfigError, ReadError, LLMError, GitError) as e:
        raise _fail(e) from e
    if edits:
        out.print(Markdown("\n".join(hand_markdown(edits))))

    if not updates:
        out.print(
            "No generated sections yet (`managed:` under a mapping in .docnevis.yml; "
            "`docnevis init` proposes them)."
        )
        return
    _print_region_problems(updates)
    changed = [u for u in updates if u.changed]
    for u in changed:
        out.print(Syntax(u.diff(), "diff", theme="ansi_dark", word_wrap=True))
        if write:
            write_text(docs_inv.path(u.doc), u.new)
    if write:
        for u in updates:
            record_doc(readings, u.doc, u.new)
    if write and readings.changed:
        readings.save(docs_inv.root)
    total = sum(len(u.regions) for u in updates)
    outdated = sum(len(u.changed) for u in updates)
    if not outdated:
        out.print(
            "The generated section is up to date."
            if total == 1
            else f"All {total} generated sections are up to date."
        )
    elif write:
        out.print(f"Updated {outdated} of {plural(total, 'generated section')}.")
    else:
        out.print(
            f"{outdated} of {plural(total, 'generated section')} out of date "
            "(`docnevis update --write` updates them)."
        )
    if check_only and outdated:
        raise typer.Exit(1)


recipes_app = typer.Typer(
    help="Search rules written by AI that read code without AI.", no_args_is_help=True
)
app.add_typer(recipes_app, name="recipes")


def _reference_facts(
    repo: Path, config: Config, types: list[str], router: Router, code_inv: Inventory
) -> FactSet:
    """The AI's own reading (no recipes), which recipes must reproduce: read with the model
    that writes the recipes (the `rules` route). Recipes copy this reading exactly and replace
    it on every later run, so an item it misses is missed for good; a small reading model
    skims big files (fd's cli.rs: 19 to 42 of its 50 options with Haiku, 49 to 50 with
    Opus)."""
    chosen = {t: config.fact_types[t] for t in types}
    files = code_inv.matching([g for ft in chosen.values() for g in ft.look_in])
    with router.careful(), Progress(console=out, transient=True) as progress:
        task = progress.add_task("reading", total=None)

        def tick(done: int, total: int, label: str) -> None:
            progress.update(task, total=total, completed=done, description=label[:70])

        facts, _ = read_code(router, files, code_inv.read, chosen, on_progress=tick)
    return facts


def _types(config: Config, requested: list[str] | None) -> list[str]:
    unknown = [t for t in requested or [] if t not in config.fact_types]
    if unknown:
        known = ", ".join(config.fact_types) or "none; run `docnevis init`"
        raise _fail(f"unknown kind of item: {', '.join(unknown)} (the config has: {known})")
    return requested or list(config.fact_types)


TypesOpt = Annotated[
    list[str] | None, typer.Option("--type", help="Only this kind of item (repeatable).")
]


def _scope_of(ft: FactType, code: Inventory) -> Callable[[str], str] | None:
    """For a kind per package, the package of each file (recipes are checked per package)."""
    if ft.scope != "package":
        return None
    return Packages(set(code.files), code.read).of


NOT_DONE = "[yellow]not done this run[/yellow]"


@recipes_app.command("learn")
def recipes_learn(
    repo: RepoArg = Path("."),
    fact_type: TypesOpt = None,
    attempts: Annotated[int, typer.Option(help="Tries per kind of item.")] = MAX_ATTEMPTS,
) -> None:
    """Have the AI write recipes, and keep those that reproduce its facts exactly."""
    started = time.monotonic()
    try:
        config, _ = _load(repo)
        types = _types(config, fact_type)
        code_inv = Inventory.scan(repo, scan_settings(config))
        router = Router(config.llm, repo)
        with router.careful():
            out.print(f"Reading the code with {_model(router.route('read'))}...")
        try:
            facts = _reference_facts(repo, config, types, router, code_inv)
        except BudgetExceeded as e:
            out.print(f"[red]Stopped at the run's limit while reading the code:[/red] {esc(e)}")
            raise _learn_stopped(router, started) from e
        book = RecipeBook.load(repo)
        out.print(
            f"Writing recipes (search patterns that find the same items without AI) with "
            f"[bold]{esc(router.route('rules').model)}[/bold]..."
        )
        table = Table(title="Recipes")
        for col in ("kind of item", "items", "tries", "result"):
            table.add_column(col)
        accepted = dropped = 0
        stopped = ""
        for name in types:
            expected = facts.of_type(name)
            if stopped:
                table.add_row(esc(name), str(len(expected)), "-", NOT_DONE)
                continue
            if not expected:
                table.add_row(esc(name), "0", "-", "[dim]no items found; nothing to learn[/dim]")
                continue
            try:
                result = learn_recipes(
                    router,
                    name,
                    config.fact_types[name],
                    expected,
                    code_inv.matching(config.fact_types[name].look_in),
                    code_inv.read,
                    commit=head_commit(repo),
                    attempts=attempts,
                    scope_of=_scope_of(config.fact_types[name], code_inv),
                )
            except BudgetExceeded as e:
                # The recipes accepted so far are saved; the rest wait for the next run.
                stopped = str(e)
                table.add_row(esc(name), str(len(expected)), "-", NOT_DONE)
                continue
            if result.accepted:
                book.replace_type(name, result.recipes, result.no_facts)
                accepted += 1
                count = len(result.recipes)
                status = (
                    f"[green]accepted[/green]: {plural(count, 'recipe')} "
                    f"{'finds' if count == 1 else 'find'} exactly these items"
                )
            else:
                status = f"[red]not accepted[/red]: {esc(result.agreement.summary())}"
                note, removed = _earlier_recipes(
                    book, name, config.fact_types[name], expected, code_inv
                )
                status += note
                dropped += removed
            table.add_row(esc(name), str(len(expected)), str(result.attempts), status)
    except (ConfigError, LLMError, RecipeError) as e:
        raise _fail(e) from e
    out.print(table)
    if accepted or dropped:
        saved = esc(shown_path(book.save(repo)))
        if accepted:
            out.print(f"Saved {saved}: these kinds are now read without AI, exactly and for free.")
        else:
            out.print(f"Saved {saved}.")
    if stopped:
        out.print(f"[red]Stopped at the run's limit:[/red] {esc(stopped)}")
        raise _learn_stopped(router, started)
    _learn_spent(router, started)


def _learn_spent(router: Router, started: float) -> None:
    out.print(_ai_summary(router, started))


def _learn_stopped(router: Router, started: float) -> typer.Exit:
    """`recipes learn` stopped at the cost or token limit: what it paid for is cached, so
    running it again (with a higher limit) continues where it stopped."""
    out.print(
        "The answers so far are saved: raise `llm.budget.max_usd_per_run` in .docnevis.yml "
        "(or learn fewer kinds with --type) and run `docnevis recipes learn` again to go on."
    )
    _learn_spent(router, started)
    return typer.Exit(STOPPED_EXIT)


def _earlier_recipes(
    book: RecipeBook, name: str, ft: FactType, expected: list[Fact], code_inv: Inventory
) -> tuple[str, bool]:
    """After a failed re-learn: the kind's earlier recipes are kept while they still agree with
    the AI's reading they were just compared with, and removed when they do not (a changed
    `describe` can make them read other items): the kind is then read by AI."""
    earlier = book.for_type(name)
    if not earlier:
        return "", False
    agreement = check_recipes(
        earlier,
        expected,
        code_inv.matching(ft.look_in),
        code_inv.read,
        list(dict.fromkeys(["name", *ft.fields])),
        _scope_of(ft, code_inv),
        ft.scope_field,
    )
    if agreement.ok:
        return "; the earlier recipes still match and are kept", False
    book.replace_type(name, [])
    return "; the earlier recipes no longer match the AI's reading, so they are removed", True


@recipes_app.command("check")
def recipes_check(repo: RepoArg = Path("."), fact_type: TypesOpt = None) -> None:
    """Compare the recipes with a fresh AI reading. Exit code 1 if any disagree."""
    try:
        config, _ = _load(repo)
        types = _types(config, fact_type)
        book = RecipeBook.load(repo)
        types = [t for t in types if book.for_type(t)]
        if not types:
            out.print("No recipes yet. Create them with `docnevis recipes learn`.")
            return
        code_inv = Inventory.scan(repo, scan_settings(config))
        router = Router(config.llm, repo)
        facts = _reference_facts(repo, config, types, router, code_inv)
        failed = 0
        for name in types:
            ft = config.fact_types[name]
            agreement = check_recipes(
                book.for_type(name),
                facts.of_type(name),
                code_inv.matching(ft.look_in),
                code_inv.read,
                list(dict.fromkeys(["name", *ft.fields])),
                _scope_of(ft, code_inv),
                ft.scope_field,
            )
            failed += not agreement.ok
            mark = "[green]ok[/green]" if agreement.ok else "[red]differs[/red]"
            out.print(f"  {mark}  {esc(name)}: {esc(agreement.summary())}")
    except (ConfigError, LLMError, RecipeError) as e:
        raise _fail(e) from e
    if failed:
        out.print("Re-learn with `docnevis recipes learn --type <fact type>`.")
        raise typer.Exit(1)


@recipes_app.command("list")
def recipes_list(repo: RepoArg = Path(".")) -> None:
    """Show the saved recipes."""
    try:
        book = RecipeBook.load(repo)
    except RecipeError as e:
        raise _fail(e) from e
    if not book.recipes:
        out.print("No recipes yet. Create them with `docnevis recipes learn`.")
        return
    table = Table(title=f"Recipes in {esc(shown_path(repo / RECIPES_FILE))}")
    table.add_column("kind of item", no_wrap=True)
    table.add_column("files", no_wrap=True)
    table.add_column("pattern (in full in the file)", no_wrap=True, overflow="ellipsis", ratio=1)
    table.add_column("checked", no_wrap=True)
    for r in book.recipes:
        checked = f"{r.verified.get('facts', '?')} items, {r.verified.get('date', '?')}"
        pattern = " ".join(r.pattern.split())
        table.add_row(esc(r.fact_type), esc(r.glob), esc(pattern), esc(checked))
    for name, paths in book.no_facts.items():
        for path in paths:
            table.add_row(esc(name), esc(path), "[dim]none: checked to hold no items[/dim]", "")
    out.print(table)


@app.command()
def fix(
    repo: RepoArg = Path("."),
    docs: DocsOpt = None,
    scratch: ScratchOpt = False,
    since: SinceOpt = None,
    write: Annotated[bool, typer.Option(help="Write the edits to the doc files.")] = False,
    sections: Annotated[
        bool, typer.Option(help="Also write new sections for things no doc mentions.")
    ] = True,
) -> None:
    """Fix outdated text with AI, and add sections for new things: small, checked edits with
    code citations."""
    started = time.monotonic()
    try:
        config, docs_inv, router, result = _run_check(repo, docs, scratch, since)
        route = router.route("write")
        out.print(f"Writing fixes with {_model(route)}...")
        code_inv = Inventory.scan(repo, scan_settings(config))
        changes = plan_changes(
            router,
            config,
            result.findings,
            docs_inv.root,
            docs_inv.read,
            docs_inv.docs(),
            result.read.current,
            code_inv.read,
            repo,
            project=project_words(code_inv),
            code_files=code_inv.files,
            sections=sections,
            managed=False,
        )
    except (ConfigError, ReadError, LLMError, GitError) as e:
        raise _fail(e) from e
    _print_prose(changes.prose)
    _print_sections(changes.sections)
    if write:
        for path, text in changes.files.items():
            _write_file(docs_inv.path(path), text)
        if result.readings.changed:
            result.readings.save(docs_inv.root)
        if str(DECISIONS_FILE) in changes.files:
            out.print(f"Recorded the 'no change needed' answers in `{DECISIONS_FILE}`.")
    done = joined(
        [
            plural(len(changes.prose.applied()), "edit"),
            plural(len(changes.sections.added()), "new section"),
        ]
    )
    out.print(f"{done} written." if write else f"{done} proposed (--write applies them).")
    out.print(_ai_summary(router, started))


def _show_diff(diff: str) -> None:
    """An edit's changed lines (no file names or line counters: the heading above says where)."""
    lines = [line for line in diff.splitlines() if not line.startswith(("---", "+++", "@@"))]
    if lines:
        out.print(Syntax("\n".join(lines), "diff", theme="ansi_dark", word_wrap=True))


def _show_sources(citations: list[Evidence]) -> None:
    if citations:
        where = ", ".join(f"{c.file}:{c.line}" for c in citations)
        out.print(f"    [dim]Source: {esc(where)}[/dim]")


def _print_sections(added: SectionsResult) -> None:
    labels = {
        "added": "[green]New section[/green]",
        "no_section": "[cyan]No section needed[/cyan]",
        "rejected": "[yellow]Not added[/yellow]",
        "reverted": "[yellow]Undone[/yellow]",
    }
    for s in added.sections:
        where = f'{s.doc}, after "{s.after}"' if s.doc else "no doc"
        out.print(f"{labels[s.status]} for {esc(s.fact.name)} ({esc(where)})")
        if s.reason:
            out.print(f"    [dim]Why: {esc(s.reason)}[/dim]")
        if s.note:
            out.print(f"    [dim]DocNevis: {esc(s.note)}[/dim]")
        if s.status == "added":
            _show_diff(s.diff())
            _show_sources(s.citations)


def _print_prose(prose: ProseResult) -> None:
    labels = {
        "applied": "[green]Fixed[/green]",
        "no_change": "[cyan]No change needed[/cyan]",
        "rejected": "[yellow]Not fixed[/yellow]",
        "reverted": "[yellow]Undone[/yellow]",
    }
    for e in prose.edits:
        out.print(f"{labels[e.status]} {esc(_where(e.finding))}: {esc(describe(e.finding))}")
        if e.reason:
            out.print(f"    [dim]Why: {esc(e.reason)}[/dim]")
        if e.note:
            out.print(f"    [dim]DocNevis: {esc(e.note)}[/dim]")
        if e.status in ("applied", "reverted"):
            _show_diff(e.diff())
            _show_sources(e.citations)


def _where(f: Finding) -> str:
    """'README.md, line 4' or 'README.md, lines 311-348'."""
    if f.doc is None:
        return "the code"
    lines = f"line {f.first}" if f.first == f.last else f"lines {f.first}-{f.last}"
    return f"{f.doc}, {lines}"


@app.command()
def generate(
    repo: RepoArg = Path("."),
    docs: DocsOpt = None,
    write: Annotated[
        bool, typer.Option(help="Write the new pages and add them to the config.")
    ] = False,
) -> None:
    """Write docs for kinds of facts that no doc covers yet: pages with prose from the code and
    reference sections that stay up to date."""
    started = time.monotonic()
    try:
        config, config_path = _load(repo)
        code_inv = Inventory.scan(repo, scan_settings(config))
        config, docs_inv = docs_view(config, code_inv, docs)
        router = Router(config.llm, repo)
        with router.careful():
            out.print(f"Reading the code with {_model(router.route('read'))}...")
        with Progress(console=out, transient=True) as progress:
            task = progress.add_task("reading", total=None)

            def tick(done: int, total: int, label: str) -> None:
                progress.update(task, total=total, completed=done, description=label[:70])

            readings = Readings.load(docs_inv.root)
            facts = read_repo(router, config, code_inv, readings=readings, on_progress=tick).current
        out.print(f"Planning and writing with [bold]{esc(router.route('write').model)}[/bold]...")
        result = generate_docs(router, config, code_inv, docs_inv, facts)
    except (ConfigError, ReadError, LLMError, GitError) as e:
        raise _fail(e) from e

    if not result.target_types:
        out.print("Every kind of fact already has docs; nothing to generate.")
        return
    for problem in result.problems:
        out.print(f"[yellow]{esc(problem)}[/yellow]")
    if result.from_layout:
        out.print(f"Following the layout `docnevis init` proposed ({LAYOUT_FILE}).")
    for page in result.pages:
        out.print(
            f"\n[bold]{esc(page.path)}[/bold]: {esc(page.title)} "
            f"({esc(', '.join(page.fact_types))})"
        )
        for s in page.sections:
            mark = {
                "written": "prose",
                "generated": "reference (auto-updated)",
                "dropped": "[yellow]dropped[/yellow]",
            }[s.status]
            note = f" [dim]({esc(s.note)})[/dim]" if s.note else ""
            out.print(f"  - {esc(s.heading)}: {mark}{note}")
        if not write:
            out.print(Syntax(page.text, "markdown", theme="ansi_dark", word_wrap=True))
    if write and result.pages:
        for page in result.pages:
            target = docs_inv.root / page.path
            if target.exists():
                out.print(f"[yellow]{esc(page.path)} exists; not overwritten.[/yellow]")
                continue
            _write_file(target, page.text)
            record_doc(readings, page.path, page.text)
        path = config_path or repo / CONFIG_NAME
        if path.is_file():
            # Added to the file as it is: init's comments stay, and the environment's provider
            # overrides (DOCNEVIS_PROVIDER_<NAME>_TYPE) are for this machine, never saved.
            text = add_mappings(path.read_text(encoding="utf-8"), result.mappings)
            parse_config(yaml.safe_load(text), str(path))  # still a valid config
        else:
            updated = config.model_copy(update={"mappings": [*config.mappings, *result.mappings]})
            text = (
                "# DocNevis configuration (pages added by `docnevis generate`).\n\n"
                + dump_config(updated)
            )
        write_text(path, text)
        if readings.changed:
            readings.save(docs_inv.root)
        # The layout init saved is done with once its pages are written.
        (docs_inv.root / LAYOUT_FILE).unlink(missing_ok=True)
        out.print(f"Wrote {plural(len(result.pages), 'page')} and updated {esc(shown_path(path))}.")
    elif result.pages:
        out.print(f"{plural(len(result.pages), 'page')} proposed (use --write to create them).")
    out.print(_ai_summary(router, started))


@app.command("ai-docs")
def ai_docs(
    repo: RepoArg = Path("."),
    docs: DocsOpt = None,
    write: Annotated[bool, typer.Option(help="Write the files.")] = False,
    check_only: Annotated[
        bool,
        typer.Option(
            "--check",
            help="No AI: exit with code 1 if the parts built from facts are out of date.",
        ),
    ] = False,
    refresh_targets: RefreshOpt = None,
    batch: BatchOpt = False,
) -> None:
    """Build the docs for AI coding agents (AGENTS.md, CLAUDE.md, llms.txt, context cards)
    from the same facts as the human docs."""
    started = time.monotonic()
    try:
        config, _ = _load(repo)
        config.llm.batch = config.llm.batch or batch
        code_inv = Inventory.scan(repo, scan_settings(config))
        config, docs_inv = docs_view(config, code_inv, docs)
        if check_only and not ai_docs_present(config, repo):
            out.print(
                "This repository has no docs for AI agents yet. `docnevis ai-docs --write` "
                "creates them (AGENTS.md, CLAUDE.md, llms.txt, llms-full.txt and a card per "
                "module); `docnevis estimate` shows what that costs."
            )
            raise typer.Exit(1)
        router = Router(config.llm, repo)
        with Progress(console=out, transient=True) as progress:
            task = progress.add_task("reading", total=None)

            def tick(done: int, total: int, label: str) -> None:
                progress.update(task, total=total, completed=done, description=label[:70])

            readings = Readings.load(docs_inv.root)
            refresh = None if check_only else _refresh(refresh_targets)
            facts = read_repo(
                router, config, code_inv, readings=readings, refresh=refresh, on_progress=tick
            ).current
        if not check_only:
            out.print(f"Writing with [bold]{esc(router.route('write').model)}[/bold]...")
        edits = ai_doc_edits(readings, ai_doc_texts(config, repo), own_root(repo, docs_inv.root))
        result = build_ai_docs(
            None if check_only else router, config, code_inv, docs_inv, facts, refresh
        )
        _report_refresh(refresh)
    except (ConfigError, ReadError, LLMError, GitError) as e:
        raise _fail(e) from e
    if edits:
        cards = config.ai_docs.out.rstrip("/") + "/cards/"
        out.print(Markdown("\n".join(hand_markdown(edits, cards))))
    for problem in result.problems:
        out.print(f"[yellow]{esc(problem)}[/yellow]")
    for note in result.dropped:
        out.print(f"[yellow]left out: {esc(note)}[/yellow]")
    for path in result.removed:
        gone = "deleted" if write and not check_only else "module no longer exists"
        out.print(f"  {esc(path)}: {gone}")
    for path in result.covered:
        state = "out of date" if path in result.stale else "up to date"
        if not check_only and path in result.files:
            state = "written" if write else "would change (use --write)"
        out.print(f"  {esc(path)}: {state}")
    if write and not check_only:
        for path, text in result.files.items():
            _write_file(repo / path, text)
        for path in result.covered:
            if path not in result.removed and (repo / path).is_file():
                record_ai_doc(readings, path, (repo / path).read_text(encoding="utf-8"))
        if readings.changed:
            readings.save(docs_inv.root)
        for path in result.removed:
            (repo / path).unlink(missing_ok=True)
    out.print(_ai_summary(router, started))
    if check_only and result.stale:
        raise typer.Exit(1)
