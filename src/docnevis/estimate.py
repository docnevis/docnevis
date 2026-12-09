"""`docnevis estimate`: how many model calls and how much money a reading run would take."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from docnevis.aidocs.agents import AGENTS_FILE, _ai_prompt, ai_parts_source, region_source
from docnevis.aidocs.bundle import ai_code_files, ai_docs_present
from docnevis.aidocs.cards import card_path, card_source, fingerprint
from docnevis.aidocs.modules import detect_modules
from docnevis.config import CODE_PREFIX, Config, ProviderConfig, Task, cards_route
from docnevis.llm import pricing
from docnevis.llm.base import Request, Response, estimate_tokens
from docnevis.llm.plugins import plugin
from docnevis.llm.router import Router
from docnevis.pipeline import RunMode, run_check
from docnevis.read.chunks import split_file
from docnevis.read.code import (
    INSTRUCTION_TOKENS,
)
from docnevis.read.facts import FactSet
from docnevis.read.recipes import RecipeBook
from docnevis.repo import Inventory, changed_since
from docnevis.words import plural

# Assumptions behind the numbers, printed with every estimate.
READ_OUTPUT_TOKENS = 300  # typical JSON answer per reading call
RULES_SAMPLE_FILES = 3  # files shown to the model when it writes a recipe
OVERVIEW_OVERHEAD_TOKENS = 1_500  # instructions and the current overview, for an update
OVERVIEW_OUTPUT_TOKENS = 1_500
EDITS_OUTPUT_TOKENS = 500  # an update through edits: the changed sentences only
RULES_OUTPUT_TOKENS = 800
RULES_OVERHEAD_TOKENS = 1_500

# Default speeds when a provider does not set input_tps / output_tps. Local numbers were
# measured with qwen3.5:4b on a CPU-only laptop (10 threads): about 27 input
# and 7 output tokens per second. A GPU is usually 10 to 50 times faster.
SPEEDS: dict[str, tuple[float, float, float]] = {
    # kind: (input tokens/s, output tokens/s, seconds of overhead per call)
    "anthropic": (5_000, 80, 2),
    "ollama": (27, 7, 1),
    "openai-compatible": (27, 7, 1),
}

ASSUMPTIONS = (
    "Reading is counted by a dry run of the real reading, with recipes and stored readings; "
    "answer sizes are as measured with Claude; times use each provider's input_tps and "
    "output_tps, or speeds measured on a laptop CPU for local models."
)


@dataclass
class TaskEstimate:
    task: Task
    what: str
    files: int = 0
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    # Input read from the prompt cache: the system prompt and output schema each request
    # of a kind shares (measured: about a third of reading input).
    cached_tokens: int = 0
    # Not part of a run's total: work a run does only on request (context cards in a
    # repository that has no docs for AI agents yet; `docnevis ai-docs` writes them).
    optional: bool = False
    _paths: set[str] = field(default_factory=set, repr=False, compare=False)

    def cost(self, model: str, provider_type: str = "anthropic") -> float:
        return pricing.estimate_cost(
            model, self.input_tokens, self.output_tokens, provider_type, self.cached_tokens
        )

    def seconds(self, provider: ProviderConfig) -> float:
        extra = plugin(provider.type)
        speeds = (extra.speed if extra is not None else None) or SPEEDS.get(provider.type)
        default_in, default_out, per_call = speeds or SPEEDS["openai-compatible"]
        speed_in = provider.input_tps or default_in
        speed_out = provider.output_tps or default_out
        return self.input_tokens / speed_in + self.output_tokens / speed_out + self.calls * per_call


@dataclass
class Estimate:
    mode: str
    tasks: list[TaskEstimate] = field(default_factory=list)
    code_files: list[str] = field(default_factory=list)
    doc_files: list[str] = field(default_factory=list)


def format_duration(seconds: float) -> str:
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def _read_code(router: Router, code: Inventory, files: list[str]) -> TaskEstimate:
    """Reading before any fact types exist (no `.docnevis.yml` yet): one call per part of
    every file. With fact types, reading is counted by a dry run of the real reading."""
    est = TaskEstimate(task="read", what="read the code", files=len(files))
    budget = router.input_budget("read") - INSTRUCTION_TOKENS
    for rel in files:
        for chunk in split_file(rel, code.read(rel), budget):
            est.calls += 1
            est.input_tokens += estimate_tokens(len(chunk.text)) + INSTRUCTION_TOKENS
            est.output_tokens += READ_OUTPUT_TOKENS
    return est


class _DryProvider:
    """Answers nothing and remembers every request: running the real reading code with it
    counts exactly what a run would ask (recipes, stored readings, fills, parts all apply)."""

    def __init__(self, kind: str) -> None:
        self.name = "dry-run"
        self.kind = kind
        self.is_local = True  # nothing leaves the machine
        self.requests: list[Request] = []
        self._lock = threading.Lock()

    def complete(self, request: Request) -> Response:
        with self._lock:
            self.requests.append(request)
        return Response(text="{}", data={}, model=request.model)

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        return [[] for _ in texts]

    def count_tokens(self, request: Request) -> int:
        return estimate_tokens(request.text_size())


# What each kind of reading request is, by its prompt version.
_READS = (
    ("read-code", "read the code"),
    ("fill-fields", "fill in details the recipes do not capture"),
    ("read-docs", "read the docs"),
    ("confirm-unknown", "confirm names in the docs"),
)
# Measured with Claude Haiku 5.5 on the samples (2026-11-23): answer tokens per value a fill
# asks for, per code reading and per name check; the output schema each structured request
# carries as input (about 1,000 tokens beyond the prompt texts).
FILL_OUTPUT_PER_VALUE = 25
CODE_READ_OUTPUT_TOKENS = 800
CONFIRM_OUTPUT_TOKENS = 100
SCHEMA_TOKENS = 1_000


def _dry_reading(
    config: Config,
    code: Inventory,
    docs: Inventory,
    since: str | None,
    reread: bool,
    code_files: list[str],
) -> tuple[list[TaskEstimate], FactSet]:
    """The reading requests a run would make (with --from: for that change), found by running
    the real reading with a model that answers nothing; and the facts known without AI."""
    llm = config.llm.model_copy(deep=True)
    llm.batch = False
    providers: dict[str, _DryProvider] = {}

    def factory(name: str, cfg: ProviderConfig) -> _DryProvider:
        return providers.setdefault(name, _DryProvider(cfg.type))

    router = Router(llm, code.root, use_cache=False, factory=factory)
    router.retry.notify = lambda message: None
    mode = RunMode(since, "estimate")
    result = run_check(router, config, code.root, code, docs, mode, reread=reread)
    by_kind: dict[str, TaskEstimate] = {}
    for provider in providers.values():
        for request in provider.requests:
            base = request.prompt_version.split("+")[0].split("#")[0]
            what = next((w for prefix, w in _READS if base.startswith(prefix)), "other reading")
            # Details are filled in by the model that writes the recipes (Router.careful).
            fills = base.startswith("fill-fields") and "rules" in config.llm.route
            task: Task = "rules" if fills else "read"
            est = by_kind.setdefault(what, TaskEstimate(task=task, what=what))
            est.calls += 1
            content = estimate_tokens(sum(len(m.content) for m in request.messages))
            est.input_tokens += content
            # The system prompt and the output schema are shared by the kind's requests.
            est.cached_tokens += estimate_tokens(request.system) + (
                SCHEMA_TOKENS if request.json_schema is not None else 0
            )
            if base.startswith("fill-fields"):
                values = max(1, (request.max_tokens - 400) // 150)
                est.output_tokens += FILL_OUTPUT_PER_VALUE * values + 50
            elif base.startswith("read-docs"):
                # A mention is quoted with its line: the answer grows with the doc.
                est.output_tokens += max(READ_OUTPUT_TOKENS, content)
            elif base.startswith("read-code"):
                est.output_tokens += CODE_READ_OUTPUT_TOKENS
            else:
                est.output_tokens += CONFIRM_OUTPUT_TOKENS
            first = request.messages[0].content.split("\n", 1)[0] if request.messages else ""
            if first.startswith(("File: ", "Document: ")):
                est._paths.add(first.split(": ", 1)[1].split(" (", 1)[0])
    code_row = by_kind.setdefault(_READS[0][1], TaskEstimate(task="read", what=_READS[0][1]))
    free = len(set(code_files) - code_row._paths)
    if free:
        code_row.what += f" ({plural(free, 'file')} without AI: recipes or stored readings)"
    tasks = []
    for prefix, what in _READS:
        found = by_kind.get(what)
        if found is not None:
            found.files = len(found._paths)
            if found.calls or prefix == "read-code":
                tasks.append(found)
    return tasks, result.read.current


def _overview(router: Router, config: Config, code: Inventory, facts: FactSet) -> TaskEstimate:
    """The AGENTS.md overview and commands, written again when their key files or the facts
    changed (only in a repository that uses AI docs)."""
    est = TaskEstimate(task="write", what="write the AGENTS.md overview and commands")
    if not ai_docs_present(config, code.root):
        return est
    agents = code.root / AGENTS_FILE
    current = agents.read_text(encoding="utf-8") if agents.is_file() else None
    source = ai_parts_source(router, config, code, facts)
    if region_source(current, "agents-overview") == source:
        return est
    prompt, _, _ = _ai_prompt(router, config, code, facts)
    est.files = 1
    est.calls = 1
    est.input_tokens = estimate_tokens(prompt) + OVERVIEW_OVERHEAD_TOKENS
    # An existing overview is updated through edits (a short answer); a new one is written.
    exists = region_source(current, "agents-overview") is not None
    est.output_tokens = EDITS_OUTPUT_TOKENS if exists else OVERVIEW_OUTPUT_TOKENS
    return est


def _has_recipe(book: RecipeBook, fact_type: str) -> bool:
    return bool(book.for_type(fact_type)) or fact_type in book.no_facts


def _read_docs(router: Router, config: Config, docs: Inventory, files: list[str]) -> TaskEstimate:
    """One call per part of each doc, per fact type the doc is mapped to."""
    est = TaskEstimate(task="read", what="read the docs", files=len(files))
    budget = router.input_budget("read") - INSTRUCTION_TOKENS
    for rel in files:
        mapped = [m for m in config.mappings if m.docs == rel]
        per_doc = max(1, sum(len(m.facts) for m in mapped))
        for chunk in split_file(rel, docs.read(rel), budget):
            est.calls += per_doc
            est.input_tokens += per_doc * (estimate_tokens(len(chunk.text)) + INSTRUCTION_TOKENS)
            est.output_tokens += per_doc * READ_OUTPUT_TOKENS
    return est


def _code_files(config: Config, code: Inventory) -> list[str]:
    if config.fact_types:
        globs = [g for ft in config.fact_types.values() for g in ft.look_in]
        return code.matching(globs)
    doc_set = set(code.docs())
    return [f for f in code.files if f not in doc_set]


def _doc_files(config: Config, docs: Inventory) -> list[str]:
    available = set(docs.docs())
    if config.mappings:
        return [m.docs for m in config.mappings if m.docs in available]
    root = config.docs.root.removeprefix("./")
    return [f for f in docs.docs() if f.startswith(root) or root in ("", "/")]


def estimate_run(
    config: Config,
    code: Inventory,
    docs: Inventory,
    *,
    since: str | None = None,
    reread: bool = False,
) -> Estimate:
    """Calls, tokens and time a run would take. `reread`: as with `docnevis run --reread`,
    which counts only readings made with the current reading model."""
    code_files = _code_files(config, code)
    doc_files = _doc_files(config, docs)

    if since is None:
        mode = "from scratch"
    else:
        mode = f"changes since {since}"
        # As a run counts it: the commit to the working tree, uncommitted edits included.
        changed = set(changed_since(code.root, since))
        code_files = [f for f in code_files if f in changed]
        # Docs are re-read when one of their fact types has changed files, or when edited.
        touched = {
            name
            for name, ft in config.fact_types.items()
            if any(f in changed for f in code.matching(ft.look_in))
        }
        # A separate docs repo has no such commit: of its docs, only the ones kept in the code
        # repo ("code:README.md") show their edits here; the others count when their facts do.
        changed_docs = changed if docs.root == code.root else {CODE_PREFIX + f for f in changed}
        doc_files = [
            f
            for f in doc_files
            if f in changed_docs
            or any(m.docs == f and touched.intersection(m.facts) for m in config.mappings)
        ]

    router = Router(config.llm, code.root)
    result = Estimate(mode=mode, code_files=code_files, doc_files=doc_files)
    facts = FactSet()
    if config.fact_types:
        reading, facts = _dry_reading(config, code, docs, since, reread, code_files)
        result.tasks += reading
    else:
        result.tasks.append(_read_code(router, code, code_files))
        result.tasks.append(_read_docs(router, config, docs, doc_files))

    if since is None and config.fact_types and config.recipes.enabled:
        # Only kinds with no recipe yet: `docnevis recipes learn` would write those (a run
        # itself never writes recipes, and kinds that have one are read by it for free).
        book = RecipeBook.load(code.root)
        new = {n: ft for n, ft in config.fact_types.items() if not _has_recipe(book, n)}
        rules = TaskEstimate(
            task="rules",
            what=f"write recipes for {plural(len(new), 'kind')} without one (recipes learn)",
        )
        for ft in new.values():
            sample = code.matching(ft.look_in)[:RULES_SAMPLE_FILES]
            rules.files += len(sample)
            rules.calls += 1
            rules.input_tokens += RULES_OVERHEAD_TOKENS + sum(
                min(estimate_tokens(code.size(f)), router.input_budget("rules")) for f in sample
            )
            rules.output_tokens += RULES_OUTPUT_TOKENS
        if new:
            result.tasks.append(rules)
    if config.ai_docs.cards.enabled:
        cards = _cards(router, config, code)
        if not ai_docs_present(config, code.root):
            cards.optional = True
            cards.what = "context cards for AI agents, if you add them (docnevis ai-docs)"
        result.tasks.append(cards)
    if "write" in config.llm.route:
        overview = _overview(router, config, code, facts)
        if overview.calls:
            result.tasks.append(overview)
    return result


def _cards(router: Router, config: Config, code: Inventory) -> TaskEstimate:
    """Context cards that `docnevis ai-docs --write` would write (current ones are free)."""
    est = TaskEstimate(task="cards", what="write AI context cards (docnevis ai-docs)")
    modules = detect_modules(ai_code_files(config, code), config.ai_docs.cards.max_module_files)
    route = cards_route(config)
    if route is not None:
        router.config.route["cards"] = route
    budget = router.input_budget("cards")
    for module in modules:
        path = code.root / card_path(config.ai_docs.out, module)
        existing = path.read_text(encoding="utf-8") if path.is_file() else None
        if card_source(existing) == fingerprint(module, code.read):
            continue
        size = sum(estimate_tokens(code.size(f)) for f in module.files) + RULES_OVERHEAD_TOKENS
        parts = max(1, -(-size // budget))
        est.files += len(module.files)
        est.calls += parts + (1 if parts > 1 else 0)
        est.input_tokens += size + (parts * 500 if parts > 1 else 0)
        # An existing card is updated through edits (a short answer); a new one is written.
        card = config.ai_docs.cards.max_tokens if existing is None else EDITS_OUTPUT_TOKENS
        est.output_tokens += card + (config.ai_docs.cards.max_tokens if parts > 1 else 0)
    return est
