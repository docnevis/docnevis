"""The `.docnevis.yml` file: what to check, where the docs are, and which AI to use."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

CONFIG_NAME = ".docnevis.yml"
STATE_DIR = ".docnevis"

# "cards" (context cards) falls back to the "write" route; see cards_route().
Task = Literal["read", "rules", "write", "embed", "cards"]
# Built-in provider types; provider plugins add more (see docnevis.llm.plugins).
BUILTIN_PROVIDERS = ("anthropic", "ollama", "openai-compatible")
ProviderType = str

_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


class ConfigError(Exception):
    pass


class _Strict(BaseModel):
    # Unknown keys are almost always typos, so reject them.
    model_config = ConfigDict(extra="forbid")


class ProviderConfig(_Strict):
    type: ProviderType
    base_url: str | None = None
    # Name of the environment variable holding the key (never the key itself).
    api_key_env: str | None = None
    # A provider that runs a program (a plugin's): the program to run. None uses its default.
    executable: str | None = None
    timeout: float = 600
    # Ollama only: CPU threads to use. None lets Ollama decide, which on some laptops uses
    # only the performance cores and leaves most of the CPU idle.
    threads: int | None = None
    # Measured speed, used by `docnevis estimate` for time. None uses built-in defaults.
    input_tps: float | None = None
    output_tps: float | None = None
    # Requests sent at once. None: 4 for the Anthropic API, 1 for a model server (one local
    # model answers one request at a time; raise it for a server that serves several).
    parallel: Annotated[int, Field(ge=1, le=32)] | None = None

    @model_validator(mode="after")
    def _needs_url(self) -> ProviderConfig:
        if self.type == "openai-compatible" and not self.base_url:
            raise ValueError(
                "openai-compatible providers need a base_url, e.g. base_url: http://host:8000/v1"
            )
        return self

    @model_validator(mode="after")
    def _known_type(self) -> ProviderConfig:
        from docnevis.llm.plugins import plugin, plugin_types  # the llm package imports this

        if self.type not in BUILTIN_PROVIDERS and plugin(self.type) is None:
            known = ", ".join([*BUILTIN_PROVIDERS, *plugin_types()])
            raise ValueError(
                f"unknown provider type {self.type!r} (known: {known}; a provider plugin adds "
                "more, see DOCNEVIS_PLUGINS)"
            )
        return self


class RouteConfig(_Strict):
    provider: str
    model: str
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    # Longest answer, in tokens.
    max_tokens: int = 16000
    # Largest input per request; bigger work is split into parts. Default depends on provider.
    max_input_tokens: int | None = None


class BudgetConfig(_Strict):
    max_usd_per_run: float | None = 2.00
    max_tokens_per_run: int | None = None


class LLMConfig(_Strict):
    providers: dict[str, ProviderConfig]
    route: dict[Task, RouteConfig]
    privacy: Literal["allow-remote", "local-only"] = "allow-remote"
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    cache: bool = True
    # How many more times a call is made after a temporary error (rate limited, overloaded,
    # a server error, a dropped connection), with growing waits.
    retries: Annotated[int, Field(ge=0, le=20)] = 5
    # Send the steps that run side by side as batches (Anthropic API: half price, results in
    # minutes to hours). For big runs from scratch; `--batch` turns it on for one run.
    batch: bool = False

    @model_validator(mode="after")
    def _routes_point_to_providers(self) -> LLMConfig:
        for task, route in self.route.items():
            if route.provider not in self.providers:
                known = ", ".join(sorted(self.providers)) or "none"
                raise ValueError(
                    f"route {task!r} uses unknown provider {route.provider!r} (llm.providers has: "
                    f"{known}); fix the name or add the provider"
                )
        return self


class FactType(_Strict):
    describe: str
    fields: list[str]
    look_in: Annotated[list[str], Field(min_length=1)]
    # What a field means, when its name alone does not say (e.g. kind: "target or variable").
    field_help: dict[str, str] = Field(default_factory=dict)
    # How users write a field's values when the code spells them differently: clap's enum
    # variant `Search` is the subcommand `search` (`name: kebab`), `OutputFormat::Text` the
    # value `text`. kebab, lower or upper; oneline joins a value wrapped over several source
    # lines (a docstring) into one line. Applied after reading.
    formats: dict[str, Literal["kebab", "lower", "upper", "oneline"]] = Field(default_factory=dict)
    # In a monorepo: items are per package (`package`), so the `build` scripts of two packages
    # are two items, shown as `build (@pinboard/core)`. The package is the nearest folder
    # with a package.json, Cargo.toml, pyproject.toml or go.mod, named as that file names it.
    # Or a field (`parent`): its value goes in front of the name, so the nested subcommand
    # `list` under `interpreter` is `interpreter list`, apart from the top-level `list`.
    scope: str | None = None
    # Items meant to stay out of the docs, by a field's value: fd's options hidden from
    # `fd -h` (`short_help: no`) are not in its README on purpose, so they are never reported
    # as not documented. Field -> one value or a list of values.
    keep_out_of_docs: dict[str, str | bool | list[str | bool]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _kept_out_by_fields(self) -> FactType:
        unknown = [f for f in self.keep_out_of_docs if f not in self.fields]
        if unknown:
            raise ValueError(
                f"keep_out_of_docs names {', '.join(unknown)}, which is not one of its fields "
                f"({', '.join(self.fields)})"
            )
        return self

    def kept_out(self, fields: dict[str, str]) -> bool:
        """Whether an item with these field values is meant to stay out of the docs."""

        def forms(value: object) -> set[str]:
            # YAML reads a bare `no` as false: yes/no and true/false are one value each.
            text = " ".join(str(value).split()).lower()
            for same in ({"no", "false"}, {"yes", "true"}):
                if text in same:
                    return same
            return {text}

        for field, values in self.keep_out_of_docs.items():
            wanted = values if isinstance(values, list) else [values]
            if forms(fields.get(field, "")) & set().union(*(forms(v) for v in wanted)):
                return True
        return False

    @model_validator(mode="after")
    def _scope_is_package_or_field(self) -> FactType:
        if self.scope not in (None, "package") and self.scope not in self.fields:
            raise ValueError(
                f"scope {self.scope!r} is neither `package` nor one of its fields "
                f"({', '.join(self.fields)})"
            )
        return self

    @property
    def scope_field(self) -> str | None:
        """The field a kind is scoped by (`parent`), or None (no scope, or per package)."""
        return self.scope if self.scope not in (None, "package") else None

    @model_validator(mode="after")
    def _formats_are_fields(self) -> FactType:
        unknown = [f for f in self.formats if f != "name" and f not in self.fields]
        if unknown:
            raise ValueError(
                f"formats names {', '.join(unknown)}, which is not one of its fields "
                f"({', '.join(['name', *self.fields])})"
            )
        return self


class Column(_Strict):
    header: str
    # A Jinja2 expression template for each cell, e.g. "`{{ name }}`" or "{{ fields.group }}".
    value: str = "{{ name }}"


class ManagedRegion(_Strict):
    """A marked section of a doc that DocNevis rebuilds from facts.

    In the doc: a line containing `docnevis:begin id=<id>` and a later line containing
    `docnevis:end`, inside whatever comment syntax the format uses.
    """

    id: str
    # "table", "list", "tree", or a path (relative to the code repo) to a Jinja2 template.
    template: str = "table"
    # Which facts fill the region; may be left out when the mapping has one fact type.
    fact_type: str | None = None
    # table: the columns. Default: one column per field of the fact type.
    columns: list[Column] = Field(default_factory=list)
    # list and tree: how each item is written.
    item: str = "`{{ name }}`"
    # tree: the top line.
    root: str | None = None
    # Wrap the output in a fenced code block with this info string (e.g. "text").
    fence: str | None = None
    # keep: existing items keep their order and new ones go at the end; name: sort by name.
    order: Literal["keep", "name"] = "keep"


# How a doc that stays in the code repository (a README) is named while the other docs live in
# a separate docs repository: "code:README.md".
CODE_PREFIX = "code:"


class Mapping(_Strict):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    docs: str
    facts: list[str] = Field(default_factory=list)
    managed: list[ManagedRegion] = Field(default_factory=list)
    display_names: dict[str, str] = Field(default_factory=dict)
    # Which repository the doc is in when the docs live in a separate one: "docs" (default)
    # or "code" (a README that stays next to the code). Ignored when they are one repo.
    in_repo: Literal["docs", "code"] = Field(default="docs", alias="in")


class CodeConfig(_Strict):
    # The code repository's main branch: pull requests for docs kept there (AI docs, a README)
    # target it when the other docs live in a separate repository.
    branch: str = "main"
    # Skip text files bigger than this many bytes. None (the default) reads every file.
    max_file_bytes: int | None = None


class DocsConfig(_Strict):
    # A local path or a git URL; "." means the docs live in the code repo.
    repo: str = "."
    branch: str = "main"
    root: str = "docs/"
    # File extensions that count as documentation.
    extensions: list[str] = Field(default_factory=lambda: [".md", ".mdx", ".rst", ".adoc", ".txt"])
    # Extra globs whose files count as documentation, whatever their extension.
    include: list[str] = Field(default_factory=list)


class RecipesConfig(_Strict):
    # Read files with accepted recipes (no AI) where they apply.
    enabled: bool = True
    # In runs with --from or since the last sync, also read changed files with AI and compare
    # with the recipes; on any difference the facts of both are kept and the recipe is flagged.
    verify_changed: bool = True


class CardsConfig(_Strict):
    enabled: bool = True
    # A model just for cards, often a cheaper one (cards summarize code; big repos have many).
    # Unset: the write route's model. provider: unset uses the write route's provider.
    model: str | None = None
    provider: str | None = None
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    per: Literal["module"] = "module"
    # Longest card, in tokens.
    max_tokens: int = 1500
    # A folder with more code files than this is split into one card per subfolder.
    max_module_files: int = 12


class AIDocsConfig(_Strict):
    """Docs for AI coding agents. They live in the code repo, where agents work."""

    # Folder for the context cards (ai-docs/cards/<module>.md).
    out: str = "ai-docs/"
    agents_md: bool = True
    # Make CLAUDE.md import AGENTS.md (`@AGENTS.md`), so Claude Code reads the same guidance.
    claude_md: bool = True
    llms_txt: bool = True
    llms_full: bool = True
    cards: CardsConfig = Field(default_factory=CardsConfig)


class DeliveryConfig(_Strict):
    # Labels put on the docs pull requests DocNevis opens.
    labels: list[str] = Field(default_factory=lambda: ["documentation", "docnevis"])


class Config(_Strict):
    version: Literal[1] = 1
    code: CodeConfig = Field(default_factory=CodeConfig)
    docs: DocsConfig = Field(default_factory=DocsConfig)
    llm: LLMConfig
    fact_types: dict[str, FactType] = Field(default_factory=dict)
    mappings: list[Mapping] = Field(default_factory=list)
    recipes: RecipesConfig = Field(default_factory=RecipesConfig)
    ai_docs: AIDocsConfig = Field(default_factory=AIDocsConfig)
    delivery: DeliveryConfig = Field(default_factory=DeliveryConfig)

    def with_code_docs(self) -> Config:
        """This config for docs in a separate repository: docs kept in the code repository
        are named with CODE_PREFIX, so one run can read and write both."""
        mappings = [
            m.model_copy(update={"docs": CODE_PREFIX + m.docs})
            if m.in_repo == "code" and not m.docs.startswith(CODE_PREFIX)
            else m
            for m in self.mappings
        ]
        return self.model_copy(update={"mappings": mappings})

    @field_validator("fact_types")
    @classmethod
    def _fact_names(cls, value: dict[str, FactType]) -> dict[str, FactType]:
        for name in value:
            if not _NAME.match(name):
                raise ValueError(
                    f"fact type {name!r} must be snake_case (lowercase words joined by _, e.g. "
                    "cli_command); rename it here and in the mappings"
                )
        return value

    @model_validator(mode="after")
    def _cards_provider_exists(self) -> Config:
        provider = self.ai_docs.cards.provider
        if provider is not None and provider not in self.llm.providers:
            known = ", ".join(sorted(self.llm.providers)) or "none"
            raise ValueError(
                f"ai_docs.cards uses unknown provider {provider!r} (llm.providers has: {known})"
            )
        return self

    @model_validator(mode="after")
    def _mappings_use_known_facts(self) -> Config:
        for mapping in self.mappings:
            unknown = [f for f in mapping.facts if f not in self.fact_types]
            if unknown:
                raise ValueError(
                    f"mapping for {mapping.docs!r} uses unknown fact types {unknown}: add them "
                    "under fact_types, or remove them from the mapping"
                )
            for region in mapping.managed:
                if region.fact_type is None and len(mapping.facts) != 1:
                    raise ValueError(
                        f"managed region {region.id!r} in {mapping.docs!r} needs a fact_type "
                        f"(the mapping has more than one: {', '.join(mapping.facts)})"
                    )
                if region.fact_type is not None and region.fact_type not in self.fact_types:
                    raise ValueError(
                        f"managed region {region.id!r} uses unknown fact type "
                        f"{region.fact_type!r} (fact_types has: {', '.join(self.fact_types)})"
                    )
        return self


def default_llm(
    *,
    claude_provider: ProviderType | None = "anthropic",
    local: bool = True,
) -> LLMConfig:
    """A starting setup: local models read, Claude writes. Either half can be left out."""
    providers: dict[str, ProviderConfig] = {}
    route: dict[Task, RouteConfig] = {}
    if local:
        providers["local"] = ProviderConfig(type="ollama", base_url="http://localhost:11434")
        route["read"] = RouteConfig(provider="local", model="qwen3.5:4b", max_tokens=4096)
        # No `embed` route by default: nothing uses embeddings yet, and `doctor --ping` would
        # ask for a model nobody needs.
    if claude_provider is not None:
        providers["claude"] = ProviderConfig(type=claude_provider)
        route["rules"] = RouteConfig(provider="claude", model="claude-opus-5-5", effort="high")
        route["write"] = RouteConfig(provider="claude", model="claude-opus-5-5", effort="medium")
        if not local:
            route["read"] = RouteConfig(provider="claude", model="claude-haiku-5-5", effort="low")
    elif local:
        route["rules"] = RouteConfig(provider="local", model="qwen3.5:9b", max_tokens=4096)
        route["write"] = RouteConfig(provider="local", model="qwen3.5:9b", max_tokens=4096)
    return LLMConfig(providers=providers, route=route)


def find_config(start: Path) -> Path | None:
    for directory in (start, *start.parents):
        candidate = directory / CONFIG_NAME
        if candidate.is_file():
            return candidate
    return None


def problem_lines(error: ValidationError) -> list[str]:
    """One line per problem of a settings file, as `where: what` (no library jargon)."""
    out = []
    for err in error.errors():
        where = ".".join(str(p) for p in err["loc"]) or "(top level)"
        what = err["msg"]
        if err["type"] == "extra_forbidden":
            what = "not a known setting (a typo?)"
        elif err["type"] == "missing":
            what = "missing (required)"
        out.append(f"  {where}: {what}")
    return out


# Settings earlier versions wrote that DocNevis never used: an old config that has them still
# loads (they are dropped, and commands say to delete them).
REMOVED_SETTINGS = (("code", "repo"), ("delivery", "mode"), ("delivery", "check_run"))


def _drop_removed(data: dict[str, Any]) -> list[str]:
    dropped = []
    for section, key in REMOVED_SETTINGS:
        part = data.get(section)
        if isinstance(part, dict) and key in part:
            del part[key]
            dropped.append(f"{section}.{key}")
            if not part:
                del data[section]
    return dropped


def parse_config(data: Any, source: str = CONFIG_NAME) -> Config:
    if not isinstance(data, dict):
        raise ConfigError(
            f"{source}: expected settings (key: value) at the top level. Fix the file, or "
            "write a new one with `docnevis init --force`."
        )
    version = data.get("version", 1)
    if isinstance(version, int) and not isinstance(version, bool) and version > 1:
        raise ConfigError(
            f"{source} is written for a newer DocNevis (config version {version}; this version "
            "reads version 1). Update DocNevis (and the version the workflow uses)."
        )
    _drop_removed(data)
    try:
        return Config.model_validate(data)
    except ValidationError as e:
        lines = [f"{source} is not valid:", *problem_lines(e)]
        lines.append(
            "Fix these in the file and run again (`docnevis doctor` checks it; "
            "docs/configuration.md describes every setting)."
        )
        raise ConfigError("\n".join(lines)) from e


def env_override_key(provider: str, setting: str) -> str:
    return f"DOCNEVIS_PROVIDER_{re.sub(r'[^A-Za-z0-9]', '_', provider).upper()}_{setting.upper()}"


def apply_env_overrides(data: Any, environ: dict[str, str] | None = None) -> Any:
    """Let the environment change a provider's settings without editing the config.

    `DOCNEVIS_PROVIDER_CLAUDE_TYPE=anthropic` switches the provider named `claude` to the API,
    which is how one config serves both a laptop (a local model, say) and CI (an API key).
    """
    environ = dict(os.environ) if environ is None else environ
    providers = (data.get("llm") or {}).get("providers") if isinstance(data, dict) else None
    for name, settings in (providers or {}).items():
        for setting in ("type", "base_url", "api_key_env", "executable"):
            value = environ.get(env_override_key(name, setting))
            if value and isinstance(settings, dict):
                settings[setting] = value
    return data


def removed_settings(path: Path) -> list[str]:
    """Settings in a config file that DocNevis no longer uses (`delivery.mode`)."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return []
    return _drop_removed(data) if isinstance(data, dict) else []


def load_config(path: Path, environ: dict[str, str] | None = None) -> Config:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(
            f"{path}: invalid YAML: {e}\nFix the line it names (indentation and quotes are "
            "the usual cause) and run again."
        ) from e
    return parse_config(apply_env_overrides(data, environ), str(path))


def dump_config(config: Config) -> str:
    """The config as YAML, with only the settings that differ from their defaults (the
    defaults are documented in docs/configuration.md), and its version first."""
    data: dict[str, Any] = {"version": config.version}
    data.update(config.model_dump(mode="json", exclude_defaults=True, by_alias=True))
    for i, mapping in enumerate(data.get("mappings", [])):
        if mapping["docs"].startswith(CODE_PREFIX):  # named so for one run, stored plainly
            mapping.pop("in", None)
            rest = {k: v for k, v in mapping.items() if k != "docs"}
            data["mappings"][i] = {"docs": mapping["docs"][len(CODE_PREFIX) :], "in": "code"}
            data["mappings"][i].update(rest)
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100)


def add_mappings(text: str, mappings: list[Mapping]) -> str:
    """A config file's text with mappings added at the end of its `mappings:` list, so its
    comments (init's reasons) and layout stay as they are. Written like dump_config."""
    dumped = yaml.safe_load(dump_config(_mappings_only(mappings)))["mappings"]
    items = yaml.safe_dump(dumped, sort_keys=False, allow_unicode=True, width=100).rstrip("\n")
    lines = text.rstrip("\n").split("\n")
    at = next((i for i, line in enumerate(lines) if re.match(r"^mappings:", line)), None)
    if at is None:
        return "\n".join([*lines, "mappings:", items]) + "\n"
    if re.match(r"^mappings:\s*\[\s*\]\s*(#.*)?$", lines[at]):
        lines[at] = "mappings:"
    # The existing items' indent (`- docs:` or `  - docs:`), so the list stays one list.
    first = next((m for line in lines[at + 1 :] if (m := re.match(r"^(\s*)- ", line))), None)
    if first and first.group(1):
        items = "\n".join(first.group(1) + line if line else line for line in items.split("\n"))
    end = next(
        (
            i
            for i in range(at + 1, len(lines))
            if lines[i] and not lines[i].startswith((" ", "-", "#"))
        ),
        len(lines),
    )
    # Comments and blank lines right before the next setting belong to that setting.
    while end > at + 1 and (not lines[end - 1].strip() or lines[end - 1].startswith("#")):
        if end == len(lines) and lines[end - 1].startswith("#"):
            break  # at the end of the file a comment is the last item's
        end -= 1
    return "\n".join([*lines[:end], items, *lines[end:]]) + "\n"


def _mappings_only(mappings: list[Mapping]) -> Config:
    fact_types = {
        t: FactType(describe="-", fields=[], look_in=["-"]) for m in mappings for t in m.facts
    }
    return Config(llm=LLMConfig(providers={}, route={}), fact_types=fact_types, mappings=mappings)


def cards_route(config: Config) -> RouteConfig | None:
    """The route context cards use: llm.route.cards, else ai_docs.cards.model on the write
    route's provider, else the write route itself (None when there is no write route)."""
    if "cards" in config.llm.route:
        return config.llm.route["cards"]
    write = config.llm.route.get("write")
    cards = config.ai_docs.cards
    if cards.model is None:
        return write
    provider = cards.provider or (write.provider if write else None)
    if provider is None:
        return None
    return RouteConfig(provider=provider, model=cards.model, effort=cards.effort)
