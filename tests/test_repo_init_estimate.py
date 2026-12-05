from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from docnevis import estimate as estimate_mod
from docnevis.config import Config, FactType, Mapping, default_llm
from docnevis.estimate import estimate_run
from docnevis.init import (
    SYSTEM,
    SYSTEM_MAP,
    SYSTEM_MERGE,
    SYSTEM_PART,
    build_overview,
    check_proposal,
    doc_blocks,
    guess_docs_root,
    make_config,
    propose,
    render,
    scan_settings,
    split_to_fit,
)
from docnevis.llm.base import Request, estimate_tokens
from docnevis.llm.router import CLAUDE_INPUT_TOKENS, DATA_RULE, LOCAL_INPUT_TOKENS, Router
from docnevis.repo import Inventory, ScanSettings, glob_match
from tests.conftest import FakeProvider, factory_for


@pytest.mark.parametrize(
    ("pattern", "path", "match"),
    [
        ("api/**/*_types.go", "api/v1/widget_types.go", True),
        ("api/**/*_types.go", "api/widget_types.go", True),
        ("api/**/*_types.go", "api/v1/widget.go", False),
        ("internal/controller/*_controller.go", "internal/controller/a_controller.go", True),
        ("internal/controller/*_controller.go", "internal/controller/x/a_controller.go", False),
        ("./docs/*.md", "docs/a.md", True),
        (".github/**", ".github/workflows/ci.yml", True),
        ("**/*.md", "README.md", True),
        ("file?.go", "file1.go", True),
        ("a.b", "aXb", False),
    ],
)
def test_glob_match(pattern: str, path: str, match: bool) -> None:
    assert glob_match(pattern, path) is match


def test_inventory_skips_binary_and_vendor(sample_repo: Path) -> None:
    inv = Inventory.scan(sample_repo)
    assert "api/v1/widget_types.go" in inv.files
    assert "logo.png" not in inv.files
    assert not any(f.startswith("node_modules") for f in inv.files)
    assert inv.docs() == ["README.md", "docs/components.md"]
    assert inv.tree()["api/v1/"] == 2


def test_overview_has_key_files_paths_and_headings(sample_repo: Path) -> None:
    inv = Inventory.scan(sample_repo)
    text = build_overview(inv, inv)
    assert "### go.mod" in text and "module example.com/sample" in text
    assert "internal/controller/widget_controller.go" in text
    assert "## docs/components.md" in text and "  Resources" in text
    assert "not a heading" not in text


def test_overview_has_a_code_outline(sample_repo: Path) -> None:
    # Seen live (Rust sample): from file names alone, config.rs became "a configuration file"
    # and query.rs "a query language". The outline shows what the code defines.
    inv = Inventory.scan(sample_repo)
    text = build_overview(inv, inv)
    assert "## Code outline" in text
    assert "### api/v1/widget_types.go" in text and "type Widget struct {}" in text
    assert "// +kubebuilder:object:root=true" in text


def test_code_outline_lines(tmp_path: Path) -> None:
    from docnevis.init import code_outline

    (tmp_path / "src").mkdir()
    (tmp_path / "src/config.rs").write_text(
        "use std::env;\n\n"
        "/// Settings from the environment.\n"
        "pub struct Settings {\n    max_line: usize,\n}\n\n"
        "impl Settings {\n    pub fn from_env() -> Settings {\n"
        '        let raw = get("LOGQ_MAX_LINE");\n        let x = 1;\n'
        "        Settings { max_line: 1 }\n    }\n}\n"
    )
    (tmp_path / "cli.py").write_text(
        "import argparse\n\n"
        "def main():\n    p = argparse.ArgumentParser()\n"
        '    p.add_argument("--limit", type=int)\n'
        '    p.add_argument("-v")\n'
    )
    (tmp_path / "app.js").write_text(
        'const PORT = 3000;\napp.get("/books/:id", handler);\n  const local = 1;\n'
    )
    (tmp_path / "Cargo.lock").write_text('[[package]]\nname = "clap"\n')
    (tmp_path / ".docnevis.yml").write_text("type: anthropic\n")
    (tmp_path / "README.md").write_text("# x\n\ntype Doc struct\n")
    text = code_outline(Inventory.scan(tmp_path), 10_000)
    assert "/// Settings from the environment.\npub struct Settings {" in text
    assert "pub fn from_env() -> Settings {" in text and 'get("LOGQ_MAX_LINE")' in text
    assert "let x = 1" not in text and "max_line: usize" not in text
    assert 'p.add_argument("--limit", type=int)' in text and 'p.add_argument("-v")' in text
    assert "const PORT = 3000;" in text and 'app.get("/books/:id", handler);' in text
    assert "const local" not in text  # not top level
    for left_out in ("Cargo.lock", ".docnevis.yml", "README.md"):
        assert f"### {left_out}" not in text


def test_a_big_outline_keeps_every_file_and_says_what_is_left_out(tmp_path: Path) -> None:
    from docnevis.init import code_outline

    for n in range(20):
        body = "".join(f"fn f{i}() {{}}\n" for i in range(50))
        (tmp_path / f"m{n}.rs").write_text(body)
    text = code_outline(Inventory.scan(tmp_path), 1_000)
    assert estimate_tokens(text) <= 1_000
    assert all(f"### m{n}.rs" in text for n in range(20))
    assert "more]" in text


def test_check_proposal_keeps_only_what_the_repo_proves(sample_repo: Path) -> None:
    inv = Inventory.scan(sample_repo)
    raw: dict[str, Any] = {
        "fact_types": [
            {
                "name": "K8s Resource",
                "describe": "CRD kinds",
                "fields": ["kind", "kind"],
                "field_help": [
                    {"field": "kind", "meaning": "the Kind of the resource"},
                    {"field": "ghost", "meaning": "not a field"},
                ],
                "look_in": ["api/**/*_types.go", "config/crd/*.yaml"],
            },
            {"name": "reconciler", "describe": "r", "fields": ["name"], "look_in": ["nope/**"]},
            {"name": "k8s_resource", "describe": "dup", "fields": [], "look_in": ["**/*.go"]},
        ],
        "mappings": [
            {"docs": "docs/components.md", "facts": ["k8s_resource", "reconciler"], "why": "w"},
            {"docs": "docs/missing.md", "facts": ["k8s_resource"], "why": "w"},
            {"docs": "README.md", "facts": ["reconciler"], "why": "w"},
        ],
    }
    p = check_proposal(raw, inv, inv)
    assert list(p.fact_types) == ["k8s_resource"]
    ft = p.fact_types["k8s_resource"]
    assert ft.look_in == ["api/**/*_types.go"] and ft.fields == ["name", "kind"]
    assert ft.field_help == {"kind": "the Kind of the resource"}  # only known fields
    assert p.matches["k8s_resource"] == 2
    assert [m.docs for m in p.mappings] == ["docs/components.md"]
    assert p.mappings[0].facts == ["k8s_resource"]
    joined = "\n".join(p.dropped)
    assert "config/crd/*.yaml" in joined and "docs/missing.md" in joined and "duplicate" in joined


def test_propose_and_render(sample_repo: Path) -> None:
    inv = Inventory.scan(sample_repo)
    provider = FakeProvider(
        is_local=False,
        data={
            "fact_types": [
                {
                    "name": "k8s_resource",
                    "describe": "CRD kinds",
                    "fields": ["kind"],
                    "look_in": ["api/**/*_types.go"],
                }
            ],
            "mappings": [{"docs": "docs/components.md", "facts": ["k8s_resource"], "why": "w"}],
        },
    )
    router = Router(default_llm(), sample_repo, factory=factory_for(provider))
    proposal, model = propose(router, inv, inv)
    request = provider.requests[0]
    assert request.model == "claude-opus-5-5" and request.json_schema is not None
    assert "widget_types.go" in request.messages[0].content

    config = make_config(default_llm(), proposal, docs_root=guess_docs_root(inv))
    text = render(config, f"proposed by {model}")
    assert text.startswith("# DocNevis configuration.")
    assert "k8s_resource:" in text and "docs/components.md" in text


def _config(**kw: Any) -> Config:
    return Config(llm=default_llm(), **kw)


def test_estimate_from_scratch(sample_repo: Path) -> None:
    inv = Inventory.scan(sample_repo)
    config = _config(
        fact_types={
            "k8s_resource": FactType(describe="d", fields=["name"], look_in=["api/**/*_types.go"])
        },
        mappings=[Mapping(docs="docs/components.md", facts=["k8s_resource"])],
    )
    result = estimate_run(config, inv, inv)
    read_code, read_docs, rules, cards = result.tasks
    # No docs for AI agents yet: a run does not write cards, so they are not in its total.
    assert cards.optional and "docnevis ai-docs" in cards.what and cards.calls >= 1
    (sample_repo / "ai-docs" / "cards").mkdir(parents=True)  # the repository uses them
    inv_ai = Inventory.scan(sample_repo)
    cards = next(t for t in estimate_run(config, inv_ai, inv_ai).tasks if t.task == "cards")
    assert not cards.optional and cards.what.startswith("write AI context cards")
    (sample_repo / "ai-docs" / "cards").rmdir()
    (sample_repo / "ai-docs").rmdir()
    assert read_code.files == 2 and read_code.calls == 2
    assert read_docs.files == 1
    assert rules.task == "rules" and rules.calls == 1
    assert read_code.output_tokens == 2 * estimate_mod.CODE_READ_OUTPUT_TOKENS
    assert read_code.input_tokens > 0
    # The system prompt and output schema each request carries, priced as cache reads.
    assert read_code.cached_tokens >= 2 * estimate_mod.SCHEMA_TOKENS


def test_estimate_counts_rules_only_for_kinds_without_a_recipe(sample_repo: Path) -> None:
    from docnevis.read.recipes import Recipe, RecipeBook

    def kind(glob: str) -> FactType:
        return FactType(describe="d", fields=["name"], look_in=[glob])

    config = _config(
        fact_types={
            "k8s_resource": kind("api/**/*_types.go"),
            "reconciler": kind("internal/controller/*.go"),
        }
    )
    pattern = r"type (?P<name>\w+) struct"
    RecipeBook(
        recipes=[Recipe(fact_type="k8s_resource", glob="api/**/*_types.go", pattern=pattern)]
    ).save(sample_repo)
    inv = Inventory.scan(sample_repo)
    rules = [t for t in estimate_run(config, inv, inv).tasks if t.task == "rules"]
    assert len(rules) == 1 and rules[0].calls == 1 and "1 kind(s)" in rules[0].what

    # Every kind has one: a run writes no recipes, so there is nothing to count.
    RecipeBook(
        recipes=[
            Recipe(fact_type="k8s_resource", glob="api/**/*_types.go", pattern=pattern),
            Recipe(fact_type="reconciler", glob="internal/controller/*.go", pattern=pattern),
        ]
    ).save(sample_repo)
    inv = Inventory.scan(sample_repo)
    assert not [t for t in estimate_run(config, inv, inv).tasks if t.task == "rules"]


def test_estimate_time() -> None:
    from docnevis.config import ProviderConfig
    from docnevis.estimate import TaskEstimate, format_duration

    task = TaskEstimate(task="read", what="w", calls=10, input_tokens=27_000, output_tokens=700)
    local = ProviderConfig(type="ollama")
    assert task.seconds(local) == pytest.approx(1000 + 100 + 10)
    fast = ProviderConfig(type="ollama", input_tps=2700, output_tps=700)
    assert task.seconds(fast) == pytest.approx(10 + 1 + 10)
    assert [format_duration(s) for s in (5, 75, 3725)] == ["5s", "1m 15s", "1h 02m"]


def test_estimate_without_config_reads_everything(sample_repo: Path) -> None:
    inv = Inventory.scan(sample_repo)
    result = estimate_run(_config(), inv, inv)
    # No fact types yet, so no recipes to write; the last row is the AI context cards.
    assert [t.task for t in result.tasks] == ["read", "read", "cards"]
    assert result.tasks[0].files == len(inv.files) - len(inv.docs())
    assert result.doc_files == ["docs/components.md"]


def test_estimate_since_commit(sample_repo: Path) -> None:
    from tests.test_deliver import _git

    _git(sample_repo, "init", "-q")
    _git(sample_repo, "add", ".")
    _git(sample_repo, "commit", "-q", "-m", "start")
    base = _git(sample_repo, "rev-parse", "HEAD").strip()
    gadget = sample_repo / "api/v1/gadget_types.go"
    gadget.write_text(gadget.read_text() + "// changed\n")
    inv = Inventory.scan(sample_repo)
    config = _config(
        fact_types={
            "k8s_resource": FactType(describe="d", fields=["name"], look_in=["api/**/*_types.go"]),
            "reconciler": FactType(
                describe="d", fields=["name"], look_in=["internal/controller/*.go"]
            ),
        },
        mappings=[
            Mapping(docs="docs/components.md", facts=["k8s_resource"]),
            Mapping(docs="README.md", facts=["reconciler"]),
        ],
    )
    result = estimate_run(config, inv, inv, since=base)
    assert result.mode == f"changes since {base}"
    assert result.code_files == ["api/v1/gadget_types.go"]
    assert result.doc_files == ["docs/components.md"]
    reading = {t.what: t for t in result.tasks if t.task == "read"}
    # As a real run: with nothing stored yet, every file is read for the current facts, and
    # the changed one also at its version at the commit (4 calls); the doc it feeds is read.
    code = reading["read code into facts"]
    assert code.files == 3 and code.calls == 4
    assert reading["read docs into claims"].files == 2  # nothing stored: both are read


# --- Big repositories: every file is shown, in parts ---------------------------------------


def test_split_to_fit() -> None:
    items = ["a" * 35, "b" * 35, "c" * 35, "d" * 700]  # ~10, 10, 10 and 200 tokens
    assert split_to_fit(items, 25) == [["a" * 35, "b" * 35], ["c" * 35], ["d" * 700]]
    assert split_to_fit([], 10) == []


def _big_repo(tmp_path: Path, n: int) -> Path:
    root = tmp_path / "big"
    for i in range(n):
        path = root / f"svc{i % 7}" / f"handler_{i:04d}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"def handle_{i}(): ...\n")
    (root / "docs").mkdir()
    for i in range(30):
        (root / "docs" / f"page{i:02d}.md").write_text(f"# Page {i}\n\n## Handlers\n")
    (root / "README.md").write_text("# Big\n" + "words " * 5000)
    return root


def _own(system: str) -> str:
    """A request's system prompt without the rule the router adds to every request."""
    return system.removesuffix("\n\n" + DATA_RULE)


def _scripted(request: Request) -> dict[str, Any]:
    system = _own(request.system)
    if system == SYSTEM_PART:
        return {
            "fact_types": [
                {"name": "handler", "describe": "h", "fields": ["name"], "look_in": ["svc*/*.py"]}
            ]
        }
    if system == SYSTEM_MERGE:
        return {
            "fact_types": [
                {"name": "handler", "describe": "h", "fields": ["name"], "look_in": ["svc*/*.py"]}
            ]
        }
    if system == SYSTEM_MAP:
        first_doc = request.messages[0].content.split("## docs/", 1)[1].split("\n", 1)[0]
        return {"mappings": [{"docs": f"docs/{first_doc}", "facts": ["handler"], "why": "w"}]}
    raise AssertionError("single-call prompt used for a big repo")


def test_propose_reads_big_repos_in_parts(tmp_path: Path) -> None:
    root = _big_repo(tmp_path, 3000)
    inv = Inventory.scan(root)
    llm = default_llm()
    llm.route["rules"].max_input_tokens = 8000
    provider = FakeProvider(is_local=False, data=_scripted)
    router = Router(llm, root, factory=factory_for(provider))

    proposal, _ = propose(router, inv, inv)

    parts = [r for r in provider.requests if _own(r.system) == SYSTEM_PART]
    maps = [r for r in provider.requests if _own(r.system) == SYSTEM_MAP]
    assert len(parts) > 1 and len(maps) >= 1
    assert proposal.calls == len(provider.requests) == len(parts) + 1 + len(maps)
    # Coverage: every file path was shown to the AI in some part.
    shown = "\n".join(r.messages[0].content for r in parts)
    assert all(f in shown for f in inv.files)
    # Every prompt stayed within the input budget.
    assert all(estimate_tokens(r.text_size()) <= 8000 for r in provider.requests)
    # The README was clipped to its share of the budget, not dropped.
    assert "rest of this file not shown" in parts[0].messages[0].content
    assert list(proposal.fact_types) == ["handler"]
    assert proposal.matches["handler"] == 3000
    assert len(proposal.mappings) == len(maps)


def test_propose_small_repo_uses_one_call(sample_repo: Path) -> None:
    inv = Inventory.scan(sample_repo)
    provider = FakeProvider(is_local=False, data={"fact_types": [], "mappings": []})
    router = Router(default_llm(), sample_repo, factory=factory_for(provider))
    proposal, _ = propose(router, inv, inv)
    assert proposal.calls == 1 and _own(provider.requests[0].system) == SYSTEM


def test_input_budget_defaults_and_override(tmp_path: Path) -> None:
    llm = default_llm()
    router = Router(llm, tmp_path)
    assert router.input_budget("rules") == CLAUDE_INPUT_TOKENS
    assert router.input_budget("read") == LOCAL_INPUT_TOKENS
    llm.route["read"].max_input_tokens = 1234
    assert router.input_budget("read") == 1234


# --- Scan settings: no size limit by default, configurable doc formats --------------------


def test_big_files_are_read_by_default(sample_repo: Path) -> None:
    big = sample_repo / "api/v1/zz_generated.go"
    big.write_text("// generated\n" * 200_000)  # ~2.6 MB
    assert "api/v1/zz_generated.go" in Inventory.scan(sample_repo).files

    limited = Inventory.scan(sample_repo, ScanSettings.create(max_file_bytes=1_000_000))
    assert "api/v1/zz_generated.go" not in limited.files
    assert limited.too_big == ["api/v1/zz_generated.go"]


def test_custom_doc_formats(sample_repo: Path) -> None:
    (sample_repo / "site").mkdir()
    (sample_repo / "site/index.html").write_text("<h1>Widgets</h1><h2>Gadgets</h2>")
    (sample_repo / "wiki").mkdir()
    (sample_repo / "wiki/Home").write_text("# Wiki home\n")
    (sample_repo / "docs/guide.rst").write_text("Guide\n=====\n\nSetup\n-----\n")

    default = Inventory.scan(sample_repo)
    assert "site/index.html" not in default.docs() and "wiki/Home" not in default.docs()

    custom = Inventory.scan(
        sample_repo,
        ScanSettings.create(doc_extensions=["md", ".RST", ".html"], doc_include=["wiki/**"]),
    )
    assert custom.settings.doc_extensions == (".md", ".rst", ".html")
    assert set(custom.docs()) == {
        "README.md",
        "docs/components.md",
        "docs/guide.rst",
        "site/index.html",
        "wiki/Home",
    }
    blocks = "\n".join(doc_blocks(custom))
    assert "## site/index.html\nWidgets\n  Gadgets" in blocks
    assert "## docs/guide.rst\nGuide\n  Setup" in blocks


def test_scan_settings_round_trip_through_config(sample_repo: Path) -> None:
    settings = ScanSettings.create(
        max_file_bytes=5000, doc_extensions=[".md", ".html"], doc_include=["wiki/**"]
    )
    config = make_config(
        default_llm(),
        check_proposal({}, Inventory.scan(sample_repo), Inventory.scan(sample_repo)),
        settings=settings,
    )
    assert scan_settings(config) == settings


def test_docs_view_joins_the_docs_repo_and_docs_kept_with_the_code(tmp_path: Path) -> None:
    from docnevis.config import CODE_PREFIX
    from docnevis.init import docs_view
    from docnevis.repo import Overlay

    code_root, docs_root = tmp_path / "code", tmp_path / "docs"
    (code_root / "src").mkdir(parents=True)
    (code_root / "src" / "a.py").write_text("x = 1\n")
    (code_root / "README.md").write_text("# Code\n")
    # The Action checks the docs repo out inside the code repo: never code.
    (code_root / ".docnevis-docs").mkdir()
    (code_root / ".docnevis-docs" / "x.md").write_text("# Docs\n")
    (docs_root / "docs").mkdir(parents=True)
    (docs_root / "docs" / "api.md").write_text("# API\n")
    config = Config(
        llm=default_llm(),
        fact_types={"f": FactType(describe="d", fields=["name"], look_in=["src/*.py"])},
        mappings=[
            Mapping(docs="README.md", facts=["f"], in_repo="code"),
            Mapping(docs="docs/api.md", facts=["f"]),
        ],
    )
    code = Inventory.scan(code_root)
    assert not any(f.startswith(".docnevis-docs") for f in code.files)
    run_config, docs = docs_view(config, code, docs_root)
    readme = CODE_PREFIX + "README.md"
    assert docs.docs() == ["code:README.md", "docs/api.md"]
    assert [m.docs for m in run_config.mappings] == [readme, "docs/api.md"]
    assert docs.read(readme) == "# Code\n" and docs.path(readme) == code_root / "README.md"
    assert docs.path("docs/api.md") == docs_root / "docs" / "api.md"
    # The docs as a run is about to write them still read the rest from both repos.
    overlay = Overlay.over(docs, {"docs/api.md": "# New\n"})
    assert overlay.read(readme) == "# Code\n" and overlay.read("docs/api.md") == "# New\n"
    # One repo: nothing changes.
    assert docs_view(config, code, None) == (config, code)


def test_estimate_counts_the_agents_overview_only_when_it_would_change(sample_repo: Path) -> None:
    from docnevis.aidocs.agents import ai_parts_source

    config = _config(
        fact_types={
            "k8s_resource": FactType(describe="d", fields=["name"], look_in=["api/**/*_types.go"])
        },
        mappings=[Mapping(docs="docs/components.md", facts=["k8s_resource"])],
    )

    def overview_row() -> object:
        inv = Inventory.scan(sample_repo)
        rows = [t for t in estimate_run(config, inv, inv).tasks if "overview" in t.what]
        return rows[0] if rows else None

    assert overview_row() is None  # no AI docs in this repository: none are written
    agents = sample_repo / "AGENTS.md"
    agents.write_text("# AGENTS.md\n")
    assert overview_row() is None  # a hand-written AGENTS.md is not DocNevis's
    agents.write_text(
        "# AGENTS.md\n\n<!-- docnevis:begin id=agents-facts -->\n<!-- docnevis:end -->\n"
    )
    row = overview_row()
    assert row is not None and row.calls == 1  # type: ignore[attr-defined]
    assert row.output_tokens == estimate_mod.OVERVIEW_OUTPUT_TOKENS  # type: ignore[attr-defined]
    # An overview that is there and up to date costs nothing.
    from docnevis.llm.router import Router
    from docnevis.read.facts import FactSet

    inv = Inventory.scan(sample_repo)
    source = ai_parts_source(Router(config.llm, sample_repo), config, inv, FactSet())
    agents.write_text(
        f"# AGENTS.md\n\n<!-- docnevis:begin id=agents-overview source={source} -->\n"
        "kv is a store.\n<!-- docnevis:end -->\n"
    )
    assert overview_row() is None


def test_check_proposal_keeps_formats_of_known_fields(sample_repo: Path) -> None:
    from docnevis.config import dump_config

    inv = Inventory.scan(sample_repo)
    raw: dict[str, Any] = {
        "fact_types": [
            {
                "name": "cmd",
                "describe": "subcommands",
                "fields": ["name", "default"],
                "field_help": [],
                "formats": [
                    {"field": "name", "format": "kebab"},
                    {"field": "default", "format": "kebab"},
                    {"field": "ghost", "format": "kebab"},
                ],
                "look_in": ["api/**/*.go"],
                "why": "x",
            },
            {
                "name": "plain",
                "describe": "d",
                "fields": ["name"],
                "field_help": [],
                "formats": [],
                "look_in": ["api/**/*.go"],
                "why": "x",
            },
        ],
        "mappings": [],
    }
    proposal = check_proposal(raw, inv, inv)
    assert proposal.fact_types["cmd"].formats == {"name": "kebab", "default": "kebab"}
    text = dump_config(make_config(default_llm(), proposal))
    assert text.count("formats:") == 1  # only where it says something
