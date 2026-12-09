from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from rich.console import Console
from typer.testing import CliRunner

from docnevis import __version__, cli, init
from docnevis.config import Config, default_llm, dump_config, load_config
from docnevis.llm.router import Router
from tests.conftest import FakeProvider, factory_for

runner = CliRunner()


@pytest.fixture(autouse=True)
def wide_console(monkeypatch: pytest.MonkeyPatch) -> None:
    # Rich wraps at the terminal width; keep table cells on one line for assertions.
    monkeypatch.setattr(cli, "out", Console(width=200))
    monkeypatch.setattr(cli, "err", Console(width=200, stderr=True))


def test_version() -> None:
    result = runner.invoke(cli.app, ["--version"])
    assert result.exit_code == 0 and __version__ in result.output


def test_init_without_ai(sample_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(init, "ollama_running", lambda base_url="": True)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)

    result = runner.invoke(cli.app, ["init", str(sample_repo), "--no-ai"])
    assert result.exit_code == 0, result.output
    config = load_config(sample_repo / ".docnevis.yml")
    # No API key: the API is still the route (only API keys and local models are built in).
    assert config.llm.providers["claude"].type == "anthropic"
    assert config.llm.route["read"].provider == "local"
    assert config.docs.root == "docs/"

    again = runner.invoke(cli.app, ["init", str(sample_repo), "--no-ai"])
    assert again.exit_code == 1 and "already exists" in again.output


def test_init_asks_through_the_provider_the_environment_chooses(
    sample_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.conftest import fake_plugin

    used: list[str] = []
    real = cli.Router

    def recording(llm: Any, root: Path) -> Any:
        used.append(llm.providers["claude"].type)
        return real(llm, root, factory=factory_for(FakeProvider(data={"fact_types": []})))

    monkeypatch.setattr(cli, "Router", recording)
    monkeypatch.setattr(init, "ollama_running", lambda base_url="": False)
    with fake_plugin() as kind:
        monkeypatch.setenv("DOCNEVIS_PROVIDER_CLAUDE_TYPE", kind)
        result = runner.invoke(cli.app, ["init", str(sample_repo), "--dry-run", "--claude", "api"])
    assert result.exit_code == 0, result.output
    assert used == [kind]  # as for every other command
    # The config it writes stays as proposed: the override is the user's, not the project's.
    data = yaml.safe_load(result.output.split("# DocNevis configuration.", 1)[1])
    assert data["llm"]["providers"]["claude"]["type"] == "anthropic"


def test_init_with_ai(sample_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = FakeProvider(
        is_local=False,
        data={
            "fact_types": [
                {
                    "name": "k8s_resource",
                    "describe": "CRD kinds",
                    "fields": ["kind"],
                    "look_in": ["api/**/*_types.go", "nowhere/*.go"],
                }
            ],
            "mappings": [{"docs": "docs/components.md", "facts": ["k8s_resource"], "why": "w"}],
        },
    )
    monkeypatch.setattr(
        cli, "Router", lambda llm, root: Router(llm, root, factory=factory_for(provider))
    )
    monkeypatch.setattr(init, "ollama_running", lambda base_url="": False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    result = runner.invoke(cli.app, ["init", str(sample_repo), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "nowhere/*.go" in result.output  # reported as dropped
    data = yaml.safe_load(result.output.split("# DocNevis configuration.", 1)[1])
    assert data["fact_types"]["k8s_resource"]["look_in"] == ["api/**/*_types.go"]
    assert not (sample_repo / ".docnevis.yml").exists()


def test_init_maps_the_code_repos_own_docs_with_a_docs_repo(
    sample_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With docs in a repository of their own, init also shows the AI the docs kept next to
    the code (the operator's README), and writes the ones it maps as `in: code`."""
    docs_repo = tmp_path / "docs-repo"
    (docs_repo / "docs").mkdir(parents=True)
    (docs_repo / "README.md").write_text("# Sample docs\n\nThe docs.\n")
    (docs_repo / "docs/components.md").write_text("# Components\n\nWidget.\n")
    provider = FakeProvider(
        is_local=False,
        data={
            "fact_types": [
                {"name": "k8s_resource", "describe": "CRD kinds", "look_in": ["api/**/*.go"]}
            ],
            "mappings": [
                {"docs": "docs/components.md", "facts": ["k8s_resource"], "why": "docs page"},
                {"docs": "README.md", "facts": ["k8s_resource"], "why": "docs README"},
                {"docs": "code:README.md", "facts": ["k8s_resource"], "why": "code README"},
            ],
        },
    )
    monkeypatch.setattr(
        cli, "Router", lambda llm, root: Router(llm, root, factory=factory_for(provider))
    )
    monkeypatch.setattr(init, "ollama_running", lambda base_url="": False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    args = ["init", str(sample_repo), "--docs", str(docs_repo), "--docs-repo", "github.com/o/d"]
    result = runner.invoke(cli.app, [*args, "--yes", "--no-workflow"])
    assert result.exit_code == 0, result.output
    assert "## code:README.md" in provider.requests[0].messages[-1].content
    assert "## code:docs/components.md" in provider.requests[0].messages[-1].content
    text = (sample_repo / ".docnevis.yml").read_text()
    # Each README gets its own reason, though both are README.md.
    assert "# code README\n- docs: README.md\n  in: code\n" in text
    assert "# docs README\n- docs: README.md\n  facts:" in text
    config = load_config(sample_repo / ".docnevis.yml")
    assert [(m.docs, m.in_repo) for m in config.mappings] == [
        ("docs/components.md", "docs"),
        ("README.md", "docs"),
        ("README.md", "code"),
    ]


def test_init_rejects_bad_claude_choice(sample_repo: Path) -> None:
    result = runner.invoke(cli.app, ["init", str(sample_repo), "--claude", "maybe"])
    assert result.exit_code == 1 and "--claude" in result.output


def test_estimate(sample_repo: Path) -> None:
    config = Config(llm=default_llm())
    (sample_repo / ".docnevis.yml").write_text(dump_config(config))
    result = runner.invoke(cli.app, ["estimate", str(sample_repo)])
    assert result.exit_code == 0, result.output
    assert "from scratch" in result.output and "free (local)" in result.output


def test_estimate_without_config(sample_repo: Path) -> None:
    result = runner.invoke(cli.app, ["estimate", str(sample_repo)])
    assert result.exit_code == 0 and "No .docnevis.yml" in result.output


def test_doctor_reports_problems(sample_repo: Path) -> None:
    from tests.conftest import fake_plugin

    with fake_plugin(check=lambda cfg: (False, "its program is not installed")) as kind:
        llm = default_llm(claude_provider=kind, local=False)
        (sample_repo / ".docnevis.yml").write_text(dump_config(Config(llm=llm)))
        result = runner.invoke(cli.app, ["doctor", str(sample_repo)])
    assert result.exit_code == 1
    assert "its program is not installed" in result.output


def test_doctor_does_not_contact_a_remote_server_under_local_only(
    sample_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from docnevis.llm.local import OllamaProvider

    def never(self: OllamaProvider) -> list[str]:
        raise AssertionError("contacted a remote server")

    monkeypatch.setattr(OllamaProvider, "list_models", never)
    llm = default_llm(claude_provider=None, local=True)
    llm.providers["local"].base_url = "http://93.184.216.34:11434"
    llm.privacy = "local-only"
    (sample_repo / ".docnevis.yml").write_text(dump_config(Config(llm=llm)))
    result = runner.invoke(cli.app, ["doctor", str(sample_repo)])
    assert result.exit_code == 1
    assert "outside this machine and network" in " ".join(result.output.split())


def test_init_writes_doc_formats(sample_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(init, "ollama_running", lambda base_url="": True)
    args = ["init", str(sample_repo), "--no-ai", "--claude", "none"]
    args += ["--doc-ext", "html", "--doc-include", "wiki/**", "--max-file-bytes", "500000"]
    result = runner.invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    config = load_config(sample_repo / ".docnevis.yml")
    assert ".html" in config.docs.extensions and ".md" in config.docs.extensions
    assert config.docs.include == ["wiki/**"]
    assert config.code.max_file_bytes == 500000


def test_estimate_reports_files_over_the_limit(sample_repo: Path) -> None:
    (sample_repo / "api/v1/huge_types.go").write_text("x\n" * 50_000)
    config = Config(llm=default_llm())
    config.code.max_file_bytes = 10_000
    (sample_repo / ".docnevis.yml").write_text(dump_config(config))
    result = runner.invoke(cli.app, ["estimate", str(sample_repo)])
    assert result.exit_code == 0, result.output
    assert "Skipped 1 file over the size limit" in result.output


def test_read_and_diff_commands(sample_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from docnevis.config import FactType
    from tests.test_read import _kinds_answer

    provider = FakeProvider(data=_kinds_answer)
    monkeypatch.setattr(
        cli, "Router", lambda llm, root: Router(llm, root, factory=factory_for(provider))
    )
    config = Config(
        llm=default_llm(),
        fact_types={"crd": FactType(describe="d", fields=["name"], look_in=["api/**/*.go"])},
    )
    (sample_repo / ".docnevis.yml").write_text(dump_config(config))
    result = runner.invoke(cli.app, ["read", str(sample_repo)])
    assert result.exit_code == 0, result.output
    assert "crd (2): Gadget, Widget" in result.output
    saved = sample_repo / ".docnevis" / "cache" / "facts.json"  # local, git ignores it
    assert saved.exists()

    (sample_repo / "api/v1/gadget_types.go").write_text("type Sprocket struct {}\n")
    after = sample_repo / "after.json"
    result = runner.invoke(cli.app, ["read", str(sample_repo), "--out", str(after)])
    assert result.exit_code == 0, result.output
    result = runner.invoke(cli.app, ["diff", str(saved), str(after)])
    assert "+ crd Sprocket" in result.output and "- crd Gadget" in result.output


def test_read_without_fact_types(sample_repo: Path) -> None:
    (sample_repo / ".docnevis.yml").write_text(dump_config(Config(llm=default_llm())))
    result = runner.invoke(cli.app, ["read", str(sample_repo)])
    assert result.exit_code == 1 and "docnevis init" in result.output


def test_doctor_checks_each_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    from docnevis.config import LLMConfig, ProviderConfig, RouteConfig
    from docnevis.llm.base import ProviderUnavailable
    from docnevis.llm.local import OllamaProvider

    def config(privacy: str = "allow-remote") -> Config:
        llm = LLMConfig(
            providers={
                "local": ProviderConfig(type="ollama", base_url="http://localhost:11434"),
                "claude": ProviderConfig(type="anthropic"),
                "far": ProviderConfig(type="ollama", base_url="https://models.example.com"),
            },
            route={
                "read": RouteConfig(provider="local", model="qwen3.5:4b"),
                "write": RouteConfig(provider="claude", model="claude-opus-5-5"),
                "rules": RouteConfig(provider="far", model="big"),
            },
            privacy=privacy,
        )
        return Config(llm=llm)

    monkeypatch.setattr(OllamaProvider, "list_models", lambda self: ["qwen3.5:4b"])
    assert cli._check_provider("local", config()) == (True, "1 models available")
    monkeypatch.setattr(OllamaProvider, "list_models", lambda self: ["other:latest"])
    ok, note = cli._check_provider("local", config())
    assert not ok and "missing models: qwen3.5:4b" in note and "ollama pull" in note

    def down(self: object) -> list[str]:
        raise ProviderUnavailable("cannot reach http://localhost:11434")

    monkeypatch.setattr(OllamaProvider, "list_models", down)
    ok, note = cli._check_provider("local", config())
    assert not ok and "is Ollama running?" in note
    # Under local-only, a server outside this machine and network is not even contacted.
    ok, note = cli._check_provider("far", config("local-only"))
    assert not ok and "local-only" in note

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert cli._check_provider("claude", config()) == (True, "credentials found")


def test_a_forced_init_keeps_the_sections_of_the_config_it_replaces(tmp_path: Path) -> None:
    from docnevis.config import FactType, ManagedRegion, Mapping
    from docnevis.init import Proposal
    from docnevis.repo import Inventory

    (tmp_path / "docs").mkdir()
    marked = "<!-- docnevis:begin id=cmds -->\n- `add`\n<!-- docnevis:end -->\n"
    (tmp_path / "docs" / "cli.md").write_text("# CLI\n\n" + marked)
    (tmp_path / "docs" / "old.md").write_text("# Old\n")  # its markers are gone
    kind = FactType(describe="commands", fields=["name"], look_in=["src/*.py"])
    old = Config(
        llm=default_llm(),
        fact_types={"cmd": kind, "gone": kind},
        mappings=[
            Mapping(docs="docs/cli.md", facts=["cmd"], managed=[ManagedRegion(id="cmds")]),
            Mapping(docs="docs/old.md", facts=["cmd"], managed=[ManagedRegion(id="x")]),
            Mapping(
                docs="docs/cli.md",
                facts=["gone"],
                managed=[ManagedRegion(id="cmds", fact_type="gone")],
            ),
        ],
    )
    target = tmp_path / ".docnevis.yml"
    target.write_text(dump_config(old))
    proposal = Proposal(fact_types={"cmd": kind})
    kept = cli._keep_old_sections(target, proposal, Inventory.scan(tmp_path))
    assert kept == ["docs/cli.md: cmds"]
    (mapping,) = proposal.mappings
    assert mapping.docs == "docs/cli.md" and mapping.facts == ["cmd"]
    assert [(r.id, r.fact_type) for r in mapping.managed] == [("cmds", "cmd")]
    # No config yet, or a broken one: nothing to keep.
    assert cli._keep_old_sections(tmp_path / "none.yml", Proposal(), Inventory.scan(tmp_path)) == []
    target.write_text("version: [")
    assert cli._keep_old_sections(target, Proposal(), Inventory.scan(tmp_path)) == []


def test_python_dash_m_runs_the_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import runpy
    import sys

    monkeypatch.setattr(sys, "argv", ["docnevis", "--version"])
    with pytest.raises(SystemExit) as done:
        runpy.run_module("docnevis", run_name="__main__")
    assert done.value.code in (0, None) and __version__ in capsys.readouterr().out


def test_text_from_the_code_is_shown_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    # Seen live (Rust sample): init's table showed "Each `#` field" for "Each `#[arg(...)]`
    # field": the terminal read the brackets as markup. Recipe patterns ([a-z]) too.
    from docnevis.config import FactType

    console = Console(width=200, record=True)
    monkeypatch.setattr(cli, "out", console)
    ft = FactType(
        describe="Each `#[arg(...)]` field is a flag", fields=["name"], look_in=["src/[a-z]*.rs"]
    )
    proposal = init.Proposal(fact_types={"cli_flag": ft}, matches={"cli_flag": 1})
    cli._print_proposal(proposal)
    cli.out.print(f"[yellow]{cli.esc('a [/bold] note with [red]brackets[/red]')}[/yellow]")
    text = console.export_text()
    assert "Each `#[arg(...)]` field is a flag" in text and "src/[a-z]*.rs" in text
    assert "a [/bold] note with [red]brackets[/red]" in text


def test_help_names_docnevis_however_python_was_started(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The single program (PyApp) starts Python with `-c`, and help said "Usage: -c [OPTIONS]".
    monkeypatch.setattr(sys, "argv", ["-c", "--help"])
    with pytest.raises(SystemExit) as done:
        cli.entry()
    assert done.value.code in (0, None)
    # GitHub's runners show the help in color: compare the text without the color codes.
    plain = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
    assert "Usage: docnevis" in plain


def test_init_uses_claude_for_everything_when_a_key_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A laptop with Ollama running and an API key set: Claude does everything (a GitHub runner
    can reach it, and a laptop CPU is slow). Ollama only without a key, or with --local."""
    monkeypatch.setattr(init, "ollama_running", lambda base_url="": True)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    llm = init.detect_llm()
    assert {r.provider for r in llm.route.values()} == {"claude"}
    assert "local" in {r.provider for r in init.detect_llm(local=True).route.values()}
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert "local" in {r.provider for r in init.detect_llm().route.values()}


def test_the_sdks_credential_notice_is_not_shown() -> None:
    """The SDK's "ANTHROPIC_API_KEY is set and takes precedence ..." line confused a first run."""
    import logging

    import docnevis.llm.anthropic  # noqa: F401  (sets the level)

    assert logging.getLogger("anthropic.lib.credentials._auth").getEffectiveLevel() >= logging.ERROR
