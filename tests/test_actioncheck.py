"""`docnevis doctor` checks of the GitHub Action setup."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from docnevis import __version__
from docnevis.actioncheck import (
    ACTION_INPUTS,
    INPUT_VALUES,
    GhError,
    check_github,
    check_workflow,
    find_workflows,
)
from docnevis.config import Config, default_llm, dump_config

ROOT = Path(__file__).resolve().parents[1]

GOOD = """\
name: Docs
on:
  pull_request:
  push:
    branches: [main]
permissions:
  contents: write
  pull-requests: write
concurrency:
  group: docs-${{ github.ref }}
jobs:
  docnevis:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
        with:
          fetch-depth: 0
      - uses: docnevis/docnevis@v{version}
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
        with:
          mode: ${{ github.event_name == 'push' && 'pr' || 'report' }}
          fail-on: any
"""


DEPENDABOT = "version: 2\nupdates:\n  - package-ecosystem: github-actions\n    directory: /\n"


def _repo(tmp_path: Path, workflow: str, llm: Any = None, dependabot: bool = True) -> Path:
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / ".github" / "workflows" / "docs.yml").write_text(
        workflow.replace("{version}", __version__)
    )
    if dependabot:
        (tmp_path / ".github" / "dependabot.yml").write_text(DEPENDABOT)
    config = Config(llm=llm or default_llm(local=False))
    (tmp_path / ".docnevis.yml").write_text(dump_config(config))
    return tmp_path


def _checks(repo: Path) -> list[tuple[str, str]]:
    (wf,), problems = find_workflows(repo)
    assert problems == []
    return [(c.level, c.text) for c in check_workflow(wf, repo, repo / ".docnevis.yml")]


def test_the_known_inputs_are_the_actions() -> None:
    action = yaml.safe_load((ROOT / "action.yml").read_text())
    assert set(action["inputs"]) == ACTION_INPUTS
    assert set(INPUT_VALUES) <= ACTION_INPUTS


def test_a_good_workflow_has_no_problem(tmp_path: Path) -> None:
    checks = _checks(_repo(tmp_path, GOOD))
    assert [t for level, t in checks if level != "ok"] == []
    assert any(
        "ANTHROPIC_API_KEY is set from ${{ secrets.ANTHROPIC_API_KEY }}" in t for _, t in checks
    )


def test_the_main_branch_is_noted_as_unreleased(tmp_path: Path) -> None:
    checks = _checks(_repo(tmp_path, GOOD.replace("docnevis@v{version}", "docnevis@main")))
    assert [level for level, t in checks if "before it is released" in t] == ["note"]


def test_an_older_release_and_no_dependabot_are_noted(tmp_path: Path) -> None:
    older = GOOD.replace("docnevis@v{version}", "docnevis@v0.0.1")
    checks = _checks(_repo(tmp_path, older, dependabot=False))
    notes = [t for level, t in checks if level == "note"]
    assert any("older release than this DocNevis" in t for t in notes)
    assert any("No Dependabot entry for GitHub Actions" in t for t in notes)


def test_a_broken_workflow_says_what_to_fix(tmp_path: Path) -> None:
    bad = (
        GOOD.replace("          fetch-depth: 0\n", "          fetch-depth: 1\n")
        .replace("  contents: write\n", "")
        .replace(
            "          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}\n", "          X: y\n"
        )
        .replace("          fail-on: any\n", "          fail-on: always\n          token: x\n")
        .replace("concurrency:\n  group: docs-${{ github.ref }}\n", "")
    )
    checks = _checks(_repo(tmp_path, bad))
    problems = [t for level, t in checks if level == "problem"]
    assert any("`fetch-depth: 0` is missing" in t for t in problems)
    assert any("lacks `contents: write`" in t for t in problems)  # mode may be pr
    assert any("needs ANTHROPIC_API_KEY in the step's env" in t for t in problems)
    assert any("`fail-on: always` must be one of any, never" in t for t in problems)
    assert any("`with: token` is not an input" in t for t in problems)
    assert any("No `concurrency` group" in t for level, t in checks if level == "note")


def test_a_separate_docs_repo_needs_its_own_token(tmp_path: Path) -> None:
    flow = GOOD.replace("          fail-on: any\n", "          docs-repository: o/docs\n")
    problems = [t for level, t in _checks(_repo(tmp_path, flow)) if level == "problem"]
    assert any("needs `docs-token: ${{ secrets.DOCS_TOKEN }}`" in t for t in problems)


def test_report_mode_needs_no_write_access_to_contents(tmp_path: Path) -> None:
    flow = GOOD.replace("  contents: write\n", "").replace(
        "          mode: ${{ github.event_name == 'push' && 'pr' || 'report' }}\n", ""
    )
    assert [t for level, t in _checks(_repo(tmp_path, flow)) if level == "problem"] == []


def test_a_model_server_on_this_machine_is_a_note_for_ci(tmp_path: Path) -> None:
    checks = _checks(_repo(tmp_path, GOOD, default_llm(claude_provider=None)))
    assert any(level == "note" and "self-hosted runner" in t for level, t in checks)


def test_no_workflow_and_unreadable_ones(tmp_path: Path) -> None:
    assert find_workflows(tmp_path) == ([], [])
    folder = tmp_path / ".github" / "workflows"
    folder.mkdir(parents=True)
    (folder / "other.yml").write_text("on: push\njobs:\n  a:\n    steps:\n      - run: true\n")
    (folder / "broken.yaml").write_text("jobs: [\n")
    found, problems = find_workflows(tmp_path)
    assert found == [] and "broken.yaml is not valid YAML" in problems[0].text


def _gh(answers: dict[str, Any]) -> Any:
    def api(path: str) -> Any:
        for end, answer in answers.items():
            if path.endswith(end):
                if isinstance(answer, Exception):
                    raise answer
                return answer
        raise GhError("HTTP 404: Not Found")

    return api


def test_github_settings_and_secrets(tmp_path: Path) -> None:
    (wf,), _ = find_workflows(_repo(tmp_path, GOOD))
    good = {
        "actions/permissions": {"enabled": True, "allowed_actions": "all"},
        "permissions/workflow": {"can_approve_pull_request_reviews": True},
        "actions/secrets": {"secrets": [{"name": "ANTHROPIC_API_KEY"}]},
    }
    assert {c.level for c in check_github(wf, "o/n", _gh(good))} == {"ok"}

    bad = {
        "actions/permissions": {"enabled": True, "allowed_actions": "selected"},
        "selected-actions": {"patterns_allowed": ["actions/*"]},
        "permissions/workflow": {"can_approve_pull_request_reviews": False},
        "actions/secrets": {"secrets": []},
        "organization-secrets": GhError("HTTP 403"),
    }
    problems = [c.text for c in check_github(wf, "o/n", _gh(bad)) if c.level == "problem"]
    assert any("`docnevis/docnevis` is not among them" in t for t in problems)
    assert any("create and approve pull requests" in t for t in problems)
    assert any("Secret ANTHROPIC_API_KEY is not set" in t for t in problems)

    org = {**good, "actions/secrets": {"secrets": []}}
    org["organization-secrets"] = {"secrets": [{"name": "ANTHROPIC_API_KEY"}]}
    assert {c.level for c in check_github(wf, "o/n", _gh(org))} == {"ok"}


def test_no_admin_access_is_a_note_not_a_problem(tmp_path: Path) -> None:
    (wf,), _ = find_workflows(_repo(tmp_path, GOOD))
    checks = check_github(wf, "o/n", _gh({}))
    assert [c.level for c in checks] == ["note"]


def test_only_actions_of_the_repository(tmp_path: Path) -> None:
    (wf,), _ = find_workflows(_repo(tmp_path, GOOD))
    gh = _gh({"actions/permissions": {"enabled": True, "allowed_actions": "local_only"}})
    assert any("allows only its own actions" in c.text for c in check_github(wf, "o/n", gh))


def test_no_permissions_block_with_a_read_only_default(tmp_path: Path) -> None:
    flow = GOOD.replace("permissions:\n  contents: write\n  pull-requests: write\n", "")
    (wf,), _ = find_workflows(_repo(tmp_path, flow))
    gh = _gh(
        {
            "actions/permissions": {"enabled": True, "allowed_actions": "all"},
            "permissions/workflow": {
                "default_workflow_permissions": "read",
                "can_approve_pull_request_reviews": True,
            },
            "actions/secrets": {"secrets": [{"name": "ANTHROPIC_API_KEY"}]},
        }
    )
    problems = [c.text for c in check_github(wf, "o/n", gh) if c.level == "problem"]
    assert len(problems) == 1 and "default token is read-only" in problems[0]


def test_doctor_counts_the_problems(tmp_path: Path) -> None:
    from docnevis import cli

    assert cli._doctor_action(tmp_path, None, github=False) == 0  # no workflow: a note
    repo = _repo(tmp_path, GOOD.replace("fetch-depth: 0", "fetch-depth: 1"))
    assert cli._doctor_action(repo, repo / ".docnevis.yml", github=False) == 1
