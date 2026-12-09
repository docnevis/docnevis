"""The GitHub workflow `docnevis init` adds."""

from __future__ import annotations

import subprocess
from pathlib import Path

from docnevis import __version__
from docnevis.actioncheck import check_workflow, find_workflows
from docnevis.config import Config, ProviderConfig, default_llm, dump_config
from docnevis.workflow import (
    DEPENDABOT_FILE,
    WORKFLOW_FILE,
    default_branch,
    github_slug,
    plan_workflow,
)


def _write(repo: Path, config: Config, text: str, path: Path = WORKFLOW_FILE) -> None:
    (repo / ".docnevis.yml").write_text(dump_config(config))
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text)


def test_the_workflow_passes_doctor(tmp_path: Path) -> None:
    config = Config(llm=default_llm(local=False))
    plan = plan_workflow(tmp_path, config, "o/docs")
    assert plan.skipped == "" and plan.secrets == ["ANTHROPIC_API_KEY", "DOCS_TOKEN"]
    assert "branches: [main]" in plan.text and "docs-repository: o/docs" in plan.text
    # The exact release of the DocNevis that writes it; Dependabot proposes the next ones.
    assert f"uses: docnevis/docnevis@v{__version__}" in plan.text
    assert "package-ecosystem: github-actions" in plan.dependabot
    _write(tmp_path, config, plan.text)
    _write(tmp_path, config, plan.dependabot, DEPENDABOT_FILE)
    (wf,), _ = find_workflows(tmp_path)
    checks = check_workflow(wf, tmp_path, tmp_path / ".docnevis.yml")
    assert [c.text for c in checks if c.level != "ok"] == []
    # Now one runs the Action: none is proposed again.
    assert "already runs the DocNevis Action" in plan_workflow(tmp_path, config).skipped


def test_no_workflow_for_local_models(tmp_path: Path) -> None:
    config = Config(llm=default_llm(claude_provider=None))
    assert "model server on this machine" in plan_workflow(tmp_path, config).skipped


def test_another_docs_workflow_is_not_overwritten(tmp_path: Path) -> None:
    (tmp_path / WORKFLOW_FILE).parent.mkdir(parents=True)
    (tmp_path / WORKFLOW_FILE).write_text("name: Build docs\non: push\njobs: {}\n")
    plan = plan_workflow(tmp_path, Config(llm=default_llm(local=False)))
    assert plan.path == WORKFLOW_FILE.with_name("docnevis.yml")


def test_a_key_named_in_the_config_is_a_secret_too(tmp_path: Path) -> None:
    llm = default_llm(local=False)
    llm.providers["claude"] = ProviderConfig(type="anthropic", api_key_env="MY_KEY")
    plan = plan_workflow(tmp_path, Config(llm=llm))
    assert plan.secrets == ["ANTHROPIC_API_KEY", "MY_KEY"]
    assert "MY_KEY: ${{ secrets.MY_KEY }}" in plan.text


def test_default_branch(tmp_path: Path) -> None:
    assert default_branch(tmp_path) == "main"  # not a git repository
    subprocess.run(["git", "init", "-q", "-b", "trunk", str(tmp_path)], check=True)
    assert default_branch(tmp_path) == "trunk"


def test_a_docs_pr_targets_the_repositorys_branch_unless_the_config_names_one(
    tmp_path: Path,
) -> None:
    """fd's default branch is `master`: a docs PR to `main` failed ("Base ref must be a
    branch"). Without a branch in the config, the repository's default is used."""
    from docnevis.config import DocsConfig
    from docnevis.workflow import branch_of

    subprocess.run(["git", "init", "-q", "-b", "master", str(tmp_path)], check=True)
    unset = DocsConfig.model_validate({"repo": "."})
    assert branch_of(unset, tmp_path) == "master"
    named = DocsConfig.model_validate({"repo": ".", "branch": "release"})
    assert branch_of(named, tmp_path) == "release"
    assert branch_of(DocsConfig(), tmp_path) == "master"


def test_github_slug() -> None:
    assert github_slug("https://github.com/o/docs.git") == "o/docs"
    assert github_slug("git@github.com:o/docs.git") == "o/docs"
    assert github_slug("github.com/o/docs") == "o/docs"
    assert github_slug("https://gitlab.com/o/docs") is None and github_slug(".") is None


def test_default_branch_is_not_the_setup_branch(tmp_path: Path) -> None:
    # `gh repo create --source --push` leaves no origin/HEAD, and init then runs on a setup
    # branch: pushes must still open docs PRs from main.
    def git(where: Path, *args: str) -> None:
        subprocess.run(
            ["git", "-C", str(where), "-c", "user.name=t", "-c", "user.email=t@e", *args],
            check=True,
            capture_output=True,
        )

    remote, clone = tmp_path / "remote.git", tmp_path / "clone"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(clone)], check=True)
    (clone / "a.txt").write_text("a\n")
    git(clone, "add", "a.txt")
    git(clone, "commit", "-q", "-m", "a")
    git(clone, "remote", "add", "origin", str(remote))
    git(clone, "push", "-q", "origin", "main")
    git(clone, "checkout", "-q", "-b", "add-docnevis")
    assert default_branch(clone) == "main"  # asked from the remote
    git(clone, "remote", "remove", "origin")
    assert default_branch(clone) == "main"  # no remote: the clone's main


def test_a_dependabot_file_is_never_overwritten(tmp_path: Path) -> None:
    config = Config(llm=default_llm(local=False))
    (tmp_path / ".github").mkdir()
    (tmp_path / DEPENDABOT_FILE).write_text(
        "version: 2\nupdates:\n  - package-ecosystem: pip\n    directory: /\n"
    )
    plan = plan_workflow(tmp_path, config)
    assert plan.dependabot == "" and "github-actions" in plan.dependabot_note
    (tmp_path / DEPENDABOT_FILE).write_text(
        "version: 2\nupdates:\n  - package-ecosystem: github-actions\n    directory: /\n"
    )
    plan = plan_workflow(tmp_path, config)
    assert plan.dependabot == "" and plan.dependabot_note == ""
