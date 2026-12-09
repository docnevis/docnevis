"""The GitHub workflow `docnevis init` adds: pull requests are checked, and a push to the
default branch opens or updates a docs pull request with the fixes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path, PurePath, PurePosixPath

from docnevis.actioncheck import (
    ACTION_REF,
    DEPENDABOT_FILES,
    dependabot_covers_actions,
    find_workflows,
)
from docnevis.config import CodeConfig, Config, DocsConfig
from docnevis.llm.plugins import plugin
from docnevis.repo import GitError, _git

# A path inside the repository: written with / on every system.
WORKFLOW_FILE = PurePosixPath(".github") / "workflows" / "docs.yml"
DEPENDABOT_FILE = PurePosixPath(DEPENDABOT_FILES[0])
# Dependabot proposes each new DocNevis release as a small pull request on the workflow.
DEPENDABOT = """\
# Added by `docnevis init`: a pull request when an Action this repository uses (such as
# DocNevis) has a new release.
version: 2
updates:
  - package-ecosystem: github-actions
    directory: /
    schedule:
      interval: weekly
"""


@dataclass
class WorkflowPlan:
    text: str = ""
    path: PurePath = WORKFLOW_FILE
    # Why no workflow is proposed ("" when one is).
    skipped: str = ""
    # What the person still sets up on GitHub, for the closing message.
    secrets: list[str] = field(default_factory=list)
    # `.github/dependabot.yml` to add (the repository has none), so new releases come as PRs.
    dependabot: str = ""
    # When the repository has a Dependabot file without GitHub Actions in it.
    dependabot_note: str = ""


def default_branch(repo: Path) -> str:
    """The branch pushes to which open docs PRs: origin's default, else `main` or `master`
    when the clone has one, else the current branch. origin's default is often unknown
    locally (a repository created with `gh repo create --source --push` has no
    `origin/HEAD`), so the remote is asked; the current branch is usually where `init` runs
    for a setup pull request, not where pushes should open docs PRs."""
    try:
        name = _git(repo, "symbolic-ref", "--short", "refs/remotes/origin/HEAD").strip()
        if name.removeprefix("origin/") not in ("", "HEAD"):
            return name.removeprefix("origin/")
    except GitError:
        pass
    try:
        # "ref: refs/heads/main\tHEAD" from the remote itself (read-only).
        out = _git(repo, "ls-remote", "--symref", "origin", "HEAD")
        for line in out.splitlines():
            if line.startswith("ref: refs/heads/"):
                return line.split("\t", 1)[0].removeprefix("ref: refs/heads/")
    except GitError:
        pass
    for name in ("main", "master"):
        try:
            _git(repo, "rev-parse", "--verify", "--quiet", f"refs/heads/{name}")
            return name
        except GitError:
            continue
    try:
        name = _git(repo, "symbolic-ref", "--short", "HEAD").strip()  # also before a commit
        if name:
            return name
    except GitError:
        pass
    return "main"


def branch_of(section: DocsConfig | CodeConfig, root: Path) -> str:
    """The branch of a repository that docs pull requests target and links point to: the one
    the config names, else the repository's default branch (fd's is `master`; assuming
    `main` failed there)."""
    if "branch" in section.model_fields_set:
        return section.branch
    return default_branch(root)


def _key_envs(config: Config) -> tuple[list[str], list[str]]:
    """Secrets the providers in use need in CI, and providers CI cannot use (with why)."""
    used = {r.provider for r in config.llm.route.values() if r.provider in config.llm.providers}
    if config.ai_docs.cards.provider:
        used.add(config.ai_docs.cards.provider)
    keys: list[str] = []
    unusable: list[str] = []
    for name in sorted(used):
        cfg = config.llm.providers[name]
        extra = plugin(cfg.type)
        if cfg.type == "anthropic":
            keys.append("ANTHROPIC_API_KEY")
        elif extra is not None and not extra.allowed_in_ci:
            unusable.append(f"`{name}` ({cfg.type}) is not for CI")
        elif cfg.type == "ollama" or (cfg.base_url or "").startswith(
            ("http://localhost", "http://127.", "http://[::1]")
        ):
            unusable.append(f"`{name}` is a model server on this machine")
        if cfg.api_key_env:
            keys.append(cfg.api_key_env)
    return list(dict.fromkeys(keys)), unusable


def plan_workflow(repo: Path, config: Config, docs_repository: str | None = None) -> WorkflowPlan:
    """The workflow to add, or why none is: one already runs the Action, or the AI routes
    use models a GitHub runner cannot reach. `docs_repository` is owner/name when the docs
    live in another GitHub repository."""
    found, _ = find_workflows(repo)
    if found:
        return WorkflowPlan(skipped=f"{found[0].path} already runs the DocNevis Action")
    keys, unusable = _key_envs(config)
    if unusable:
        return WorkflowPlan(
            skipped=(
                "the AI routes use " + "; ".join(unusable) + ", which a GitHub-hosted runner "
                "cannot reach (route them to an API, or add a workflow for a self-hosted "
                "runner by hand)"
            )
        )
    # Never over another workflow of the same name.
    path = next(
        (
            p
            for p in (WORKFLOW_FILE, WORKFLOW_FILE.with_name("docnevis.yml"))
            if not (repo / p).exists()
        ),
        None,
    )
    if path is None:
        return WorkflowPlan(skipped=f"{WORKFLOW_FILE} and docnevis.yml already exist")
    branch = default_branch(repo)
    env = "".join(f"          {k}: ${{{{ secrets.{k} }}}}\n" for k in keys)
    docs = ""
    secrets = list(keys)
    if docs_repository:
        docs = (
            f"          docs-repository: {docs_repository}\n"
            "          # A fine-grained token with Contents and Pull requests (read and write)\n"
            "          # on the docs repository: the workflow's own token cannot reach it.\n"
            "          docs-token: ${{ secrets.DOCS_TOKEN }}\n"
        )
        secrets.append("DOCS_TOKEN")
    text = f"""\
# Added by `docnevis init`. Pull requests: report the docs they make outdated and fail the
# check until the docs are right. Pushes to {branch}: open or update a pull request with
# the doc fixes (rebuilt sections, AI text fixes for review).
name: Docs

on:
  pull_request:
  push:
    branches: [{branch}]

permissions:
  contents: write
  pull-requests: write

concurrency:
  # One run per branch at a time: a newer push waits, and replaces an older waiting run.
  group: docs-${{{{ github.ref }}}}
  cancel-in-progress: ${{{{ github.event_name == 'pull_request' }}}}

jobs:
  docnevis:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
        with:
          fetch-depth: 0 # needed to compare a pull request with its base
      - uses: {ACTION_REF}
"""
    if env:
        text += "        env:\n" + env
    text += f"""\
        with:
{docs}          mode: ${{{{ github.event_name == 'push' && 'pr' || 'report' }}}}
          fail-on: ${{{{ github.event_name == 'push' && 'never' || 'any' }}}}
"""
    plan = WorkflowPlan(text=text, path=path, secrets=secrets)
    covered = dependabot_covers_actions(repo)
    if covered is None:
        plan.dependabot = DEPENDABOT
    elif not covered:
        plan.dependabot_note = (
            "Your Dependabot file has no `package-ecosystem: github-actions` entry: add one, so "
            "new DocNevis releases come as pull requests."
        )
    return plan


def github_slug(url: str | None) -> str | None:
    """owner/name of a GitHub repository written as a URL or host/owner/name."""
    if not url:
        return None
    rest = url.split("://", 1)[-1].removeprefix("www.")
    if rest.startswith("git@github.com:"):
        rest = "github.com/" + rest.removeprefix("git@github.com:")
    if not rest.startswith("github.com/"):
        return None
    parts = rest.removeprefix("github.com/").removesuffix(".git").strip("/").split("/")
    return "/".join(parts[:2]) if len(parts) >= 2 else None
