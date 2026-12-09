"""`docnevis doctor` checks of the GitHub Action setup: the workflow file that runs the
Action, the settings and secrets it needs, and (through the `gh` CLI, when it is logged in)
the repository's Actions settings and secrets on GitHub.

Each check gives a level: ok, note (worth knowing, nothing breaks) or problem (a run fails
or does less than the workflow asks for), with what to do.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from docnevis import __version__
from docnevis.config import Config, ConfigError, load_config
from docnevis.llm.local import is_local_url
from docnevis.llm.plugins import plugin

Level = Literal["ok", "note", "problem"]

# The Action's inputs (action.yml; a test keeps the two the same).
ACTION_INPUTS = {
    "mode",
    "fail-on",
    "ai-fixes",
    "comment",
    "docs-repository",
    "docs-ref",
    "docs-token",
    "args",
}
INPUT_VALUES = {"mode": {"report", "pr"}, "fail-on": {"never", "any"}}
ACTION = "docnevis/docnevis"
# The release tag a workflow should use: the version of this DocNevis (`init` writes it).
ACTION_REF = f"{ACTION}@v{__version__}"
DEPENDABOT_FILES = (".github/dependabot.yml", ".github/dependabot.yaml")
_EXPR = re.compile(r"\$\{\{.*?\}\}", re.S)
_SECRET = re.compile(r"\bsecrets\.([A-Za-z_][A-Za-z0-9_]*)")


@dataclass
class Check:
    level: Level
    text: str


@dataclass
class Workflow:
    path: str
    data: dict[str, Any]
    # The job and the index of the step that uses the Action.
    job: str = ""
    step: int = -1
    checks: list[Check] = field(default_factory=list)

    @property
    def steps(self) -> list[dict[str, Any]]:
        steps = self.data["jobs"][self.job].get("steps") or []
        return [s for s in steps if isinstance(s, dict)]

    @property
    def action_step(self) -> dict[str, Any]:
        return self.steps[self.step]

    @property
    def inputs(self) -> dict[str, str]:
        return {str(k): str(v) for k, v in (self.action_step.get("with") or {}).items()}

    def env(self) -> dict[str, str]:
        """The environment the Action's step gets: workflow, job and step `env`."""
        out: dict[str, str] = {}
        for scope in (self.data, self.data["jobs"][self.job], self.action_step):
            out.update({str(k): str(v) for k, v in (scope.get("env") or {}).items()})
        return out

    def triggers(self) -> set[str]:
        # YAML 1.1 reads a bare `on` key as true.
        data: dict[Any, Any] = self.data
        on = data.get("on", data.get(True))
        if isinstance(on, str):
            return {on}
        if isinstance(on, list):
            return {str(t) for t in on}
        if isinstance(on, dict):
            return {str(t) for t in on}
        return set()

    def permissions(self) -> dict[str, str] | str | None:
        """The token permissions of the Action's job (its own, else the workflow's)."""
        job = self.data["jobs"][self.job]
        found = job.get("permissions", self.data.get("permissions"))
        if isinstance(found, dict):
            return {str(k): str(v) for k, v in found.items()}
        return found if isinstance(found, str) else None


def _uses_action(step: dict[str, Any]) -> bool:
    uses = str(step.get("uses") or "")
    return uses.split("@")[0].rstrip("/") == ACTION


def find_workflows(repo: Path) -> tuple[list[Workflow], list[Check]]:
    """Workflows in `.github/workflows` with a step that uses the Action, and problems with
    workflow files that could not be read."""
    found: list[Workflow] = []
    problems: list[Check] = []
    folder = repo / ".github" / "workflows"
    files = sorted([*folder.glob("*.yml"), *folder.glob("*.yaml")]) if folder.is_dir() else []
    for path in files:
        rel = path.relative_to(repo).as_posix()
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as e:
            problems.append(Check("problem", f"{rel} is not valid YAML: {e}"))
            continue
        if not isinstance(data, dict) or not isinstance(data.get("jobs"), dict):
            continue
        for job, spec in data["jobs"].items():
            steps = spec.get("steps") if isinstance(spec, dict) else None
            for i, step in enumerate(s for s in steps or [] if isinstance(s, dict)):
                if _uses_action(step):
                    found.append(Workflow(rel, data, str(job), i))
    return found, problems


def _literal(value: str) -> bool:
    return not _EXPR.search(value)


def _may_be(value: str | None, wanted: str, default: str) -> bool:
    """Whether an input may take a value: a literal says, an expression may give anything
    it names."""
    if value is None:
        return default == wanted
    if _literal(value):
        return value.strip() == wanted
    return f"'{wanted}'" in value or f'"{wanted}"' in value


def _release(ref: str) -> tuple[int, ...] | None:
    m = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", ref)
    return tuple(int(x) for x in m.groups()) if m else None


def _older(ref: str, version: str) -> bool:
    """Whether a release tag (`v0.1.0`) is older than this DocNevis's version."""
    pinned, current = _release(ref), _release(version)
    return pinned is not None and current is not None and pinned < current


def dependabot_covers_actions(repo: Path) -> bool | None:
    """Whether Dependabot updates the repository's GitHub Actions (None: no Dependabot file)."""
    for name in DEPENDABOT_FILES:
        path = repo / name
        if path.is_file():
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            except yaml.YAMLError:
                return False
            updates = data.get("updates") if isinstance(data, dict) else None
            return any(
                isinstance(u, dict) and u.get("package-ecosystem") == "github-actions"
                for u in updates or []
            )
    return None


def check_dependabot(repo: Path) -> list[Check]:
    """A workflow pins a DocNevis release; Dependabot proposes the next ones as pull requests."""
    if dependabot_covers_actions(repo):
        return [Check("ok", "Dependabot proposes new releases of the Actions this repo uses")]
    return [
        Check(
            "note",
            "No Dependabot entry for GitHub Actions: new DocNevis releases will not reach this "
            "workflow by themselves. Add `package-ecosystem: github-actions` to "
            "`.github/dependabot.yml` (`docnevis init` adds it to a repository without one).",
        )
    ]


def check_workflow(wf: Workflow, repo: Path, config_path: Path | None) -> list[Check]:
    """Checks of one workflow that need nothing but its file and the config."""
    out: list[Check] = []
    step = wf.action_step
    uses = str(step.get("uses"))
    out.append(Check("ok", f"{wf.path} (job `{wf.job}`) uses {uses}"))
    ref = uses.rsplit("@", 1)[1] if "@" in uses else ""
    if not ref:
        out.append(Check("problem", f"`uses: {uses}` needs a version, e.g. `{ACTION_REF}`."))
    elif ref in ("main", "master"):
        out.append(
            Check(
                "note",
                f"`{uses}` runs DocNevis's newest code, before it is released; "
                f"`{ACTION_REF}` is a release.",
            )
        )
    elif _older(ref, __version__):
        out.append(
            Check(
                "note",
                f"`{uses}` is an older release than this DocNevis ({__version__}); "
                f"`{ACTION_REF}` is the newest you have.",
            )
        )
    out.extend(check_dependabot(repo))
    inputs = wf.inputs
    for key in sorted(set(inputs) - ACTION_INPUTS):
        out.append(
            Check(
                "problem",
                f"`with: {key}` is not an input of the Action (known: "
                f"{', '.join(sorted(ACTION_INPUTS))}); GitHub ignores it with a warning.",
            )
        )
    for key, allowed in INPUT_VALUES.items():
        value = inputs.get(key)
        if value is not None and _literal(value) and value.strip() not in allowed:
            out.append(
                Check("problem", f"`{key}: {value}` must be one of {', '.join(sorted(allowed))}.")
            )
    pr_mode = _may_be(inputs.get("mode"), "pr", "report")

    # The code checkout, with history: a pull request is compared with its base commit, and
    # the last synced commit must be in the clone.
    checkouts = [
        s
        for s in wf.steps[: wf.step]
        if str(s.get("uses") or "").startswith("actions/checkout@")
        and not (s.get("with") or {}).get("repository")
    ]
    if not checkouts:
        out.append(
            Check(
                "problem",
                "No `actions/checkout` step before DocNevis: it has no code to read. Add "
                "`- uses: actions/checkout@v7` with `fetch-depth: 0` before it.",
            )
        )
    elif str((checkouts[-1].get("with") or {}).get("fetch-depth", 1)) != "0":
        out.append(
            Check(
                "problem",
                "The checkout has no history (`fetch-depth: 0` is missing): a pull request's "
                "base commit is not in the clone, so its check fails, and neither is the last "
                "synced commit, so push runs read everything again (slow, and costs more).",
            )
        )
    else:
        out.append(Check("ok", "code checked out with its history (fetch-depth: 0)"))

    triggers = wf.triggers()
    if "pull_request" not in triggers and "pull_request_target" not in triggers:
        out.append(
            Check(
                "note",
                "The workflow does not run on `pull_request`, so pull requests are not checked.",
            )
        )
    if (
        pr_mode
        and "push" not in triggers
        and "workflow_dispatch" not in triggers
        and "schedule" not in triggers
    ):
        out.append(
            Check(
                "note",
                "`mode: pr` runs open docs PRs after a merge; the workflow has no `push` trigger.",
            )
        )
    if "concurrency" not in wf.data and "concurrency" not in wf.data["jobs"][wf.job]:
        out.append(
            Check(
                "note",
                "No `concurrency` group: two quick pushes run side by side (DocNevis handles "
                "it, but one run per branch at a time is simpler; see the README).",
            )
        )

    # Token permissions: comments and docs PRs need write access.
    perms = wf.permissions()
    needs = {"pull-requests": "write"}
    docs_here = not inputs.get("docs-repository")
    if pr_mode:
        needs["contents"] = "write"
    if perms is None:
        out.append(
            Check(
                "note",
                "No `permissions` block: the token gets the repository's default, which is often "
                "read-only. Add " + ", ".join(f"`{k}: {v}`" for k, v in needs.items()) + ".",
            )
        )
    elif isinstance(perms, str):
        if perms != "write-all":
            out.append(Check("problem", f"`permissions: {perms}` cannot comment or open PRs."))
    else:
        missing = [k for k, v in needs.items() if perms.get(k) != v]
        why = {
            "pull-requests": "to comment on pull requests and open docs PRs",
            "contents": "to push the docs PR branch"
            + ("" if docs_here else " (AI docs go in a PR on this repository)"),
        }
        for key in missing:
            out.append(
                Check(
                    "problem",
                    f"`permissions` lacks `{key}: write`, needed {why[key]}.",
                )
            )
        if not missing:
            out.append(
                Check(
                    "ok", "token permissions: " + ", ".join(f"{k}: {v}" for k, v in needs.items())
                )
            )

    # A separate docs repo needs a token that reaches it.
    if not docs_here:
        token = inputs.get("docs-token", "")
        if "secrets." not in token:
            out.append(
                Check(
                    "problem",
                    f"`docs-repository: {inputs['docs-repository']}` needs `docs-token: "
                    "${{ secrets.DOCS_TOKEN }}`: the workflow's own token cannot reach another "
                    "repository. Use a fine-grained token with Contents and Pull requests "
                    "(read and write) on the docs repository.",
                )
            )

    out += _check_providers(wf, repo, config_path)
    return out


def _check_providers(wf: Workflow, repo: Path, config_path: Path | None) -> list[Check]:
    """The AI providers as the workflow's environment sets them up."""
    if config_path is None:
        return [Check("problem", "No `.docnevis.yml` in the repository: run `docnevis init`.")]
    env = wf.env()
    try:
        config: Config = load_config(config_path, environ=env)
    except ConfigError as e:
        return [Check("problem", f"With the workflow's settings the config does not load: {e}")]
    out: list[Check] = []
    used = {r.provider for r in config.llm.route.values()}
    if config.ai_docs.cards.provider:
        used.add(config.ai_docs.cards.provider)
    for name in sorted(used):
        cfg = config.llm.providers.get(name)
        if cfg is None:
            continue
        extra = plugin(cfg.type)
        if extra is not None and not extra.allowed_in_ci:
            out.append(
                Check(
                    "problem",
                    f"Provider `{name}` is `{cfg.type}`, which is not for CI. Set "
                    f"`DOCNEVIS_PROVIDER_{name.upper()}_TYPE: anthropic` in the step's env, or "
                    "use `type: anthropic` in the config.",
                )
            )
        elif cfg.type == "anthropic":
            key = "ANTHROPIC_API_KEY"
            if key in env:
                out.append(Check("ok", f"provider `{name}`: {key} is set from {env[key].strip()}"))
            else:
                out.append(
                    Check(
                        "problem",
                        f"Provider `{name}` (anthropic) needs {key} in the step's env: "
                        f"`{key}: ${{{{ secrets.{key} }}}}`.",
                    )
                )
        elif cfg.type in ("ollama", "openai-compatible"):
            url = cfg.base_url or "http://localhost:11434"
            if is_local_url(url, resolve=lambda _host: []):
                out.append(
                    Check(
                        "note",
                        f"Provider `{name}` is a model server at {url}: a GitHub-hosted runner "
                        "has none; this works only on a self-hosted runner that reaches it.",
                    )
                )
            if cfg.api_key_env and cfg.api_key_env not in env:
                out.append(
                    Check(
                        "problem", f"Provider `{name}` needs {cfg.api_key_env} in the step's env."
                    )
                )
    return out


def secrets_named(wf: Workflow) -> set[str]:
    """Secrets the Action's step uses (its env, its inputs, and the job and workflow env)."""
    text = json.dumps([wf.env(), wf.inputs])
    return {s for s in _SECRET.findall(text) if s != "GITHUB_TOKEN"}


# Runs `gh api <path>` and gives the parsed JSON, or raises an error with GitHub's message.
GhApi = Callable[[str], Any]


class GhError(Exception):
    pass


def check_github(wf: Workflow, slug: str, gh: GhApi) -> list[Check]:
    """Checks on GitHub: Actions allowed to run the Action, docs PRs allowed, secrets set."""
    out: list[Check] = []
    pr_mode = _may_be(wf.inputs.get("mode"), "pr", "report")
    try:
        actions = gh(f"repos/{slug}/actions/permissions")
    except GhError as e:
        return [Check("note", f"GitHub settings not checked ({e}); they need admin access.")]
    if not actions.get("enabled", True):
        out.append(Check("problem", "GitHub Actions is turned off for this repository."))
    elif actions.get("allowed_actions") == "local_only":
        out.append(
            Check(
                "problem",
                f"The repository allows only its own actions, so `{ACTION}` cannot run "
                "(Settings > Actions > General > Actions permissions).",
            )
        )
    elif actions.get("allowed_actions") == "selected":
        try:
            selected = gh(f"repos/{slug}/actions/permissions/selected-actions")
            patterns = selected.get("patterns_allowed") or []
        except GhError:
            patterns = []
        if not any(p.split("@")[0].rstrip("*/") in ("docnevis", ACTION) for p in patterns):
            out.append(
                Check(
                    "problem",
                    f"Only selected actions may run, and `{ACTION}` is not among them (add "
                    f"`{ACTION}@*`).",
                )
            )
    workflow = None
    if pr_mode or wf.permissions() is None:
        try:
            workflow = gh(f"repos/{slug}/actions/permissions/workflow")
        except GhError as e:
            out.append(Check("note", f"Workflow permissions not checked ({e})."))
    read_only = workflow is not None and workflow.get("default_workflow_permissions") == "read"
    if read_only and wf.permissions() is None:
        out.append(
            Check(
                "problem",
                "The workflow has no `permissions` block and this repository's default "
                "token is read-only, so DocNevis cannot comment or open PRs. Add "
                "`permissions:` with `pull-requests: write`"
                + (" and `contents: write`." if pr_mode else "."),
            )
        )
    if pr_mode and workflow is not None:
        if not workflow.get("can_approve_pull_request_reviews", False):
            out.append(
                Check(
                    "problem",
                    '"Allow GitHub Actions to create and approve pull requests" is off, so '
                    "`mode: pr` cannot open docs PRs with the workflow's token (Settings > "
                    "Actions > General > Workflow permissions; for an organization, its "
                    "settings first).",
                )
            )
        else:
            out.append(Check("ok", "GitHub Actions may open pull requests"))
    wanted = secrets_named(wf)
    if wanted:
        try:
            names = {s["name"] for s in gh(f"repos/{slug}/actions/secrets").get("secrets", [])}
        except GhError as e:
            return [*out, Check("note", f"Secrets not checked ({e}); they need admin access.")]
        try:
            org = gh(f"repos/{slug}/actions/organization-secrets").get("secrets", [])
            names |= {s["name"] for s in org}
        except GhError:
            pass  # not in an organization, or no access: repository secrets only
        for name in sorted(wanted):
            if name in names:
                out.append(Check("ok", f"secret {name} is set"))
            else:
                out.append(
                    Check(
                        "problem",
                        f"Secret {name} is not set for this repository (Settings > Secrets and "
                        f"variables > Actions, or `gh secret set {name}`).",
                    )
                )
    return out
