"""Open or update a pull request on the docs repository with DocNevis's changes.

Uses `git` and the GitHub CLI (`gh`) in the docs checkout. In GitHub Actions, `gh` reads its
token from GH_TOKEN; for a docs repo other than the one running the workflow, that token
needs write access to it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docnevis.textfile import write_text
from docnevis.words import plural

Runner = Callable[..., subprocess.CompletedProcess[str]]

COMMITTER = ("DocNevis", "docnevis@users.noreply.github.com")
REPORT_MARKER = "<!-- docnevis-report -->"


class DeliveryError(Exception):
    pass


@dataclass(frozen=True)
class PullRequest:
    url: str
    branch: str
    created: bool
    # Commits people added to the open PR; this update was built on top of them.
    kept_commits: int = 0
    # Files where a person's edit and DocNevis's update change the same lines: the person's
    # version was kept and DocNevis's update for them is not applied.
    kept_files: tuple[str, ...] = ()
    # Nothing was pushed: the same proposal was closed without merging in this PR.
    declined: bool = False
    # Nothing was pushed: a run for a newer commit already updated this PR.
    stale: bool = False


PROPOSAL = re.compile(r"<!-- docnevis-proposal: ([0-9a-f]+) -->")
# The code commit a docs PR was built from.
SOURCE = re.compile(r"<!-- docnevis-source: ([0-9a-f]+) -->")
# Tries to push when another run pushes to the same branch in between.
PUSH_ATTEMPTS = 3


class _Rejected(Exception):
    """The branch moved since this run looked at it."""


# Marks DocNevis's proposal commits, so a later run finds the one people built on.
TRAILER = "DocNevis-Proposal:"


def proposal_key(files: dict[str, str], deleted: list[str] | None = None) -> str:
    """A fingerprint of what a PR proposes (the files that matter, not the sync state)."""
    h = hashlib.sha256()
    for path, text in sorted(files.items()):
        h.update(f"{path}\0{text}\0".encode())
    for path in sorted(deleted or []):
        h.update(f"-{path}\0".encode())
    return h.hexdigest()[:16]


def branch_for(repo_id: str) -> str:
    """One rolling branch per code repo, so repeated runs update one PR instead of opening many."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", repo_id.split("/", 1)[-1]).strip("-").lower()
    return f"docnevis/sync-{slug or 'code'}"


def _run(runner: Runner, args: list[str], cwd: Path, env: dict[str, str] | None = None) -> str:
    extra = {"env": env} if env is not None else {}
    proc = runner(
        args,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        **extra,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise DeliveryError(
            f"`{' '.join(args[:3])}` failed: {detail}{_delivery_hint(args, detail)}"
        )
    return proc.stdout


def _delivery_hint(args: list[str], detail: str) -> str:
    """What to do after a git or gh command failed while delivering a docs PR."""
    text = detail.lower()
    if args and args[0] == "gh" and ("not found" in text or "executable" in text):
        return ". Install the GitHub CLI (gh) where DocNevis runs."
    if any(w in text for w in ("403", "permission", "denied", "not accessible", "authentication")):
        return (
            ". The token cannot do this: it needs Contents and Pull requests (read and write) on "
            "the docs repository (the Action's docs-token; GH_TOKEN locally), and for the "
            'workflow\'s own token, "Allow GitHub Actions to create and approve pull requests". '
            "`docnevis doctor` checks the setup."
        )
    if "could not read from remote" in text or "repository not found" in text:
        return ". Check that the docs repository exists and that the token can reach it."
    return ". Run again; if it repeats, `docnevis doctor` checks the setup."


def open_docs_pr(
    docs_root: Path,
    files: dict[str, str],
    *,
    runner: Runner = subprocess.run,
    **options: Any,
) -> PullRequest | None:
    """Deliver in a temporary worktree of the docs checkout, at the commit the run read: the
    checkout itself (a person's own clone, when run on a laptop) keeps its branch and files.
    See `_open_docs_pr` for what is delivered and how."""
    base_sha = _run(runner, ["git", "-C", str(docs_root), "rev-parse", "HEAD"], docs_root).strip()
    work = Path(tempfile.mkdtemp(prefix="docnevis-pr-"))
    _run(
        runner,
        ["git", "-C", str(docs_root), "worktree", "add", "--detach", str(work), base_sha],
        docs_root,
    )
    try:
        return _open_docs_pr(work, files, runner=runner, **options)
    finally:
        with contextlib.suppress(DeliveryError):
            _run(
                runner,
                ["git", "-C", str(docs_root), "worktree", "remove", "--force", str(work)],
                docs_root,
            )
        shutil.rmtree(work, ignore_errors=True)


def _open_docs_pr(
    docs_root: Path,
    files: dict[str, str],
    *,
    branch: str,
    base: str,
    title: str,
    body: str,
    labels: list[str] | None = None,
    deleted: list[str] | None = None,
    token: str | None = None,
    proposal: str = "",
    source: str = "",
    newer: Callable[[str], bool] | None = None,
    runner: Runner = subprocess.run,
) -> PullRequest | None:
    """Commit `files` (path -> new content) and the removal of `deleted` (cards of modules
    that are gone) on `branch`, and open or update its PR against `base`. Returns None when
    there is nothing to propose. `token`: the GitHub token for `gh` here, when it is not the
    one in GH_TOKEN (a code repo next to a separate docs repo).

    People's work is never lost: when someone added commits to the open PR, the update is a
    new commit on top of theirs (a file both changed is merged line by line; where the same
    lines conflict, their version stays). `proposal` (see `proposal_key`) is stored in the PR
    body: a PR closed without merging is not opened again for the same proposal. `source` is
    the code commit the proposal was built from, stored in the body too; `newer(commit)` says
    whether a commit is newer than it, so a run that finishes after a newer one leaves the PR
    as the newer run left it."""
    gh_env = {**os.environ, "GH_TOKEN": token} if token else None

    def git(*args: str) -> str:
        return _run(runner, ["git", "-C", str(docs_root), *args], docs_root)

    def gh(*args: str) -> str:
        return _run(runner, ["gh", *args], docs_root, gh_env)

    name, email = COMMITTER
    who = ["-c", f"user.name={name}", "-c", f"user.email={email}"]
    marker = f"{TRAILER} {proposal or 'yes'}"
    base_sha = git("rev-parse", "HEAD").strip()  # what this run read; every attempt starts here
    for attempt in range(PUSH_ATTEMPTS):
        existing = gh(
            "pr", "list", "--head", branch, "--state", "open", "--json", "url", "--jq", ".[0].url"
        ).strip()
        if not existing and proposal:
            closed = _last_closed(gh, branch)
            if closed is not None and closed[1] == proposal:
                return PullRequest(closed[0], branch, False, declined=True)
        if existing and source and newer is not None:
            # Two pushes close together run at the same time; the older run must not put
            # its older proposal over the newer one.
            shown = SOURCE.search(gh("pr", "view", existing, "--json", "body", "--jq", ".body"))
            if shown and shown.group(1) != source and newer(shown.group(1)):
                return PullRequest(existing, branch, False, stale=True)
        try:
            done = _update_branch(
                git,
                runner,
                docs_root,
                files,
                deleted or [],
                branch,
                base,
                title,
                marker,
                who,
                base_sha,
                bool(existing),
            )
        except _Rejected:
            if attempt == PUSH_ATTEMPTS - 1:
                raise DeliveryError(
                    f"another run kept updating {branch} at the same time; the next run "
                    "brings the PR up to date"
                ) from None
            continue  # someone pushed in between: look again at what is there now
        if done is None:
            return None
        people, kept = done
        break
    else:  # pragma: no cover - the loop always returns, breaks or raises
        return None

    if _tip(git, branch) != git("rev-parse", "HEAD").strip():
        # Another run pushed right after this one: the PR and its description are its now.
        return PullRequest(existing or "", branch, False, stale=True)
    count = len(people)
    note = _kept_note(count, kept)
    full_body = body + (f"\n\n{note}" if note else "")
    if proposal:
        full_body += f"\n\n<!-- docnevis-proposal: {proposal} -->\n"
    if source:
        full_body += f"<!-- docnevis-source: {source} -->\n"
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
        f.write(full_body)
        body_file = f.name
    created = False
    if not existing:
        try:
            existing = (
                gh(
                    "pr",
                    "create",
                    "--base",
                    base,
                    "--head",
                    branch,
                    "--title",
                    title,
                    "--body-file",
                    body_file,
                )
                .strip()
                .splitlines()[-1]
            )
            created = True
        except DeliveryError as e:
            if "already exists" not in str(e):
                raise
            # Another run opened it a moment ago: update that one.
            existing = gh(
                "pr",
                "list",
                "--head",
                branch,
                "--state",
                "open",
                "--json",
                "url",
                "--jq",
                ".[0].url",
            ).strip()
    # Through the REST API, not `gh pr edit`: older gh versions query GitHub's retired
    # Projects (classic) there and fail. {owner}/{repo} is the docs checkout's repository.
    number = existing.rstrip("/").rsplit("/", 1)[-1]
    if not created:
        gh(
            "api",
            "-X",
            "PATCH",
            f"repos/{{owner}}/{{repo}}/pulls/{number}",
            "-f",
            f"title={title}",
            "-F",
            f"body=@{body_file}",
        )
    url = existing
    if kept:
        # A comment notifies the people on the PR; the description alone would not.
        gh("pr", "comment", url, "--body", note)
    for label in labels or []:
        # The label may not exist in the docs repo; it is only a convenience.
        with contextlib.suppress(DeliveryError):
            gh(
                "api",
                "-X",
                "POST",
                f"repos/{{owner}}/{{repo}}/issues/{number}/labels",
                "-f",
                f"labels[]={label}",
            )
    Path(body_file).unlink(missing_ok=True)
    return PullRequest(url, branch, created, kept_commits=count, kept_files=tuple(kept))


def _update_branch(
    git: Callable[..., str],
    runner: Runner,
    root: Path,
    files: dict[str, str],
    deleted: list[str],
    branch: str,
    base: str,
    title: str,
    marker: str,
    who: list[str],
    base_sha: str,
    open_pr: bool,
) -> tuple[list[str], list[str]] | None:
    """Put the proposal on the branch and push it: (people's commits kept, files where their
    version was kept), or None when the branch already has it all. Raises _Rejected when the
    branch moved since it was looked at (another run pushed)."""
    tip = _tip(git, branch)
    people = _people_commits(git, base, branch) if open_pr else []
    kept: list[str] = []
    if people:
        # Someone worked on the PR: never push over it. The new proposal becomes a commit
        # after the previous one, and is merged into their branch, so git applies only
        # what DocNevis changed since then, line by line, and their edits stay.
        previous = _last_proposal(git, base, branch)
        tree = _tree(runner, root, files, deleted, base_sha)
        # Its parents: the previous proposal (so git applies only what changed since) and the
        # base the run read (so the PR is compared with that base, not with an older one, and
        # shows no code changes that are already on it).
        parents = [*(["-p", previous] if previous else []), "-p", base_sha]
        commit = git(*who, "commit-tree", tree, *parents, "-m", title, "-m", marker).strip()
        git("checkout", "--ignore-other-worktrees", "-B", branch, f"refs/remotes/origin/{branch}")
        merge = runner(
            ["git", "-C", str(root), *who, "merge", "--no-ff", "--no-edit", "-m", title, commit],
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if merge.returncode != 0:
            kept = git("diff", "--name-only", "--diff-filter=U").split()
            if not kept:
                raise DeliveryError(f"`git merge` failed: {(merge.stderr or merge.stdout).strip()}")
            for path in kept:
                # Where both changed the same lines, the person's version stays whole.
                if git("ls-tree", "--name-only", "HEAD", "--", path).strip():
                    git("checkout", "--ours", "--", path)
                    git("add", "--", path)
                else:
                    git("rm", "--quiet", "--cached", "--ignore-unmatch", "--", path)
                    (root / path).unlink(missing_ok=True)
            git(*who, "commit", "--no-edit", "--quiet")
        if not git("rev-list", f"refs/remotes/origin/{branch}..HEAD").strip():
            return None  # their branch already has all of it
        _push(runner, root, ["origin", f"HEAD:refs/heads/{branch}"])  # on top, never forced
        return people, kept
    git("checkout", "--ignore-other-worktrees", "-B", branch, base_sha)
    for path, text in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        write_text(target, text)
    gone = [p for p in deleted if (root / p).is_file()]
    for path in gone:
        (root / path).unlink()
    paths = [*files, *gone]
    # -A stages the deleted files too.
    git("add", "-A", "--", *paths)
    if not git("status", "--porcelain", "--", *paths).strip():
        return None
    git(*who, "commit", "-m", title, "-m", marker)
    # Forced, as the branch is DocNevis's own, but only over what this run saw there.
    lease = f"--force-with-lease=refs/heads/{branch}:{tip}"
    _push(runner, root, [lease, "origin", f"HEAD:refs/heads/{branch}"])
    return [], []


def _tip(git: Callable[..., str], branch: str) -> str:
    out = git("ls-remote", "origin", f"refs/heads/{branch}").split()
    return out[0] if out else ""


def _push(runner: Runner, root: Path, args: list[str]) -> None:
    proc = runner(
        ["git", "-C", str(root), "push", *args],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode == 0:
        return
    detail = (proc.stderr or proc.stdout).strip()
    if "stale info" in detail or "rejected" in detail or "fetch first" in detail:
        raise _Rejected(detail)
    raise DeliveryError(f"`git push` failed: {detail}{_delivery_hint(['git', 'push'], detail)}")


def _last_closed(gh: Callable[..., str], branch: str) -> tuple[str, str] | None:
    """(url, proposal) of the newest PR from `branch` closed without merging, if that is
    the newest closed one (a merged one means the proposal was taken)."""
    raw = gh(
        "pr",
        "list",
        "--head",
        branch,
        "--state",
        "closed",
        "--limit",
        "1",
        "--json",
        "url,body,mergedAt",
    )
    items = json.loads(raw or "[]")
    if not items or items[0].get("mergedAt"):
        return None
    found = PROPOSAL.search(items[0].get("body") or "")
    return (str(items[0]["url"]), found.group(1)) if found else None


def _people_commits(git: Callable[..., str], base: str, branch: str) -> list[str]:
    """Commits on the PR branch that DocNevis did not make (someone's edits, or GitHub's
    "Update branch" merge), newest first."""
    if git("rev-parse", "--is-shallow-repository").strip() == "true":
        git("fetch", "--quiet", "--unshallow", "origin")  # the history decides who did what
    try:
        git(
            "fetch",
            "--quiet",
            "origin",
            f"+refs/heads/{branch}:refs/remotes/origin/{branch}",
            f"+refs/heads/{base}:refs/remotes/origin/{base}",
        )
    except DeliveryError:
        return []  # no such branch yet
    log = git(
        "log", "--format=%H %ce %ae", f"refs/remotes/origin/{base}..refs/remotes/origin/{branch}"
    )
    ours = COMMITTER[1]
    return [
        parts[0]
        for line in log.splitlines()
        if (parts := line.split()) and parts[1:3] != [ours, ours]
    ]


def _last_proposal(git: Callable[..., str], base: str, branch: str) -> str | None:
    """DocNevis's newest proposal commit on the branch (marked with TRAILER), or its oldest
    own commit there (the proposal it opened the PR with)."""
    shas = git(
        "log",
        "--format=%H",
        f"--grep=^{TRAILER}",
        f"refs/remotes/origin/{base}..refs/remotes/origin/{branch}",
    ).split()
    if shas:
        return shas[0]
    ours = git(
        "log",
        "--format=%H",
        f"--committer={COMMITTER[1]}",
        "--no-merges",
        f"refs/remotes/origin/{base}..refs/remotes/origin/{branch}",
    ).split()
    return ours[-1] if ours else None


def _tree(
    runner: Runner, root: Path, files: dict[str, str], deleted: list[str], base_sha: str
) -> str:
    """A git tree of `base_sha` with `files` written and `deleted` removed, built in a
    temporary index so the working tree is left as it is."""
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}

        def git(*args: str) -> str:
            return _run(runner, ["git", "-C", str(root), *args], root, env)

        git("read-tree", base_sha)
        for n, (path, text) in enumerate(sorted(files.items())):
            blob_file = Path(tmp) / f"blob{n}"
            write_text(blob_file, text)
            sha = git("hash-object", "-w", str(blob_file)).strip()
            git("update-index", "--add", "--cacheinfo", f"100644,{sha},{path}")
        for path in deleted:
            git("update-index", "--force-remove", "--", path)
        return git("write-tree").strip()


def _kept_note(commits: int, kept: list[str]) -> str:
    if not commits:
        return ""
    lines = [
        "### Edits by people kept",
        "",
        f"This PR has {plural(commits, 'commit')} by people. DocNevis added its update on top "
        "of them, "
        "so their edits stay.",
    ]
    if kept:
        names = ", ".join(f"`{p}`" for p in kept)
        lines += [
            "",
            f"In {names}, a person's edit and DocNevis's update change the same lines, so the "
            "person's version was kept and DocNevis's update there is not applied. Review "
            "those files; after merging, the next run proposes what is still out of date.",
        ]
    return "\n".join(lines)
