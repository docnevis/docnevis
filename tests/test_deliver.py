"""Docs PRs against real git repositories (only `gh` is faked): people's edits on an open PR
are kept, and a PR closed without merging is not opened again for the same proposal."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from docnevis.deliver import PullRequest, open_docs_pr, proposal_key

BRANCH = "docnevis/sync-code"
TABLE = "| Name |\n| --- |\n| `add` |\n"
DOC = f"# CLI\n\nThe tool has a few commands.\n\n{TABLE}\nRun `make test` to check it.\n"


def _git(cwd: Path, *args: str) -> str:
    who = ["-c", "user.name=Person", "-c", "user.email=person@example.com"]
    done = subprocess.run(
        ["git", "-C", str(cwd), *who, *args], check=True, capture_output=True, text=True
    )
    return done.stdout


class FakeGh:
    """Answers `gh` like GitHub would; git commands really run."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.open_url = ""
        self.closed: list[dict[str, Any]] = []
        self.bodies: list[str] = []

    def __call__(self, args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(args)
        if args[0] != "gh":
            return subprocess.run(args, **kwargs)
        if "--body-file" in args:
            self.bodies.append(Path(args[args.index("--body-file") + 1]).read_text())
        for arg in args:  # the description through the REST API: -F body=@file
            if arg.startswith("body=@"):
                self.bodies.append(Path(arg[len("body=@") :]).read_text())
        text = " ".join(args)
        out = ""
        if "--state open" in text:
            out = self.open_url
        elif "--state closed" in text:
            out = json.dumps(self.closed)
        elif args[1:3] == ["pr", "view"]:
            out = self.bodies[-1] if self.bodies else ""
        elif args[1:3] == ["pr", "create"]:
            self.open_url = "https://gh/pr/1"
            out = self.open_url + "\n"
        return subprocess.CompletedProcess(args, 0, out, "")

    def ran(self, text: str) -> bool:
        return any(text in " ".join(c) for c in self.calls)


@pytest.fixture
def repos(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A docs remote, the checkout DocNevis runs in, and a person's clone."""
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    docs = tmp_path / "docs"
    subprocess.run(["git", "clone", "-q", str(remote), str(docs)], check=True)
    (docs / "docs").mkdir()
    (docs / "docs" / "cli.md").write_text(DOC)
    _git(docs, "add", "-A")
    _git(docs, "commit", "-q", "-m", "docs")
    _git(docs, "push", "-q", "origin", "HEAD:refs/heads/main")
    person = tmp_path / "person"
    subprocess.run(["git", "clone", "-q", str(remote), str(person)], check=True)
    return remote, docs, person


def _propose(docs: Path, gh: FakeGh, files: dict[str, str]) -> PullRequest | None:
    return open_docs_pr(
        docs,
        files,
        branch=BRANCH,
        base="main",
        title="docs: sync",
        body="summary",
        proposal=proposal_key(files),
        runner=gh,
    )


def _person_edits(person: Path, edit: Any) -> None:
    _git(person, "fetch", "-q", "origin")
    _git(person, "checkout", "-q", "-B", "work", f"origin/{BRANCH}")
    path = person / "docs" / "cli.md"
    path.write_text(edit(path.read_text()))
    _git(person, "commit", "-q", "-am", "reword")
    _git(person, "push", "-q", "origin", f"HEAD:refs/heads/{BRANCH}")


def _remote_file(remote: Path, path: str) -> str:
    return _git(remote, "show", f"{BRANCH}:{path}")


def test_people_edits_on_an_open_pr_are_kept(repos: tuple[Path, Path, Path]) -> None:
    remote, docs, person = repos
    gh = FakeGh()
    first = DOC.replace(TABLE, TABLE + "| `list` |\n")
    pr = _propose(docs, gh, {"docs/cli.md": first})
    assert pr is not None and pr.created and gh.ran("push --force")
    assert "<!-- docnevis-proposal: " in gh.bodies[-1]

    # Someone rewords a sentence on the PR.
    _person_edits(person, lambda t: t.replace("a few commands", "these commands"))
    # The code changes again: one more row, and a new page.
    _git(docs, "checkout", "-q", "main")
    second = first.replace("| `list` |\n", "| `list` |\n| `done` |\n")
    gh.calls.clear()
    pr = _propose(docs, gh, {"docs/cli.md": second, "docs/new.md": "# New\n"})
    assert pr is not None and not pr.created and pr.kept_commits == 1 and pr.kept_files == ()
    assert not gh.ran("push --force")  # never over their commits
    text = _remote_file(remote, "docs/cli.md")
    assert "these commands" in text and "| `done` |" in text  # both kept
    assert _remote_file(remote, "docs/new.md") == "# New\n"
    assert "Edits by people kept" in gh.bodies[-1]

    # A third run builds on the second proposal, so only its own change is merged again.
    _git(docs, "checkout", "-q", "main")
    third = second.replace("Run `make test`", "Run `make check`")
    pr = _propose(docs, gh, {"docs/cli.md": third, "docs/new.md": "# New\n"})
    assert pr is not None and pr.kept_files == ()
    text = _remote_file(remote, "docs/cli.md")
    assert "these commands" in text and "| `done` |" in text and "make check" in text


def test_where_both_change_the_same_lines_the_person_wins(
    repos: tuple[Path, Path, Path],
) -> None:
    remote, docs, person = repos
    gh = FakeGh()
    _propose(docs, gh, {"docs/cli.md": DOC.replace("a few commands", "four commands")})
    _person_edits(person, lambda t: t.replace("four commands", "4 commands"))
    _git(docs, "checkout", "-q", "main")
    pr = _propose(docs, gh, {"docs/cli.md": DOC.replace("a few commands", "five commands")})
    assert pr is not None and pr.kept_files == ("docs/cli.md",)
    assert "4 commands" in _remote_file(remote, "docs/cli.md")
    assert gh.ran("pr comment https://gh/pr/1")  # the people on the PR are told


def test_a_closed_pr_is_not_opened_again_for_the_same_proposal(
    repos: tuple[Path, Path, Path],
) -> None:
    remote, docs, _ = repos
    gh = FakeGh()
    files = {"docs/cli.md": DOC.replace("a few", "some")}
    _propose(docs, gh, files)
    body = gh.bodies[-1]
    gh.open_url = ""
    gh.closed = [{"url": "https://gh/pr/1", "body": body, "mergedAt": None}]
    _git(docs, "checkout", "-q", "main")
    before = _git(remote, "rev-parse", BRANCH)
    pr = _propose(docs, gh, files)
    assert pr is not None and pr.declined and pr.url == "https://gh/pr/1"
    assert _git(remote, "rev-parse", BRANCH) == before  # nothing pushed
    # A different proposal opens a new PR.
    pr = _propose(docs, gh, {"docs/cli.md": DOC.replace("a few", "many")})
    assert pr is not None and pr.created and not pr.declined
    # A merged PR does not block anything either.
    gh.open_url = ""
    gh.closed = [{"url": "https://gh/pr/2", "body": body, "mergedAt": "2026-11-10T10:00:00Z"}]
    _git(docs, "checkout", "-q", "main")
    pr = _propose(docs, gh, files)
    assert pr is not None and not pr.declined


def test_a_card_a_person_edited_is_not_deleted(repos: tuple[Path, Path, Path]) -> None:
    remote, docs, person = repos
    gh = FakeGh()
    _propose(docs, gh, {"cards/old.md": "# Old card\n"})
    _git(person, "fetch", "-q", "origin")
    _git(person, "checkout", "-q", "-B", "work", f"origin/{BRANCH}")
    (person / "cards" / "old.md").write_text("# Old card\n\nA note from a person.\n")
    _git(person, "commit", "-q", "-am", "note")
    _git(person, "push", "-q", "origin", f"HEAD:refs/heads/{BRANCH}")
    _git(docs, "checkout", "-q", "main")
    pr = open_docs_pr(
        docs,
        {"docs/cli.md": DOC.replace("a few", "some")},
        branch=BRANCH,
        base="main",
        title="t",
        body="b",
        deleted=["cards/old.md"],
        runner=gh,
    )
    assert pr is not None and pr.kept_files == ("cards/old.md",)
    assert "A note from a person." in _remote_file(remote, "cards/old.md")
    assert "some commands" in _remote_file(remote, "docs/cli.md")


def test_people_commits_are_found_in_a_shallow_checkout(
    repos: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    remote, docs, person = repos
    gh = FakeGh()
    _propose(docs, gh, {"docs/cli.md": DOC.replace("a few", "some")})
    _person_edits(person, lambda t: t.replace("Run `make test`", "Run `make test` often"))
    shallow = tmp_path / "shallow"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", f"file://{remote}", str(shallow)], check=True
    )
    pr = _propose(shallow, gh, {"docs/cli.md": DOC.replace("a few", "many")})
    assert pr is not None and pr.kept_commits == 1
    text = _remote_file(remote, "docs/cli.md")
    assert "many commands" in text and "make test` often" in text


def test_the_pr_shows_only_its_own_changes_after_main_moved(
    repos: tuple[Path, Path, Path],
) -> None:
    remote, docs, person = repos
    gh = FakeGh()
    _propose(docs, gh, {"docs/cli.md": DOC.replace("a few", "some")})
    _person_edits(person, lambda t: t.replace("Run `make test`", "Run `make test` often"))
    # Meanwhile main gets a code change (the one this run documents).
    _git(docs, "checkout", "-q", "main")
    (docs / "src.c").write_text("int main(void) { return 0; }\n")
    _git(docs, "add", "src.c")
    _git(docs, "commit", "-q", "-m", "code")
    _git(docs, "push", "-q", "origin", "HEAD:refs/heads/main")
    _propose(docs, gh, {"docs/cli.md": DOC.replace("a few", "many")})
    _git(remote, "fetch", "-q", str(remote), "main")
    changed = _git(remote, "diff", "--name-only", f"main...{BRANCH}").split()
    assert changed == ["docs/cli.md"]  # not src.c, which main already has


def test_an_older_run_leaves_a_newer_runs_pr_alone(repos: tuple[Path, Path, Path]) -> None:
    remote, docs, _ = repos
    gh = FakeGh()
    newer_files = {"docs/cli.md": DOC.replace("a few", "many")}
    pr = open_docs_pr(
        docs,
        newer_files,
        branch=BRANCH,
        base="main",
        title="t",
        body="b",
        source="bbbb",
        newer=lambda sha: False,
        runner=gh,
    )
    assert pr is not None and "<!-- docnevis-source: bbbb -->" in gh.bodies[-1]
    tip = _git(remote, "rev-parse", BRANCH)
    _git(docs, "checkout", "-q", "main")
    # A run for an older commit ("aaaa") finishes after it.
    pr = open_docs_pr(
        docs,
        {"docs/cli.md": DOC.replace("a few", "some")},
        branch=BRANCH,
        base="main",
        title="t",
        body="b",
        source="aaaa",
        newer=lambda sha: sha == "bbbb",
        runner=gh,
    )
    assert pr is not None and pr.stale
    assert _git(remote, "rev-parse", BRANCH) == tip  # nothing pushed


def test_a_push_in_between_is_not_overwritten_blindly(repos: tuple[Path, Path, Path]) -> None:
    remote, docs, person = repos
    gh = FakeGh()
    other = person  # stands in for another run's checkout

    def racing(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if args[:1] == ["git"] and "push" in args and not getattr(racing, "done", False):
            racing.done = True  # type: ignore[attr-defined]
            # Another run pushes to the branch right before this one.
            _git(other, "checkout", "-q", "-B", "other", "origin/main")
            (other / "docs" / "cli.md").write_text(DOC.replace("a few", "several"))
            _git(other, "commit", "-q", "-am", "other run")
            _git(other, "push", "-q", "origin", f"HEAD:refs/heads/{BRANCH}")
        return gh(args, **kwargs)

    pr = open_docs_pr(
        docs,
        {"docs/cli.md": DOC.replace("a few", "many")},
        branch=BRANCH,
        base="main",
        title="t",
        body="b",
        source="bbbb",
        newer=lambda sha: False,
        runner=racing,
    )
    # The first push was refused (the branch moved); the second, after a fresh look, went in.
    assert pr is not None and not pr.stale
    assert "many commands" in _remote_file(remote, "docs/cli.md")
    assert sum("push" in c and c[0] == "git" for c in gh.calls) == 2


def test_the_checkout_keeps_its_branch_and_files(repos: tuple[Path, Path, Path]) -> None:
    remote, docs, _ = repos
    before = (docs / "docs" / "cli.md").read_text()
    pr = _propose(docs, FakeGh(), {"docs/cli.md": before + "More.\n"})
    assert pr is not None and "More." in _remote_file(remote, "docs/cli.md")
    # A run on a laptop works in the person's own clone: it stays on main, files as they were.
    assert _git(docs, "branch", "--show-current").strip() == "main"
    assert (docs / "docs" / "cli.md").read_text() == before
    assert not _git(docs, "status", "--porcelain").strip()
    assert len(_git(docs, "worktree", "list").splitlines()) == 1  # the temporary one is gone
    # Also when the clone is on DocNevis's own branch (a person looking at the PR).
    _git(docs, "checkout", "-q", "-B", BRANCH, f"origin/{BRANCH}")
    pr = _propose(docs, FakeGh(), {"docs/cli.md": before + "More.\nAnd more.\n"})
    assert pr is not None and "And more." in _remote_file(remote, "docs/cli.md")
    assert _git(docs, "branch", "--show-current").strip() == BRANCH
