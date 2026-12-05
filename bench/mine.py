"""Mine a repository's history for docs that fell behind the code.

A case is a pair of commits: A added a name to the code (a flag, an option, a function), and
a later commit B, which changes only docs, added that name to a doc that did not mention it.
So the docs were outdated from A until B, and B is a person's fix to compare with DocNevis's.

    uv run python bench/mine.py CLONE --name REPO [--limit 600] [--per-commit 4]

Reads git history only (log, show), never changes the clone. Writes bench/cases/REPO.json.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

BENCH = Path(__file__).resolve().parent
DOC_SUFFIXES = (".md", ".rst", ".adoc", ".txt", ".markdown")
# Names worth a case: long flags, and code spans that look like identifiers or flags.
_FLAG = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]{2,}")
_SPAN = re.compile(r"`([A-Za-z_][\w.-]{2,}|--?[a-z][\w-]+)`")
# Too common to say anything about one change.
_COMMON = {"--help", "--version", "true", "false", "null", "none", "None", "self", "this"}
# Docs that record history, not how things are: written after the fact by design.
_HISTORY = re.compile(r"(?i)(changelog|changes|history|news|release|upgrading|migration)[^/]*$")
# Files that define no user-facing name: manifests, lockfiles, CI and tooling settings.
_NOT_SOURCE = re.compile(
    r"(?i)(^|/)(\.github/|\.circleci/|\.gitlab|\.pre-commit|cargo\.(toml|lock)|"
    r"package(-lock)?\.json|yarn\.lock|pnpm-lock|go\.(mod|sum)|.*\.lock$|requirements[^/]*\.txt|"
    r"pyproject\.toml|setup\.(cfg|py)|tox\.ini|noxfile|\.ya?ml$|dockerfile)"
)


def worth_a_case(name: str) -> bool:
    """A flag, or a name that only code would have (snake_case, CamelCase, UPPER_CASE); plain
    words ("time", "stdout") match too much to tie one change to one doc fix."""
    if name.startswith("-"):
        return True
    return "_" in name or bool(re.search(r"[a-z][A-Z]", name)) or (name.isupper() and len(name) > 3)


def git(clone: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(clone), *args], capture_output=True, text=True, check=True
    ).stdout


def is_doc(path: str) -> bool:
    return path.lower().endswith(DOC_SUFFIXES) or "/docs/" in f"/{path}" or path.startswith("doc/")


def doc_only_commits(clone: Path, limit: int) -> list[tuple[str, list[str]]]:
    out = git(clone, "log", f"-{limit}", "--no-merges", "--format=@%H", "--name-only")
    commits: list[tuple[str, list[str]]] = []
    for block in out.split("@")[1:]:
        sha, *files = [line for line in block.splitlines() if line.strip()]
        if files and all(is_doc(f) for f in files):
            commits.append((sha, files))
    return commits


def added_names(clone: Path, sha: str, path: str) -> list[str]:
    diff = git(clone, "show", "-U0", "--format=", sha, "--", path)
    names: list[str] = []
    for line in diff.splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        names += _FLAG.findall(line)
        names += _SPAN.findall(line)
    return [n for n in dict.fromkeys(names) if n not in _COMMON]


def text_at(clone: Path, sha: str, path: str) -> str:
    try:
        return git(clone, "show", f"{sha}:{path}")
    except subprocess.CalledProcessError:
        return ""


def docs_mention(clone: Path, sha: str, name: str) -> bool:
    """Whether any doc at a commit already names it (then B did not fix a gap)."""
    found = subprocess.run(
        ["git", "-C", str(clone), "grep", "-l", "-F", "-e", name, sha, "--"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return any(is_doc(line.split(":", 1)[-1]) for line in found.splitlines())


def code_introduced(clone: Path, before: str, name: str) -> str | None:
    """The first commit (before `before`) that added the name to a file that is not a doc."""
    out = git(clone, "log", "--format=%H", "--reverse", "-S", name, before, "--", ".")
    for sha in out.split():
        files = git(clone, "show", "--format=", "--name-only", sha).split()
        source = [f for f in files if not is_doc(f) and not _NOT_SOURCE.search(f)]
        if source:
            # The name must be added to a source file the commit changed.
            diff = git(clone, "show", "--format=", sha, "--", *source)
            if any(line.startswith("+") and name in line for line in diff.splitlines()):
                return sha
    return None


def mine(clone: Path, name: str, limit: int, per_commit: int) -> list[dict[str, object]]:
    cases: list[dict[str, object]] = []
    seen: set[str] = set()
    for fix, files in doc_only_commits(clone, limit):
        parent = f"{fix}^"
        for path in files:
            if not path.lower().endswith(DOC_SUFFIXES) or _HISTORY.search(path):
                continue
            before = text_at(clone, parent, path)
            if not before:
                continue  # a new doc is writing, not fixing
            fresh = [
                n
                for n in added_names(clone, fix, path)
                if n not in before and n not in seen and worth_a_case(n)
            ]
            for token in fresh[:per_commit]:
                if docs_mention(clone, parent, token):
                    continue
                change = code_introduced(clone, parent, token)
                if change is None:
                    continue
                gap = int(git(clone, "rev-list", "--count", f"{change}..{fix}").strip())
                seen.add(token)
                cases.append(
                    {
                        "name": token,
                        "doc": path,
                        "change": change,
                        "fix": fix,
                        "commits_between": gap,
                        "change_subject": git(clone, "log", "-1", "--format=%s", change).strip(),
                        "fix_subject": git(clone, "log", "-1", "--format=%s", fix).strip(),
                    }
                )
                print(f"{token}: {change[:10]} -> {fix[:10]} ({path}, {gap} commits)", flush=True)
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("clone", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--limit", type=int, default=600, help="newest commits to look at")
    parser.add_argument("--per-commit", type=int, default=4)
    args = parser.parse_args()
    cases = mine(args.clone.expanduser(), args.name, args.limit, args.per_commit)
    out = BENCH / "cases" / f"{args.name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"repo": args.name, "cases": cases}, indent=2) + "\n")
    print(f"{len(cases)} case(s) -> {out.relative_to(BENCH.parent)}")


if __name__ == "__main__":
    main()
