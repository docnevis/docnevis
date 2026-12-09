"""Read-only access to a repository: listing files, matching globs, and changed files."""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

# Directories that never hold source or docs worth reading.
# DOCS_CHECKOUT is where the GitHub Action checks out a separate docs repository, inside the
# code repository's working tree: its files are the docs, never code.
DOCS_CHECKOUT = ".docnevis-docs"
SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".docnevis",
        DOCS_CHECKOUT,
        ".venv",
        "venv",
        "node_modules",
        "vendor",
        "__pycache__",
    }
)
# Usually build output or caches. Skipped only outside git: files that git tracks in these
# directories were committed on purpose (for example a Helm chart under dist/).
UNTRACKED_SKIP_DIRS = SKIP_DIRS | {
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    "dist",
    "build",
    "target",
}
DEFAULT_DOC_EXTENSIONS = (".md", ".mdx", ".rst", ".adoc", ".txt")


def normalize_extension(ext: str) -> str:
    ext = ext.strip().lower()
    return ext if ext.startswith(".") else f".{ext}"


@dataclass(frozen=True)
class ScanSettings:
    """What to include when listing a repository."""

    # Skip text files bigger than this many bytes. None reads every file, whatever its size.
    max_file_bytes: int | None = None
    # File extensions that count as documentation.
    doc_extensions: tuple[str, ...] = DEFAULT_DOC_EXTENSIONS
    # Extra globs whose files count as documentation, whatever their extension.
    doc_include: tuple[str, ...] = ()

    @classmethod
    def create(
        cls,
        *,
        max_file_bytes: int | None = None,
        doc_extensions: list[str] | tuple[str, ...] | None = None,
        doc_include: list[str] | tuple[str, ...] = (),
    ) -> ScanSettings:
        extensions = DEFAULT_DOC_EXTENSIONS if doc_extensions is None else doc_extensions
        return cls(
            max_file_bytes=max_file_bytes,
            doc_extensions=tuple(dict.fromkeys(normalize_extension(e) for e in extensions)),
            doc_include=tuple(doc_include),
        )


class GitError(Exception):
    pass


def _git(root: Path, *args: str) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as e:
        raise GitError("git is not installed or not on PATH. Install git and run again.") from e
    if proc.returncode != 0:
        raise GitError(proc.stderr.strip() or f"git {' '.join(args)} failed")
    return proc.stdout


def is_git_repo(root: Path) -> bool:
    try:
        return _git(root, "rev-parse", "--is-inside-work-tree").strip() == "true"
    except GitError:
        return False


def remote_url(root: Path, remote: str = "origin") -> str | None:
    try:
        return _git(root, "remote", "get-url", remote).strip()
    except GitError:
        return None


def head_commit(root: Path) -> str | None:
    try:
        return _git(root, "rev-parse", "HEAD").strip()
    except GitError:
        return None


def resolve_commit(root: Path, rev: str) -> str:
    return _git(root, "rev-parse", "--verify", f"{rev}^{{commit}}").strip()


def file_at(root: Path, rev: str, path: str) -> str | None:
    """A file's text at a commit, or None if it did not exist there."""
    try:
        return _git(root, "show", f"{rev}:{path}")
    except GitError:
        return None


def changed_since(root: Path, since: str) -> list[str]:
    """Every path that differs between a commit and the working tree: added, modified,
    deleted, or new and not yet tracked. Renames count as a delete plus an add."""
    tracked = _git(root, "diff", "--name-only", "--no-renames", since)
    untracked = _git(root, "ls-files", "--others", "--exclude-standard")
    return sorted({line for line in (tracked + untracked).splitlines() if line})


def is_ancestor(root: Path, older: str, newer: str) -> bool:
    """Whether `older` is an ancestor of `newer` (False when either is unknown here)."""
    proc = subprocess.run(
        ["git", "-C", str(root), "merge-base", "--is-ancestor", older, newer],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return proc.returncode == 0


def is_ignored(root: Path, path: str) -> bool:
    """Whether the repository's ignore rules cover a path (whether or not it exists): a file
    made locally, such as build output or a generated list."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "check-ignore", "-q", "--no-index", "--", path],
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        return False
    return proc.returncode == 0


def renamed_since(root: Path, since: str) -> dict[str, str]:
    """Files git sees as moved between a commit and the working tree: old path -> new path."""
    out = _git(root, "diff", "-M", "--name-status", "--diff-filter=R", since)
    moves = {}
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[0].startswith("R"):
            moves[parts[1]] = parts[2]
    return moves


def files_at(root: Path, rev: str) -> list[str]:
    """Every tracked file at a commit."""
    return [line for line in _git(root, "ls-tree", "-r", "--name-only", rev).splitlines() if line]


@lru_cache(maxsize=512)
def _glob_regex(pattern: str) -> re.Pattern[str]:
    out, i = [], 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


def glob_match(pattern: str, path: str) -> bool:
    """Match a repo-relative path against a glob where `**` spans directories."""
    return _glob_regex(pattern.removeprefix("./")).match(path) is not None


def _is_text(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return b"\0" not in f.read(8192)
    except OSError:
        return False


@dataclass
class Inventory:
    root: Path
    files: list[str] = field(default_factory=list)
    settings: ScanSettings = field(default_factory=ScanSettings)
    # Text files left out because of settings.max_file_bytes, so callers can report them.
    too_big: list[str] = field(default_factory=list)

    @classmethod
    def scan(cls, root: Path, settings: ScanSettings | None = None) -> Inventory:
        settings = settings or ScanSettings()
        root = root.resolve()
        if is_git_repo(root):
            listed = _git(root, "ls-files", "--cached", "--others", "--exclude-standard")
            candidates, skip = listed.splitlines(), SKIP_DIRS
        else:
            candidates = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
            skip = UNTRACKED_SKIP_DIRS
        files, too_big = [], []
        limit = settings.max_file_bytes
        for rel in sorted(set(candidates)):
            if any(part in skip for part in Path(rel).parts):
                continue
            path = root / rel
            if not path.is_file() or not _is_text(path):
                continue
            if limit is not None and path.stat().st_size > limit:
                too_big.append(rel)
                continue
            files.append(rel)
        return cls(root=root, files=files, settings=settings, too_big=too_big)

    def matching(self, patterns: list[str]) -> list[str]:
        return [f for f in self.files if any(glob_match(p, f) for p in patterns)]

    def is_doc(self, rel: str) -> bool:
        if Path(rel).suffix.lower() in self.settings.doc_extensions:
            return True
        return any(glob_match(p, rel) for p in self.settings.doc_include)

    def docs(self) -> list[str]:
        return [f for f in self.files if self.is_doc(f)]

    def read(self, rel: str) -> str:
        return (self.root / rel).read_text(encoding="utf-8", errors="replace")

    def size(self, rel: str) -> int:
        return (self.root / rel).stat().st_size

    def path(self, rel: str) -> Path:
        """Where the file is on disk (to write it)."""
        return self.root / rel

    def extension_counts(self) -> Counter[str]:
        return Counter(Path(f).suffix.lower() or Path(f).name for f in self.files)

    def tree(self, depth: int = 2) -> dict[str, int]:
        """File counts per directory, down to `depth` levels."""
        counts: Counter[str] = Counter()
        for f in self.files:
            parts = Path(f).parts[:-1][:depth]
            counts["/".join(parts) + "/" if parts else "./"] += 1
        return dict(sorted(counts.items()))


@dataclass
class Overlay(Inventory):
    """An inventory that reads some files from memory: the docs as a run is about to write them."""

    overrides: dict[str, str] = field(default_factory=dict)
    base: Inventory | None = None

    @classmethod
    def over(cls, base: Inventory, overrides: dict[str, str]) -> Overlay:
        # New files join the list only where a scan would have listed them (never, say,
        # DocNevis's own .docnevis/ state files).
        new = {p for p in overrides if not SKIP_DIRS.intersection(p.split("/")[:-1])}
        files = sorted(set(base.files) | new)
        return cls(
            root=base.root, files=files, settings=base.settings, overrides=overrides, base=base
        )

    def read(self, rel: str) -> str:
        if rel in self.overrides:
            return self.overrides[rel]
        return self.base.read(rel) if self.base is not None else super().read(rel)

    def path(self, rel: str) -> Path:
        return self.base.path(rel) if self.base is not None else super().path(rel)


@dataclass
class DocsView(Inventory):
    """The docs of a run whose docs live in a separate repository: that repository's files,
    plus the docs that stay in the code repository (a README), named with `prefix`
    ("code:README.md"). One run reads, checks and fixes both."""

    code: Inventory | None = None
    prefix: str = "code:"

    @classmethod
    def join(cls, docs: Inventory, code: Inventory, in_code: list[str], prefix: str) -> DocsView:
        kept = [prefix + p for p in in_code if p in code.files]
        return cls(
            root=docs.root,
            files=sorted(set(docs.files) | set(kept)),
            settings=docs.settings,
            too_big=docs.too_big,
            code=code,
            prefix=prefix,
        )

    def in_code(self, rel: str) -> bool:
        return self.code is not None and rel.startswith(self.prefix)

    def read(self, rel: str) -> str:
        if self.in_code(rel):
            assert self.code is not None
            return self.code.read(rel[len(self.prefix) :])
        return super().read(rel)

    def path(self, rel: str) -> Path:
        if self.in_code(rel):
            assert self.code is not None
            return self.code.path(rel[len(self.prefix) :])
        return super().path(rel)

    def size(self, rel: str) -> int:
        return self.path(rel).stat().st_size
