"""Paths written in the docs (`tests/test_kvstore.c`, **test/**) must exist in the code.

A renamed or deleted folder leaves such mentions behind, and no fact covers them. A path
counts when it is written in code formatting or in bold, has no spaces, and looks like part of
this repository (its first part is a top-level file or folder, now or at the base commit).
When git saw the files move, the new path is known exactly, and runs that write docs replace
the old one without AI.
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path

from docnevis.config import CODE_PREFIX
from docnevis.docformat import is_history_doc
from docnevis.impact import Finding, suggest_path
from docnevis.localdir import LOCAL_DIR
from docnevis.managed import find_regions
from docnevis.repo import is_ignored

# DocNevis's own files, which docs may name in any repository whether or not this one has them
# yet: the layout `init` plans until `generate` writes it, the files of a docs repository, the
# local folder of saved answers.
LOCAL = str(LOCAL_DIR)
DOCNEVIS_FILES = {
    ".docnevis.yml",
    ".docnevis",
    LOCAL,
    *(f".docnevis/{n}" for n in ("state.json", "readings.json", "decisions.json", "recipes.yml")),
    ".docnevis/layout.json",
}

# Code (`x`, reST ``x``, AsciiDoc `+x+`) or bold (**x**, AsciiDoc *x*).
_MARKED = re.compile(
    r"``([^`\n]+?)``|`\+?([^`+\n]+)\+?`|\*\*([^*\n]+)\*\*|(?<![*\w])\*([^*\s][^*\n]*?)\*(?![*\w])"
)
_PATHLIKE = re.compile(r"^(?:\./)?[\w.@+-]+(?:/[\w.@+-]*)*$")
# Link targets, relative to the doc: Markdown [t](target), reST `t <target>`_, AsciiDoc
# link:target[t] and xref:target[t].
_LINK = re.compile(
    r"\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)|`[^`<\n]*<([^>\n]+)>`__?|\b(?:link|xref):([^\s\[]+)\["
)
DOC_SUFFIXES = (".md", ".mdx", ".rst", ".rest", ".adoc", ".asciidoc", ".asc", ".txt")


@dataclass
class PathIndex:
    files: list[str]
    before: list[str]  # the files at the base commit (empty without one)
    moves: dict[str, str]  # old path -> new path, as git saw them
    root: Path | None = None  # also checked on disk (ignored or skipped paths that exist)
    # A separate docs repository: its pages link each other (`docs/api.md`), so its files and
    # folders exist too, and it is checked on disk as well.
    docs_files: list[str] = field(default_factory=list)
    docs_root: Path | None = None
    _now: set[str] = field(init=False, default_factory=set)

    def __post_init__(self) -> None:
        both = [*self.files, *self.docs_files]
        self._now = set(both)
        self._dirs = {"/".join(f.split("/")[:i]) for f in both for i in range(1, f.count("/") + 1)}
        self._top = {f.split("/")[0] for f in both} | {f.split("/")[0] for f in self.before}
        self._before_dirs = {
            "/".join(f.split("/")[:i]) for f in self.before for i in range(1, f.count("/") + 1)
        }

    def exists(self, path: str) -> bool:
        p = path.strip("/")
        if p in self._now or p in self._dirs or p in DOCNEVIS_FILES or p.startswith(LOCAL + "/"):
            return True
        roots = [r for r in (self.root, self.docs_root) if r is not None]
        # A path the ignore rules cover is made locally (build output, a generated list): it
        # counts as there, so the laptop, where it exists, and CI, where it does not, agree.
        return any((r / p).exists() for r in roots) or any(is_ignored(r, p) for r in roots)

    def is_repo_path(self, path: str) -> bool:
        return path.strip("/").split("/")[0] in self._top

    def existed(self, path: str) -> bool:
        p = path.strip("/")
        return p in set(self.before) or p in self._before_dirs

    def new_place(self, path: str) -> str | None:
        """Where git saw the file or folder move to."""
        p = path.strip("/")
        if p in self.moves:
            return self.moves[p]
        moved = {old: new for old, new in self.moves.items() if old.startswith(p + "/")}
        heads = {
            new[: len(new) - len(old) + len(p)]
            for old, new in moved.items()
            if new.endswith(old[len(p) :])
        }
        if len(heads) == 1:
            head = heads.pop()
            return head + ("/" if path.endswith("/") else "")
        return None


def _suggest(path: str, files: list[str]) -> str | None:
    """A close existing file, or for a folder a close existing folder."""
    last = path.rstrip("/").rsplit("/", 1)[-1]
    if path.endswith("/") or "." not in last:
        found = suggest_path(path.rstrip("/") + "/**", files)
        if found:
            return found[: -len("/**")] + ("/" if path.endswith("/") else "")
    return suggest_path(path.rstrip("/"), files)


def _link_path(doc: str, target: str) -> str | None:
    """The repository path a relative link in `doc` points at (None for URLs, anchors and
    paths outside the repository)."""
    target = target.split("#", 1)[0]
    if not target or "://" in target or target.startswith(("mailto:", "/")):
        return None
    base = posixpath.dirname(doc.removeprefix(CODE_PREFIX))
    path = posixpath.normpath(posixpath.join(base, target))
    return None if path.startswith("..") or path == "." else path


def same_page(path: str, files: list[str]) -> str | None:
    """The one page with the same name in another doc format (`docs/cli.md` written again as
    `docs/cli.rst`)."""
    stem, ext = posixpath.splitext(path)
    if ext.lower() not in DOC_SUFFIXES:
        return None
    same = [
        f
        for f in files
        if f != path
        and posixpath.splitext(f)[0] == stem
        and posixpath.splitext(f)[1].lower() in DOC_SUFFIXES
    ]
    return same[0] if len(same) == 1 else None


def path_findings(
    doc_lines: dict[str, list[str]], index: PathIndex, skip: set[str] | None = None
) -> list[Finding]:
    """Paths the docs name that the repository does not have. Files DocNevis generates
    (`skip`) and its generated sections are left out: they are rewritten anyway."""
    findings = []
    for doc, lines in sorted(doc_lines.items()):
        if doc in (skip or set()) or is_history_doc(doc):
            continue
        regions, _ = find_regions(lines)
        generated = {n for r in regions for n in range(r.begin, r.end + 1)}
        for n, line in enumerate(lines, 1):
            if n in generated:
                continue
            for m in _MARKED.finditer(line):
                token = next(g for g in m.groups() if g is not None).strip()
                path = token[2:] if token.startswith("./") else token
                if (
                    not _PATHLIKE.match(token)
                    or "/" not in path
                    or "://" in token
                    or not index.is_repo_path(path)
                    or index.exists(path)
                ):
                    continue
                moved = index.new_place(path)
                hint = moved or _suggest(path, index.files)
                findings.append(
                    Finding(
                        "missing_path",
                        "",
                        [token],
                        doc,
                        n,
                        n,
                        "prose",
                        detail=hint or "",
                        fixable=moved is not None,
                        from_change=index.existed(path),
                    )
                )
            for m in _LINK.finditer(line):
                target = next(g for g in m.groups() if g is not None).strip()
                path = _link_path(doc, target)
                if path is None or index.exists(path):
                    continue
                every = [*index.files, *index.docs_files]
                moved = index.new_place(path) or same_page(path, every)
                hint = moved or _suggest(path, every)
                findings.append(
                    Finding(
                        "missing_path",
                        "",
                        [target.split("#", 1)[0]],
                        doc,
                        n,
                        n,
                        "prose",
                        detail=hint or "",
                        fixable=moved is not None,
                        from_change=index.existed(path),
                    )
                )
    return findings


def fix_paths(text: str, findings: list[Finding]) -> str:
    """Replace moved paths in their lines (only the marked mention, never other text)."""
    lines = text.split("\n")
    for f in findings:
        if f.kind != "missing_path" or not f.fixable or not f.detail:
            continue
        old = f.names[0]
        new = ("./" + f.detail) if old.startswith("./") else f.detail
        if old.endswith("/") and not new.endswith("/"):
            new += "/"
        i = f.first - 1
        if 0 <= i < len(lines) and f.doc is not None:
            # A link: the new place written relative to the doc, inside the link only.
            base = posixpath.dirname(f.doc.removeprefix(CODE_PREFIX))
            rel = posixpath.relpath(f.detail, base or ".")
            for a, b in (
                ("](", ")"),
                ("](", "#"),
                ("<", ">`"),
                ("<", "#"),
                ("link:", "["),
                ("xref:", "["),
            ):
                lines[i] = lines[i].replace(f"{a}{old}{b}", f"{a}{rel}{b}")
            # Link text that spells the path: [docs/cli.md](docs/cli.md).
            lines[i] = lines[i].replace(f"[{old}]({rel}", f"[{rel}]({rel}")
        if 0 <= i < len(lines):
            # Only inside its marks: `x`, ``x``, `+x+`, **x**, *x*.
            for a, b in (("`", "`"), ("`+", "+`"), ("**", "**"), ("*", "*")):
                lines[i] = lines[i].replace(f"{a}{old}{b}", f"{a}{new}{b}")
    return "\n".join(lines)
