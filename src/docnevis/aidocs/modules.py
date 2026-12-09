"""Split a repository's code into modules: folders small enough to describe in one card.

Works for any language: a folder is a module unless it holds more code files than the limit
and has subfolders, in which case each subfolder becomes a module (and the folder's own files
form one more). Files at the top level form the root module.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from docnevis.repo import Inventory

MAX_DEPTH = 4
ROOT = "."


@dataclass
class Module:
    path: str  # "." for the root module
    files: list[str] = field(default_factory=list)

    @property
    def slug(self) -> str:
        if self.path == ROOT:
            return "root"
        return re.sub(r"[^a-z0-9]+", "-", self.path.lower()).strip("-") or "root"

    @property
    def title(self) -> str:
        return "./" if self.path == ROOT else f"{self.path}/"


def code_files(inv: Inventory, exclude: list[str]) -> list[str]:
    """Files that are not docs and not generated AI docs."""
    docs = set(inv.docs())
    prefixes = tuple(p.rstrip("/") + "/" for p in exclude if p)
    return [
        f for f in inv.files if f not in docs and not f.startswith(prefixes) and f not in exclude
    ]


def _split(folder: str, files: list[str], depth: int, limit: int) -> list[Module]:
    prefix = "" if folder == ROOT else folder + "/"
    direct = [f for f in files if "/" not in f[len(prefix) :]]
    subs: dict[str, list[str]] = defaultdict(list)
    for f in files:
        rest = f[len(prefix) :]
        if "/" in rest:
            subs[prefix + rest.split("/", 1)[0]].append(f)
    # A folder with no files of its own and several subfolders only groups them (Go's
    # internal/ holding api, note and store): each subfolder is a module of its own.
    container = not direct and len(subs) >= 2
    if folder != ROOT and not container and (len(files) <= limit or depth >= MAX_DEPTH or not subs):
        return [Module(folder, sorted(files))]
    modules = [Module(folder, sorted(direct))] if direct else []
    for sub in sorted(subs):
        modules += _split(sub, subs[sub], depth + 1, limit)
    return modules


def detect_modules(files: list[str], limit: int = 12) -> list[Module]:
    return _split(ROOT, sorted(files), 0, limit)


def depth(module: Module) -> int:
    return 0 if module.path == ROOT else len(PurePosixPath(module.path).parts)
