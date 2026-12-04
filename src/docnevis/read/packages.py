"""Which package of a monorepo a file belongs to.

A package is the nearest folder (the file's own, or one above it) with a manifest: a
package.json, Cargo.toml, pyproject.toml or go.mod. Its name is the one the manifest gives
(`@pinboard/core`, a crate or project name, a Go module path), else the folder's path; the
repository's own top folder without a name is `(root)`.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Callable
from pathlib import PurePosixPath

MANIFESTS = ("package.json", "Cargo.toml", "pyproject.toml", "go.mod")
ROOT = "(root)"

_GO_MODULE = re.compile(r"^module\s+(\S+)", re.MULTILINE)


def manifest_name(path: str, text: str) -> str:
    """The package name a manifest gives, or "" when it gives none (or cannot be read)."""
    name = PurePosixPath(path).name
    try:
        if name == "package.json":
            value = json.loads(text).get("name", "")
        elif name == "Cargo.toml":
            data = tomllib.loads(text)
            value = data.get("package", {}).get("name", "")
        elif name == "pyproject.toml":
            data = tomllib.loads(text)
            value = data.get("project", {}).get("name") or data.get("tool", {}).get(
                "poetry", {}
            ).get("name", "")
        elif name == "go.mod":
            m = _GO_MODULE.search(text)
            value = m.group(1) if m else ""
        else:
            value = ""
    except (ValueError, AttributeError, tomllib.TOMLDecodeError):
        return ""
    return value.strip() if isinstance(value, str) else ""


class Packages:
    """Finds a file's package by its nearest manifest, with the answers cached."""

    def __init__(self, files: set[str], read: Callable[[str], str]) -> None:
        self.files = files
        self.read = read
        self._names: dict[str, str] = {}

    def of(self, path: str) -> str:
        """The name of the package the file at `path` belongs to."""
        folder = PurePosixPath(path).parent
        while True:
            prefix = "" if str(folder) == "." else f"{folder}/"
            for manifest in MANIFESTS:
                candidate = prefix + manifest
                if candidate in self.files:
                    return self._name(candidate, prefix.rstrip("/"))
            if str(folder) == ".":
                return ROOT
            folder = folder.parent

    def _name(self, manifest: str, folder: str) -> str:
        if manifest not in self._names:
            try:
                given = manifest_name(manifest, self.read(manifest))
            except (OSError, KeyError, UnicodeDecodeError):
                given = ""
            self._names[manifest] = given or folder or ROOT
        return self._names[manifest]
