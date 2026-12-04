"""File paths in fact fields, written one way: repo-relative.

A recipe copies what the code says, so a re-export in `src/index.js` gives `./task.js`, while
the AI writes `src/storage.js` for another item. In a table side by side that reads as two
kinds of value. A field value that is a relative path is resolved against the file that defines
the fact, and replaced when it names a real file of the repository; anything else (a package
name such as `node:util`, a Python module such as `.models`) stays as it is.
"""

from __future__ import annotations

import posixpath
import re
from pathlib import PurePosixPath

from docnevis.read.facts import FactSet

# Looks like a path: has a slash or a file extension, and no spaces.
_PATHLIKE = re.compile(r"^(\.{1,2}/)?[\w.@+-]+(/[\w.@+-]+)*$")
_QUOTES = "'\"`"


def resolve(value: str, defined_in: str, files: set[str]) -> str | None:
    """The repo-relative file a relative path in `defined_in` names, or None."""
    raw = value.strip().strip(_QUOTES)
    if not raw or raw in files or not _PATHLIKE.match(raw):
        return None
    relative = raw.startswith(("./", "../"))
    if not relative and "/" in raw:
        return None  # already from the root, or a package path
    base = posixpath.dirname(defined_in)
    target = posixpath.normpath(posixpath.join(base, raw))
    if target.startswith("../"):
        return None
    suffix = PurePosixPath(defined_in).suffix
    candidates = [target]
    if relative and not PurePosixPath(raw).suffix:
        # Import specifiers may leave out the extension or name a folder's index file.
        candidates += [target + suffix, f"{target}/index{suffix}"]
    elif not relative and not PurePosixPath(raw).suffix:
        return None  # a bare word without an extension is not a file name
    stem, ext = posixpath.splitext(target)
    if relative and ext in _JS_TO_TS:
        # TypeScript imports name the compiled file: "./types.js" is src/types.ts.
        candidates += [stem + ts for ts in _JS_TO_TS[ext]]
    return next((c for c in candidates if c in files), None)


_JS_TO_TS = {".js": (".ts", ".tsx"), ".mjs": (".mts",), ".cjs": (".cts",), ".jsx": (".tsx",)}


def normalize_paths(facts: FactSet, files: set[str]) -> int:
    """Rewrite relative file paths in field values as repo-relative paths. Returns how many
    values changed."""
    changed = 0
    for fact in facts.facts.values():
        if not fact.evidence:
            continue
        defined_in = fact.evidence[0].file
        for name, value in fact.fields.items():
            if name == "name" or not value:
                continue
            target = resolve(value, defined_in, files)
            if target is not None and target != value:
                fact.fields[name] = target
                changed += 1
    return changed
