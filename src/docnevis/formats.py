"""Format versions of the files DocNevis keeps (state, readings, decisions, recipes, facts).

Each file says which format it is in. An older format is upgraded when it is read (one
migration per version step) and written in the current one. A file from a newer DocNevis is
never read with the old rules and never overwritten: the run stops and says to update. A file
that cannot be parsed (often a merge conflict) stops the run with what deleting it means,
instead of being dropped silently.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path, PurePath
from typing import Any

import yaml

from docnevis.config import ConfigError

# One step: the data of format N -> the data of format N + 1.
Migration = Callable[[dict[str, Any]], dict[str, Any]]


class FormatError(ConfigError):
    """A DocNevis file that this version cannot read safely."""


def upgrade(
    data: Any,
    *,
    path: PurePath | str,
    current: int,
    migrations: Mapping[int, Migration],
) -> dict[str, Any]:
    """The data in the current format: migrated step by step from an older one; a FormatError
    for a newer, unknown or missing version."""
    if not isinstance(data, dict):
        raise FormatError(
            f"{path} is not a DocNevis file (expected a mapping at the top level). Restore it "
            "from git (`git checkout -- <file>`), or delete it and run again."
        )
    found = data.get("version", 1)
    if isinstance(found, bool) or not isinstance(found, int) or found < 1:
        raise FormatError(
            f"{path} has an unknown format version: {found!r}. Restore it from git "
            "(`git checkout -- <file>`), or delete it and run again."
        )
    if found > current:
        raise FormatError(
            f"{path} was written by a newer DocNevis (format {found}; this version reads format "
            f"{current} and older). Update DocNevis (and the version the workflow uses) before "
            "running it on this repository. The file was left as it is."
        )
    result: dict[str, Any] = data
    while found < current:
        step = migrations.get(found)
        if step is None:
            raise FormatError(
                f"{path}: no way to upgrade format {found} to {found + 1}. Update DocNevis; if "
                "this version is the newest, please report it."
            )
        result = step(result)
        found += 1
        result["version"] = found
    return result


def read_json(
    path: Path,
    *,
    current: int,
    migrations: Mapping[int, Migration] | None = None,
    if_deleted: str,
) -> dict[str, Any] | None:
    """A JSON file in the current format, or None when it does not exist. `if_deleted` says
    what deleting a broken file means ("the next run checks everything")."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise FormatError(
            broken(path, path.read_text(encoding="utf-8", errors="replace"), e, if_deleted)
        ) from e
    return upgrade(data, path=path, current=current, migrations=migrations or {})


def read_yaml(
    path: Path,
    *,
    current: int,
    migrations: Mapping[int, Migration] | None = None,
    if_deleted: str,
) -> dict[str, Any] | None:
    """A YAML file in the current format, or None when it does not exist (an empty file is
    an empty mapping)."""
    if not path.is_file():
        return None
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        raise FormatError(
            broken(path, path.read_text(encoding="utf-8", errors="replace"), e, if_deleted)
        ) from e
    return upgrade(data or {}, path=path, current=current, migrations=migrations or {})


def broken(path: PurePath | str, text: str, error: Exception, if_deleted: str) -> str:
    """Why a file cannot be read, and what to do about it."""
    conflict = any(line.startswith(("<<<<<<< ", ">>>>>>> ")) for line in text.splitlines())
    cause = "it has merge conflict markers" if conflict else f"it cannot be parsed ({error})"
    return (
        f"{path} is broken: {cause}. Fix it (for a merge conflict, keep one side), or delete it: "
        f"{if_deleted}."
    )
