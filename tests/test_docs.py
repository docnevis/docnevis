"""The reference pages name every setting and every command option, so a new one cannot be
added without documenting it."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, get_args

import typer.main
from pydantic import BaseModel

from docnevis import cli
from docnevis.config import Config

DOCS = Path(__file__).parents[1] / "docs"


def _models(model: type[BaseModel], seen: set[type[BaseModel]]) -> list[type[BaseModel]]:
    """A model and every model its fields hold (directly, in lists or in dicts)."""
    if model in seen:
        return []
    seen.add(model)
    out = [model]
    for info in model.model_fields.values():
        for kind in _types(info.annotation):
            if isinstance(kind, type) and issubclass(kind, BaseModel):
                out += _models(kind, seen)
    return out


def _types(annotation: Any) -> list[Any]:
    args = get_args(annotation)
    if not args:
        return [annotation]
    found: list[Any] = []
    for arg in args:
        found += _types(arg)
    return found


def test_every_setting_is_in_the_configuration_reference() -> None:
    text = (DOCS / "configuration.md").read_text(encoding="utf-8")
    names = {
        info.alias or name
        for model in _models(Config, set())
        for name, info in model.model_fields.items()
    }
    # Written alone (`labels`) or as part of a path (`budget.max_usd_per_run`).
    missing = sorted(n for n in names if not re.search(rf"[`.]{re.escape(n)}[`.]", text))
    assert missing == [], f"docs/configuration.md does not name: {missing}"


def _commands(cmd: Any, path: list[str]) -> list[tuple[str, Any]]:
    subs = getattr(cmd, "commands", None)
    if subs:
        return [c for name, sub in subs.items() for c in _commands(sub, [*path, name])]
    return [(" ".join(path), cmd)]


def test_every_command_and_option_is_in_the_commands_reference() -> None:
    text = (DOCS / "commands.md").read_text(encoding="utf-8")
    missing = []
    for name, cmd in _commands(typer.main.get_command(cli.app), []):
        if not re.search(rf"^## {re.escape(name.split()[0])}\b", text, re.MULTILINE):
            missing.append(name)
        for param in cmd.params:
            opts = [o for o in [*param.opts, *param.secondary_opts] if o.startswith("-")]
            # An on/off option counts when either form is named (`--write` or `--no-write`).
            if opts and not any(re.search(rf"`{re.escape(o)}[`\s]", text) for o in opts):
                missing.append(f"{name} {opts[0]}")
    assert missing == [], f"docs/commands.md does not name: {missing}"


def test_every_action_input_is_in_the_action_reference() -> None:
    import yaml

    action = yaml.safe_load((DOCS.parent / "action.yml").read_text(encoding="utf-8"))
    text = (DOCS / "github-action.md").read_text(encoding="utf-8")
    names = [*action["inputs"], *action.get("outputs", {})]
    missing = [n for n in names if f"`{n}`" not in text]
    assert missing == [], f"docs/github-action.md does not name: {missing}"


def test_the_action_examples_name_this_release() -> None:
    # A release has one tag, vX.Y.Z; the workflow examples must name it (the release steps say
    # to update them, and this catches a forgotten one).
    from docnevis import __version__

    text = (DOCS / "github-action.md").read_text()
    refs = set(re.findall(r"docnevis/docnevis@(v[\w.]+)", text))
    assert refs == {f"v{__version__}"}
