"""Provider plugins: provider types that are not built into DocNevis.

A plugin is a Python module that calls `register_provider` when it is imported. DocNevis
imports the modules named in the `DOCNEVIS_PLUGINS` environment variable (separated by commas
or spaces) and the modules installed packages declare under the `docnevis.providers` entry
point group. A plugin's `type` can then be used in `.docnevis.yml` like a built-in one.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from docnevis.llm.base import LLMProvider

PLUGINS_ENV = "DOCNEVIS_PLUGINS"
ENTRY_POINT_GROUP = "docnevis.providers"


@dataclass(frozen=True)
class ProviderPlugin:
    type: str  # the `type:` value in .docnevis.yml
    # Builds the provider from its name and its ProviderConfig.
    build: Callable[[str, Any], LLMProvider]
    # Serves Claude models: requests get Claude's input size, costs use Claude's prices.
    claude_models: bool = False
    # Input tokens are billed at this many times the normal rate (for cost estimates).
    input_factor: float = 1.0
    # (input tokens/s, output tokens/s, seconds per call) for time estimates.
    speed: tuple[float, float, float] | None = None
    # False for a provider tied to one person's account: refused when CI=true.
    allowed_in_ci: bool = True
    # `docnevis doctor`: (ok, note) for a provider config, without a model call.
    check: Callable[[Any], tuple[bool, str]] | None = None
    # Costs are the list-price equivalent of a plan that does not bill per call.
    list_price: bool = False
    # Requests sent at once, unless the provider's config says (`parallel`).
    parallel: int = 1


_REGISTRY: dict[str, ProviderPlugin] = {}
_loaded = False


def register_provider(plugin: ProviderPlugin) -> None:
    _REGISTRY[plugin.type] = plugin


def load_plugins() -> None:
    """Import the plugin modules once: those named in DOCNEVIS_PLUGINS, then installed ones.
    A plugin that fails to import is reported by name, never skipped silently."""
    global _loaded
    if _loaded:
        return
    _loaded = True
    names = os.environ.get(PLUGINS_ENV, "").replace(",", " ").split()
    for name in names:
        try:
            importlib.import_module(name)
        except ImportError as e:
            raise PluginError(
                f"{PLUGINS_ENV} names {name!r}, which cannot be imported: {e}. Install it where "
                f"DocNevis runs, or remove it from {PLUGINS_ENV}."
            ) from e
    for entry in entry_points(group=ENTRY_POINT_GROUP):
        try:
            entry.load()
        except ImportError as e:
            raise PluginError(
                f"provider plugin {entry.name!r} cannot be imported: {e}. Reinstall or update "
                "it, or uninstall it."
            ) from e


def plugin(provider_type: str) -> ProviderPlugin | None:
    load_plugins()
    return _REGISTRY.get(provider_type)


def plugin_types() -> list[str]:
    load_plugins()
    return sorted(_REGISTRY)


class PluginError(Exception):
    pass
