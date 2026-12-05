"""Provider plugins: provider types added by modules outside DocNevis."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from docnevis.config import ConfigError, parse_config
from docnevis.llm import plugins
from docnevis.llm.plugins import PluginError
from docnevis.llm.router import Router
from tests.conftest import fake_plugin

CONFIG = {
    "llm": {
        "providers": {"x": {"type": "PLACEHOLDER"}},
        "route": {
            "read": {"provider": "x", "model": "m"},
            "rules": {"provider": "x", "model": "m"},
            "write": {"provider": "x", "model": "m"},
        },
    }
}


def _config(kind: str) -> dict:  # type: ignore[type-arg]
    import copy

    data = copy.deepcopy(CONFIG)
    data["llm"]["providers"]["x"]["type"] = kind
    return data


def test_an_unknown_provider_type_is_refused_with_the_known_ones() -> None:
    with pytest.raises(ConfigError, match=r"unknown provider type 'nope'.*anthropic.*ollama"):
        parse_config(_config("nope"))


def test_a_plugin_type_works_like_a_built_in_one(tmp_path: Path) -> None:
    with fake_plugin(claude_models=True) as kind:
        config = parse_config(_config(kind))
        router = Router(config.llm, tmp_path, use_cache=False)
        assert router.complete("read", "hi").text == "ok"
        assert router.input_budget("read") == 200_000  # it serves Claude models


def test_plugins_named_in_the_environment_are_imported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "my_plugin.py").write_text(
        "from docnevis.llm.plugins import ProviderPlugin, register_provider\n"
        "from tests.conftest import FakeProvider\n"
        "register_provider(ProviderPlugin(type='mine', build=lambda n, c: FakeProvider()))\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv(plugins.PLUGINS_ENV, "my_plugin")
    monkeypatch.setattr(plugins, "_loaded", False)
    try:
        assert plugins.plugin("mine") is not None
        assert "mine" in plugins.plugin_types()
    finally:
        plugins._REGISTRY.pop("mine", None)
        sys.modules.pop("my_plugin", None)


def test_a_plugin_that_cannot_be_imported_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(plugins.PLUGINS_ENV, "no_such_plugin_module")
    monkeypatch.setattr(plugins, "_loaded", False)
    with pytest.raises(PluginError, match="no_such_plugin_module"):
        plugins.load_plugins()
    monkeypatch.setattr(plugins, "_loaded", True)
