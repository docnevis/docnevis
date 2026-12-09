"""Every error message says what to do next."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

from docnevis import cli
from docnevis.config import ConfigError, load_config
from docnevis.llm.plugins import PluginError


def test_unexpected_errors_are_a_message_not_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(**kwargs: object) -> None:
        raise KeyError("x")

    monkeypatch.setattr(cli, "app", broken)
    monkeypatch.delenv("DOCNEVIS_DEBUG", raising=False)
    with pytest.raises(SystemExit) as stop:
        cli.entry()
    assert stop.value.code == 1
    text = capsys.readouterr().err
    assert "This is a bug" in text and "DOCNEVIS_DEBUG=1" in text and "Traceback" not in text
    monkeypatch.setenv("DOCNEVIS_DEBUG", "1")
    with pytest.raises(KeyError):
        cli.entry()


def test_known_errors_keep_their_own_words() -> None:
    assert cli.unexpected(PluginError("X. Install it.")) == "X. Install it."
    assert "Check that you may read and write there" in cli.unexpected(PermissionError("p"))


def test_ctrl_c_says_the_answers_are_kept(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupted(**kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "app", interrupted)
    with pytest.raises(SystemExit) as stop:
        cli.entry()
    assert stop.value.code == 130 and "running again reuses them" in capsys.readouterr().err


def _config(tmp_path: Path, data: object) -> str:
    path = tmp_path / ".docnevis.yml"
    path.write_text(yaml.safe_dump(data) if not isinstance(data, str) else data)
    with pytest.raises(ConfigError) as e:
        load_config(path)
    return str(e.value)


def test_config_problems_say_what_to_do(tmp_path: Path) -> None:
    llm = {
        "providers": {"claude": {"type": "anthropic"}},
        "route": {"read": {"provider": "clude", "model": "m"}},
    }
    text = _config(tmp_path, {"llm": llm})
    assert "unknown provider 'clude' (llm.providers has: claude)" in text and "Fix these" in text
    text = _config(tmp_path, {"llm": {"providers": {}, "route": {}}, "colour": 1})
    assert "colour: not a known setting (a typo?)" in text
    assert "Fix the line it names" in _config(tmp_path, "llm:\n  route: [\n")
    assert "docnevis init --force" in _config(tmp_path, "- a list\n")


def test_entry_point_is_the_guarded_one() -> None:
    import tomllib

    root = Path(__file__).resolve().parents[1]
    scripts = tomllib.loads((root / "pyproject.toml").read_text())["project"]["scripts"]
    assert scripts["docnevis"] == "docnevis.cli:entry"
    assert "entry()" in (root / "src" / "docnevis" / "__main__.py").read_text()
    assert sys.version_info >= (3, 12)
