"""Format versions of DocNevis's own files: older ones are upgraded, newer ones and broken ones
stop the run with a clear message and are never overwritten."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from docnevis.config import ConfigError, parse_config
from docnevis.formats import FormatError, read_json, upgrade
from docnevis.read import readings as readings_mod
from docnevis.read.facts import FactSet
from docnevis.read.readings import READINGS_FILE, Readings
from docnevis.read.recipes import RECIPES_FILE, RecipeBook
from docnevis.state import STATE_FILE, SyncState
from docnevis.write.decisions import DECISIONS_FILE, Decisions


def test_an_older_format_is_upgraded_step_by_step() -> None:
    def one_to_two(data: dict[str, Any]) -> dict[str, Any]:
        rest = {k: v for k, v in data.items() if k != "entries"}
        return {**rest, "items": data["entries"]}

    def two_to_three(data: dict[str, Any]) -> dict[str, Any]:
        return {**data, "items": [{"name": n} for n in data["items"]]}

    data = upgrade(
        {"version": 1, "entries": ["a"]},
        path="x.json",
        current=3,
        migrations={1: one_to_two, 2: two_to_three},
    )
    assert data == {"version": 3, "items": [{"name": "a"}]}
    # A file without a version is format 1.
    assert upgrade({"entries": ["b"]}, path="x", current=2, migrations={1: one_to_two}) == {
        "version": 2,
        "items": ["b"],
    }


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"version": 7}, r"written by a newer DocNevis \(format 7"),
        ({"version": "2"}, "unknown format version"),
        ({"version": 0}, "unknown format version"),
        (["not", "a", "mapping"], "not a DocNevis file"),
    ],
)
def test_files_this_version_cannot_read_safely(data: Any, message: str) -> None:
    with pytest.raises(FormatError, match=message):
        upgrade(data, path="x.json", current=1, migrations={})


def test_a_broken_file_says_why_and_what_deleting_it_means(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text('{\n<<<<<<< HEAD\n "a": 1\n=======\n "a": 2\n>>>>>>> branch\n}\n')
    with pytest.raises(FormatError) as raised:
        read_json(path, current=1, if_deleted="the next run checks everything")
    assert "merge conflict markers" in str(raised.value)
    assert "delete it: the next run checks everything" in str(raised.value)


def _newer(path: Path, data: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({**data, "version": 99})
    path.write_text(text)
    return text


def test_every_file_from_a_newer_docnevis_stops_the_run_and_stays(tmp_path: Path) -> None:
    for path, data, load in [
        (STATE_FILE, {"sources": {}}, SyncState.load),
        (DECISIONS_FILE, {"decisions": []}, Decisions.load),
        (READINGS_FILE, {"files": []}, Readings.load),
    ]:
        text = _newer(tmp_path / path, data)
        with pytest.raises(FormatError, match="newer DocNevis"):
            load(tmp_path)
        assert (tmp_path / path).read_text() == text  # never overwritten
    recipes = tmp_path / RECIPES_FILE
    recipes.write_text("version: 99\nrecipes: []\n")
    with pytest.raises(FormatError, match="newer DocNevis"):
        RecipeBook.load(tmp_path)
    facts = tmp_path / "facts.json"
    facts.write_text(json.dumps({"version": 99, "facts": []}))
    with pytest.raises(FormatError, match="newer DocNevis"):
        FactSet.load(facts)
    with pytest.raises(ConfigError, match="newer DocNevis"):
        parse_config({"version": 2})


def test_broken_files_are_not_dropped_silently(tmp_path: Path) -> None:
    for path in (STATE_FILE, DECISIONS_FILE, READINGS_FILE):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text("{ broken")
    with pytest.raises(FormatError, match="no sync point"):
        SyncState.load(tmp_path)
    with pytest.raises(FormatError, match="decisions are then lost"):
        Decisions.load(tmp_path)
    with pytest.raises(FormatError, match="reads the code and docs again"):
        Readings.load(tmp_path)
    (tmp_path / RECIPES_FILE).write_text("recipes: [unclosed\n")
    with pytest.raises(FormatError, match="re-learn them"):
        RecipeBook.load(tmp_path)


def test_readings_in_an_older_format_are_upgraded_and_written_anew(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def add_note(data: dict[str, Any]) -> dict[str, Any]:
        return {**data, "written": {"ai:note": "x"}}

    current = readings_mod.READINGS_VERSION
    monkeypatch.setattr(readings_mod, "READINGS_VERSION", current + 1)
    monkeypatch.setattr(readings_mod, "MIGRATIONS", {**readings_mod.MIGRATIONS, current: add_note})
    path = tmp_path / READINGS_FILE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"version": 1, "files": [], "values": []}))
    loaded = Readings.load(tmp_path)
    assert loaded.written == {"ai:note": "x"}  # every step ran, the real ones and this one
    # Worth writing even though nothing else changed: the file moves to the current format.
    assert loaded.changed and json.loads(loaded.to_json())["version"] == current + 1
    assert any("is now in format" in note for note in loaded.summary())


FORMAT_1 = {
    "version": 1,
    "read_with": "m",
    "files": [
        {
            "file": "api/widget.go",
            "type": "crd",
            "key": "k1",
            "facts": [
                {
                    "name": "Widget",
                    "fields": {"name": "Widget", "group": "apps"},
                    "evidence": [{"file": "api/widget.go", "line": 3, "quote": "type Widget"}],
                }
            ],
        },
        {
            "file": "api/widget.go",
            "type": "crd#fields",
            "key": "k2",
            "facts": [{"name": "Widget", "fields": {"group": "apps"}}],
        },
    ],
    "values": [{"type": "crd", "name": "Widget", "window": "w", "fields": {"group": "apps"}}],
    "docs": [
        {
            "doc": "docs/c.md",
            "type": "crd",
            "key": "k3",
            "mentions": [
                {"line": 5, "name": "Gadget", "quote": "Widget and Gadget"},
                {"line": 5, "name": "Widget", "quote": "Widget and Gadget"},
            ],
        }
    ],
}


def test_readings_format_1_is_upgraded_to_the_compact_format() -> None:
    loaded = Readings.from_json(json.dumps(FORMAT_1, indent=1))
    # In use, nothing changed: the same facts, fill answers, values and doc mentions.
    (fact,) = loaded.files[("api/widget.go", "crd")][1]
    assert fact == FORMAT_1["files"][0]["facts"][0]
    assert loaded.files[("api/widget.go", "crd#fields")][1] == FORMAT_1["files"][1]["facts"]
    assert loaded.docs[("docs/c.md", "crd")][1] == FORMAT_1["docs"][0]["mentions"]
    text = loaded.to_json()
    # One line per fact and per quoted doc line; the quote is kept once, not per name.
    assert '{"name": "Widget", "fields": {"group": "apps"}, "evidence": [{"line": 3' in text
    assert text.count("Widget and Gadget") == 1
    assert '"names": ["Gadget", "Widget"]' in text
    again = Readings.from_json(text)
    assert again.files == loaded.files and again.docs == loaded.docs
    assert again.to_json() == text


def test_a_newer_file_stops_a_run_with_a_message_not_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from docnevis import cli
    from docnevis.config import dump_config
    from tests.test_run import CONFIG

    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    (repo / ".docnevis.yml").write_text(dump_config(CONFIG))
    text = _newer(repo / READINGS_FILE, {"files": []})
    result = CliRunner().invoke(cli.app, ["run", str(repo)])
    # A clear message and exit code 1, not a traceback.
    assert result.exit_code == 1 and not isinstance(result.exception, FormatError)
    # The console wraps lines (a long Windows temp path moves the breaks): compare the words.
    assert "newer DocNevis" in " ".join(result.output.split())
    assert (repo / READINGS_FILE).read_text() == text
