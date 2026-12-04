"""Text files are written the same way on every system, keeping their line ends."""

from __future__ import annotations

from pathlib import Path

import pytest

from docnevis.textfile import write_text


def test_new_files_get_lf_and_crlf_files_keep_crlf(tmp_path: Path) -> None:
    new = tmp_path / "new.md"
    write_text(new, "# Title\n\ntext\n")
    assert new.read_bytes() == b"# Title\n\ntext\n"  # not \r\n, also on Windows

    windows = tmp_path / "windows.md"
    windows.write_bytes(b"# Title\r\n\r\nold\r\n")
    text = windows.read_text(encoding="utf-8")  # read with \n line ends
    assert text == "# Title\n\nold\n"
    write_text(windows, text.replace("old", "new é"))
    assert windows.read_bytes() == "# Title\r\n\r\nnew é\r\n".encode()


def test_docnevis_file_names_use_slashes_on_every_system() -> None:
    from docnevis.read.readings import READINGS_FILE
    from docnevis.state import STATE_FILE
    from docnevis.workflow import WORKFLOW_FILE
    from docnevis.write.decisions import DECISIONS_FILE
    from docnevis.write.generate import LAYOUT_FILE

    names = [str(p) for p in (READINGS_FILE, STATE_FILE, WORKFLOW_FILE, DECISIONS_FILE)]
    names.append(str(LAYOUT_FILE))
    assert names == [
        ".docnevis/readings.json",
        ".docnevis/state.json",
        ".github/workflows/docs.yml",
        ".docnevis/decisions.json",
        ".docnevis/layout.json",
    ]
    assert (Path("repo") / STATE_FILE).name == "state.json"


def test_a_console_that_cannot_show_a_character_gets_a_question_mark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io
    import sys

    from docnevis import cli

    cp1252 = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", newline="\n")
    monkeypatch.setattr(sys, "stdout", cp1252)
    cli._printable_output()
    print("a → b")
    cp1252.flush()
    assert cp1252.buffer.getvalue() == b"a ? b\n"  # type: ignore[attr-defined]
