"""Text people read: plurals, lists, times, costs, and values shown in the terminal."""

from __future__ import annotations

from rich.console import Console

from docnevis.words import ai_use, dollars, duration, joined, plural


def test_plural() -> None:
    assert plural(1, "finding") == "1 finding"
    assert plural(2, "finding") == "2 findings"
    assert plural(0, "doc") == "0 docs"
    assert plural(3, "entry") == "3 entries"
    assert plural(2, "day") == "2 days"
    assert plural(2, "match") == "2 matches"
    assert plural(1200, "file") == "1,200 files"
    assert plural(2, '"no change needed" answer') == '2 "no change needed" answers'


def test_joined() -> None:
    assert joined([]) == ""
    assert joined(["a"]) == "a"
    assert joined(["a", "b"]) == "a and b"
    assert joined(["a", "b", "c"]) == "a, b and c"
    assert joined(["a", "b", "c", "d", "e"], limit=3) == "a, b, c and 2 more"


def test_duration_and_dollars() -> None:
    assert duration(2.4) == "2 s"
    assert duration(178) == "2 min 58 s"
    assert duration(120) == "2 min"
    assert duration(3900) == "1 h 5 min"
    assert dollars(0) == "$0"
    assert dollars(0.0049) == "$0.0049"
    assert dollars(0.6227) == "$0.62"


def test_ai_use_line() -> None:
    # The demo's check: every answer from earlier runs.
    assert ai_use(0, 19, 0, 2) == "No new AI calls (19 answers reused), $0, 2 s."
    assert ai_use(1, 31, 0.0418, 9) == "1 AI call (31 answers reused), $0.04, 9 s."
    line = ai_use(15, 0, 0.6227, 178, retries=2, dropped=1)
    assert line.startswith("15 AI calls (2 calls asked again after an error), $0.62, 2 min 58 s.")
    assert line.endswith("Left out 1 item the AI named that the code does not have.")


def test_terminal_shows_code_spans_and_backslashes_as_they_are() -> None:
    from docnevis import cli

    console = cli._Console(width=200, record=True, color_system=None)
    console.print("Run `docnevis check` now.")
    # A recipe pattern: rich would drop the backslash before a `[` that is not markup.
    pattern = r"^\s*#\[arg\((?:[^)]|x)"
    console.print(cli.esc(pattern))
    console.print(cli.esc("[bold] stays text"))
    text = console.export_text()
    assert "Run docnevis check now." in text
    assert pattern in text
    assert "[bold] stays text" in text
    assert isinstance(console, Console)
