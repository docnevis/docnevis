"""Writing text files the same way on every system."""

from __future__ import annotations

from pathlib import Path


def write_text(path: Path, text: str) -> None:
    """Write `text` (with `\\n` line ends, as files are read) as UTF-8, keeping the line ends
    the file already has: `\\r\\n` where it uses them, else `\\n`. Python's own default writes
    `\\r\\n` on Windows, which would show every line of a doc as changed."""
    newline = "\n"
    try:
        if b"\r\n" in path.read_bytes():
            newline = "\r\n"
    except OSError:
        pass  # a new file
    path.write_text(text, encoding="utf-8", newline=newline)
