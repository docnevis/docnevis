"""Folders only this machine uses (the AI answer cache): git ignores them by themselves.

DocNevis writes a `.gitignore` holding `*` into such a folder when it creates it, like
pytest's cache, so `git add .docnevis/` never commits it, in any repository and with no setup.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from docnevis.config import STATE_DIR

# DocNevis's local folder: saved AI answers, batch records, facts `read` saved to look at.
LOCAL_DIR = PurePosixPath(STATE_DIR) / "cache"
GITIGNORE = "# DocNevis's local files (saved AI answers): not for git.\n*\n"


def mark_local(directory: Path) -> None:
    """Create `directory` if needed, with a `.gitignore` that makes git ignore all of it."""
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / ".gitignore"
    if not marker.exists():
        marker.write_text(GITIGNORE, encoding="utf-8", newline="\n")
