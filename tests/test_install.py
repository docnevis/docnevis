"""scripts/install.sh, against a local folder standing in for a GitHub release."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("curl") is None,
    reason="install.sh is for Linux and macOS",
)


def _target() -> str:
    arch = "aarch64" if platform.machine().lower() in ("arm64", "aarch64") else "x86_64"
    return f"{arch}-{'apple-darwin' if sys.platform == 'darwin' else 'unknown-linux-gnu'}"


def _release(tmp_path: Path, checksum: str | None = None) -> Path:
    release = tmp_path / "release"
    release.mkdir()
    name = f"docnevis-{_target()}"
    program = release / name
    # A stand-in for the real program: it answers --version and `self remove`.
    program.write_text('#!/bin/sh\n[ "$1" = --version ] && echo "docnevis 9.9.9"\nexit 0\n')
    digest = checksum or hashlib.sha256(program.read_bytes()).hexdigest()
    (release / "SHA256SUMS").write_text(f"{digest}  {name}\n{'0' * 64}  docnevis-other\n")
    return release


def _install(release: Path, into: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ | {
        "DOCNEVIS_DOWNLOAD_URL": release.as_uri(),
        "DOCNEVIS_INSTALL_DIR": str(into),
    }
    return subprocess.run(
        ["sh", str(ROOT / "scripts" / "install.sh")], env=env, capture_output=True, text=True
    )


def test_installs_the_program_for_this_system(tmp_path: Path) -> None:
    into = tmp_path / "bin"
    done = _install(_release(tmp_path), into)
    assert done.returncode == 0, done.stderr
    assert "Installed docnevis 9.9.9" in done.stdout and "Add " in done.stdout  # not on PATH
    assert os.access(into / "docnevis", os.X_OK)
    # Again: an update over the installed program.
    again = _install(tmp_path / "release", into)
    assert again.returncode == 0, again.stderr


def test_refuses_a_program_that_does_not_match_its_checksum(tmp_path: Path) -> None:
    into = tmp_path / "bin"
    done = _install(_release(tmp_path, checksum="f" * 64), into)
    assert done.returncode != 0 and "does not match its published checksum" in done.stderr
    assert not (into / "docnevis").exists()
