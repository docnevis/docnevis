"""The version is set once, and every release has its changelog section."""

import tomllib
from pathlib import Path

import yaml

from docnevis import __version__

ROOT = Path(__file__).resolve().parent.parent


def _project_version() -> str:
    return str(tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"])


def test_version_comes_from_pyproject() -> None:
    assert __version__ == _project_version()


def test_changelog_has_a_section_for_the_version() -> None:
    lines = (ROOT / "CHANGELOG.md").read_text().splitlines()
    assert f"## {_project_version()}" in lines


def test_release_workflow_publishes_with_trusted_publishing() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
    pypi = workflow["jobs"]["pypi"]
    # PyPI's trusted publisher names this environment; the job needs nothing else to upload.
    assert pypi["environment"]["name"] == "pypi"
    assert pypi["permissions"] == {"id-token": "write"}
    assert workflow["permissions"] == {"contents": "read"}
