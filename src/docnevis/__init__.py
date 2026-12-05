"""DocNevis: AI-maintained documentation that follows your code."""

from importlib.metadata import PackageNotFoundError, version

# The version is set in one place, pyproject.toml; the release workflow checks that the tag
# matches it.
try:
    __version__ = version("docnevis")
except PackageNotFoundError:  # pragma: no cover - only when run from an uninstalled copy
    __version__ = "0+unknown"
