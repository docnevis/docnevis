"""Section headings of documentation files, for Markdown, reStructuredText, AsciiDoc and HTML.

Each heading is returned indented two spaces per level below the top, so a list of them reads
like a table of contents.
"""

from __future__ import annotations

import html
import re

_MD = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_ADOC = re.compile(r"^(={1,6})\s+(.+?)\s*$")
_HTML = re.compile(r"<h([1-6])\b[^>]*>(.*?)</h\1\s*>", re.IGNORECASE | re.DOTALL)
_TAG = re.compile(r"<[^>]+>")
# Characters reStructuredText allows for section adornments.
_RST_ADORNMENT = re.compile(r"""^([=\-`:'"~^_*+#<>.!$%&(),/;?@\[\]\\{|}])\1+\s*$""")


def _entry(level: int, title: str) -> str:
    return f"{'  ' * (level - 1)}{title}"


def _markdown(text: str) -> list[str]:
    found, in_fence = [], False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if not in_fence and (m := _MD.match(line)):
            found.append(_entry(len(m.group(1)), m.group(2)))
    return found


def _asciidoc(text: str) -> list[str]:
    found, block = [], None
    for line in text.splitlines():
        stripped = line.strip()
        # Listing, literal and example blocks: ----, ...., ====, ```
        if stripped in ("----", "....", "```") or (len(stripped) >= 4 and set(stripped) == {"="}):
            block = None if block == stripped else (block or stripped)
            continue
        if block is None and (m := _ADOC.match(line)):
            found.append(_entry(len(m.group(1)), m.group(2)))
    return found


def _rst(text: str) -> list[str]:
    """Titles underlined (and optionally overlined) with punctuation.

    reST has no fixed levels: the first adornment style seen is level 1, the next new one
    level 2, and so on.
    """
    lines = text.splitlines()
    styles: list[tuple[str, bool]] = []
    found: list[str] = []
    i = 0
    while i < len(lines) - 1:
        title, under = lines[i], lines[i + 1]
        m = _RST_ADORNMENT.match(under)
        # An overline must repeat the underline exactly; overlined titles may be inset.
        over = i > 0 and lines[i - 1].strip() != "" and lines[i - 1].rstrip() == under.rstrip()
        is_title = (
            m is not None
            and title.strip()
            and (over or not title[:1].isspace())
            and not _RST_ADORNMENT.match(title)
            and len(under.rstrip()) >= len(title.rstrip())
        )
        if is_title and m is not None:
            style = (m.group(1), over)
            if style not in styles:
                styles.append(style)
            found.append(_entry(styles.index(style) + 1, title.strip()))
            i += 2
            continue
        i += 1
    return found


def _html(text: str) -> list[str]:
    found = []
    for m in _HTML.finditer(text):
        title = " ".join(html.unescape(_TAG.sub("", m.group(2))).split())
        if title:
            found.append(_entry(int(m.group(1)), title))
    return found


def headings(text: str, suffix: str) -> list[str]:
    suffix = suffix.lower()
    if suffix == ".rst":
        return _rst(text)
    if suffix in (".adoc", ".asciidoc", ".asc"):
        return _asciidoc(text)
    if suffix in (".html", ".htm", ".xhtml"):
        return _html(text)
    return _markdown(text)
