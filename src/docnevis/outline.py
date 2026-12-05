"""The heading structure of a doc: headings, where a section ends, per-item sections."""

from __future__ import annotations

import re

from docnevis.docformat import Format, Heading, code_spans, heading_lines
from docnevis.read.evidence import has_whole_name
from docnevis.read.facts import Fact, normalize_name

# Words a heading may add to an item's name ("The `search` command", "--level option").
_GENERIC = re.compile(
    r"\b(?:the|a|an|command|commands|subcommand|option|options|flag|flags|argument|route|"
    r"endpoint|target|setting|variable|type|class|function|method|resource)\b",
    re.IGNORECASE,
)
# What may follow the name in a heading that is about it: "search: find records".
_AFTER_NAME = re.compile(r"^\s*(?::|\(|-\s|\u2013|\u2014)")


def is_item_heading(name: str, heading: str) -> bool:
    """Whether a heading is the item's own: the name itself (in code formatting or not, with
    generic words such as "command" around it), or the name followed by ":", "(" or a dash.
    "Count groupings" is not the `count` command's heading, nor "Levels and matching" the
    `levels` command's."""
    key = normalize_name(name)
    if not key:
        return False
    if any(normalize_name(span) == key for span in code_spans(heading)):
        return True
    text = heading.replace("`", "").replace("*", "").strip()
    if normalize_name(_GENERIC.sub(" ", text)) == key:
        return True
    bare = name.strip(" `")
    if text.lower().startswith(bare.lower()):
        return bool(_AFTER_NAME.match(text[len(bare) :]))
    return False


def headings(lines: list[str], fmt: Format = "md") -> list[Heading]:
    """The headings of a doc with their lines (an underlined reST title spans two or three)."""
    return heading_lines(lines, fmt)


def section_end(lines: list[str], heading: Heading, all_headings: list[Heading]) -> int:
    """Last line (1-based) of the section that starts at `heading`."""
    later = [h for h in all_headings if h.line > heading.line and h.level <= heading.level]
    end = later[0].start - 1 if later else len(lines)
    while end > heading.end and not lines[end - 1].strip():
        end -= 1
    return end


def siblings(lines: list[str], known: list[Fact], fmt: Format = "md") -> list[Heading]:
    """Headings that each name one known fact of a kind, at the level where most do."""
    named = [h for h in headings(lines, fmt) if any(is_item_heading(f.name, h.text) for f in known)]
    by_level: dict[int, list[Heading]] = {}
    for h in named:
        by_level.setdefault(h.level, []).append(h)
    best = max(by_level.values(), key=len, default=[])
    return best if len(best) >= 2 else []


def without_section(
    lines: list[str], known: list[Fact], fmt: Format = "md"
) -> tuple[list[Fact], list[Heading]]:
    """Facts that lack their own section in a doc where most facts of the kind have one."""
    sibs = siblings(lines, known, fmt)
    if not known or 2 * len(sibs) < len(known):
        return [], sibs
    covered = [f for f in known if any(is_item_heading(f.name, h.text) for h in sibs)]
    missing = [f for f in known if f not in covered]
    return [f for f in missing if not _in_parent_section(lines, f, fmt)], sibs


def _in_parent_section(lines: list[str], fact: Fact, fmt: Format) -> bool:
    """For an item under a parent (`recipes learn`, scoped by a field): whether the parent has
    its own section that names the item (`## recipes`, with a row for `learn`). Then the
    parent's section is where it is documented; it needs no section of its own."""
    if not (fact.prefixed and fact.package):
        return False
    heads = headings(lines, fmt)
    for h in heads:
        if is_item_heading(fact.package, h.text):
            body = "\n".join(lines[h.line : section_end(lines, h, heads)])
            if has_whole_name(fact.bare, body):
                return True
    return False
