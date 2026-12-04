from __future__ import annotations

from docnevis.headings import headings


def test_markdown_skips_code_fences() -> None:
    text = "# Title\n\n## Part\n\n```\n# not a heading\n```\n~~~\n## nor this\n~~~\n### Deep ##\n"
    assert headings(text, ".md") == ["Title", "  Part", "    Deep"]


def test_rst_levels_follow_first_use() -> None:
    text = """\
=========
 Project
=========

Install
=======

From source
-----------

Usage
=====

    Indented
    --------

Not a title because the underline is short
---
"""
    assert headings(text, ".rst") == ["Project", "  Install", "    From source", "  Usage"]


def test_asciidoc() -> None:
    text = "= Guide\n\n== Setup\n\n----\n== inside a listing\n----\n\n=== Options\n====\nx\n====\n"
    assert headings(text, ".adoc") == ["Guide", "  Setup", "    Options"]


def test_html() -> None:
    text = '<h1 class="t">Federation <em>API</em></h1><p>x</p><H2>Routes &amp; auth</H2>'
    assert headings(text, ".html") == ["Federation API", "  Routes & auth"]


def test_unknown_format_falls_back_to_markdown() -> None:
    assert headings("# A\nplain", ".txt") == ["A"]
