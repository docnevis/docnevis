"""Values as users write them (`formats` on a fact type)."""

from __future__ import annotations

import pytest

from docnevis.config import FactType
from docnevis.read.facts import Fact, FactSet
from docnevis.read.valueformat import apply_formats, format_value


@pytest.mark.parametrize(
    ("value", "how", "result"),
    [
        ("Search", "kebab", "search"),
        ("ShowStats", "kebab", "show-stats"),
        ("OutputFormat::Text", "kebab", "text"),
        ("GroupBy::Level", "lower", "level"),
        ("warn", "upper", "WARN"),
        # Not a single identifier: as it is.
        ("100", "kebab", "100"),
        ("127.0.0.1", "kebab", "127.0.0.1"),
        ("--level", "kebab", "--level"),
        ("Standard input", "kebab", "Standard input"),
        ("n/a", "kebab", "n/a"),
    ],
)
def test_format_value(value: str, how: str, result: str) -> None:
    assert format_value(value, how) == result


def test_formats_apply_to_names_and_fields_and_keep_identity() -> None:
    # Seen live (Rust sample): clap's `Search` is typed `search`, the default
    # `OutputFormat::Text` is `text`.
    kind = FactType(
        describe="flags",
        fields=["default", "description"],
        look_in=["src/*.rs"],
        formats={"name": "kebab", "default": "kebab"},
    )
    facts = FactSet()
    facts.add(Fact("flag", "ShowStats", {"name": "ShowStats", "default": "OutputFormat::Text"}))
    facts.add(Fact("flag", "Limit", {"name": "Limit", "default": "100", "description": "Most"}))
    key = next(iter(facts.facts))
    assert apply_formats(facts, {"flag": kind}) == 3  # two names, one default
    show = facts.facts[key]
    assert (show.name, show.fields["name"], show.fields["default"]) == (
        "show-stats",
        "show-stats",
        "text",
    )
    assert show.key == key  # the same item, so its stored values stay its own
    limit = next(f for f in facts.facts.values() if f.name == "limit")
    assert limit.fields == {"name": "limit", "default": "100", "description": "Most"}


def test_formats_must_name_fields() -> None:
    with pytest.raises(ValueError, match="formats names colour"):
        FactType(describe="d", fields=["default"], look_in=["*.rs"], formats={"colour": "kebab"})
