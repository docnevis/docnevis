"""How users write an item's values when the code spells them differently.

clap turns the enum variant `Search` into the subcommand `search`, and a default written
`OutputFormat::Text` is the value `text` on the command line. A fact type's `formats` say so
(`{name: kebab, default: kebab}`); they apply after reading, whatever read the item (a recipe
or the AI), so the docs show what users type and re-learning a recipe changes nothing.
"""

from __future__ import annotations

import re

from docnevis.config import FactType
from docnevis.read.facts import FactSet
from docnevis.read.recipes import kebab

# A Rust or C++ path in front of the identifier: `OutputFormat::Text`, `GroupBy::Level`.
_PATH = re.compile(r"^(?:[A-Za-z_]\w*::)+(?=[A-Za-z_]\w*$)")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def format_value(value: str, how: str) -> str:
    """The value as users write it. `oneline` joins a value's lines with spaces (a docstring
    or help text wrapped in the source); the others change only a single identifier (with an
    optional `Type::` path): `100`, `127.0.0.1`, `--level` and `Standard input` stay as they are."""
    if how == "oneline":
        return " ".join(line.strip() for line in value.splitlines() if line.strip())
    bare = _PATH.sub("", value.strip())
    if not _IDENTIFIER.fullmatch(bare):
        return value
    if how == "kebab":
        return kebab(bare)
    return bare.lower() if how == "lower" else bare.upper()


def apply_formats(facts: FactSet, fact_types: dict[str, FactType]) -> int:
    """Write names and field values as the fact types' `formats` say. Items keep their
    identity (`Search` and `search` are one item), so stored values stay theirs. Returns how
    many values changed."""
    changed = 0
    for fact in facts.facts.values():
        formats = fact_types[fact.type].formats if fact.type in fact_types else {}
        for field, how in formats.items():
            if field == "name":
                new = format_value(fact.name, how)
                if new != fact.name:
                    fact.name = new
                    fact.fields["name"] = new
                    changed += 1
            elif fact.fields.get(field):
                new = format_value(fact.fields[field], how)
                if new != fact.fields[field]:
                    fact.fields[field] = new
                    changed += 1
    return changed
