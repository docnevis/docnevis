"""`--refresh`: ask the AI again for chosen things, ignoring what was stored.

DocNevis keeps AI answers so runs stay identical (`.docnevis/readings.json`, card and
AGENTS.md fingerprints, the answer cache). That also keeps a wrong answer until the code it
came from changes. `--refresh TARGET` asks again, from scratch and past the cache, for:

- an item name (`kv_rename`, `--search`): its field values;
- a code file or glob (`src/cli.js`, `src/**`): everything read from it, and its module's card;
- a doc (`docs/api.md`): its reading (the mentions of facts in it);
- a module or card (`src`, `src/`, `ai-docs/cards/src.md`): that card;
- `AGENTS.md`: its overview and commands.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from docnevis.read.facts import normalize_name
from docnevis.repo import glob_match

if TYPE_CHECKING:
    from docnevis.aidocs.modules import Module

AGENTS_FILE = "AGENTS.md"


@dataclass
class Refresh:
    targets: list[str] = field(default_factory=list)
    matched: set[str] = field(default_factory=set)

    def __bool__(self) -> bool:
        return bool(self.targets)

    def _hit(self, target: str) -> bool:
        self.matched.add(target)
        return True

    def file(self, path: str) -> bool:
        """Whether a code file is to be read again."""
        for t in self.targets:
            folder = t.rstrip("/") + "/"
            if t == path or glob_match(t, path) or path.startswith(folder):
                return self._hit(t)
        return False

    def item(self, name: str) -> bool:
        """Whether an item's field values are to be asked for again."""
        key = normalize_name(name)
        return any(normalize_name(t) == key and self._hit(t) for t in self.targets)

    def agents(self) -> bool:
        return any(t in (AGENTS_FILE, "agents") and self._hit(t) for t in self.targets)

    def card(self, module: Module, path: str) -> bool:
        """Whether a module's card is to be written again (named, or one of its files is)."""
        names = {path, module.slug, module.title, module.title.rstrip("/")}
        if any(t in names and self._hit(t) for t in self.targets):
            return True
        return any(self.file(f) for f in module.files)

    def unmatched(self) -> list[str]:
        return [t for t in self.targets if t not in self.matched]
