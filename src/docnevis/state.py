"""The sync state: which code commit the docs were last brought up to date with.

It lives in the docs repository (`.docnevis/state.json`) and changes only together with the
docs themselves: written by `docnevis run --mode write`, or included in the docs PR so it
moves forward only when that PR is merged.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from docnevis.config import STATE_DIR
from docnevis.formats import read_json
from docnevis.read.facts import FactSet
from docnevis.repo import remote_url
from docnevis.textfile import write_text

# A path inside the repository: written with / on every system.
STATE_FILE = PurePosixPath(STATE_DIR) / "state.json"
STATE_VERSION = 1


def code_repo_id(root: Path) -> str:
    """A stable name for a code repository: its origin URL as host/owner/name, or the folder
    name when there is no remote. Several code repos can feed one docs repo."""
    url = remote_url(root)
    if url is None:
        return root.resolve().name
    url = re.sub(r"^(?:https?://|ssh://)?(?:[^@/]+@)?", "", url)
    url = url.replace(":", "/", 1) if ":" in url.split("/", 1)[0] else url
    return url.removesuffix(".git").rstrip("/")


def facts_digest(facts: FactSet) -> str:
    """A hash of the facts' content, not of when or at which commit they were read (the
    commit is recorded next to it), so it changes only when the facts do."""
    data = json.loads(facts.to_json())
    data.pop("generated_at", None)
    data.pop("commit", None)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


@dataclass
class SourceState:
    commit: str
    facts_sha256: str
    synced_at: str


@dataclass
class SyncState:
    sources: dict[str, SourceState] = field(default_factory=dict)

    @classmethod
    def load(cls, docs_root: Path) -> SyncState:
        data = read_json(
            docs_root / STATE_FILE,
            current=STATE_VERSION,
            if_deleted="the next run then has no sync point and checks everything",
        )
        if data is None:
            return cls()
        return cls({k: SourceState(**v) for k, v in data.get("sources", {}).items()})

    def last_commit(self, repo_id: str) -> str | None:
        source = self.sources.get(repo_id)
        return source.commit if source else None

    def record(self, repo_id: str, commit: str, facts: FactSet) -> None:
        self.sources[repo_id] = SourceState(
            commit=commit,
            facts_sha256=facts_digest(facts),
            synced_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )

    def to_json(self) -> str:
        data = {
            "version": STATE_VERSION,
            "sources": {
                k: {"commit": v.commit, "facts_sha256": v.facts_sha256, "synced_at": v.synced_at}
                for k, v in sorted(self.sources.items())
            },
        }
        return json.dumps(data, indent=2) + "\n"

    def save(self, docs_root: Path) -> Path:
        path = docs_root / STATE_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text(path, self.to_json())
        return path
