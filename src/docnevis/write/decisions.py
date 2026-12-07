"""Remembered "no change needed" decisions, so a reviewed part of a doc is not flagged again.

A decision is tied to the exact text of the flagged block: when someone edits that block, the
decision no longer applies and the block is checked again. Decisions live in the docs repo
(`.docnevis/decisions.json`) and reach it through the docs PR, so a person approves them by
merging.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from docnevis.config import STATE_DIR
from docnevis.docformat import doc_format
from docnevis.formats import read_json
from docnevis.impact import Finding, split_blocks
from docnevis.read.facts import FactSet, normalize_name
from docnevis.textfile import write_text

# A path inside the repository: written with / on every system.
DECISIONS_FILE = PurePosixPath(STATE_DIR) / "decisions.json"
DECISIONS_VERSION = 1
# Findings about facts rather than about a block of doc text.
PER_NAME_KINDS = ("undocumented", "missing_section")
# Findings whose names are items of the code (an "unknown" one names what the code lacks).
ITEM_KINDS = ("incomplete", "changed", *PER_NAME_KINDS)


def block_digest(lines: list[str], first: int, last: int) -> str:
    text = "\n".join(line.strip() for line in lines[first - 1 : last])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class Decision:
    doc: str
    kind: str
    fact_type: str
    names: tuple[str, ...]
    block: str  # digest of the block's text
    reason: str
    by: str = ""
    date: str = ""
    # An answer that a person must decide: the finding stays open (it is not accepted), and
    # the AI is not asked again while the text is unchanged. Written only when true.
    open: bool = False

    def matches(self, finding: Finding, digest: str) -> bool:
        """The same reviewed text, and the same names left out (or the same outdated ones).
        A list left out on purpose stays so whichever kind reads it: the JS errors list that
        leaves out the base class `TaskflowError`, as an `error_class` and a `public_export`."""
        return (
            self.doc == finding.doc
            and self.kind == finding.kind
            and (self.fact_type == finding.fact_type or self.kind == "incomplete")
            and self.block == digest
            and set(self.names) == {normalize_name(n) for n in finding.names}
        )


@dataclass
class Decisions:
    items: list[Decision] = field(default_factory=list)

    @classmethod
    def load(cls, docs_root: Path) -> Decisions:
        data = read_json(
            docs_root / DECISIONS_FILE,
            current=DECISIONS_VERSION,
            if_deleted=(
                'the reviewed "no change needed" decisions are then lost, and their findings '
                "come back for a person"
            ),
        )
        if data is None:
            return cls()
        return cls(
            [Decision(**{**d, "names": tuple(d["names"])}) for d in data.get("decisions", [])]
        )

    def add(
        self, finding: Finding, lines: list[str], reason: str, by: str, *, open: bool = False
    ) -> None:
        assert finding.doc is not None
        decision = Decision(
            doc=finding.doc,
            kind=finding.kind,
            fact_type=finding.fact_type,
            names=tuple(sorted(normalize_name(n) for n in finding.names)),
            block=block_digest(lines, finding.first, finding.last),
            reason=reason,
            by=by,
            date=datetime.now(UTC).date().isoformat(),
            open=open,
        )
        # One block leaves out one set of items: a newer "incomplete" decision for the same
        # text replaces the older one (written before an item was added to the code).
        self.items = [
            d for d in self.items if not _same(d, decision) and not _one_list(d, decision)
        ] + [decision]

    def add_for_name(self, kind: str, fact_type: str, name: str, reason: str, by: str) -> None:
        """Accept a finding about one fact (for example: it needs no section of its own)."""
        decision = Decision(
            doc="",
            kind=kind,
            fact_type=fact_type,
            names=(normalize_name(name),),
            block="",
            reason=reason,
            by=by,
            date=datetime.now(UTC).date().isoformat(),
        )
        self.items = [d for d in self.items if not _same(d, decision)] + [decision]

    def accepted_name(self, kind: str, fact_type: str, name: str) -> Decision | None:
        key = normalize_name(name)
        return next(
            (
                d
                for d in self.items
                if d.kind == kind and d.fact_type == fact_type and d.names == (key,)
            ),
            None,
        )

    def follow(
        self, doc: str, before: str, after: str, *, other_than: set[str] | None = None
    ) -> None:
        """Keep decisions on blocks that DocNevis itself edited without changing their
        meaning (a moved path written at its new place): the same lines, new text. Only for
        edits that keep every line where it was. With `other_than`, only decisions about
        other kinds follow: an AI fix that adds `logfmt` to a sentence about output formats
        does not touch why the same sentence leaves out the `levels` command."""
        old_lines, new_lines = before.splitlines(), after.splitlines()
        if len(old_lines) != len(new_lines):
            return
        spans = [(b.first, b.last) for b in split_blocks(old_lines, doc_format(doc))]
        spans += [(n, n) for n in range(1, len(old_lines) + 1)]
        moved: dict[str, str] = {}
        for first, last in spans:
            was = block_digest(old_lines, first, last)
            now = block_digest(new_lines, first, last)
            if was != now:
                moved.setdefault(was, now)
        self.items = [
            replace(d, block=moved[d.block])
            if d.doc == doc
            and d.block in moved
            and (other_than is None or d.fact_type not in other_than)
            else d
            for d in self.items
        ]

    def prune(self, texts: dict[str, str], docs: set[str], facts: FactSet) -> list[Decision]:
        """Drop decisions that can never apply again, and return them: the reviewed text is
        gone from its doc (edited, moved into a bigger block, or the doc deleted), or the item
        a per-item decision is about no longer exists. Docs this run did not look at keep
        theirs."""
        live: dict[str, set[str]] = {}
        for doc, text in texts.items():
            lines = text.splitlines()
            blocks = split_blocks(lines, doc_format(doc))
            digests = {block_digest(lines, b.first, b.last) for b in blocks}
            digests |= {block_digest(lines, n, n) for n in range(1, len(lines) + 1)}
            live[doc] = digests
        names = {(f.type, normalize_name(f.name)) for f in facts.facts.values()}

        def alive(d: Decision) -> bool:
            if (not d.block or d.kind in ITEM_KINDS) and not all(
                (d.fact_type, n) in names for n in d.names
            ):
                return False  # about an item that no longer exists: never named again
            if not d.block:
                return True
            return d.block in live[d.doc] if d.doc in live else d.doc in docs

        survivors = [d for d in self.items if alive(d)]
        # The same block left out fewer items before one was added to the code: of two
        # "incomplete" decisions for one text, the one naming a subset of the other's can
        # never match again.
        kept = [
            d
            for d in survivors
            if not any(_one_list(d, o) and set(d.names) < set(o.names) for o in survivors)
        ]
        dropped = [d for d in self.items if d not in kept]
        self.items = kept
        return dropped

    def to_json(self) -> str:
        items = sorted(self.items, key=lambda d: (d.doc, d.fact_type, d.names))
        return (
            json.dumps(
                {"version": DECISIONS_VERSION, "decisions": [_dumped(d) for d in items]},
                indent=2,
            )
            + "\n"
        )

    def save(self, docs_root: Path) -> Path:
        path = docs_root / DECISIONS_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text(path, self.to_json())
        return path


def _dumped(d: Decision) -> dict[str, object]:
    data = asdict(d)
    if not d.open:
        del data["open"]  # files written before open answers existed stay as they were
    return data


def _one_list(a: Decision, b: Decision) -> bool:
    """Two "incomplete" decisions about the same block text."""
    return a.kind == b.kind == "incomplete" and (a.doc, a.fact_type, a.block) == (
        b.doc,
        b.fact_type,
        b.block,
    )


def _same(a: Decision, b: Decision) -> bool:
    return (a.doc, a.kind, a.fact_type, a.names, a.block) == (
        b.doc,
        b.kind,
        b.fact_type,
        b.names,
        b.block,
    )


def apply_decisions(
    findings: list[Finding], decisions: Decisions, doc_lines: dict[str, list[str]]
) -> list[Finding]:
    """Mark findings that a merged decision already accepted. They stay in the report but no
    longer fail a check."""
    result: list[Finding] = []
    for finding in findings:
        if finding.kind in PER_NAME_KINDS:
            result += _split_by_name(finding, decisions)
            continue
        result.append(finding)
        if finding.doc is None or finding.doc not in doc_lines:
            continue
        digest = block_digest(doc_lines[finding.doc], finding.first, finding.last)
        match = next((d for d in decisions.items if d.matches(finding, digest)), None)
        if match is not None and match.open:
            finding.person = match.reason or "a person must decide"
        elif match is not None:
            finding.accepted = match.reason or "accepted as is"
    return result


def _split_by_name(finding: Finding, decisions: Decisions) -> list[Finding]:
    """Findings about facts (not about doc text) are accepted fact by fact."""
    open_names, accepted = [], []
    for name in finding.names:
        decision = decisions.accepted_name(finding.kind, finding.fact_type, name)
        if decision is None:
            open_names.append(name)
        else:
            accepted.append(
                replace(
                    finding,
                    names=[name],
                    new=[n for n in finding.new if n == name],
                    accepted=decision.reason or "accepted as is",
                )
            )
    still = (
        [replace(finding, names=open_names, new=[n for n in finding.new if n in open_names])]
        if open_names
        else []
    )
    return still + accepted
