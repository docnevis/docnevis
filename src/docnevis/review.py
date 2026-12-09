"""The review `docnevis init` asks for before it writes: each group of choices is listed
with numbers, and the person names the ones to leave out (Enter keeps them all)."""

from __future__ import annotations

import re
from collections.abc import Callable

from docnevis.init import Proposal
from docnevis.initsections import SectionsProposal
from docnevis.write.generate import Page

# Asks one question and returns the answer (a prompt in a terminal; scripted in tests).
Ask = Callable[[str], str]


def parse_numbers(answer: str, count: int) -> set[int] | None:
    """The 1-based numbers in an answer ("2 5", "2,5", "1-3"), as 0-based indexes; None when
    the answer is not such a list or names a number out of range."""
    picked: set[int] = set()
    for part in re.split(r"[\s,]+", answer.strip()):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if m is None:
            return None
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        if not 1 <= lo <= hi <= count:
            return None
        picked |= set(range(lo - 1, hi))
    return picked


def choose(ask: Ask, what: str, rows: list[str]) -> set[int]:
    """List the rows with numbers and ask which to leave out; the 0-based indexes left out."""
    if not rows:
        return set()
    lines = [f"  {i}. {row}" for i, row in enumerate(rows, 1)]
    question = "\n".join(
        [
            "",
            f"{what}:",
            *lines,
            "Leave any out? Type their numbers (e.g. 2 5 or 1-3), or press Enter to keep all",
        ]
    )
    while True:
        picked = parse_numbers(ask(question), len(rows))
        if picked is not None:
            return picked
        question = f"Numbers from 1 to {len(rows)}, separated by spaces, or Enter to keep all"


def kind_row(name: str, proposal: Proposal) -> str:
    """A kind of item in one line: its name, where it is read and why the docs need it (the
    full description is in the config)."""
    ft = proposal.fact_types[name]
    files = ", ".join(ft.look_in[:2]) + (", ..." if len(ft.look_in) > 2 else "")
    why = proposal.why.get(name) or ft.describe
    return f"{name}, from {files}: {short(why)}"


def short(text: str, limit: int = 160) -> str:
    """Text cut at a word before `limit` characters."""
    one = " ".join(text.split())
    if len(one) <= limit:
        return one
    return one[:limit].rsplit(" ", 1)[0].rstrip(",;:") + "..."


def drop_kinds(proposal: Proposal, names: set[str]) -> None:
    """Leave kinds of items out: from the config, the docs mapped to them and their sections."""
    for name in names:
        proposal.fact_types.pop(name, None)
        proposal.matches.pop(name, None)
        proposal.why.pop(name, None)
    for mapping in proposal.mappings:
        mapping.facts = [f for f in mapping.facts if f not in names]
        mapping.managed = [
            r for r in mapping.managed if (r.fact_type or "") not in names or not r.fact_type
        ]
    proposal.mappings = [m for m in proposal.mappings if m.facts]


def drop_docs(proposal: Proposal, docs: set[str]) -> None:
    proposal.mappings = [m for m in proposal.mappings if m.docs not in docs]
    for doc in docs:
        proposal.why.pop(doc, None)


def review_proposal(ask: Ask, proposal: Proposal) -> None:
    """Kinds of items first, then the docs mapped to them (before any further AI call)."""
    kinds = list(proposal.fact_types)
    rows = [kind_row(k, proposal) for k in kinds]
    drop_kinds(proposal, {kinds[i] for i in choose(ask, "Kinds of items to keep in sync", rows)})
    docs = [m.docs for m in proposal.mappings]
    rows = [f"{m.docs}: {', '.join(m.facts)}" for m in proposal.mappings]
    drop_docs(proposal, {docs[i] for i in choose(ask, "Docs to keep in sync", rows)})


def review_sections(ask: Ask, sections: SectionsProposal) -> None:
    """Tables and lists to mark as generated sections."""
    rows = [
        f"{s.doc}, lines {s.first}-{s.last}: {s.region.fact_type} ({s.region.template})"
        + (f": {s.why}" if s.why else "")
        for s in sections.sections
    ]
    left_out = choose(ask, "Tables and lists to generate from the code", rows)
    sections.sections = [s for i, s in enumerate(sections.sections) if i not in left_out]


def review_pages(ask: Ask, pages: list[Page]) -> list[Page]:
    rows = [f"{p.path} (new): {p.title}, for {', '.join(p.fact_types)}" for p in pages]
    left_out = choose(ask, "New pages to plan (written later by `docnevis generate --write`)", rows)
    return [p for i, p in enumerate(pages) if i not in left_out]
