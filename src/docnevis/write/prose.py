"""Fix outdated prose with AI: the smallest edit that makes a flagged part of a doc correct.

Each edit is checked before it is kept: it may only change text inside the flagged part
(matched exactly), it must actually fix the finding, and it may not introduce names the
code does not have. Citations come from the facts' evidence, never from the model.
"""

from __future__ import annotations

import difflib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Any, Literal

from docnevis.config import Config
from docnevis.docformat import Format, code_spans, doc_format, heading_lines
from docnevis.impact import Finding, analyze, split_blocks
from docnevis.llm.base import BudgetExceeded, estimate_tokens
from docnevis.llm.router import Router, ask
from docnevis.read.chunks import number_lines
from docnevis.read.claims import read_claims
from docnevis.read.code import TextSource, item_code
from docnevis.read.evidence import has_whole_name, names_item
from docnevis.read.facts import Evidence, Fact, FactSet, normalize_name, same_value
from docnevis.write.decisions import Decisions
from docnevis.write.grounding import (
    commentary,
    steered_note,
    ungrounded_plain,
    ungrounded_spans,
    words,
)

PROMPT_VERSION = "fix-prose-v5"
# Lines around a flagged block that an edit may also touch (a sentence can span them).
EDIT_MARGIN_LINES = 3
CONTEXT_LINES = 60
# Lines after a flagged block shown up to the next heading (a note right below a table).
CONTEXT_AFTER = 30

SYSTEM = """\
You keep a project's documentation in line with its code. You get one part of a doc that a
check flagged, why it was flagged, and the facts from the code that matter.

Make the smallest edit that makes the text correct:
- Keep the author's wording, style, formatting and order. Change only what the finding needs.
- Add or remove only the names in the finding. Do not add anything the facts do not support.
- Where the text sorts items by what they do (commands that change data, and read-only
  ones), put each where its code (code_of_these_items) says it belongs.
- "old" must be copied exactly from the doc (it is replaced as is) and appear once in it.
- Extend only text that is meant to name every item (of this kind, or of the group it lists).
  Never add a new sentence about items the text does not cover: when the missing items belong
  to another part (another table, level or group than the one the text is about), the text
  is correct as it is.
- When the section explains a missing item apart from the list (a note or sentence about it
  next to the list, see named_elsewhere_in_section), the author left it out of the list on
  purpose: do not add it there.
- If the text is correct as it is (for example a list that is meant to show only some items,
  like the children of a parent), answer with decision "no_change" and say why.
- A name the code no longer has: when the facts show which current item took its place (a
  renamed resource, a moved route or key), write that item's name where the old one is.
  Never delete a command, a step, a list entry or a table row that uses the old name, and
  never just drop the name from a command: that changes what readers do. When the facts do
  not show what replaced it, answer with decision "needs_person" and say what a person must
  decide.
- covers: the names from the finding that your edit adds (or, for outdated names, removes)."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["edit", "no_change", "needs_person"]},
        "reason": {"type": "string"},
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
                "required": ["old", "new"],
                "additionalProperties": False,
            },
        },
        "covers": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["decision", "reason", "edits", "covers"],
    "additionalProperties": False,
}

Status = Literal["applied", "no_change", "rejected", "reverted"]
FIXABLE_KINDS = ("incomplete", "unknown", "changed")


@dataclass
class ProseEdit:
    doc: str
    finding: Finding
    status: Status
    reason: str = ""
    old: str = ""
    new: str = ""
    covers: list[str] = field(default_factory=list)
    citations: list[Evidence] = field(default_factory=list)
    # Why DocNevis rejected or reverted the edit.
    note: str = ""
    # The model that wrote the edit or decision.
    by: str = ""
    # The findings asked about together as `finding` (old names in one command or table).
    parts: list[Finding] = field(default_factory=list)
    # The AI answered that a person must decide (remembered as an open decision).
    person: bool = False

    def diff(self) -> str:
        return "".join(
            difflib.unified_diff(
                [line + "\n" for line in self.old.splitlines()],
                [line + "\n" for line in self.new.splitlines()],
                fromfile=f"a/{self.doc}",
                tofile=f"b/{self.doc}",
                n=0,
            )
        )


@dataclass
class ProseResult:
    edits: list[ProseEdit] = field(default_factory=list)
    # Doc path -> text with the applied edits.
    texts: dict[str, str] = field(default_factory=dict)
    # Why fixing stopped early (the run's cost or token limit), else "".
    stopped: str = ""

    def applied(self) -> list[ProseEdit]:
        return [e for e in self.edits if e.status == "applied"]


def _section(lines: list[str], first: int, last: int, fmt: Format = "md") -> tuple[int, int]:
    """Lines to show the model: from the closest heading above the block to the next heading
    below it (at most CONTEXT_AFTER lines after the block), so a note right below a table that
    covers an item apart is seen."""
    heads = [h.start for h in heading_lines(lines, fmt)]
    above = [h for h in heads if h <= first]
    below = [h - 1 for h in heads if h > last]
    start = max(above[-1] if above else 1, first - CONTEXT_LINES, 1)
    end = min(len(lines), below[0] if below else len(lines), last + CONTEXT_AFTER)
    return start, max(end, min(len(lines), last + EDIT_MARGIN_LINES))


def _facts_for(finding: Finding, facts: FactSet) -> list[Fact]:
    keys = {normalize_name(n) for n in [*finding.names, *finding.listed, finding.renamed_to] if n}
    return [f for f in facts.of_type(finding.fact_type) if normalize_name(f.name) in keys]


def _fact_json(fact: Fact) -> dict[str, Any]:
    return {
        "name": fact.name,
        "fields": fact.fields,
        "defined_at": [f"{e.file}:{e.line}: {e.quote}" for e in fact.evidence[:2]],
    }


def _prompt(
    finding: Finding,
    lines: list[str],
    facts: FactSet,
    describe: str,
    code_text: TextSource | None = None,
    code_files: Sequence[str] = (),
) -> str:
    start, end = _section(lines, finding.first, finding.last, doc_format(finding.doc or ""))
    current = [f.name for f in facts.of_type(finding.fact_type)]
    info: dict[str, Any] = {
        "finding": describe,
        "fact_type": finding.fact_type,
        "names": finding.names,
        "new_since_last_sync": finding.new,
        "facts": [_fact_json(f) for f in _facts_for(finding, facts)],
        f"all current {finding.fact_type} names": current,
    }
    if finding.kind == "changed":
        info["what_changed"] = finding.detail
    if finding.kind == "incomplete":
        # Missing items the section names outside the flagged lines (pipx's note under the
        # variables table: "pipx falls back to USE_EMOJI when PIPX_USE_EMOJI is unset").
        elsewhere = {
            name: [
                f"line {n}: {lines[n - 1].strip()}"
                for n in range(start, end + 1)
                if not finding.first <= n <= finding.last and has_whole_name(name, lines[n - 1])
            ][:2]
            for name in finding.names
        }
        if any(elsewhere.values()):
            info["named_elsewhere_in_section"] = {k: v for k, v in elsewhere.items() if v}
    if code_text is not None:
        # The code of the items the fix is about, so the text says what they do (a command
        # that only reads goes in the list of read-only ones), not just their names.
        about = {normalize_name(n) for n in [*finding.names, finding.renamed_to] if n}
        code = {
            f.name: shown
            for f in facts.of_type(finding.fact_type)
            if normalize_name(f.name) in about and (shown := item_code(f, code_text, code_files))
        }
        if code:
            info["code_of_these_items"] = dict(list(code.items())[:3])
    renamed = ""
    if finding.renamed_to:
        info["renamed_to"] = finding.renamed_to
        renamed = (
            f"\n\nThe code renamed {finding.names[0]} to {finding.renamed_to}: write the new "
            "name where the text names the old one, and keep what the text says about it "
            "(do not delete the mention)."
        )
    return (
        f"Doc: {finding.doc} (flagged lines {finding.first}-{finding.last})\n\n"
        + "\n".join(number_lines(lines[start - 1 : end], start))
        + "\n\n"
        + json.dumps(info, indent=1)
        + renamed
    )


def _known_values(facts: FactSet) -> set[str]:
    values = set()
    for fact in facts.facts.values():
        values.add(normalize_name(fact.name))
        values.update(normalize_name(v) for v in fact.fields.values() if v)
    return values


def _check_edit(
    finding: Finding,
    text: str,
    old: str,
    new: str,
    covers: list[str],
    facts: FactSet,
) -> str | None:
    """Why an edit must be rejected, or None if it passes."""
    if not old.strip() or old == new:
        return "empty or unchanged edit"
    if text.count(old) != 1:
        return "the 'old' text does not appear exactly once in the doc"
    line = text[: text.index(old)].count("\n") + 1
    span = old.count("\n")
    if line + span < finding.first - EDIT_MARGIN_LINES or line > finding.last + EDIT_MARGIN_LINES:
        return (
            f"the edit is at line {line}, outside the flagged lines {finding.first}-{finding.last}"
        )
    finding_names = {normalize_name(n) for n in [*finding.names, finding.renamed_to] if n}
    if any(normalize_name(c) not in finding_names for c in covers):
        return "covers names that are not part of the finding"
    if finding.kind == "incomplete":
        if not covers:
            return "adds none of the missing names"
        missing = [c for c in covers if not has_whole_name(c, new)]
        if missing:
            return f"says it adds {', '.join(missing)} but the new text does not contain it"
    if finding.kind == "unknown" and any(_still_names(n, new) for n in finding.names):
        return f"still mentions {', '.join(finding.names)}"
    if finding.kind == "unknown" and not finding.renamed_to and not finding.from_change:
        # Not a name the change removed (then dropping it is right): what replaced it is
        # unknown, so its uses are updated, never deleted.
        problem = _drops_use(finding, old, new, facts)
        if problem:
            return problem
    if finding.renamed_to and not names_item(finding.renamed_to, new):
        return f"drops the mention instead of writing the new name {finding.renamed_to}"
    known = _known_values(facts)
    allowed = words(text) | {
        w for f in facts.facts.values() for w in words(" ".join([f.name, *f.fields.values()]))
    }
    added = set(code_spans(new)) - set(code_spans(old))
    # A new code span is a fact's name or value, or made only of words the doc and the facts
    # have, short flags and common tool words (`ls -A`, where the doc already names `ls`).
    invented = sorted(
        a
        for a in added
        if normalize_name(a) not in known
        and not any(same_value(a, k) for k in known if len(k) > 3)
        and ungrounded_spans(f"`{a}`", allowed)
    )
    if invented:
        return f"introduces {', '.join(invented)}, which the code does not have"
    # Code-like names written as plain text: new ones must be facts or already in the doc.
    new_names = set(ungrounded_plain(new, allowed)) - set(ungrounded_plain(old, allowed))
    if new_names:
        return f"introduces {', '.join(sorted(new_names))}, which the code does not have"
    remarks = set(commentary(new)) - set(commentary(old))
    if remarks:
        return f"talks about what it was shown instead of the project: {' '.join(sorted(remarks))}"
    return None


def _still_names(name: str, text: str) -> bool:
    """Whether a fix's new text still has the old name: as written (`imagePullPolicy` is not
    in `image.pullPolicy`), and not as part of a longer dotted name (`image.tag` is not in
    `manager.image.tag`). A name of several words is still found however it is spaced."""
    bare = name.strip(" `")
    if re.search(r"\s", bare):
        return names_item(bare, text)
    return re.search(rf"(?<![\w.-]){re.escape(bare)}(?![\w-]|\.\w)", text) is not None


def _filled_lines(text: str) -> int:
    return sum(1 for line in text.split("\n") if line.strip())


def _drops_use(finding: Finding, old: str, new: str, facts: FactSet) -> str | None:
    """Why an edit for a name the code no longer has must be rejected: it deletes a line (a
    command, a step, a list entry, a table row), or takes the name out of a command, list or
    table without writing the item that took its place. Either changes what readers do; when
    the replacement is not clear, a person decides."""
    if _filled_lines(new) < _filled_lines(old):
        return (
            "it deletes a line that uses the old name; write the current item that took its "
            "place, or answer needs_person"
        )
    if finding.block in ("code", "table", "list"):
        current = [f.name for f in facts.of_type(finding.fact_type)]
        if not any(names_item(n, new) and not names_item(n, old) for n in current):
            return (
                "it takes the old name out of a command, list or table without writing the "
                "current item that took its place; write that item, or answer needs_person"
            )
    return None


def _citations(covers: list[str], finding: Finding, facts: FactSet) -> list[Evidence]:
    keys = {normalize_name(c) for c in covers} or {normalize_name(n) for n in finding.names}
    return [
        f.evidence[0]
        for f in facts.of_type(finding.fact_type)
        if normalize_name(f.name) in keys and f.evidence
    ]


_SAYS_PRESENT = re.compile(
    r"\b(already|includes?|including|contains?|lists? all|does (list|name|mention))\b", re.I
)


_SAYS_MISSING = re.compile(
    r"\b(belongs? (in|to|on)|should (also )?(be )?(added|included|listed|in)|"
    r"must (also )?be (added|included|listed))\b",
    re.I,
)


# Where the model was told the items: the facts and the finding are not the doc's text.
_FROM_PROMPT = re.compile(r"\b(in|under|from) the ['\"]?(facts?|finding|code facts)\b", re.I)

# The reason agrees that the text leaves the items out.
_SAYS_ABSENT = re.compile(
    r"\b(not (present|listed|included|shown|mentioned|named)|missing|absent|leaves? out|"
    r"left out|lacks?|does(n't| not) (list|include|mention|name|show|contain)|"
    r"(is|are) incomplete|accurately (reflects|describes|states|identifies)|"
    r"finding is (accurate|correct|right|valid))\b",
    re.I,
)

# The reason disputes the finding (then the names it claims are checked instead).
_DISPUTES = re.compile(
    r"\b(finding (is )?(incorrect|wrong|mistaken)|incorrectly (claims|states|says)|"
    r"false positive|(are|is) not (actually )?missing|but (they|it) (are|is) (present|listed))\b",
    re.I,
)

# A reason why a list leaves items out on purpose.
_LEFT_OUT_ON_PURPOSE = re.compile(
    r"\b(examples?|e\.g\.|for instance|such as|subset|selection|partial|"
    r"not (meant|intended|supposed|trying) to|not (a |an )?(complete|full|exhaustive)|exhaustive|"
    r"(meant|intended|supposed) to (list|name|show|cover|describe|mention) only|"
    r"(is|are|as|marked|being) (hidden|internal|deprecated|private|undocumented)|"
    r"(hidden|internal|deprecated|private) (options?|flags?|items?|commands?|ones?|by)|"
    r"intentional(ly)?|on purpose|deliberate(ly)?|highlights?|children|subclasses|"
    r"only (the |its |their )?(common|main|most|key|some|a few|popular|frequently|important|"
    r"relevant)|belongs? (to|under|in) (another|a different|the other)|"
    r"(documented|covered|described|listed) (elsewhere|in (another|a different|the other))|"
    r"another (section|page|list|table)|not (a |an )?(real|actual|user-facing|public)|"
    r"placeholder|positional|scope|alias(es)?|abbreviations?|short (forms?|names?))\b",
    re.I,
)


def _own_words(reason: str) -> str:
    """The reason without what it quotes (the doc, the instructions) and without sentences
    about the instructions: a model that copies "for example a list meant to show only some
    items" from them has not said why this list leaves items out."""
    text = re.sub(r"'[^'\n]{0,400}'|\"[^\"\n]{0,400}\"", " ", reason)
    text = re.sub(r"['\"][^'\"]*$", " ", text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(s for s in sentences if not re.search(r"\binstructions?\b", s, re.I))


def _wrong_reason(finding: Finding, lines: list[str], reason: str) -> str:
    """Why a "no change needed" answer cannot be right, for a list said to leave items out:
    its reason claims the text already names one of them though the flagged lines do not (or
    finds them in the facts or the finding, which are not the text), says one of them belongs
    in the list (then the answer is an edit), or agrees that they are missing without saying
    why the list leaves them out on purpose."""
    if finding.kind != "incomplete":
        return ""
    belongs = [n for n in finding.names if has_whole_name(n, reason)]
    if belongs and _SAYS_MISSING.search(reason):
        return (
            f"your reason says {', '.join(belongs)} belongs in the text; then add it with an "
            "edit instead of answering no_change"
        )
    if _SAYS_PRESENT.search(reason) and _FROM_PROMPT.search(reason):
        return (
            "your reason finds the items in the facts or the finding; those are what you were "
            f"shown about the code, not lines {finding.first}-{finding.last} of the doc"
        )
    if _SAYS_PRESENT.search(reason):
        # The whole section around the flagged lines: "the paragraph right after the example
        # lists them" is a fair reason when it does.
        fmt = doc_format(finding.doc or "")
        heads = [h.start for h in heading_lines(lines, fmt)]
        first = max([h for h in heads if h <= finding.first], default=1)
        last = min([h - 1 for h in heads if h > finding.last], default=len(lines))
        region = "\n".join(lines[max(0, first - 1) : last])
        # A claim that the text names an item is a sentence with both ("already lists
        # `GET /cards`"); naming them in one sentence and "already covers" in another is not.
        claims = [c for c in re.split(r"(?<=[.!?])\s+", reason) if _SAYS_PRESENT.search(c)]
        claimed = [
            n
            for n in finding.names
            if any(has_whole_name(n, c) for c in claims) and not has_whole_name(n, region)
        ]
        if claimed:
            return (
                f"your reason says the text names {', '.join(claimed)}, but lines "
                f"{finding.first}-{finding.last} do not"
            )
        return ""
    own = _own_words(reason)
    if _DISPUTES.search(own) or not _SAYS_ABSENT.search(own):
        return ""
    if _LEFT_OUT_ON_PURPOSE.search(own):
        return ""
    return (
        f"your reason agrees that the text leaves out {', '.join(finding.names)} but does not "
        "say why it leaves them out on purpose; add them with an edit, or say why the text is "
        "meant to show only some items"
    )


def _joined(text: str, edits: list[Any]) -> list[Any]:
    """Several edits of one doc as one (old and new from the first one's start to the last
    one's end), when each old text appears exactly once and none overlaps another; else
    unchanged (and rejected as not one edit)."""
    places = []
    for edit in edits:
        old, new = str(edit.get("old", "")), str(edit.get("new", ""))
        if not old or text.count(old) != 1:
            return edits
        places.append((text.index(old), old, new))
    places.sort()
    for (a, old, _), (b, _, _) in pairwise(places):
        if a + len(old) > b:
            return edits
    start, end = places[0][0], places[-1][0] + len(places[-1][1])
    joined, at = [], start
    for pos, old, new in places:
        joined += [text[at:pos], new]
        at = pos + len(old)
    return [{"old": text[start:end], "new": "".join(joined)}]


def answer_limit(lines: list[str], finding: Finding) -> int:
    """Tokens an answer for one finding may take: one edit of the flagged lines (and the few
    around them) twice, old and new, plus a reason. A model that repeats itself stops there
    instead of running for many minutes."""
    lo = max(0, finding.first - 1 - EDIT_MARGIN_LINES)
    region = "\n".join(lines[lo : finding.last + EDIT_MARGIN_LINES])
    return 3 * estimate_tokens(region) + 800


def propose_edit(
    router: Router,
    config: Config,
    finding: Finding,
    text: str,
    facts: FactSet,
    describe: str,
    code_text: TextSource | None = None,
    code_files: Sequence[str] = (),
) -> ProseEdit:
    """Ask the writing model for one finding, check the answer, retry once with the reason."""
    assert finding.doc is not None
    lines = text.splitlines()
    prompt = _prompt(finding, lines, facts, describe, code_text, code_files)
    options: dict[str, Any] = {
        "system": SYSTEM,
        "json_schema": SCHEMA,
        "prompt_version": PROMPT_VERSION,
        "max_tokens": answer_limit(lines, finding),
    }
    start, end = _section(lines, finding.first, finding.last, doc_format(finding.doc))
    steered = steered_note("\n".join(lines[start - 1 : end]))
    note = ""
    for attempt in range(2):
        response, note = ask(router, "write", prompt, **options)
        if response is None:
            if attempt == 0:
                prompt += f"\n\nYour previous answer was rejected: {note}."
            continue
        data = response.data or {}
        reason = str(data.get("reason", ""))
        if data.get("decision") == "needs_person":
            # Left open, never recorded as a decision: the AI cannot tell what replaced it.
            return ProseEdit(
                finding.doc,
                finding,
                "rejected",
                reason,
                note=reason,
                by=response.model,
                person=True,
            )
        if data.get("decision") == "no_change":
            if steered:
                # Never recorded as a decision: the finding stays open for a person.
                return ProseEdit(
                    finding.doc, finding, "rejected", reason, note=steered, by=response.model
                )
            note = _wrong_reason(finding, lines, reason)
            if not note:
                return ProseEdit(finding.doc, finding, "no_change", reason, by=response.model)
            if attempt == 0:
                prompt += f"\n\nYour previous answer was rejected: {note}. Answer again."
            continue
        edits = data.get("edits") or []
        covers = [str(c) for c in data.get("covers", [])]
        if len(edits) > 1 and finding.kind == "incomplete":
            # Items of a list split into sections go into different sections: the edits
            # become one, from the first one's start to the last one's end.
            edits = _joined(text, edits)
        if len(edits) != 1:
            note = "expected exactly one edit"
        else:
            old, new = str(edits[0].get("old", "")), str(edits[0].get("new", ""))
            if finding.kind == "incomplete":
                # An edit that adds some of the missing names but also claims one it left out
                # (an option the list rightly leaves out) is kept for the names it adds; the
                # rest stay left out on purpose, as with any partial edit.
                added = [c for c in covers if has_whole_name(c, new)]
                if added:
                    covers = added
            problem = _check_edit(finding, text, old, new, covers, facts)
            if problem is None:
                return ProseEdit(
                    finding.doc,
                    finding,
                    "applied",
                    reason,
                    old,
                    new,
                    covers,
                    _citations(covers, finding, facts),
                    by=response.model,
                )
            note = problem
        if attempt == 0:
            prompt += (
                f"\n\nYour previous answer was rejected: {note}. "
                "Answer again with exactly one edit whose 'old' text is copied from the doc, "
                "or with decision no_change."
            )
    return ProseEdit(finding.doc, finding, "rejected", note=note)


def fix_prose(
    router: Router,
    config: Config,
    findings: list[Finding],
    texts: dict[str, str],
    facts: FactSet,
    describe: Any,
    *,
    recheck: bool = True,
    code_text: TextSource | None = None,
    code_files: Sequence[str] = (),
) -> ProseResult:
    """Propose and apply edits for every prose finding, then re-check the edited docs."""
    result = ProseResult(texts=dict(texts))
    asked = _together(
        [
            f
            for f in findings
            if f.kind in FIXABLE_KINDS
            and not f.fixable
            and not f.accepted
            and not f.person
            and f.doc in texts
        ],
        texts,
    )

    def propose(finding: Finding) -> ProseEdit:
        assert finding.doc is not None
        return propose_edit(
            router,
            config,
            finding,
            texts[finding.doc],
            facts,
            describe(finding),
            code_text,
            code_files,
        )

    todo = [f for f, _ in asked]
    todo_parts = {id(f): parts for f, parts in asked}
    # Asked side by side (each edit is checked against the doc as it is), used in order.
    for answer in router.map("write", todo, propose):
        if isinstance(answer, BudgetExceeded):
            # Keep what is done; the rest waits for the next run.
            result.stopped = result.stopped or str(answer)
            continue
        if isinstance(answer, Exception):
            raise answer
        answer.parts = todo_parts.get(id(answer.finding), [answer.finding])
        result.edits.append(answer)

    _drop_contradicted(result, texts)
    for doc in sorted({e.doc for e in result.applied()}):
        edits = sorted(
            (e for e in result.applied() if e.doc == doc), key=lambda e: texts[doc].index(e.old)
        )
        new_text = texts[doc]
        kept: list[ProseEdit] = []
        for edit in edits:
            # Edits overlap where one spans a list split into sections: a later edit still
            # applies when the earlier ones left its text as it was (once).
            if any(_overlaps(edit, k, texts[doc]) for k in kept) and new_text.count(edit.old) != 1:
                edit.status, edit.note = "rejected", "overlaps another edit"
                continue
            new_text = new_text.replace(edit.old, edit.new, 1)
            kept.append(edit)
        if recheck and kept:
            try:
                new_text = _recheck(router, config, doc, new_text, kept, facts)
            except BudgetExceeded as e:
                # An edit that was not read again is not kept (the next run makes it again).
                result.stopped = result.stopped or str(e)
                for edit in kept:
                    edit.status = "rejected"
                    edit.note = "left out: the run's limit was reached before it was checked again"
                continue
        result.texts[doc] = new_text
    return result


def _together(
    findings: list[Finding], texts: dict[str, str]
) -> list[tuple[Finding, list[Finding]]]:
    """The findings to ask about, each with the findings it stands for. Names the code no
    longer has in one command, table or list (each `--set` line of a `helm install`) are one
    question: asked apart, each answer's edit takes in the lines around it to be unique, and
    the edits overlap, so all but one are rejected."""
    out: list[tuple[Finding, list[Finding]]] = []
    groups: dict[tuple[str, str, int], list[Finding]] = {}
    blocks_of: dict[str, list[Any]] = {}
    for f in findings:
        if f.kind != "unknown" or f.renamed_to or f.block not in ("code", "table", "list"):
            out.append((f, [f]))
            continue
        assert f.doc is not None
        if f.doc not in blocks_of:
            blocks_of[f.doc] = split_blocks(texts[f.doc].splitlines(), doc_format(f.doc))
        block = next((b for b in blocks_of[f.doc] if b.contains(f.first)), None)
        if block is None:
            out.append((f, [f]))
            continue
        key = (f.doc, f.fact_type, block.first)
        if key not in groups:
            groups[key] = []
            out.append((f, groups[key]))  # replaced below once the group is complete
        groups[key].append(f)
    merged: list[tuple[Finding, list[Finding]]] = []
    for f, parts in out:
        if len(parts) <= 1:
            merged.append((parts[0] if parts else f, parts or [f]))
            continue
        lines = sorted({n for p in parts for n in (p.first, *p.also)})
        merged.append(
            (
                replace(
                    parts[0],
                    names=list(dict.fromkeys(n for p in parts for n in p.names)),
                    first=lines[0],
                    last=lines[-1],
                    also=lines[1:],
                    from_change=all(p.from_change for p in parts),
                    detail="\n".join(dict.fromkeys(p.detail for p in parts if p.detail)),
                ),
                parts,
            )
        )
    return merged


def _drop_contradicted(result: ProseResult, texts: dict[str, str]) -> None:
    """Names the code lacks, in one passage, get one answer: when the AI keeps one of them ("no
    change needed": another tool's command, say) and would delete another from the same lines,
    the deletion is dropped and both stay for a person. Seen on DocNevis's own docs: the
    single program's `self remove` was deleted while the answer about `self cache` on the same
    line said both belong to the program's wrapper."""
    kept = [e for e in result.edits if e.status == "no_change" and e.finding.kind == "unknown"]
    for edit in result.applied():
        if edit.finding.kind != "unknown" or edit.old not in texts[edit.doc]:
            continue
        start = texts[edit.doc][: texts[edit.doc].index(edit.old)].count("\n") + 1
        end = start + edit.old.count("\n")
        for other in kept:
            f = other.finding
            if other.doc == edit.doc and f.first <= end and start <= max(f.last, f.first):
                edit.status = "rejected"
                edit.note = (
                    "another answer about these lines keeps them "
                    f"({', '.join(f.names)}: no change needed)"
                )
                break


def _overlaps(a: ProseEdit, b: ProseEdit, text: str) -> bool:
    a0, b0 = text.index(a.old), text.index(b.old)
    return a0 < b0 + len(b.old) and b0 < a0 + len(a.old)


def _recheck(
    router: Router,
    config: Config,
    doc: str,
    after: str,
    edits: list[ProseEdit],
    facts: FactSet,
) -> str:
    """Re-read the edited doc. An edit that added a name the code does not have to its part of
    the doc is reverted. Names the text had before the edit are not the edit's doing (an edit
    of a whole help block keeps its other lines, `-t f|d|l|x|e` included)."""
    claims, _ = read_claims(router, config, [doc], {doc: after}.__getitem__, facts)
    findings = analyze(config, facts, claims, {doc: after.splitlines()})
    unknown = [f for f in findings if f.kind == "unknown" and f.doc == doc]
    for edit in edits:
        start = after.find(edit.new)
        if start < 0:
            continue
        first = after[:start].count("\n") + 1
        last = first + edit.new.count("\n")
        added = [
            n
            for f in unknown
            if first <= f.first <= last
            for n in f.names
            if not has_whole_name(n, edit.old)
        ]
        if added:
            edit.status = "reverted"
            edit.note = (
                f"the re-check found {', '.join(added)} in the edited text, which the code "
                "does not have"
            )
            after = after.replace(edit.new, edit.old, 1)
    return after


def partial_edits(prose: ProseResult) -> list[tuple[ProseEdit, list[str]]]:
    """Applied edits that complete a list but leave some of its missing names out on purpose,
    with those names."""
    out = []
    for edit in prose.applied():
        if edit.finding.kind != "incomplete":
            continue
        covered = {normalize_name(c) for c in edit.covers}
        left = [n for n in edit.finding.names if normalize_name(n) not in covered]
        if left:
            out.append((edit, left))
    return out


def record_partial_edits(prose: ProseResult, decisions: Decisions) -> None:
    """When an edit completes a list but leaves some names out on purpose (for example a
    `help` command), remember that choice for the edited text, so the next check accepts it."""
    for edit, left in partial_edits(prose):
        text = prose.texts.get(edit.doc, "")
        start = text.find(edit.new)
        if not left or start < 0:
            continue
        line = text[:start].count("\n") + 1
        lines = text.splitlines()
        block = next(
            (b for b in split_blocks(lines, doc_format(edit.doc)) if b.contains(line)), None
        )
        if block is None:
            continue
        rest = Finding(
            "incomplete",
            edit.finding.fact_type,
            left,
            edit.doc,
            block.first,
            block.last,
            block.kind,
        )
        decisions.add(
            rest, lines, f"{edit.reason} Left out on purpose: {', '.join(left)}.", edit.by
        )
