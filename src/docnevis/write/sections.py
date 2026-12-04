"""Write new doc sections for facts that no doc mentions, next to their siblings.

A doc that has a section per item of a kind (for example "### FederationReconciler",
"### ImageReconciler") gets a section for the new item right after the last sibling, written
in the siblings' style from the item's code. Every code-formatted name in the new section
must come from the material the model was shown, and the doc is re-read afterwards.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import Any, Literal

from docnevis.config import Config
from docnevis.docformat import FORMAT_NAMES, doc_format, heading_title, render_heading
from docnevis.impact import Finding, analyze
from docnevis.llm.base import BudgetExceeded, estimate_tokens
from docnevis.llm.router import Router, ask
from docnevis.outline import headings, is_item_heading, section_end, siblings
from docnevis.read.chunks import number_lines
from docnevis.read.claims import read_claims
from docnevis.read.code import TextSource
from docnevis.read.facts import Evidence, Fact, FactSet
from docnevis.write.grounding import (
    commentary,
    fix_nested_quotes,
    steered_note,
    ungrounded_names,
    without_commentary,
    words,
)

PROMPT_VERSION = "new-section-v1"
CODE_BEFORE, CODE_AFTER = 10, 80
MAX_SIBLING_EXAMPLES = 2

SYSTEM = """\
You add a section to project documentation for something new in the code. The doc already
has sections for similar items (its siblings); the new section goes right after the last one.

Write it like the siblings: same heading level and naming, same structure, length, tone and
formatting. Describe only what the code shown supports. Use code formatting only for names
that appear in the material you were given.

If this item should not get its own section (for example the siblings are not really per-item
sections), answer with decision "no_section" and say why."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["add", "no_section"]},
        "reason": {"type": "string"},
        "heading": {"type": "string"},
        "body": {"type": "string"},
    },
    "required": ["decision", "reason", "heading", "body"],
    "additionalProperties": False,
}

Status = Literal["added", "no_section", "rejected", "reverted"]


@dataclass
class NewSection:
    fact: Fact
    status: Status
    doc: str = ""
    heading: str = ""
    body: str = ""
    after: str = ""  # the sibling heading it follows
    reason: str = ""
    note: str = ""
    by: str = ""
    citations: list[Evidence] = field(default_factory=list)
    old_text: str = ""
    new_text: str = ""

    def diff(self) -> str:
        return "".join(
            difflib.unified_diff(
                self.old_text.splitlines(keepends=True),
                self.new_text.splitlines(keepends=True),
                fromfile=f"a/{self.doc}",
                tofile=f"b/{self.doc}",
                n=1,
            )
        )


@dataclass
class SectionsResult:
    sections: list[NewSection] = field(default_factory=list)
    texts: dict[str, str] = field(default_factory=dict)
    # Why writing sections stopped early (the run's cost or token limit), else "".
    stopped: str = ""

    def added(self) -> list[NewSection]:
        return [s for s in self.sections if s.status == "added"]


def _code_excerpt(fact: Fact, code_text: TextSource, room: int) -> tuple[str, list[str]]:
    """The code that defines the fact, numbered, and its text for grounding: the whole file
    when it fits `room` tokens (a reconciler's logic is often far below its type), else the
    lines around the definition."""
    parts, raw = [], []
    evidence = list({ev.file: ev for ev in fact.evidence}.values())[:2]
    for ev in evidence:
        try:
            lines = code_text(ev.file).splitlines()
        except (OSError, KeyError):
            continue
        if estimate_tokens("\n".join(lines)) <= room // len(evidence):
            start, chunk = 1, lines
        else:
            start = max(1, ev.line - CODE_BEFORE)
            chunk = lines[start - 1 : ev.line + CODE_AFTER]
        raw.append("\n".join(chunk))
        parts.append(f"### {ev.file}\n" + "\n".join(number_lines(chunk, start)))
    return "\n\n".join(parts), raw


def _check(section: NewSection, grounding: set[str]) -> str | None:
    if not heading_title(section.heading):
        return "the heading is empty"
    if not is_item_heading(section.fact.name, heading_title(section.heading)):
        # The same rule that finds an item's own section, so the next run sees this one.
        return f"the heading is not {section.fact.name}'s own (write its name, as its siblings do)"
    if not section.body.strip():
        return "the section is empty"
    ungrounded = ungrounded_names(section.heading + "\n" + section.body, grounding)
    if ungrounded:
        return f"uses {', '.join(ungrounded)}, which is not in the code or docs it was shown"
    remarks = commentary(section.body)
    if remarks:
        return f"talks about what it was shown instead of the project: {' '.join(remarks)}"
    return None


def write_section(
    router: Router,
    config: Config,
    fact: Fact,
    doc: str,
    text: str,
    facts: FactSet,
    code_text: TextSource,
    project: set[str] | None = None,
) -> NewSection:
    lines = text.splitlines()
    fmt = doc_format(doc)
    known = facts.of_type(fact.type)
    sibs = siblings(lines, known, fmt)
    all_heads = headings(lines, fmt)
    last = sibs[-1]
    examples = []
    for sib in sibs[-MAX_SIBLING_EXAMPLES:]:
        end = section_end(lines, sib, all_heads)
        examples.append("\n".join(lines[sib.start - 1 : end]))
    # Half of a request for the code: the instructions, siblings and facts take the rest.
    code, raw_code = _code_excerpt(fact, code_text, router.input_budget("write") // 2)
    prompt = (
        f"Doc: {doc}\nNew item: {fact.type} {fact.name}\nFields: {fact.fields}\n"
        f'It goes after the section "{last.text}" (heading level {last.level}).\n'
        f"The doc is written in {FORMAT_NAMES[fmt]}: write the body in it. The heading is "
        "written for you at the siblings' level: give only its title text.\n\n"
        "Sibling sections (match their style):\n\n"
        + "\n\n---\n\n".join(examples)
        + "\n\nCode of the new item:\n\n"
        + code
    )
    grounding = "\n".join(
        [*examples, *raw_code, fact.name, *fact.fields.values(), *(f.name for f in known)]
    )
    options: dict[str, Any] = {
        "system": SYSTEM,
        "json_schema": SCHEMA,
        "prompt_version": PROMPT_VERSION,
    }
    note = ""
    for attempt in range(2):
        response, note = ask(router, "write", prompt, **options)
        if response is None:
            if attempt == 0:
                prompt += f"\n\nYour previous answer was rejected: {note}. Answer again."
            continue
        data = response.data or {}
        title = heading_title(str(data.get("heading", "")))
        heading = "\n".join(render_heading(fmt, last, last.level, title)) if title else ""
        result = NewSection(
            fact,
            "added",
            doc,
            heading,
            fix_nested_quotes(str(data.get("body", ""))).strip(),
            last.text,
            str(data.get("reason", "")),
            by=response.model,
            citations=fact.evidence[:2],
        )
        if data.get("decision") == "no_section":
            if steered := steered_note(grounding):
                # Never recorded as a decision: the finding stays open for a person.
                return NewSection(fact, "rejected", doc, note=steered, after=last.text)
            result.status = "no_section"
            return result
        if attempt == 1:
            # Last resort after the retry: drop sentences about the writer's own input.
            result.body = without_commentary(result.body).strip()
        note = _check(result, words(grounding) | (project or set())) or ""
        if not note:
            end = section_end(lines, last, all_heads)
            block = ["", *result.heading.split("\n"), "", *result.body.splitlines()]
            new_lines = lines[:end] + block + lines[end:]
            result.old_text = text
            result.new_text = "\n".join(new_lines) + ("\n" if text.endswith("\n") else "")
            return result
        if attempt == 0:
            prompt += f"\n\nYour previous answer was rejected: {note}. Answer again."
    return NewSection(fact, "rejected", doc, note=note, after=last.text)


def add_sections(
    router: Router,
    config: Config,
    findings: list[Finding],
    texts: dict[str, str],
    facts: FactSet,
    code_text: TextSource,
    *,
    recheck: bool = True,
    project: set[str] | None = None,
) -> SectionsResult:
    """A section for each fact that lacks one where its siblings have theirs."""
    result = SectionsResult(texts=dict(texts))
    for finding in findings:
        if finding.kind != "missing_section" or finding.accepted or finding.doc not in texts:
            continue
        doc = finding.doc
        assert doc is not None
        for name in finding.names:
            fact = next((f for f in facts.of_type(finding.fact_type) if f.name == name), None)
            if fact is None:
                continue
            try:
                section = write_section(
                    router, config, fact, doc, result.texts[doc], facts, code_text, project
                )
                if (
                    section.status == "added"
                    and recheck
                    and _introduces_unknown(router, config, section, facts)
                ):
                    section.status = "reverted"
                    section.note = (
                        "the re-check found names the code does not have in the new section"
                    )
            except BudgetExceeded as e:
                # Keep what is done; the rest waits for the next run.
                result.stopped = str(e)
                return result
            if section.status == "added":
                result.texts[doc] = section.new_text
            result.sections.append(section)
    return result


def _introduces_unknown(
    router: Router, config: Config, section: NewSection, facts: FactSet
) -> bool:
    doc, after = section.doc, section.new_text
    claims, _ = read_claims(router, config, [doc], {doc: after}.__getitem__, facts)
    findings = analyze(config, facts, claims, {doc: after.splitlines()})
    lines = after.splitlines()
    heading = section.heading.split("\n")
    start = next(
        (n for n in range(1, len(lines) + 1) if lines[n - 1 : n - 1 + len(heading)] == heading), 0
    )
    end = start + len(heading) + len(section.body.splitlines())
    return any(f.kind == "unknown" and start <= f.first <= end for f in findings)
