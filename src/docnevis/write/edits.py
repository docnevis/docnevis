"""Updating a text DocNevis wrote earlier (a card, the AGENTS.md overview) through edits.

Asked to rewrite a whole text and "keep its wording", a small model often writes a new text
anyway: details get lost and errors come in, and a reviewer sees everything change. Asking for
edits instead (old text copied exactly, new text) keeps every other line as it is by
construction, and each edit can be checked before it is used.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from docnevis.config import Task
from docnevis.docformat import code_spans
from docnevis.llm.base import estimate_tokens
from docnevis.llm.router import Router, ask
from docnevis.write.grounding import ungrounded_names

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
                "required": ["old", "new"],
                "additionalProperties": False,
            },
        },
        "reason": {"type": "string"},
    },
    "required": ["edits", "reason"],
    "additionalProperties": False,
}

INSTRUCTIONS = """\
Do not write the text again. Answer with edits to it:
- old: a part of the current text, copied exactly (it is replaced as is) and found once in it.
  Keep it short: the sentence or list item that changes. To add a list item, use the item it
  goes after as old, and that item plus the new one as new.
- new: what replaces it.
Change only what the code now shows differently, and add what is new. Leave everything that is
still correct as it is. If the text is still correct, answer with no edits.
reason: one sentence on what changed."""


@dataclass
class EditResult:
    text: str | None  # the updated text; None when no answer passed the checks
    model: str = ""
    problems: list[str] = field(default_factory=list)
    edits: int = 0


def apply_edits(text: str, edits: list[dict[str, Any]]) -> tuple[str, str]:
    """The text with the edits made one after another, or the text and why they cannot be."""
    for n, edit in enumerate(edits, 1):
        old, new = str(edit.get("old", "")), str(edit.get("new", ""))
        if not old.strip():
            return text, f"edit {n} has an empty old text"
        found = text.count(old)
        if found == 0:
            return text, f"edit {n}: its old text is not in the current text: {old[:80]!r}"
        if found > 1:
            return text, f"edit {n}: its old text appears {found} times; copy a longer part"
        text = text.replace(old, new, 1)
    return text, ""


def apply_found_edits(text: str, edits: list[dict[str, Any]]) -> tuple[str, int, list[str]]:
    """The text with the edits whose old text is found exactly once; the others are left
    out (a small model sometimes "edits" a line that is not there, meaning to add it). Returns
    the text, the number of edits made and a note per edit left out."""
    made, skipped = 0, []
    for n, edit in enumerate(edits, 1):
        old, new = str(edit.get("old", "")), str(edit.get("new", ""))
        found = text.count(old) if old.strip() else 0
        if found != 1:
            why = "is not in the text" if found == 0 else f"appears {found} times"
            skipped.append(f"edit {n} not made: its old text {why}: {old[:80]!r}")
            continue
        text = text.replace(old, new, 1)
        made += 1
    return text, made, skipped


def repeated(before: str, after: str) -> list[str]:
    """Lines the edits copied a second time (a small model often writes the old text into the
    new one and then the rest again)."""
    was = before.split("\n")
    now = after.split("\n")
    doubled = sorted(
        {
            line
            for line in now
            if line.strip() and was.count(line) >= 1 and now.count(line) > was.count(line)
        }
    )
    return (
        [f"the edits repeat lines that are already there: {doubled[0][:80]!r}"] if doubled else []
    )


def dropped(before: str, after: str, keep: Callable[[str], bool]) -> list[str]:
    """Code names the text had that the edits took out although they are still right (`keep`
    says so: the code still has them and the change did not remove or rename them). A small
    model sometimes swaps a correct name for another while adding something else."""
    now = set(code_spans(after))
    return [n for n in dict.fromkeys(code_spans(before)) if n not in now and keep(n)]


def _names(names: list[str]) -> str:
    return ", ".join(f"`{n}`" for n in names)


def added_text(before: str, after: str) -> str:
    """The lines an update added or changed (the text it wrote itself)."""
    was = set(before.split("\n"))
    return "\n".join(line for line in after.split("\n") if line not in was)


def added_names(before: str, after: str, known: set[str]) -> list[str]:
    """Names the edits wrote that `known` does not have and the text did not have before.
    A changed line is checked for the names it adds only: a paragraph is one line, and adding
    one name to it must not make the names it always had look new."""
    return [
        n
        for n in ungrounded_names(added_text(before, after), known)
        if not re.search(rf"(?<![\w$]){re.escape(n)}(?![\w$])", before)
    ]


def answer_limit(text: str) -> int:
    """Edits rewrite a part of the text at most twice over (old and new), plus a reason."""
    return 2 * estimate_tokens(text) + 800


def ask_edits(
    router: Router,
    task: Task,
    prompt: str,
    current: str,
    check: Callable[[str], list[str]],
    *,
    system: str,
    prompt_version: str,
    keep: Callable[[str], bool] | None = None,
) -> EditResult:
    """Ask for edits to `current`, apply them and check the result (`check` returns the
    problems of a text). One retry with the problems; None when the answer still fails.

    With `keep`, edits that take out a code name that is still right are asked again too; if
    the second answer does so as well but passes everything else, it is used and the names
    are reported (writing the whole text again would change more)."""
    body = f"{prompt}\n\nThe current text:\n\n{current}\n\n{INSTRUCTIONS}"
    options: dict[str, Any] = {
        "system": system,
        "json_schema": SCHEMA,
        "prompt_version": prompt_version + "+edits",
        "max_tokens": answer_limit(current),
    }
    problems: list[str] = []
    # Answers with an edit of text that is not there, newest first: (model, edits).
    unplaced: list[tuple[str, list[dict[str, Any]]]] = []
    # The newest answer that only takes out names that are still right.
    lossy: EditResult | None = None
    for attempt in range(2):
        response, bad = ask(router, task, body, **options)
        if response is None:
            problems = [bad]
        else:
            edits = list((response.data or {}).get("edits") or [])
            text, wrong = apply_edits(current, edits)
            problems = [wrong] if wrong else repeated(current, text) + check(text)
            lost = dropped(current, text, keep) if keep and not problems else []
            if not problems and not lost:
                return EditResult(text, response.model, edits=len(edits))
            if lost:
                problems = [
                    f"the edits take out {_names(lost)}, which the code still has; leave them in"
                ]
                note = (
                    f"the update took out {_names(lost)}, which the code still has "
                    "(asked again, the AI kept it out)"
                )
                lossy = EditResult(text, response.model, problems=[note], edits=len(edits))
            if wrong:
                unplaced.insert(0, (response.model, edits))
        if attempt == 0:
            body += "\n\nYour previous answer was rejected: " + "; ".join(problems) + "."
    if lossy is not None:
        return lossy
    # Still edits of text that is not there: keep the edits of an answer that do apply, when
    # the result passes the same checks (the others are reported).
    for model, edits in unplaced:
        kept, made, skipped = apply_found_edits(current, edits)
        if made and not repeated(current, kept) + check(kept):
            return EditResult(kept, model, problems=skipped, edits=made)
    return EditResult(None, problems=problems)
