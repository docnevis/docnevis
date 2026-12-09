"""Read documentation into claims: which facts each doc mentions, and where.

A claim is a mention of one fact (or of something that looks like one) at a line of a doc,
backed by an exact quote that is checked against the doc, just like facts from code.
"""

from __future__ import annotations

import re
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from docnevis.config import Config, FactType
from docnevis.docformat import code_spans
from docnevis.llm.base import estimate_tokens
from docnevis.llm.router import Router, ask
from docnevis.read.chunks import Chunk, split_file
from docnevis.read.code import (
    INSTRUCTION_TOKENS,
    ProgressFn,
    ReadReport,
    Rejected,
    TextSource,
    ask_verified,
)
from docnevis.read.evidence import Checked, check
from docnevis.read.facts import Fact, FactSet, identity
from docnevis.read.readings import Readings, digest
from docnevis.refresh import Refresh

PROMPT_VERSION = "read-docs-v1"

SYSTEM = """\
You read project documentation for DocNevis and list where it mentions one kind of thing.

Kind: {name}
In the code, a {name} is: {describe}
Names of every {name} currently in the code: {known}

Rules:
- Report every place in the shown lines that names a specific {name}: in prose, lists,
  tables, headings, diagrams or code blocks. Include names that are NOT in the list above
  (old, renamed or misspelled ones), because those may be outdated.
- Do not report general words or concepts; only names of specific {name}s.
- name: the name as it is written in the document.
- line: the line number from the left margin.
- quote: copy the line (or a few consecutive lines) exactly as written, without the line
  number and the "|" margin. The quote must contain the name.
- One entry per mention. If the same name appears on several lines, report each line.
- If there are no mentions, return an empty list."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "mentions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "line": {"type": "integer"},
                    "quote": {"type": "string"},
                },
                "required": ["name", "line", "quote"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["mentions"],
    "additionalProperties": False,
}


CONFIRM_VERSION = "confirm-unknown-v7"

CONFIRM_SYSTEM = """\
You check a reading of project documentation. The reading said that the lines below name a
{name} that the code does not have. In the code, a {name} is: {describe}
The {name}s in the code now: {known}

Such a mention may be outdated (an item that was removed or renamed), or the reading may have
taken something else for a {name}: a parameter, a variable, a field of another type, an option
of another tool, or a plain word.

For each name, answer with one verdict:
- "item" when the doc uses it as the name of a {name} of this project that the list above
  does not have (an old one too: removed or renamed);
- "known" when it is a plain word for one of the {name}s above (a plural, a longer or
  shorter word, other capitals); give that name, exactly as listed, in same_as. Never for a
  flag, command or code name spelled differently from a current one: that is an old name,
  so "item";
- "outside" when it is a {name} the project uses but does not define in its own code: one a
  library, the system or another tool provides (an environment variable a library reads,
  git's own ignore file, the --help and --version flags an argument parser adds by itself,
  an option of another program in an example);
- "other" when it names something else: an example of a value the reader picks freely
  (any file name or glob where the docs let the user choose one, like `Vagrantfile` or
  `*.md` as a colour key; a format string of their own), a value one of the project's
  options or settings accepts, as users type it (the sort key `created` of `--sort`, even
  when it stands for a {name} such as createdAt), a former name the doc itself gives as
  old ("pipx renamed `--include-apps-from` to `--include-resources-from`", "formerly",
  "the deprecated alias"), or a word that describes a kind of value rather than one the
  reader types ("a custom style"). An old name used as if it were current is "item".
same_as is empty unless the verdict is "known". When unsure, answer "item"."""

CONFIRM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "verdict": {"type": "string", "enum": ["item", "known", "outside", "other"]},
                    "same_as": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["name", "verdict", "same_as", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["answers"],
    "additionalProperties": False,
}
# Lines shown around a mention when confirming it.
CONFIRM_CONTEXT = 4


@dataclass(frozen=True, order=True)
class Claim:
    doc: str
    fact_type: str
    line: int
    name: str
    quote: str


@dataclass
class ClaimSet:
    claims: list[Claim] = field(default_factory=list)

    def add(self, claim: Claim) -> None:
        if claim not in self.claims:
            self.claims.append(claim)

    def for_doc(self, doc: str, fact_type: str | None = None) -> list[Claim]:
        return sorted(
            c
            for c in self.claims
            if c.doc == doc and (fact_type is None or c.fact_type == fact_type)
        )

    def docs(self) -> list[str]:
        return sorted({c.doc for c in self.claims})


def system_prompt(name: str, fact_type: FactType, known: list[str]) -> str:
    return SYSTEM.format(
        name=name, describe=fact_type.describe, known=", ".join(known) if known else "(none)"
    )


def _verify(
    chunk: Chunk, fact_type: str, raw: dict[str, Any], lines: list[str]
) -> tuple[list[Claim], list[Rejected]]:
    kept, rejected = [], []
    for item in raw.get("mentions", []):
        name = str(item.get("name", "")).strip()
        quote = str(item.get("quote", ""))
        result = check(name, quote, int(item.get("line") or 0), lines)
        if isinstance(result, Checked):
            kept.append(Claim(chunk.path, fact_type, result.line, name, result.quote))
        else:
            rejected.append(Rejected(chunk.path, fact_type, name, quote, result))
    return kept, rejected


def doc_jobs(config: Config, docs: list[str]) -> list[tuple[str, str]]:
    """(doc, fact type) pairs to read: every fact type each doc is mapped to."""
    available = set(docs)
    pairs = []
    for mapping in config.mappings:
        if mapping.docs in available:
            pairs += [(mapping.docs, ft) for ft in mapping.facts if ft in config.fact_types]
    return sorted(set(pairs))


def read_claims(
    router: Router,
    config: Config,
    docs: list[str],
    text_of: TextSource,
    facts: FactSet,
    *,
    readings: Readings | None = None,
    refresh: Refresh | None = None,
    on_progress: ProgressFn | None = None,
) -> tuple[ClaimSet, ReadReport]:
    """Read every mapped doc, once per fact type it is mapped to, part by part. With
    `readings`, a doc whose text, reading prompt, model and known names are unchanged is not
    read again: its stored mentions are used, so every machine gets the same findings."""
    model = router.route("read").model
    jobs: list[tuple[str, Chunk]] = []
    claims = ClaimSet()
    fresh: dict[tuple[str, str], str] = {}  # (doc, fact type) -> key, read in this run
    for doc, fact_type in doc_jobs(config, docs):
        ft = config.fact_types[fact_type]
        known = [f.name for f in facts.of_type(fact_type)]
        text = text_of(doc)

        def doc_key(by: str, ft: FactType = ft, known: list[str] = known, text: str = text) -> str:
            return digest(
                PROMPT_VERSION, by, ft.describe, *ft.fields, "\0".join(sorted(known)), text
            )

        key = doc_key(model)
        again = refresh is not None and refresh.file(doc)
        stored = (
            None
            if readings is None or again
            # A reading by an earlier model still counts for an unchanged doc (not --reread).
            else readings.doc_mentions(doc, fact_type, readings.keys(model, doc_key))
        )
        if stored is not None:
            for m in stored:
                claims.add(Claim(doc, fact_type, int(m["line"]), str(m["name"]), str(m["quote"])))
            continue
        fresh[(doc, fact_type)] = key
        overhead = estimate_tokens(system_prompt(fact_type, ft, known)) + INSTRUCTION_TOKENS
        budget = max(500, router.input_budget("read") - overhead)
        jobs += [(fact_type, chunk) for chunk in split_file(doc, text_of(doc), budget)]

    report = ReadReport(files=len({c.path for _, c in jobs}), parts=len(jobs))

    def read_part(job: tuple[str, Chunk]) -> tuple[list[Claim], list[Rejected], bool]:
        fact_type, chunk = job
        ft = config.fact_types[fact_type]
        known = [f.name for f in facts.of_type(fact_type)]
        options: dict[str, Any] = {
            "system": system_prompt(fact_type, ft, known),
            "json_schema": SCHEMA,
            "prompt_version": PROMPT_VERSION,
        }
        lines = text_of(chunk.path).splitlines()
        again = refresh is not None and refresh.file(chunk.path)
        with router.fresh() if again else nullcontext():
            return ask_verified(
                router,
                f"Document: {chunk.label}\n\n{chunk.text}",
                options,
                partial(_verify, chunk, fact_type, lines=lines),
            )

    def progress(n: int, job: tuple[str, Chunk]) -> None:
        if on_progress:
            on_progress(n, len(jobs), f"{job[0]}: {job[1].label}")

    # Parts are read side by side; their answers are used in order.
    for answer in router.map("read", jobs, read_part, on_done=progress):
        if isinstance(answer, Exception):
            raise answer
        kept, rejected, retried = answer
        report.retries += retried
        report.rejected += rejected
        for claim in kept:
            claims.add(claim)
    for doc, fact_type in fresh:
        _confirm_unknown(router, config, claims, doc, fact_type, text_of(doc), facts, readings)
    if readings is not None:
        for (doc, fact_type), key in fresh.items():
            mentions = [
                {"line": c.line, "name": c.name, "quote": c.quote}
                for c in claims.for_doc(doc, fact_type)
            ]
            readings.put_doc(doc, fact_type, key, mentions)
    for doc, fact_type in doc_jobs(config, docs):
        for claim in exact_mentions(doc, fact_type, text_of(doc), facts.of_type(fact_type)):
            # Already found by the AI for this kind (another kind's claim of the same word,
            # the flag `amount` beside the CSV column `amount`, is a mention of its own).
            if not any(
                c.doc == doc
                and c.fact_type == fact_type
                and c.line == claim.line
                and identity(c.name) == identity(claim.name)
                for c in claims.claims
            ):
                claims.add(claim)
    return claims, report


def _names_before(readings: Readings | None, fact_type: str) -> set[str]:
    """Items of this kind the stored readings knew (stored values, AI readings of files):
    a doc naming one that is gone now is outdated, not a misreading."""
    if readings is None:
        return set()
    names = {norm for (kind, norm) in readings.values if kind == fact_type}
    for (_, kind), (_, items) in readings.files.items():
        if kind == fact_type:
            names |= {identity(str(item.get("name", ""))) for item in items}
    return names


def _confirm_unknown(
    router: Router,
    config: Config,
    claims: ClaimSet,
    doc: str,
    fact_type: str,
    text: str,
    facts: FactSet,
    readings: Readings | None,
) -> None:
    """Ask once more about mentions of names the code does not have: a small model sometimes
    reads a query parameter as a field of a type. Mentions judged to name something else, or
    an item the project does not define (an environment variable a library reads), are
    dropped; one judged another way of writing a current item (a plural) counts for that item.
    All before the reading is stored (so every machine reads the doc the same way).
    Names of items the code had before (removed or renamed ones) are never asked about."""
    from docnevis.impact import _RUNNER_ONLY, match_fact  # impact imports this module

    known = facts.of_type(fact_type)
    before = _names_before(readings, fact_type)
    unknown = [
        c
        for c in claims.for_doc(doc, fact_type)
        if match_fact(c.name, known) is None
        and not _RUNNER_ONLY.match(c.name.strip())
        and identity(c.name) not in before
    ]
    if not unknown:
        return
    lines = text.splitlines()
    shown = []
    for claim in unknown:
        lo, hi = max(1, claim.line - CONFIRM_CONTEXT), min(len(lines), claim.line + CONFIRM_CONTEXT)
        excerpt = "\n".join(f"{n:4} | {lines[n - 1]}" for n in range(lo, hi + 1))
        shown.append(f"Name: {claim.name} (line {claim.line})\n{excerpt}")
    ft = config.fact_types[fact_type]
    system = CONFIRM_SYSTEM.format(
        name=fact_type, describe=ft.describe, known=", ".join(f.name for f in known) or "(none)"
    )
    response, _ = ask(
        router,
        "read",
        f"Document: {doc}\n\n" + "\n\n".join(shown),
        system=system,
        json_schema=CONFIRM_SCHEMA,
        prompt_version=CONFIRM_VERSION,
        max_tokens=300 + 150 * len(unknown),
    )
    if response is None:
        return  # no usable answer: the mentions stay (a finding a person can judge)
    # Models often copy the header they were shown ("offset (line 6)"): an answer is matched
    # to its mention by name and line, or by name alone.
    by_line: dict[tuple[str, int], dict[str, Any]] = {}
    by_name: dict[str, dict[str, Any]] = {}
    for a in (response.data or {}).get("answers", []):
        if not isinstance(a, dict):
            continue
        said = _SAID_LINE.fullmatch(str(a.get("name", "")).strip())
        if said is None:
            continue
        if said.group(2):
            by_line[(said.group(1).strip(), int(said.group(2)))] = a
        by_name.setdefault(said.group(1).strip(), a)
    for claim in unknown:
        answer = by_line.get((claim.name, claim.line)) or by_name.get(claim.name) or {}
        verdict = answer.get("verdict")
        if verdict in ("other", "outside"):
            # Something else, or an item the project does not define (LS_COLORS, which a
            # library reads): not one the docs should drop.
            claims.claims.remove(claim)
        elif verdict == "known" and _plain_word(claim.name):
            # A plain word for a current item (`Images` for `Image`): a mention of it. A flag
            # or code name is written exactly, so `--blocks` is the old name of `--blocksize`.
            same = match_fact(str(answer.get("same_as", "")), known)
            if same is not None:
                claims.claims.remove(claim)
                claims.add(Claim(claim.doc, claim.fact_type, claim.line, same.name, claim.quote))


_SAID_LINE = re.compile(r"(.*?)(?:\s*\(line (\d+)\))?", re.S)


def _plain_word(name: str) -> bool:
    """Words as a sentence writes them (`Images`, `Lossless music`), not a flag, path or
    identifier."""
    return bool(re.fullmatch(r"[A-Za-z][a-z]*(?: [A-Za-z][a-z]*)*", name.strip()))


def _code_like(name: str) -> bool:
    """Names that cannot be ordinary words: with _, digits, or capitals inside."""
    return "_" in name or any(c.isdigit() for c in name) or any(c.isupper() for c in name[1:])


def exact_mentions(
    doc: str, fact_type: str, text: str, known: list[Fact], *, loose: bool = True
) -> list[Claim]:
    """Mentions of known names found by exact search, to back up the AI's reading.

    A name counts where it is code-formatted, or anywhere when it looks like an identifier
    (`kv_store`, `ConsumptionMonitoring`), so plain words such as "list" or "set" in a
    sentence are not mistaken for commands. The AI still finds old and loosely written names.
    Items named per parent or package (`run --refresh`, `build (@pinboard/core)`) are also
    found by their bare name in code (`--refresh` in the `run` section), as docs write them;
    which item a bare name is, is decided like any mention (by its section or line). So is
    a flag's negated form (`--no-sections` for `--sections`). `loose=False` searches the full
    names only (for removed items: another command's `--docs` is not the removed one).
    """
    names = {fact.name for fact in known}
    if loose:
        names |= {fact.bare for fact in known}
        names |= {f"--no-{name[2:]}" for name in names if name.startswith("--")}
    found = []
    for n, line in enumerate(text.splitlines(), 1):
        spans = " ".join(code_spans(line))
        for name in sorted(names):
            pattern = rf"(?<![A-Za-z0-9_-]){re.escape(name)}(?![A-Za-z0-9_-])"
            # An argument as a usage line shows it: `[pattern]`, `<path>` (fd's
            # "Usage: fd [OPTIONS] [pattern] [path]...").
            usage = rf"[\[<]{re.escape(name)}[\]>]"
            if (
                re.search(pattern, spans)
                or (_code_like(name) and re.search(pattern, line))
                or re.search(usage, line)
            ):
                found.append(Claim(doc, fact_type, n, name, line.strip()))
    return found
