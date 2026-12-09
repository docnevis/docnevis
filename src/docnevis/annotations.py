"""GitHub annotations for the open findings: each shows on its line in a pull request's
"Files changed" view (and in the check's summary when its file is not in the diff).

They are workflow commands printed by the step that runs DocNevis (`::error file=...,line=...`),
so they need no API token or extra permission. GitHub shows at most 10 errors and 10 warnings
per step; the rest are counted in one notice that points to the job summary.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from docnevis.impact import Finding
from docnevis.read.facts import FactSet, identity
from docnevis.report import TITLES, describe
from docnevis.words import plural

# GitHub shows this many annotations of each level per step.
SHOWN_PER_LEVEL = 10


@dataclass(frozen=True)
class Annotation:
    level: str  # error | warning | notice
    title: str
    message: str
    file: str = ""
    line: int = 0
    end_line: int = 0

    def command(self) -> str:
        props = [f"title={_property(self.title)}"]
        if self.file:
            props.insert(0, f"file={_property(self.file)}")
            if self.line:
                props.insert(1, f"line={self.line}")
                if self.end_line > self.line:
                    props.insert(2, f"endLine={self.end_line}")
        return f"::{self.level} {','.join(props)}::{_data(self.message)}"


def _data(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _property(text: str) -> str:
    return _data(text).replace(":", "%3A").replace(",", "%2C")


def _level(finding: Finding) -> str:
    # A list in prose may leave items out on purpose: a warning for a person to judge.
    if finding.kind == "incomplete" and finding.block == "prose":
        return "warning"
    return "error"


def finding_annotations(
    findings: list[Finding],
    facts: FactSet,
    where: Callable[[str], str],
) -> list[Annotation]:
    """Annotations for the open findings. `where` turns a doc path (as findings name it) or
    a code file into a path relative to the workspace."""
    out: list[Annotation] = []
    for finding in findings:
        if finding.accepted:
            continue
        title = f"DocNevis: {TITLES.get(finding.kind, finding.kind)}"
        message = describe(finding).replace("`", "")
        level = _level(finding)
        if finding.doc:
            out.append(
                Annotation(level, title, message, where(finding.doc), finding.first, finding.last)
            )
        elif finding.kind == "undocumented":
            # On the item's definition: often a line the pull request itself adds.
            for name in finding.names:
                fact = next(
                    (
                        f
                        for f in facts.of_type(finding.fact_type)
                        if identity(f.name) == identity(name)
                    ),
                    None,
                )
                evidence = fact.evidence[0] if fact is not None and fact.evidence else None
                if evidence is None:
                    out.append(Annotation(level, title, message))
                    continue
                text = f"No mapped doc mentions {finding.fact_type} {name}."
                out.append(Annotation(level, title, text, where(evidence.file), evidence.line))
        else:
            out.append(Annotation(level, title, message))
    return out


def commands(found: list[Annotation]) -> list[str]:
    """The workflow commands to print: errors first, at most what GitHub shows per level,
    and a notice counting the rest."""
    shown: list[Annotation] = []
    hidden = 0
    for level in ("error", "warning"):
        same = [a for a in found if a.level == level]
        shown += same[:SHOWN_PER_LEVEL]
        hidden += max(0, len(same) - SHOWN_PER_LEVEL)
    lines = [a.command() for a in shown]
    if hidden:
        notice = Annotation(
            "notice",
            "DocNevis: more findings",
            f"{plural(hidden, 'more finding')} {'is' if hidden == 1 else 'are'} listed in the "
            "job summary.",
        )
        lines.append(notice.command())
    return lines


def relative_to(workspace: Path) -> Callable[[Path], str]:
    """A file's path as the workspace (GITHUB_WORKSPACE) sees it."""

    def rel(path: Path) -> str:
        try:
            return path.resolve().relative_to(workspace.resolve()).as_posix()
        except ValueError:
            return path.as_posix()

    return rel
