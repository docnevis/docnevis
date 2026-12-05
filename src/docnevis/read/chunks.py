"""Guardrail 3: split a file into numbered parts that each fit one model request."""

from __future__ import annotations

from dataclasses import dataclass

from docnevis.llm.base import CHARS_PER_TOKEN, estimate_tokens

# Lines repeated at the start of the next part, so a definition cut at a boundary is seen whole.
OVERLAP_LINES = 10


@dataclass(frozen=True)
class Chunk:
    path: str
    first: int  # 1-based first line
    last: int  # 1-based last line
    text: str  # numbered lines, e.g. "  12 | func main() {"
    index: int
    total: int

    @property
    def label(self) -> str:
        part = f", part {self.index} of {self.total}" if self.total > 1 else ""
        return f"{self.path} (lines {self.first}-{self.last}{part})"


def number_lines(lines: list[str], first: int) -> list[str]:
    width = len(str(first + len(lines)))
    return [f"{n:>{width}} | {line}" for n, line in enumerate(lines, start=first)]


# A line longer than one part (minified code, one-line JSON) is cut into pieces that repeat
# this many characters of the piece before, so a name cut at the edge is seen whole.
OVERLAP_CHARS = 200


def _pieces(line: str, budget_tokens: int) -> list[str]:
    """A line as pieces that each fit the budget (most lines are one piece)."""
    size = max(400, int(budget_tokens * CHARS_PER_TOKEN) - 20)
    if len(line) <= size:
        return [line]
    step = size - OVERLAP_CHARS
    return [line[i : i + size] for i in range(0, len(line) - OVERLAP_CHARS, step)]


def split_file(path: str, text: str, budget_tokens: int) -> list[Chunk]:
    """Cut a file into parts of whole lines, each at most `budget_tokens`. A line longer than
    a part is cut into pieces, each shown with its line number (every piece is part of the
    real line, so a quote from it passes the proof check)."""
    lines = text.splitlines()
    if not lines:
        return []
    # (line number, text) units: whole lines, or the pieces of a very long one.
    units = [
        (n, piece) for n, line in enumerate(lines, 1) for piece in _pieces(line, budget_tokens)
    ]
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < len(units):
        end, used = start, 0
        while end < len(units):
            cost = estimate_tokens(len(units[end][1]) + 10)
            if end > start and used + cost > budget_tokens:
                break
            used += cost
            end += 1
        ranges.append((start, end))
        if end >= len(units):
            break
        start = max(start + 1, end - OVERLAP_LINES)
    total = len(ranges)
    width = len(str(len(lines) + 1))
    return [
        Chunk(
            path=path,
            first=units[a][0],
            last=units[b - 1][0],
            text="\n".join(f"{n:>{width}} | {piece}" for n, piece in units[a:b]),
            index=i,
            total=total,
        )
        for i, (a, b) in enumerate(ranges, 1)
    ]
