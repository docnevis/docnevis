"""Small helpers for text people read: counts with the right plural, lists joined with "and",
times and costs in a readable form."""

from __future__ import annotations

from pathlib import Path

# Plurals that are not the word plus "s".
_IRREGULAR = {"entry": "entries", "is": "are", "has": "have", "was": "were", "this": "these"}


def plural(count: int, word: str, many: str | None = None) -> str:
    """'1 finding', '2 findings', '0 findings'; `many` for a plural that is not word + s."""
    if count == 1:
        return f"1 {word}"
    if many is None:
        many = _IRREGULAR.get(word)
    if many is None:
        if word.endswith(("s", "x", "ch", "sh")):
            many = word + "es"
        elif word.endswith("y") and word[-2:-1] not in ("a", "e", "o", "u"):
            many = word[:-1] + "ies"
        else:
            many = word + "s"
    return f"{count:,} {many}"


def joined(items: list[str], limit: int = 0) -> str:
    """'a', 'a and b', 'a, b and c'; with `limit`, 'a, b, c and 4 more'."""
    if limit and len(items) > limit:
        shown = items[:limit]
        return ", ".join(shown) + f" and {len(items) - limit} more"
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def duration(seconds: float) -> str:
    """'3 s', '2 min 5 s', '1 h 4 min'."""
    s = round(seconds)
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min" + (f" {s % 60} s" if s % 60 else "")
    return f"{s // 3600} h" + (f" {s % 3600 // 60} min" if s % 3600 // 60 else "")


def dollars(amount: float) -> str:
    """'$0', '$0.0049' (below a cent, so a small run is not '$0.00'), '$0.62'."""
    if amount <= 0:
        return "$0"
    return f"${amount:.4f}" if amount < 0.01 else f"${amount:.2f}"


def ai_use(
    calls: int,
    reused: int,
    cost: float,
    seconds: float | None = None,
    retries: int = 0,
    dropped: int = 0,
) -> str:
    """One line on what a command asked of the AI: '7 AI calls (25 answers reused), $0.05,
    38 s.' A dropped item is one the AI named that the code does not have."""
    head = plural(calls, "AI call") if calls else "No new AI calls"
    extra = [f"{plural(reused, 'answer')} reused"] if reused else []
    if retries:
        extra.append(f"{plural(retries, 'call')} asked again after an error")
    if extra:
        head += f" ({', '.join(extra)})"
    parts = [head, dollars(cost)]
    if seconds is not None:
        parts.append(duration(seconds))
    text = ", ".join(parts) + "."
    if dropped:
        text += f" Left out {plural(dropped, 'item')} the AI named that the code does not have."
    return text


def shown_path(path: Path | str) -> str:
    """A path as people want to read it: relative to the current folder when inside it."""
    p = Path(path)
    try:
        rel = p.resolve().relative_to(Path.cwd().resolve())
    except (ValueError, OSError):
        return str(p)
    return "." if str(rel) == "." else rel.as_posix()
