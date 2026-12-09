"""Guardrail 2: a fact is kept only if its quote really is in the file, near the stated line."""

from __future__ import annotations

import re
from dataclasses import dataclass

from docnevis.llm.redact import redact
from docnevis.read.facts import normalize_name

# How far the stated line may be from where the quote really is before we search the file.
LINE_WINDOW = 3
# Lines around the quote in which the fact's name must appear.
NAME_WINDOW = 2
MIN_QUOTE_CHARS = 3


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class Checked:
    line: int  # where the quote really starts (may differ from what the model said)
    quote: str  # the quote as it appears in the file


def find_quote(quote: str, lines: list[str], near: int) -> int | None:
    """1-based line where the quote starts, preferring lines near `near`, or None."""
    target = _squash(quote)
    if len(target) < MIN_QUOTE_CHARS:
        return None
    span = max(1, quote.strip().count("\n") + 1)
    total = len(lines)

    hidden = "[REDACTED:" in target

    def matches(start: int) -> bool:
        window = " ".join(lines[start - 1 : start - 1 + span])
        # A quote may show a secret on the line as hidden (the model saw it hidden, or its
        # answer was cleaned): compare with the line hidden the same way.
        return target in _squash(window) or (hidden and target in _squash(redact(window)[0]))

    nearby = range(max(1, near - LINE_WINDOW), min(total, near + LINE_WINDOW) + 1)
    for start in sorted(nearby, key=lambda n: abs(n - near)):
        if matches(start):
            return start
    for start in range(1, total + 1):
        if matches(start):
            return start
    return None


_WORD = re.compile(r"[A-Za-z0-9]+")


def _words(text: str) -> list[str]:
    """Words of a text, also splitting identifiers like snake_case and kebab-case."""
    return [w.lower() for w in _WORD.findall(text)]


def has_whole_name(name: str, text: str) -> bool:
    """Whether the name appears in the text as whole words, not inside a longer word.

    "AvailabilityZone" matches "type AvailabilityZone struct" and "Availability Zone", but
    "ApplicationDeployment" does not match "ApplicationDeploymentReconciler".
    """
    key = normalize_name(name)
    if not key:
        # Only symbols (`{/.}`): the name exactly, not inside a longer run of symbols.
        bare = name.strip(" `")
        return (
            bool(bare)
            and re.search(rf"(?<![^\s\w\"'`(\[]){re.escape(bare)}(?![^\s\w\"'`)\],.:;])", text)
            is not None
        )
    words = _words(text)
    for i in range(len(words)):
        joined = ""
        for word in words[i:]:
            joined += word
            if joined == key:
                return True
            if not key.startswith(joined):
                break
    return False


def names_item(name: str, text: str) -> bool:
    """Whether the text names the item as whole words; a flag ("--limit") only with its
    dashes, so the plain word "limit" is not a mention of the flag."""
    bare = name.strip(" `")
    if bare.startswith("-"):
        return re.search(rf"(?<![\w-]){re.escape(bare)}(?![\w-])", text) is not None
    return has_whole_name(name, text)


def exact_name(name: str, text: str) -> bool:
    """Whether the text writes the item's name exactly (same letters and case, not inside a
    longer word or flag): what AI-written text that refers to an item does. "RENAME" is not
    in "kv_rename", "ID" not in "the given id", "--limit" not in "a limit"."""
    bare = name.strip(" `")
    return bool(bare) and re.search(rf"(?<![\w-]){re.escape(bare)}(?![\w-])", text) is not None


def part_of_longer_word(name: str, text: str) -> str | None:
    """A longer word in the text that contains the name, if any (for a helpful rejection)."""
    key = normalize_name(name)
    for word in _WORD.findall(text):
        if key and key in word.lower() and word.lower() != key:
            return str(word)
    return None


def check(name: str, quote: str, line: int, lines: list[str]) -> Checked | str:
    """Verify one piece of evidence. Returns the checked evidence, or why it was rejected."""
    if not name.strip():
        return "no name"
    start = find_quote(quote, lines, line)
    if start is None and "\n" in quote.strip():
        # A long quote with a slip in a later line (a dropped quote mark): its first lines,
        # as far as they really are in the file.
        parts = quote.strip().split("\n")
        for keep in range(len(parts) - 1, 0, -1):
            start = find_quote("\n".join(parts[:keep]), lines, line)
            if start is not None:
                quote = "\n".join(parts[:keep])
                break
    if start is None:
        return "quote not found in the file"
    span = max(1, quote.strip().count("\n") + 1)
    lo = max(0, start - 1 - NAME_WINDOW)
    hi = min(len(lines), start - 1 + span + NAME_WINDOW)
    if has_whole_name(name, quote) or has_whole_name(name, " ".join(lines[lo:hi])):
        # Quotes are kept (readings.json in the docs repo) and shown (PR summaries): never
        # with a secret in them.
        return Checked(line=start, quote=_squash(redact(quote)[0]))
    nested = _nested_key(name, lines, start - 1, start - 1 + span)
    if nested is not None:
        return Checked(line=nested, quote=_squash(redact(lines[nested - 1])[0]))
    if route_on_line(name, quote) or _prefixed_literal(name, quote, lines):
        return Checked(line=start, quote=_squash(redact(quote)[0]))
    longer = part_of_longer_word(name, quote)
    if longer is not None:
        return f"name {name!r} is only part of {longer!r} in the quote"
    below = _defined_below(name, quote, lines, start - 1 + span)
    if below is not None:
        # The quote is the comments or annotations above the item (kubebuilder markers, a
        # decorator): the proof is the line below them that names it.
        return Checked(line=below, quote=_squash(redact(lines[below - 1])[0]))
    return f"name {name!r} does not appear near the quote"


# Lines that only annotate what follows: comments, markers, decorators, attributes.
_ANNOTATION = ("//", "#", "/*", "*", "@", "--", ";", "<!--")
# How far below an annotation block the item it annotates may start.
ANNOTATION_LINES = 15


def _defined_below(name: str, quote: str, lines: list[str], after: int) -> int | None:
    """1-based line right below a quote made only of annotation lines that names the item,
    with nothing but more annotations in between; None otherwise."""
    if not all(q.strip().startswith(_ANNOTATION) for q in quote.strip().split("\n")):
        return None
    for i in range(after, min(len(lines), after + ANNOTATION_LINES)):
        text = lines[i].strip()
        if not text or text.startswith(_ANNOTATION):
            continue
        # The first line of code below: it must be the item's own definition.
        return i + 1 if has_whole_name(name, text) else None
    return None


# A key in an indented file (YAML, pretty-printed JSON): `  tag: v1`, `- name: x`, `"tag": 1`.
_KEY = re.compile(r"""^(\s*)(?:-\s+)?["']?([\w.-]+)["']?\s*:(?:\s|$)""")


def spells_nested_key(name: str, text: str) -> bool:
    """Whether an indented file (a Helm values.yaml) has the dotted key, also as a key left
    commented out (`# nodePort: 30081`): how such files show an optional value."""
    lines = text.split("\n")
    return _nested_key(name, lines, 0, len(lines), commented=True) is not None


def _nested_key(
    name: str, lines: list[str], first: int, end: int, *, commented: bool = False
) -> int | None:
    """1-based line in [first, end) whose key is the last part of a dotted name
    (`federation.image.tag`) and whose enclosing keys, by indentation, are the earlier parts
    from the top of the file: how YAML and JSON write a nested key, which no single line
    holds. With `commented`, the key's own line may be commented out."""
    parts = name.strip(" `").split(".")
    if len(parts) < 2 or not all(parts):
        return None
    for i in range(first, min(end, len(lines))):
        line = lines[i]
        if commented:
            line = re.sub(r"^(\s*)#\s?", r"\1", line)
        m = _KEY.match(line)
        if m is None or m.group(2) != parts[-1]:
            continue
        path, indent = [parts[-1]], len(m.group(1))
        for j in range(i - 1, -1, -1):
            if indent == 0:
                break
            up = _KEY.match(lines[j])
            if up is None or len(up.group(1)) >= indent:
                continue
            # A key with a value on its own line is a leaf, not a section above this one.
            if lines[j].split(":", 1)[1].strip() not in ("", "{"):
                return None
            path.insert(0, up.group(2))
            indent = len(up.group(1))
        if indent == 0 and path == parts:
            return i + 1
    return None


# A path parameter as frameworks write it: `:id` (Express, Gin, echo), `<id>` or `<int:id>`
# (Flask), `{id}` (OpenAPI, FastAPI, Spring); names may have dashes (`:subs-id`).
_PARAM = re.compile(r":(\w[\w-]*)|<(?:\w+:)?(\w[\w-]*)>|\{(\w[\w-]*)\}")


def braces(path: str) -> str:
    """A route path with its parameters written `{id}`, as OpenAPI and most docs do."""
    return _PARAM.sub(lambda m: "{" + (m.group(1) or m.group(2) or m.group(3)) + "}", path)


ROUTE_METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS")
_ROUTE = re.compile(rf"^({'|'.join(ROUTE_METHODS)})\s+(/\S*)$", re.IGNORECASE)
_LITERAL = re.compile(r"""(["'`])([^"'`\n]*)\1""")


def route_on_line(name: str, text: str) -> bool:
    """Whether a route named `METHOD /path` is registered in the text: the method as a word
    (`router.POST(`, `@app.get(`, `methods=["PUT"]`) and the path as a string literal, its
    parameters written in any framework's way (`:id`, `<int:id>`, `{id}`). The code often
    registers it with a prefix variable between the two (`router.POST(baseURL+"/partner"`)."""
    m = _ROUTE.match(name.strip(" `"))
    if m is None:
        return False
    method, path = m.group(1), braces(m.group(2))
    if not re.search(rf"(?<![A-Za-z]){method}(?![A-Za-z])", text, re.IGNORECASE):
        return False
    return any(braces(lit.group(2)) == path for lit in _LITERAL.finditer(text))


def _prefixed_literal(name: str, quote: str, lines: list[str]) -> bool:
    """Whether the name is a string literal of the quoted line after a prefix that is a whole
    string literal of the same file, joined by `/`, `.`, `:`, `-` or `_`: a label key the code
    builds as prefix + "/" + key (`opg.ewbi.katalis.com/id` from "opg.ewbi.katalis.com" and
    `idLabel labelKey = "id"`)."""
    bare = name.strip(" `")
    file_literals: set[str] | None = None
    for lit in _LITERAL.finditer(quote):
        tail = lit.group(2)
        if not tail or not bare.endswith(tail) or len(bare) <= len(tail) + 1:
            continue
        sep = bare[-len(tail) - 1]
        if sep not in "/.:-_":
            continue
        if file_literals is None:
            file_literals = {m.group(2) for line in lines for m in _LITERAL.finditer(line)}
        if bare[: -len(tail) - 1] in file_literals:
            return True
    return False
