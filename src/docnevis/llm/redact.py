"""Hide secrets from text before it is sent to a remote model."""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from docnevis.llm.base import Message, Request, Response

# The end of a name that holds a secret: DB_PASSWORD, client_secret, GITHUB_TOKEN, api-key.
_SECRET_NAME = (
    r"(?:password|passwd|secret|api[_-]?key|access[_-]?key|private[_-]?key|secret[_-]?key"
    r"|auth[_-]?token|token|credentials?)\b"
)

# (label, pattern). A pattern with a group named "secret" redacts only that group. Specific
# token shapes come first; the assignment patterns catch the rest by the name they are given.
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "private-key",
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            re.DOTALL,
        ),
    ),
    ("aws-key-id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})")),
    ("gitlab-token", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}")),
    ("anthropic-key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}")),
    ("openai-key", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}")),
    ("stripe-key", re.compile(r"\b(?:sk|rk|pk)_(?:live|test)_[A-Za-z0-9]{16,}")),
    ("slack-token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    (
        "slack-webhook",
        re.compile(r"https://hooks\.slack\.com/services/[A-Za-z0-9]+/[A-Za-z0-9]+/[A-Za-z0-9]+"),
    ),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("google-oauth-secret", re.compile(r"\bGOCSPX-[A-Za-z0-9_-]{20,}")),
    ("npm-token", re.compile(r"\bnpm_[A-Za-z0-9]{36}\b")),
    ("pypi-token", re.compile(r"\bpypi-AgE[A-Za-z0-9_-]{50,}")),
    ("huggingface-token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("sendgrid-key", re.compile(r"\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
    (
        "azure-key",
        re.compile(r"(?i)\b(?:AccountKey|SharedAccessKey)=(?P<secret>[A-Za-z0-9+/=]{20,})"),
    ),
    # user:password@ in a URL (not a regex or a format string that happens to hold "://").
    (
        "url-password",
        re.compile(r"(?<=://)[\w.%+~-]+:(?P<secret>[^/\s@()\[\]{}?*^$|\\]+)(?=@)"),
    ),
    ("bearer-token", re.compile(r"(?i)\bBearer\s+(?P<secret>[A-Za-z0-9._~+/-]{20,}=*)")),
    (
        "assigned-secret",
        re.compile(
            # password = "...", "api_key": "...", API_TOKEN='...': a name that ends in a
            # secret word (not secretName, tokenUrl or max_tokens), then a quoted value.
            r"(?i)\b[\w.-]*?" + _SECRET_NAME + r"[\"']?\s*[:=]\s*[\"'](?P<secret>[^\"'\s]{8,})[\"']"
        ),
    ),
    (
        "assigned-secret",
        re.compile(
            # .env and YAML, unquoted: API_KEY=abc..., password: abc... (a value with a digit
            # and a letter, so that `password: required` or `token=TOKEN_NAME` stay; no
            # brackets, so that code such as `token = match.group(0)` stays).
            r"(?im)^[ \t-]*(?:export\s+)?[\w.-]*?" + _SECRET_NAME + r"\s*[:=][ \t]*"
            r"(?P<secret>(?=[^\s\"'#]*\d)(?=[^\s\"'#]*[A-Za-z])[^\s\"'#$<>{}()\[\]]{8,})[ \t]*$"
        ),
    ),
]


def redact(text: str) -> tuple[str, int]:
    """Return the text with secrets replaced, and how many were found."""
    count = 0
    for label, pattern in _PATTERNS:

        def _sub(match: re.Match[str], label: str = label) -> str:
            nonlocal count
            count += 1
            marker = f"[REDACTED:{label}]"
            if "secret" in match.groupdict():
                start, end = match.span("secret")
                offset = match.start()
                whole = match.group(0)
                return whole[: start - offset] + marker + whole[end - offset :]
            return marker

        text = pattern.sub(_sub, text)
    return text, count


def redact_request(request: Request) -> tuple[Request, int]:
    system, total = redact(request.system)
    messages = []
    for message in request.messages:
        content, n = redact(message.content)
        total += n
        messages.append(Message(message.role, content))
    if total == 0:
        return request, 0
    return replace(request, system=system, messages=tuple(messages)), total


def redact_data(value: Any) -> tuple[Any, int]:
    """A JSON-like value with secrets replaced in every string, and how many were found."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, list):
        total, items = 0, []
        for item in value:
            clean, n = redact_data(item)
            items.append(clean)
            total += n
        return items, total
    if isinstance(value, dict):
        total, out = 0, {}
        for key, item in value.items():
            clean, n = redact_data(item)
            out[key] = clean
            total += n
        return out, total
    return value, 0


def redact_response(response: Response) -> tuple[Response, int]:
    """A model's answer with secrets replaced. A local model reads the code as it is and may
    copy a key into what it writes (a card, a table value), which then goes into a docs PR."""
    text, found = redact(response.text)
    data, more = redact_data(response.data)
    if found + more == 0:
        return response, 0
    return replace(response, text=text, data=data), found + more
