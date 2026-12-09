"""Provider-neutral types shared by every LLM adapter."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

Role = Literal["user", "assistant"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str


@dataclass(frozen=True)
class Request:
    """One model call.

    Everything that shapes the answer lives here, so a request can be hashed into a cache key.
    """

    model: str
    messages: tuple[Message, ...]
    system: str = ""
    max_tokens: int = 16000
    # When set, the provider must return JSON matching this schema in Response.data.
    json_schema: dict[str, Any] | None = None
    # Claude only; local providers ignore it.
    effort: Effort | None = None
    # Bump when a prompt template changes so old cached answers are not reused.
    prompt_version: str = "v1"

    @classmethod
    def single(
        cls,
        model: str,
        prompt: str,
        *,
        system: str = "",
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 16000,
        effort: Effort | None = None,
        prompt_version: str = "v1",
    ) -> Request:
        return cls(
            model=model,
            messages=(Message("user", prompt),),
            system=system,
            max_tokens=max_tokens,
            json_schema=json_schema,
            effort=effort,
            prompt_version=prompt_version,
        )

    def text_size(self) -> int:
        return len(self.system) + sum(len(m.content) for m in self.messages)

    def cache_key(self, provider_kind: str) -> str:
        payload = {"provider": provider_kind, **asdict(self)}
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens
        self.cost_usd += other.cost_usd


@dataclass
class Response:
    text: str
    data: Any = None
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    stop_reason: str = ""
    # True when DocNevis served the answer from its own disk cache (no model call, no cost).
    cached: bool = False


class LLMError(Exception):
    """A model call failed in a way the caller should report."""


class BadAnswer(LLMError):
    """The model answered, but the answer cannot be used: cut off at the answer limit (a small
    model can repeat itself until it runs out), or not the JSON that was asked for. One bad
    answer is one rejected answer: callers retry once and then skip the item, never the run."""


class ProviderUnavailable(LLMError):
    """The provider cannot be used at all (missing CLI, no credentials, server down)."""


class MissingCredentials(ProviderUnavailable):
    """No key, token or profile for a provider at all. In GitHub Actions that is often a pull
    request from Dependabot or a fork, which GitHub gives no repository secrets."""


class TemporaryError(LLMError):
    """A call that may work when it is made again a little later: rate limited, overloaded,
    a server error or a dropped connection (`timeout`: the request took too long). The router
    asks again with growing waits, or after `retry_after` seconds when the server says so."""

    def __init__(
        self, message: str, *, retry_after: float | None = None, timeout: bool = False
    ) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.timeout = timeout


class Unreachable(ProviderUnavailable):
    """The server did not answer at all (not running, no network). Asked again briefly: it
    may be restarting, but usually it is not running."""


def retry_after(headers: Any) -> float | None:
    """Seconds a server asks the client to wait (Retry-After, or retry-after-ms), if any."""
    if headers is None:
        return None
    try:
        if (ms := headers.get("retry-after-ms")) is not None:
            return max(0.0, float(ms) / 1000)
        if (seconds := headers.get("retry-after")) is not None:
            return max(0.0, float(seconds))
    except (TypeError, ValueError):
        return None  # an HTTP date: wait as usual
    return None


class RefusalError(LLMError):
    """The model declined the request."""


class BudgetExceeded(LLMError):
    """The run would go over its configured cost or token limit."""


class PrivacyViolation(LLMError):
    """A remote provider was requested while privacy is local-only."""


class LLMProvider(Protocol):
    name: str
    kind: str
    is_local: bool

    def complete(self, request: Request) -> Response: ...

    def embed(self, model: str, texts: list[str]) -> list[list[float]]: ...

    def count_tokens(self, request: Request) -> int: ...


# Rough characters-per-token ratio for code and English prose. Only used for estimates;
# the Anthropic adapter asks the API for exact counts.
CHARS_PER_TOKEN = 3.5


def estimate_tokens(text_or_size: str | int) -> int:
    size = text_or_size if isinstance(text_or_size, int) else len(text_or_size)
    return math.ceil(size / CHARS_PER_TOKEN)


def parse_json(text: str) -> Any:
    """Parse a model's JSON answer, tolerating a Markdown code fence around it."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[1] if "\n" in stripped else ""
        stripped = stripped.rsplit("```", 1)[0]
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as e:
        raise BadAnswer(f"model did not return valid JSON: {e}") from e
