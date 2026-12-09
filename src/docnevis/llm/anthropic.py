"""Claude through the Anthropic API (API key or `ant auth login` profile)."""

from __future__ import annotations

import logging
from typing import Any, cast

import anthropic
from anthropic.types.messages.batch_create_params import Request as BatchRequest

from docnevis.llm import pricing
from docnevis.llm.base import (
    BadAnswer,
    LLMError,
    MissingCredentials,
    ProviderUnavailable,
    RefusalError,
    Request,
    Response,
    TemporaryError,
    Unreachable,
    Usage,
    parse_json,
    retry_after,
)

# Statuses worth asking again: timeout, conflict, rate limit, server errors (529: overloaded).
RETRY_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504, 529})

# Models that accept the server-side refusal fallback ("default" form). Haiku has none.
FALLBACK_MODELS = frozenset(
    {"claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
)
FALLBACK_BETA = "server-side-fallback-2026-07-01"
NO_CREDENTIALS = "Set ANTHROPIC_API_KEY or run `ant auth login`."

# The SDK says once per run that ANTHROPIC_API_KEY wins over its other ways of finding
# credentials (a profile, federation). For DocNevis that is the intended setup, and the line
# only confuses people; real credential errors are reported as DocNevis's own messages.
logging.getLogger("anthropic.lib.credentials").setLevel(logging.ERROR)


def _api_hint(status: int) -> str:
    """What to do after an API error that asking again does not fix."""
    if status == 400:
        return (
            ". The request was not accepted; if it is too large, lower max_input_tokens for "
            "that route in .docnevis.yml"
        )
    if status == 403:
        return ". The key may lack access to this model; check it at console.anthropic.com"
    if status == 413:
        return ". The request is too large: lower max_input_tokens for that route in .docnevis.yml"
    return ""


# Batch requests are billed at half the standard price.
BATCH_PRICE = 0.5


class AnthropicProvider:
    kind = "anthropic"
    is_local = False

    def __init__(self, name: str, client: anthropic.Anthropic | None = None) -> None:
        self.name = name
        self._client = client

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            try:
                # No retries inside the SDK: DocNevis asks again itself, the same way for every
                # provider, and says when it waits.
                self._client = anthropic.Anthropic(max_retries=0)
            except anthropic.AnthropicError as e:
                raise MissingCredentials(
                    f"{self.name}: no Anthropic credentials found. {NO_CREDENTIALS}"
                ) from e
        return self._client

    def _params(self, request: Request) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
        }
        if request.system:
            # The system prompt is the stable prefix, so it is marked for caching. With the
            # output schema it is about 800 tokens or more, past the minimum (512 on current
            # models): measured, about a third of a reading step's input is read from cache.
            params["system"] = [
                {"type": "text", "text": request.system, "cache_control": {"type": "ephemeral"}}
            ]
        output_config: dict[str, Any] = {}
        if request.json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": request.json_schema}
        if request.effort is not None:
            output_config["effort"] = request.effort
        if output_config:
            params["output_config"] = output_config
        return params

    def complete(self, request: Request) -> Response:
        params = self._params(request)

        def create() -> Any:
            if request.model in FALLBACK_MODELS:
                return self.client.beta.messages.create(
                    betas=[FALLBACK_BETA], fallbacks="default", **params
                )
            return self.client.messages.create(**params)

        return self._response(self._call(create, request.model), request)

    def _call(self, call: Any, model: str = "") -> Any:
        """Make an API call, with its errors as DocNevis's kinds (temporary ones are asked
        again by the router)."""
        try:
            return call()
        except anthropic.AuthenticationError as e:
            raise ProviderUnavailable(
                f"{self.name}: invalid Anthropic credentials. Check ANTHROPIC_API_KEY (a key "
                "from console.anthropic.com), or run `ant auth login`."
            ) from e
        except anthropic.NotFoundError as e:
            raise LLMError(
                f"{self.name}: unknown model {model!r}. Fix the model in llm.route in "
                ".docnevis.yml (e.g. claude-haiku-5-5); `docnevis doctor --ping` tries every route."
            ) from e
        except anthropic.RateLimitError as e:
            raise TemporaryError(
                f"{self.name}: rate limited (HTTP 429)", retry_after=retry_after(e.response.headers)
            ) from e
        except anthropic.APIStatusError as e:
            message = f"{self.name}: API error {e.status_code}: {e.message}"
            if e.status_code in RETRY_STATUSES:
                raise TemporaryError(message, retry_after=retry_after(e.response.headers)) from e
            raise LLMError(message + _api_hint(e.status_code)) from e
        except anthropic.APITimeoutError as e:
            raise TemporaryError(f"{self.name}: the request timed out", timeout=True) from e
        except anthropic.APIConnectionError as e:
            raise Unreachable(f"{self.name}: cannot reach the Anthropic API") from e
        except anthropic.AnthropicError as e:
            # Credentials are read when the first request is made (a profile file, a key).
            raise MissingCredentials(f"{self.name}: {e} {NO_CREDENTIALS}") from e
        except TypeError as e:
            # With no key, token or profile at all, the SDK raises a TypeError ("Could not
            # resolve authentication method") before sending anything.
            if "authentication method" not in str(e):
                raise
            raise MissingCredentials(
                f"{self.name}: no Anthropic credentials found. {NO_CREDENTIALS}"
            ) from e

    def _response(self, message: Any, request: Request, *, batch: bool = False) -> Response:
        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise RefusalError(f"{self.name}: the model declined (category: {category})")
        if message.stop_reason == "max_tokens":
            raise BadAnswer(f"{self.name}: answer was cut off at max_tokens={request.max_tokens}")

        text = "".join(block.text for block in message.content if block.type == "text")
        usage = Usage(
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            cache_read_tokens=message.usage.cache_read_input_tokens or 0,
            cache_write_tokens=message.usage.cache_creation_input_tokens or 0,
        )
        usage.cost_usd = pricing.cost(message.model, usage) * (BATCH_PRICE if batch else 1.0)
        return Response(
            text=text,
            data=parse_json(text) if request.json_schema is not None else None,
            usage=usage,
            model=message.model,
            stop_reason=message.stop_reason or "",
        )

    # --- batches (half price; see docnevis.llm.batch) ------------------------------------

    def submit_batch(self, items: list[tuple[str, Request]]) -> str:
        """Send requests as one batch (custom ids: the keys). A batch request cannot use the
        refusal fallback, so it goes without it."""
        requests = [
            BatchRequest(custom_id=key, params=cast(Any, self._params(request)))
            for key, request in items
        ]
        batch = self._call(lambda: self.client.messages.batches.create(requests=requests))
        return str(batch.id)

    def batch_progress(self, batch_id: str) -> tuple[bool, int, int]:
        batch = self._call(lambda: self.client.messages.batches.retrieve(batch_id))
        counts = batch.request_counts
        done = counts.succeeded + counts.errored + counts.canceled + counts.expired
        return batch.processing_status == "ended", done, done + counts.processing

    def batch_results(
        self, batch_id: str, requests: dict[str, Request]
    ) -> dict[str, Response | LLMError]:
        results: dict[str, Response | LLMError] = {}
        for item in self._call(lambda: list(self.client.messages.batches.results(batch_id))):
            request = requests.get(item.custom_id)
            if request is None:
                continue
            outcome = item.result
            if outcome.type == "succeeded":
                try:
                    results[item.custom_id] = self._response(outcome.message, request, batch=True)
                except LLMError as e:
                    results[item.custom_id] = e
            elif outcome.type == "errored":
                kind = getattr(getattr(outcome.error, "error", outcome.error), "type", "")
                message = f"{self.name}: batch request failed ({kind or 'error'})"
                invalid = "invalid_request" in str(kind)
                results[item.custom_id] = LLMError(message) if invalid else TemporaryError(message)
            elif outcome.type == "expired":
                results[item.custom_id] = TemporaryError(
                    f"{self.name}: batch {batch_id} expired before this request ran"
                )
            else:
                results[item.custom_id] = LLMError(f"{self.name}: batch {batch_id} was canceled")
        return results

    def count_tokens(self, request: Request) -> int:
        params = self._params(request)
        params.pop("max_tokens")
        try:
            result = self.client.messages.count_tokens(**params)
        except anthropic.AnthropicError as e:
            raise LLMError(f"{self.name}: token counting failed: {e}. Run again.") from e
        return result.input_tokens

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        raise LLMError(
            f"{self.name}: the Anthropic API has no embeddings endpoint; "
            "route `embed` to a local provider"
        )
