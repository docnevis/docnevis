"""Provider adapters, with the network and the CLI replaced by fakes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest

from docnevis.llm.anthropic import FALLBACK_BETA, AnthropicProvider
from docnevis.llm.base import (
    LLMError,
    ProviderUnavailable,
    RefusalError,
    Request,
    TemporaryError,
    Unreachable,
)
from docnevis.llm.local import (
    OllamaProvider,
    OpenAICompatProvider,
    context_window,
    is_local_url,
)

SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}

# --- Anthropic ---------------------------------------------------------------------------


def _message(text: str, stop_reason: str = "end_turn", model: str = "claude-opus-5-5") -> Any:
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category="cyber") if stop_reason == "refusal" else None,
        model=model,
        usage=SimpleNamespace(
            input_tokens=1000,
            output_tokens=100,
            cache_read_input_tokens=None,
            cache_creation_input_tokens=0,
        ),
    )


class FakeMessages:
    def __init__(self, reply: Any) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.reply

    def count_tokens(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(input_tokens=42)


def _anthropic(reply: Any) -> tuple[AnthropicProvider, FakeMessages, FakeMessages]:
    plain, beta = FakeMessages(reply), FakeMessages(reply)
    client = SimpleNamespace(messages=plain, beta=SimpleNamespace(messages=beta))
    return AnthropicProvider("claude", client=client), plain, beta  # type: ignore[arg-type]


def test_anthropic_opus_uses_fallback_schema_and_cached_system() -> None:
    provider, plain, beta = _anthropic(_message('{"n": 5}'))
    response = provider.complete(
        Request.single("claude-opus-5-5", "count", system="sys", json_schema=SCHEMA, effort="high")
    )
    assert response.data == {"n": 5}
    assert not plain.calls
    call = beta.calls[0]
    assert call["betas"] == [FALLBACK_BETA] and call["fallbacks"] == "default"
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert call["output_config"] == {
        "format": {"type": "json_schema", "schema": SCHEMA},
        "effort": "high",
    }
    assert "temperature" not in call
    assert response.usage.cost_usd == pytest.approx((1000 * 4 + 100 * 20) / 1_000_000)


def test_anthropic_haiku_has_no_fallback() -> None:
    provider, plain, beta = _anthropic(_message("hi", model="claude-haiku-5-5"))
    response = provider.complete(Request.single("claude-haiku-5-5", "hello"))
    assert response.text == "hi" and response.data is None
    assert plain.calls and not beta.calls
    assert "system" not in plain.calls[0] and "output_config" not in plain.calls[0]


def test_anthropic_refusal_and_truncation() -> None:
    provider, _, _ = _anthropic(_message("", stop_reason="refusal"))
    with pytest.raises(RefusalError, match="cyber"):
        provider.complete(Request.single("claude-opus-5-5", "x"))
    provider, _, _ = _anthropic(_message("partial", stop_reason="max_tokens"))
    with pytest.raises(LLMError, match="cut off"):
        provider.complete(Request.single("claude-haiku-5-5", "x"))


class _Raises:
    def __init__(self, error: Exception) -> None:
        self.error = error

    def create(self, **kwargs: Any) -> Any:
        raise self.error


def _anthropic_raising(error: Exception) -> AnthropicProvider:
    client = SimpleNamespace(messages=_Raises(error), beta=SimpleNamespace(messages=_Raises(error)))
    return AnthropicProvider("claude", client=client)  # type: ignore[arg-type]


def _status_error(cls: Any, status: int, headers: dict[str, str] | None = None) -> Exception:

    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(status, request=request, headers=headers or {})
    return cls(f"status {status}", response=response, body=None)  # type: ignore[no-any-return]


def test_anthropic_errors_that_are_worth_asking_again() -> None:
    import anthropic

    request = Request.single("claude-haiku-5-5", "x")
    limited = _status_error(anthropic.RateLimitError, 429, {"retry-after": "9"})
    with pytest.raises(TemporaryError, match="rate limited") as raised:
        _anthropic_raising(limited).complete(request)
    assert raised.value.retry_after == 9.0
    overloaded = _status_error(anthropic.InternalServerError, 529)
    with pytest.raises(TemporaryError, match="529"):
        _anthropic_raising(overloaded).complete(request)
    timeout = anthropic.APITimeoutError(httpx2.Request("POST", "https://api.anthropic.com"))
    with pytest.raises(TemporaryError) as raised:
        _anthropic_raising(timeout).complete(request)
    assert raised.value.timeout
    offline = anthropic.APIConnectionError(request=httpx2.Request("POST", "https://x"))
    with pytest.raises(Unreachable, match="cannot reach the Anthropic API"):
        _anthropic_raising(offline).complete(request)
    # Not worth asking again: a bad request stays a plain error.
    bad = _status_error(anthropic.BadRequestError, 400)
    with pytest.raises(LLMError) as raised:
        _anthropic_raising(bad).complete(request)
    assert not isinstance(raised.value, TemporaryError)


def test_missing_credentials_at_the_first_request_say_what_to_do() -> None:
    import anthropic

    missing = anthropic.CredentialsError("Credentials file not found (profile 'default').")
    with pytest.raises(ProviderUnavailable, match="Set ANTHROPIC_API_KEY"):
        _anthropic_raising(missing).complete(Request.single("claude-haiku-5-5", "x"))


def test_the_anthropic_sdk_does_not_retry_on_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert AnthropicProvider("claude").client.max_retries == 0


def test_anthropic_count_tokens_and_no_embeddings() -> None:
    provider, plain, _ = _anthropic(_message(""))
    assert provider.count_tokens(Request.single("claude-opus-5-5", "x", system="s")) == 42
    assert "max_tokens" not in plain.calls[0]
    with pytest.raises(LLMError, match="embeddings"):
        provider.embed("m", ["x"])


def test_anthropic_without_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    # Seen in the single program's first try on a runner with no key: the SDK raises a
    # TypeError before sending anything, which DocNevis reported as a bug of its own.
    provider = AnthropicProvider("claude")
    with pytest.raises(ProviderUnavailable, match="Set ANTHROPIC_API_KEY"):
        provider.complete(Request.single("claude-haiku-5-5", "x"))


# --- Ollama and OpenAI-compatible ---------------------------------------------------------


def _http(handler):  # type: ignore[no-untyped-def]
    return httpx2.Client(base_url="http://localhost:11434", transport=httpx2.MockTransport(handler))


def test_ollama_chat_with_schema() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        assert request.url.path == "/api/chat"
        return httpx2.Response(
            200,
            json={
                "message": {"role": "assistant", "content": '{\n "n": 5\n}'},
                "prompt_eval_count": 32,
                "eval_count": 11,
                "done_reason": "stop",
            },
        )

    provider = OllamaProvider("local", "http://localhost:11434", client=_http(handler))
    response = provider.complete(
        Request.single("qwen3.5:4b", "count", system="json only", json_schema=SCHEMA)
    )
    assert response.data == {"n": 5} and response.usage.input_tokens == 32
    body = seen[0]
    assert body["format"] == SCHEMA and body["think"] is False and body["stream"] is False
    assert body["options"]["num_ctx"] == 32768  # prompt + room for a 16,000-token answer
    assert "num_thread" not in body["options"]
    assert body["messages"][0] == {"role": "system", "content": "json only"}
    assert provider.is_local


def test_ollama_errors_and_models() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/tags":
            return httpx2.Response(200, json={"models": [{"name": "qwen3.5:4b"}]})
        if request.url.path == "/api/embed":
            return httpx2.Response(200, json={"embeddings": [[0.1, 0.2]]})
        return httpx2.Response(404, text="model not found")

    provider = OllamaProvider("local", "http://localhost:11434", client=_http(handler))
    assert provider.list_models() == ["qwen3.5:4b"]
    assert provider.embed("embeddinggemma", ["x"]) == [[0.1, 0.2]]
    with pytest.raises(LLMError, match="404"):
        provider.complete(Request.single("nope", "x"))

    def down(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused")

    provider = OllamaProvider("local", "http://localhost:11434", client=_http(down))
    with pytest.raises(ProviderUnavailable):
        provider.complete(Request.single("m", "x"))


def test_http_errors_that_are_worth_asking_again() -> None:
    def busy(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(503, headers={"Retry-After": "4"}, text="loading model")

    provider = OllamaProvider("local", "http://localhost:11434", client=_http(busy))
    with pytest.raises(TemporaryError, match="503") as raised:
        provider.complete(Request.single("m", "x"))
    assert raised.value.retry_after == 4.0

    def slow(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("slow")

    provider = OllamaProvider("local", "http://localhost:11434", client=_http(slow))
    with pytest.raises(TemporaryError) as raised:
        provider.complete(Request.single("m", "x"))
    assert raised.value.timeout

    def dropped(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.RemoteProtocolError("server disconnected")

    provider = OllamaProvider("local", "http://localhost:11434", client=_http(dropped))
    with pytest.raises(TemporaryError, match="broke"):
        provider.complete(Request.single("m", "x"))

    def down(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused")

    provider = OllamaProvider("local", "http://localhost:11434", client=_http(down))
    with pytest.raises(Unreachable):
        provider.complete(Request.single("m", "x"))


def test_openai_compatible() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(json.loads(request.content))
        if request.url.path.endswith("/embeddings"):
            return httpx2.Response(200, json={"data": [{"embedding": [1.0]}]})
        return httpx2.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"n": 7}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 3},
            },
        )

    client = httpx2.Client(
        base_url="http://gpu-box.lan:8000/v1", transport=httpx2.MockTransport(handler)
    )
    provider = OpenAICompatProvider("vllm", "http://gpu-box.lan:8000/v1", client=client)
    assert not provider.is_local
    response = provider.complete(Request.single("m", "x", json_schema=SCHEMA))
    assert response.data == {"n": 7} and response.usage.output_tokens == 3
    assert seen[0]["response_format"]["json_schema"]["schema"] == SCHEMA
    assert provider.embed("e", ["x"]) == [[1.0]]


@pytest.mark.parametrize(
    ("url", "local"),
    [
        ("http://localhost:11434", True),
        ("http://127.0.0.1:8080/v1", True),
        ("http://[::1]:11434", True),
        ("https://openrouter.ai/api/v1", False),
        ("http://192.168.1.5:11434", True),  # a team's model server on the private network
        ("http://10.0.0.7:8000/v1", True),
        ("http://172.20.1.1:11434", True),
        ("http://[fd12::1]:11434", True),
        ("http://172.32.0.1:11434", False),  # just outside 172.16/12
        ("http://8.8.8.8:11434", False),
        ("http://0.0.0.0:11434", False),
    ],
)
def test_is_local_url(url: str, local: bool) -> None:
    assert is_local_url(url, resolve=lambda host: ["93.184.216.34"]) is local


def test_a_host_name_counts_as_local_only_when_all_its_addresses_are() -> None:
    assert is_local_url("http://models.lan:11434", resolve=lambda h: ["192.168.1.20"])
    assert not is_local_url("http://models.lan", resolve=lambda h: ["10.0.0.2", "93.184.216.34"])
    assert not is_local_url("http://models.lan", resolve=lambda h: [])

    def fails(host: str) -> list[str]:
        raise OSError("no such host")

    assert not is_local_url("http://nosuchhost.invalid", resolve=fails)


def test_a_local_server_is_reached_without_the_environment_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    local = OllamaProvider("local", "http://192.168.1.20:11434")
    assert local.is_local and local._client._trust_env is False


def test_ollama_context_window_fits_the_prompt() -> None:
    small = Request.single("m", "hi", max_tokens=4096)
    assert context_window(small) == 8192
    big = Request.single("m", "x" * 70_000, max_tokens=4096)  # ~20,000 tokens
    assert context_window(big) == 32768  # next power of two above ~24,600


def test_a_named_key_variable_that_is_not_set_is_missing_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from docnevis.config import ProviderConfig
    from docnevis.llm.base import MissingCredentials
    from docnevis.llm.router import build_provider

    monkeypatch.delenv("MY_SERVER_KEY", raising=False)
    cfg = ProviderConfig(
        type="openai-compatible", base_url="http://gpu:8000/v1", api_key_env="MY_SERVER_KEY"
    )
    with pytest.raises(MissingCredentials, match="MY_SERVER_KEY is not set"):
        build_provider("srv", cfg)
    monkeypatch.setenv("MY_SERVER_KEY", "k")
    assert build_provider("srv", cfg) is not None
