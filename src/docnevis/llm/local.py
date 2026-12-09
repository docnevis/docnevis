"""Local and self-hosted models: Ollama's native API and any OpenAI-compatible server."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

import httpx2

from docnevis.llm.base import (
    BadAnswer,
    LLMError,
    ProviderUnavailable,
    Request,
    Response,
    TemporaryError,
    Unreachable,
    Usage,
    estimate_tokens,
    parse_json,
    retry_after,
)

# Statuses worth asking again: timeout, too many requests, server errors (a model server
# that is loading a model often answers 503).
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})

LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _inside(address: str) -> bool:
    """An address that never leaves the machine or the private network: loopback, the
    private ranges (10/8, 172.16/12, 192.168/16, fc00::/7) and link-local addresses."""
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback or ip.is_link_local or (ip.is_private and not ip.is_unspecified)


def is_local_url(url: str, resolve: Callable[[str], list[str]] | None = None) -> bool:
    """Whether a model server is on this machine or the private network (a team's own model
    server), so `privacy: local-only` may use it. A host name counts when every address it
    resolves to is such an address; a name that does not resolve does not count."""
    host = urlparse(url).hostname or ""
    if host in LOCAL_HOSTS or _inside(host):
        return True
    if not host or host.replace(".", "").isdigit() or ":" in host:
        return False  # an IP address outside the private ranges
    try:
        addresses = (resolve or _resolve)(host)
    except OSError:
        return False
    return bool(addresses) and all(_inside(a) for a in addresses)


def _resolve(host: str) -> list[str]:
    return sorted({str(info[4][0]) for info in socket.getaddrinfo(host, None)})


def context_window(request: Request) -> int:
    """Context size to ask Ollama for.

    Ollama's default context is small (a few thousand tokens) and it drops the start of
    longer prompts without an error, so the size must be set on every request.
    """
    needed = estimate_tokens(request.text_size()) + request.max_tokens + 512
    # Powers of two only: Ollama reloads the model whenever the context size changes,
    # so a few fixed sizes keep the model loaded across requests.
    size = 8192
    while size < needed:
        size *= 2
    return size


def _chat_messages(request: Request) -> list[dict[str, str]]:
    messages = [{"role": m.role, "content": m.content} for m in request.messages]
    if request.system:
        messages.insert(0, {"role": "system", "content": request.system})
    return messages


class _HttpProvider:
    kind = ""

    def __init__(
        self,
        name: str,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout: float = 600,
        client: httpx2.Client | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.is_local = is_local_url(self.base_url)
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        # A server on this machine or the private network is reached directly: a proxy from
        # the environment (HTTPS_PROXY) would carry the code outside it.
        self._client = client or httpx2.Client(
            base_url=self.base_url, timeout=timeout, headers=headers, trust_env=not self.is_local
        )

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            resp = self._client.post(path, json=body)
        except httpx2.ConnectError as e:
            raise Unreachable(
                f"{self.name}: cannot reach {self.base_url}. Is the server running (`ollama "
                "serve`)? Check base_url in .docnevis.yml"
            ) from e
        except httpx2.TimeoutException as e:
            raise TemporaryError(
                f"{self.name}: request to {self.base_url} timed out", timeout=True
            ) from e
        except httpx2.TransportError as e:
            raise TemporaryError(f"{self.name}: the connection to {self.base_url} broke") from e
        if resp.status_code >= 400:
            message = f"{self.name}: HTTP {resp.status_code}: {resp.text[:300]}"
            if resp.status_code in RETRY_STATUSES:
                raise TemporaryError(message, retry_after=retry_after(resp.headers))
            if resp.status_code == 404 and "model" in resp.text.lower():
                message += ". Pull the model (`ollama pull <model>`) or fix its name in llm.route"
            raise LLMError(message)
        data: dict[str, Any] = resp.json()
        return data

    def count_tokens(self, request: Request) -> int:
        return estimate_tokens(request.text_size())


class OllamaProvider(_HttpProvider):
    """Ollama's native API, which supports JSON-schema output and turning thinking off."""

    kind = "ollama"
    # CPU threads for the model; None lets Ollama decide (it often uses only a few cores).
    threads: int | None = None

    def complete(self, request: Request) -> Response:
        body: dict[str, Any] = {
            "model": request.model,
            "messages": _chat_messages(request),
            "stream": False,
            # Thinking is slow on CPU and not needed for extraction-style prompts.
            "think": False,
            "options": {
                "temperature": 0,
                "num_predict": request.max_tokens,
                "num_ctx": context_window(request),
            },
        }
        if self.threads is not None:
            body["options"]["num_thread"] = self.threads
        if request.json_schema is not None:
            body["format"] = request.json_schema
        out = self._post("/api/chat", body)
        text = str((out.get("message") or {}).get("content") or "")
        if out.get("done_reason") == "length":
            raise BadAnswer(f"{self.name}: answer was cut off at max_tokens={request.max_tokens}")
        return Response(
            text=text,
            data=parse_json(text) if request.json_schema is not None else None,
            usage=Usage(
                input_tokens=int(out.get("prompt_eval_count") or 0),
                output_tokens=int(out.get("eval_count") or 0),
            ),
            model=request.model,
            stop_reason=str(out.get("done_reason") or ""),
        )

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        out = self._post("/api/embed", {"model": model, "input": texts})
        embeddings: list[list[float]] = out.get("embeddings") or []
        return embeddings

    def list_models(self) -> list[str]:
        try:
            resp = self._client.get("/api/tags")
        except httpx2.ConnectError as e:
            raise ProviderUnavailable(
                f"{self.name}: cannot reach {self.base_url}. Is the server running (`ollama "
                "serve`)? Check base_url in .docnevis.yml"
            ) from e
        return [m["name"] for m in resp.json().get("models", [])]


class OpenAICompatProvider(_HttpProvider):
    """Any server speaking the OpenAI chat API: vLLM, LM Studio, llama.cpp, OpenRouter, ..."""

    kind = "openai-compatible"

    def complete(self, request: Request) -> Response:
        body: dict[str, Any] = {
            "model": request.model,
            "messages": _chat_messages(request),
            "max_tokens": request.max_tokens,
            "temperature": 0,
        }
        if request.json_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": request.json_schema, "strict": True},
            }
        out = self._post("/chat/completions", body)
        choices = out.get("choices") or []
        if not choices:
            raise LLMError(
                f"{self.name}: empty answer. Run again, or route this task to another model."
            )
        choice = choices[0]
        if choice.get("finish_reason") == "length":
            raise BadAnswer(f"{self.name}: answer was cut off at max_tokens={request.max_tokens}")
        text = str((choice.get("message") or {}).get("content") or "")
        raw = out.get("usage") or {}
        return Response(
            text=text,
            data=parse_json(text) if request.json_schema is not None else None,
            usage=Usage(
                input_tokens=int(raw.get("prompt_tokens") or 0),
                output_tokens=int(raw.get("completion_tokens") or 0),
            ),
            model=request.model,
            stop_reason=str(choice.get("finish_reason") or ""),
        )

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        out = self._post("/embeddings", {"model": model, "input": texts})
        return [item["embedding"] for item in out.get("data", [])]
