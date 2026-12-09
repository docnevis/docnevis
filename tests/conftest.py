from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from docnevis.config import ProviderConfig
from docnevis.llm.base import Request, Response, Usage


@dataclass
class FakeProvider:
    """Records requests and answers with canned responses."""

    name: str = "fake"
    kind: str = "fake"
    is_local: bool = True
    data: Any = None
    text: str = "ok"
    cost: float = 0.0
    requests: list[Request] = field(default_factory=list)

    def complete(self, request: Request) -> Response:
        self.requests.append(request)
        return Response(
            text=self.text,
            # `data` may be a function of the request, to script multi-call flows.
            data=self.data(request) if callable(self.data) else self.data,
            usage=Usage(input_tokens=10, output_tokens=5, cost_usd=self.cost),
            model=request.model,
        )

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        return [[0.0, 1.0] for _ in texts]

    def count_tokens(self, request: Request) -> int:
        return 1


def factory_for(provider: FakeProvider):  # type: ignore[no-untyped-def]
    def factory(name: str, cfg: ProviderConfig) -> FakeProvider:
        provider.name = name
        return provider

    return factory


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    """A small kubebuilder-style repo with docs, not under git."""
    root = tmp_path / "repo"
    (root / "api/v1").mkdir(parents=True)
    (root / "internal/controller").mkdir(parents=True)
    (root / "docs").mkdir()
    (root / "node_modules/x").mkdir(parents=True)
    (root / "README.md").write_text("# Sample operator\n\nManages widgets.\n")
    (root / "go.mod").write_text("module example.com/sample\n\ngo 1.24\n")
    (root / "api/v1/widget_types.go").write_text(
        "// +kubebuilder:object:root=true\ntype Widget struct {}\n"
    )
    (root / "api/v1/gadget_types.go").write_text(
        "// +kubebuilder:object:root=true\ntype Gadget struct {}\n"
    )
    (root / "internal/controller/widget_controller.go").write_text(
        "type WidgetReconciler struct {}\n"
    )
    (root / "docs/components.md").write_text(
        "# Components\n\n## Resources\n\n| Resource |\n|---|\n| Widget |\n\n"
        "```\n# not a heading\n```\n"
    )
    (root / "node_modules/x/index.js").write_text("ignored\n")
    (root / "logo.png").write_bytes(b"\x89PNG\x00\x00binary")
    return root


@contextmanager
def fake_plugin(**settings: Any) -> Iterator[str]:
    """A provider plugin registered for the test, answering like FakeProvider."""
    from docnevis.llm.plugins import _REGISTRY, ProviderPlugin, register_provider

    kind = "test-plugin"
    register_provider(ProviderPlugin(type=kind, build=lambda name, cfg: FakeProvider(), **settings))
    try:
        yield kind
    finally:
        _REGISTRY.pop(kind, None)


@pytest.fixture(autouse=True)
def _no_docnevis_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests do not see the developer's own settings (provider overrides, plugins)."""
    import os

    for name in list(os.environ):
        if name.startswith("DOCNEVIS_PROVIDER_") or name == "DOCNEVIS_PLUGINS":
            monkeypatch.delenv(name)
