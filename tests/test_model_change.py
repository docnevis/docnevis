"""A new reading model: readings from the earlier one are kept until their file changes, and
everything is read again only on purpose (--reread)."""

from __future__ import annotations

from pathlib import Path

from docnevis.config import LLMConfig, default_llm
from docnevis.llm.router import Router
from docnevis.read.claims import read_claims
from docnevis.read.code import read_code
from docnevis.read.readings import Readings
from tests.conftest import FakeProvider, factory_for
from tests.test_check import CONFIG, DOC, _facts, _model

CODE = {
    "api/widget.go": "package api\n\ntype Widget struct {}\n",
    "api/gadget.go": "package api\n\ntype Gadget struct {}\n",
}


def _llm(read_model: str) -> LLMConfig:
    llm = default_llm()
    llm.route["read"].model = read_model
    return llm


def _read(
    tmp_path: Path, model: str, code: dict[str, str], readings: Readings
) -> tuple[set[str], FakeProvider]:
    provider = FakeProvider(data=_model)
    router = Router(_llm(model), tmp_path, use_cache=False, factory=factory_for(provider))
    facts, _ = read_code(router, list(code), code.__getitem__, CONFIG.fact_types, readings=readings)
    return {f.name for f in facts.facts.values()}, provider


def test_a_new_model_keeps_the_earlier_readings_until_their_file_changes(tmp_path: Path) -> None:
    readings = Readings()
    first, provider = _read(tmp_path, "old-model", CODE, readings)
    assert first == {"Widget", "Gadget"} and len(provider.requests) == 2

    # The model changes: nothing is read again just for that.
    stored = Readings.from_json(readings.to_json())
    again, provider = _read(tmp_path, "new-model", CODE, stored)
    assert again == first and provider.requests == []
    assert stored.model_changed and stored.read_with_before == "old-model"

    # One file changes: only it is read, with the new model; the other keeps its reading.
    changed = dict(CODE, **{"api/gadget.go": CODE["api/gadget.go"] + "\ntype Gizmo struct {}\n"})
    stored = Readings.from_json(readings.to_json())
    names, provider = _read(tmp_path, "new-model", changed, stored)
    assert names == {"Widget", "Gadget", "Gizmo"} and len(provider.requests) == 1
    assert provider.requests[0].model == "new-model"
    saved = Readings.from_json(stored.to_json())
    # The file says which models made what it keeps.
    assert saved.read_with == "new-model" and saved.models("new-model") == [
        "new-model",
        "old-model",
    ]
    assert any("Code and docs that changed were read with new-model" in n for n in stored.summary())

    # Once no reading of the earlier model is used any more, it is no longer listed.
    stored = Readings.from_json(saved.to_json())
    stored.reread = True
    _, provider = _read(tmp_path, "new-model", changed, stored)
    assert len(provider.requests) == 1  # widget.go, still from old-model, is read again
    assert Readings.from_json(stored.to_json()).models("new-model") == ["new-model"]


def test_reread_reads_everything_with_the_current_model(tmp_path: Path) -> None:
    readings = Readings()
    _read(tmp_path, "old-model", CODE, readings)
    stored = Readings.from_json(readings.to_json())
    stored.reread = True
    _, provider = _read(tmp_path, "new-model", CODE, stored)
    assert len(provider.requests) == 2 and {r.model for r in provider.requests} == {"new-model"}


def test_doc_readings_of_an_earlier_model_are_kept_too(tmp_path: Path) -> None:
    from tests.test_check import _mentions

    facts = _facts("Widget", "Gadget", "Gizmo")
    docs = {"docs/c.md": DOC}
    readings = Readings()

    def read(model: str, stored: Readings) -> FakeProvider:
        provider = FakeProvider(data=_mentions)
        router = Router(_llm(model), tmp_path, use_cache=False, factory=factory_for(provider))
        read_claims(router, CONFIG, list(docs), docs.__getitem__, facts, readings=stored)
        return provider

    assert read("old-model", readings).requests
    readings.read_with = "old-model"  # as a reading of the code records it
    stored = Readings.from_json(readings.to_json())
    stored.read_with = "new-model"
    assert read("new-model", stored).requests == []
    stored = Readings.from_json(readings.to_json())
    stored.reread = True
    assert read("new-model", stored).requests
