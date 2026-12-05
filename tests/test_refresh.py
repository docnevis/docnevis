"""`--refresh`: asking the AI again for chosen things, past stored answers and the cache."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from docnevis.aidocs.modules import Module
from docnevis.config import FactType, default_llm
from docnevis.llm.base import Request
from docnevis.llm.router import Router
from docnevis.read.code import read_code
from docnevis.read.readings import Readings
from docnevis.read.recipes import Recipe, RecipeBook
from docnevis.refresh import Refresh
from tests.conftest import FakeProvider, factory_for


def test_fresh_requests_skip_the_answer_cache(tmp_path: Path) -> None:
    provider = FakeProvider(data={"ok": True})
    router = Router(default_llm(), tmp_path, factory=factory_for(provider))
    router.complete("read", "same prompt", prompt_version="v1")
    router.complete("read", "same prompt", prompt_version="v1")
    assert len(provider.requests) == 1  # the second came from the cache
    with router.fresh():
        router.complete("read", "same prompt", prompt_version="v1")
    assert len(provider.requests) == 2
    router.complete("read", "same prompt", prompt_version="v1")
    assert len(provider.requests) == 2  # outside fresh(), the cache is used again


def test_targets_match_items_files_modules_and_agents() -> None:
    refresh = Refresh(["kv_rename", "src/cli.js", "include/", "AGENTS.md", "nothing-here"])
    assert refresh.item("kv_rename") and not refresh.item("kv_get")
    assert refresh.file("src/cli.js") and not refresh.file("src/task.js")
    assert refresh.file("include/kvstore.h")  # a folder
    assert refresh.agents()
    assert refresh.card(Module("src", ["src/cli.js", "src/task.js"]), "ai-docs/cards/src.md")
    assert not refresh.card(Module("test", ["test/a.js"]), "ai-docs/cards/test.md")
    assert Refresh(["test"]).card(Module("test", ["test/a.js"]), "ai-docs/cards/test.md")
    assert refresh.unmatched() == ["nothing-here"]
    assert not Refresh() and Refresh(["x"])


C = {
    "src/cmd.c": '{"GET", get},\n{"SET", set},\n',
}
CMD = FactType(describe="commands", fields=["name", "description"], look_in=["src/*.c"])
BOOK = RecipeBook(recipes=[Recipe(fact_type="cmd", glob="src/*.c", pattern=r'^\{"(?P<name>\w+)"')])


def _describing(word: str) -> Any:
    def answer(request: Request) -> dict[str, Any]:
        names = [
            line[2:].split(" (line")[0]
            for line in request.messages[0].content.splitlines()
            if line[:2] == "- "
        ]
        return {"items": [{"name": n, "fields": {"description": f"{word} {n}"}} for n in names]}

    return answer


def _read(tmp_path: Path, word: str, readings: Readings, refresh: Refresh | None = None) -> Any:
    provider = FakeProvider(data=_describing(word))
    router = Router(default_llm(), tmp_path, factory=factory_for(provider))
    facts, _ = read_code(
        router,
        list(C),
        C.__getitem__,
        {"cmd": CMD},
        recipes=BOOK,
        readings=readings,
        refresh=refresh,
    )
    return {f.name: f.fields["description"] for f in facts.of_type("cmd")}, provider


def test_refreshing_an_item_replaces_only_its_values(tmp_path: Path) -> None:
    readings = Readings()
    first, _ = _read(tmp_path, "old", readings)
    assert first == {"GET": "old GET", "SET": "old SET"}

    # A run without --refresh keeps the stored values, whatever the model says now.
    same, provider = _read(tmp_path, "new", readings)
    assert same == first and provider.requests == []

    refresh = Refresh(["SET"])
    again, provider = _read(tmp_path, "new", readings, refresh)
    assert again == {"GET": "old GET", "SET": "new SET"}  # only the named item
    assert len(provider.requests) == 1 and refresh.unmatched() == []

    # The new value is stored: later runs keep it.
    later, _ = _read(tmp_path, "newer", readings)
    assert later == again


def test_refreshing_a_file_asks_again_for_everything_read_from_it(tmp_path: Path) -> None:
    readings = Readings()
    _read(tmp_path, "old", readings)
    again, _ = _read(tmp_path, "new", readings, Refresh(["src/cmd.c"]))
    assert again == {"GET": "new GET", "SET": "new SET"}


def test_a_docs_pr_lists_ai_doc_updates_and_refreshed_targets() -> None:
    from docnevis.cli import _ai_docs_summary

    refresh = Refresh(["AGENTS.md", "PRIORITIES", "typo"])
    refresh.agents()
    refresh.item("PRIORITIES")
    text = _ai_docs_summary(["AGENTS.md", "llms-full.txt"], ["ai-docs/cards/old.md"], refresh)
    assert "### Docs for AI agents updated" in text and "- `llms-full.txt`" in text
    assert "`ai-docs/cards/old.md` (removed" in text
    assert "### Asked again (`--refresh`)" in text
    assert "`AGENTS.md`, `PRIORITIES`." in text and "typo" not in text
    assert _ai_docs_summary([], [], None) == ""
    # What a reviewer should know about the AI docs is in the docs PR too.
    note = "AGENTS.md: the update took out `loadConfig`, which the code still has"
    text = _ai_docs_summary(["AGENTS.md"], [], None, [note])
    assert "Notes on the docs for AI agents:" in text and f"- {note}" in text
