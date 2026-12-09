"""Answers a model gets wrong in whole: cut off, not JSON, or a text rewritten instead of
updated. Found with a small local model (live test, 2026-11-12)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from docnevis.aidocs.agents import parse_ai_parts, write_ai_parts
from docnevis.aidocs.cards import write_card
from docnevis.aidocs.modules import Module
from docnevis.config import Config, FactType, Mapping, default_llm
from docnevis.llm.base import BadAnswer, LLMError, Request
from docnevis.llm.router import Router
from docnevis.read.claims import read_claims
from docnevis.read.code import read_code
from docnevis.read.facts import Evidence, Fact, FactSet
from docnevis.read.readings import Readings
from docnevis.repo import Inventory
from docnevis.write.edits import apply_edits
from docnevis.write.prose import propose_edit
from tests.conftest import FakeProvider, factory_for
from tests.test_prose import CONFIG as PROSE_CONFIG
from tests.test_prose import DOC, INCOMPLETE, NEW, OLD, _edit
from tests.test_prose import _facts as prose_facts

CUT = BadAnswer("local: answer was cut off at max_tokens=1000")


def _router(answer: Any) -> tuple[Router, FakeProvider]:
    provider = FakeProvider(data=answer)
    return Router(
        default_llm(), Path("/x"), use_cache=False, factory=factory_for(provider)
    ), provider


def _script(*answers: Any) -> Any:
    """Answers in turn; an exception in the list is raised instead."""
    queue = list(answers)

    def answer(request: Request) -> Any:
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return answer


# --- one bad answer is one rejected answer ------------------------------------------------


def test_a_cut_off_prose_fix_is_asked_again_with_the_reason() -> None:
    router, provider = _router(_script(CUT, _edit(OLD, NEW, ["Sprocket"])))
    edit = propose_edit(router, PROSE_CONFIG, INCOMPLETE, DOC, prose_facts(), "d")
    assert edit.status == "applied"
    assert "cut off at the answer limit" in provider.requests[1].messages[0].content
    # The answer limit fits one small edit, not the route's 16,000 tokens.
    assert provider.requests[0].max_tokens < 2000


def test_a_prose_fix_that_stays_unusable_is_skipped_not_the_run() -> None:
    router, _ = _router(_script(CUT, BadAnswer("model did not return valid JSON")))
    edit = propose_edit(router, PROSE_CONFIG, INCOMPLETE, DOC, prose_facts(), "d")
    assert edit.status == "rejected" and "JSON" in edit.note


CMD = FactType(describe="commands", fields=["name", "description"], look_in=["cli.py"])
CLI = 'add = sub.add_parser("add")\nlist_ = sub.add_parser("list")\n'


def _recipes() -> Any:
    from docnevis.read.recipes import Recipe, RecipeBook

    return RecipeBook(
        recipes=[
            Recipe(
                fact_type="cmd", glob="cli.py", pattern=r'^\w+ = sub\.add_parser\("(?P<name>\w+)"\)'
            )
        ]
    )


def _fill(wording: str) -> Any:
    def answer(request: Request) -> dict[str, Any]:
        names = [
            line[2:].split(" (line")[0]
            for line in request.messages[0].content.splitlines()
            if line[:2] == "- "
        ]
        return {"items": [{"name": n, "fields": {"description": f"{wording} {n}"}} for n in names]}

    return answer


def test_a_fill_without_a_usable_answer_is_not_stored_and_is_reported() -> None:
    readings = Readings()
    router, _ = _router(_fill("first"))
    read_code(
        router,
        ["cli.py"],
        {"cli.py": CLI}.__getitem__,
        {"cmd": CMD},
        recipes=_recipes(),
        readings=readings,
    )
    stored = dict(readings.values)
    fields_before = {k: v for k, v in readings.files.items() if k[1].endswith("#fields")}
    changed = CLI.replace('"add")', '"add")  # adds')

    def broken(request: Request) -> Any:
        raise CUT

    router, _ = _router(broken)
    facts, report = read_code(
        router,
        ["cli.py"],
        {"cli.py": changed}.__getitem__,
        {"cmd": CMD},
        recipes=_recipes(),
        readings=readings,
    )
    described = {f.name: f.fields.get("description", "") for f in facts.of_type("cmd")}
    assert described == {"add": "", "list": "first list"}  # list's lines did not change
    assert report.unanswered and "could not be used" in report.unanswered[0]
    # add's old value is not replaced by an empty one, so the next run asks again.
    assert readings.values[("cmd", "add")] == stored[("cmd", "add")]
    # The fill answer for the new file version is not stored either.
    assert {k: v for k, v in readings.files.items() if k[1].endswith("#fields")} == fields_before


def test_a_reading_is_never_skipped() -> None:
    def broken(request: Request) -> Any:
        raise CUT

    router, provider = _router(broken)
    with pytest.raises(LLMError, match="asked twice"):
        read_code(router, ["cli.py"], {"cli.py": CLI}.__getitem__, {"cmd": CMD})
    assert len(provider.requests) == 2


# --- updates through edits ----------------------------------------------------------------


def test_apply_edits() -> None:
    assert apply_edits("a b c", [{"old": "b", "new": "B"}]) == ("a B c", "")
    assert "not in the current text" in apply_edits("a b", [{"old": "x", "new": "y"}])[1]
    assert "2 times" in apply_edits("a a", [{"old": "a", "new": "b"}])[1]
    assert "empty" in apply_edits("a", [{"old": " ", "new": "b"}])[1]


CARD_TEXT = """---
module: src/
files: 1
source: old
generated_by: DocNevis (claude-haiku-5-5)
---

# src/

## Purpose

A key-value store with an interactive shell.

## Public surface

- Shell commands: GET key; SET key value

## Watch out for

- SAVE and LOAD with no path and no CLI data file return ERR invalid argument.
"""
SRC = {"src/command.c": '{"GET", 1}, {"SET", 2}, {"TOUCH", 1},\n'}


def _card_facts() -> FactSet:
    facts = FactSet()
    for n, name in enumerate(("GET", "SET", "TOUCH"), 1):
        quote = SRC["src/command.c"].splitlines()[0]
        facts.add(Fact("cmd", name, {"name": name}, [Evidence("src/command.c", n, quote)]))
    return facts


def test_a_card_is_updated_through_edits_and_keeps_the_rest_word_for_word() -> None:
    edit = {"old": "GET key; SET key value", "new": "GET key; SET key value; TOUCH key"}
    router, provider = _router(_script({"edits": [edit], "reason": "new command"}))
    card = write_card(
        router,
        Module("src", list(SRC)),
        "c.md",
        "new",
        SRC.__getitem__,
        _card_facts(),
        1500,
        previous=CARD_TEXT,
    )
    assert card.text is not None and "TOUCH key" in card.text
    assert "no path and no CLI data file" in card.text  # untouched lines stay as they were
    assert "source: new" in card.text and "generated_by: DocNevis (claude-opus-5-5)" in card.text
    assert len(provider.requests) == 1
    assert "The current text:" in provider.requests[0].messages[0].content
    # TOUCH is a command the card does not name yet: the prompt says so.
    assert "TOUCH (cmd)" in provider.requests[0].messages[0].content


def test_a_card_whose_edits_fail_is_written_whole() -> None:
    whole = {
        "purpose": "A key-value store.",
        "key_files": [],
        "public_surface": ["Shell commands: GET, SET, TOUCH"],
        "how_it_works": "",
        "gotchas": [],
    }
    bad_edit = {"edits": [{"old": "not in the card", "new": "x"}], "reason": "x"}
    router, provider = _router(_script(bad_edit, bad_edit, whole))
    card = write_card(
        router,
        Module("src", list(SRC)),
        "c.md",
        "new",
        SRC.__getitem__,
        _card_facts(),
        1500,
        previous=CARD_TEXT,
    )
    assert card.text is not None and "GET, SET, TOUCH" in card.text
    assert "not in the current text" in provider.requests[1].messages[0].content
    assert "purpose" in (provider.requests[2].json_schema or {})["properties"]


def test_after_the_retry_the_edits_that_apply_are_kept() -> None:
    # A small model "edits" a line that is not there (meaning to add it), twice; its other
    # edits are fine. Those are kept when the result passes the checks; the rest is reported.
    answer = {
        "edits": [
            {"old": "- TOUCH key: refreshes a key", "new": "- TOUCH key: refreshes a key."},
            {"old": "GET key; SET key value", "new": "GET key; SET key value; TOUCH key"},
        ],
        "reason": "new command",
    }
    router, provider = _router(_script(answer, answer))
    card = write_card(
        router,
        Module("src", list(SRC)),
        "c.md",
        "new",
        SRC.__getitem__,
        _card_facts(),
        1500,
        previous=CARD_TEXT,
    )
    assert card.text is not None and "GET key; SET key value; TOUCH key" in card.text
    assert "no path and no CLI data file" in card.text  # not written whole
    assert len(provider.requests) == 2
    assert any("edit 1 not made: its old text is not in the text" in p for p in card.problems)

    # The second answer's edits that apply fail the checks, the first one's pass: those.
    wrong_second = {
        "edits": [answer["edits"][0], {"old": "A key-value", "new": "A small key-value"}],
        "reason": "x",
    }
    router, provider = _router(_script(answer, wrong_second))
    card = write_card(
        router,
        Module("src", list(SRC)),
        "c.md",
        "new",
        SRC.__getitem__,
        _card_facts(),
        1500,
        previous=CARD_TEXT,
    )
    assert card.text is not None and "TOUCH key" in card.text and len(provider.requests) == 2

    # Nothing is kept when what applies still fails the checks (TOUCH not named): whole.
    partial = {"edits": [answer["edits"][0], {"old": "A key-value", "new": "A small key-value"}]}
    whole = {
        "purpose": "A key-value store.",
        "key_files": [],
        "public_surface": ["GET, SET, TOUCH"],
    }
    router, provider = _router(
        _script({**partial, "reason": "x"}, {**partial, "reason": "x"}, whole)
    )
    card = write_card(
        router,
        Module("src", list(SRC)),
        "c.md",
        "new",
        SRC.__getitem__,
        _card_facts(),
        1500,
        previous=CARD_TEXT,
    )
    assert card.text is not None and "GET, SET, TOUCH" in card.text and len(provider.requests) == 3


def test_a_card_without_any_usable_answer_stays_and_is_reported() -> None:
    def broken(request: Request) -> Any:
        raise CUT

    router, _ = _router(broken)
    card = write_card(
        router,
        Module("src", list(SRC)),
        "c.md",
        "new",
        SRC.__getitem__,
        _card_facts(),
        1500,
        previous=CARD_TEXT,
    )
    assert card.text is None and any("cut off" in p for p in card.problems)


def test_the_overview_and_commands_are_updated_through_edits(tmp_path: Path) -> None:
    (tmp_path / "Makefile").write_text("test:\n\tcc -o t t.c\ncheck: test\n")
    (tmp_path / "README.md").write_text("# kv\n\nA store. Run `make check`.\n")
    previous = "Overview:\nkv is a store.\n\nCommands:\n- `make test`: run the tests"
    edit = {
        "old": "- `make test`: run the tests",
        "new": "- `make test`: run the tests\n- `make check`: build and test",
    }
    router, provider = _router(_script({"edits": [edit], "reason": "new target"}))
    config = Config(llm=default_llm(), fact_types={}, mappings=[])
    overview, commands, dropped = write_ai_parts(
        router, config, Inventory.scan(tmp_path), FactSet(), previous=previous
    )
    assert overview == "kv is a store."
    assert commands == [("make test", "run the tests"), ("make check", "build and test")]
    assert dropped == [] and len(provider.requests) == 1


def test_parse_ai_parts() -> None:
    text = "Overview:\nLine one.\nLine two.\n\nCommands:\n- `make`: build\n- `make test`: test"
    assert parse_ai_parts(text) == (
        "Line one.\nLine two.",
        [("make", "build"), ("make test", "test")],
    )


# --- names in the docs that the code does not have ----------------------------------------

NOTE = FactType(describe="fields of the Note type", fields=["name"], look_in=["note.go"])
API_DOC = (
    "# API\n\n`GET /notes` accepts:\n\n- `pinned`: only pinned notes\n- `offset`: skip notes\n"
)


def _doc_reader(verdict: str, same_as: str = "") -> Any:
    def answer(request: Request) -> dict[str, Any]:
        props = (request.json_schema or {}).get("properties", {})
        if "answers" in props:
            said = {"name": "offset", "verdict": verdict, "same_as": same_as, "reason": "r"}
            return {"answers": [said]}
        return {
            "mentions": [
                {"name": "Pinned", "line": 5, "quote": "- `pinned`: only pinned notes"},
                {"name": "offset", "line": 6, "quote": "- `offset`: skip notes"},
            ]
        }

    return answer


def _note_facts() -> FactSet:
    facts = FactSet()
    facts.add(
        Fact("note_field", "Pinned", {"name": "Pinned"}, [Evidence("note.go", 3, "Pinned bool")])
    )
    return facts


def _read_api(
    verdict: str, readings: Readings | None = None, same_as: str = ""
) -> tuple[list[str], FakeProvider]:
    config = Config(
        llm=default_llm(),
        fact_types={"note_field": NOTE},
        mappings=[Mapping(docs="docs/api.md", facts=["note_field"])],
    )
    router, provider = _router(_doc_reader(verdict, same_as))
    claims, _ = read_claims(
        router,
        config,
        ["docs/api.md"],
        {"docs/api.md": API_DOC}.__getitem__,
        _note_facts(),
        readings=readings,
    )
    return [c.name for c in claims.for_doc("docs/api.md")], provider


def test_an_unknown_name_that_is_something_else_is_dropped_before_it_is_stored() -> None:
    readings = Readings()
    names, provider = _read_api("other", readings)
    assert "offset" not in names and "Pinned" in names
    confirm = provider.requests[-1].messages[0].content
    assert "Name: offset (line 6)" in confirm and "`pinned`" in confirm
    # Stored without it: the next run (any machine) reads the doc the same way, no AI call.
    stored = [m["name"] for (_, mentions) in readings.docs.values() for m in mentions]
    assert stored == ["Pinned"]


def test_an_unknown_name_the_doc_uses_as_an_item_stays() -> None:
    names, _ = _read_api("item")
    assert "offset" in names


def test_an_unknown_name_from_outside_the_project_is_dropped() -> None:
    # LS_COLORS in fd's README: an environment variable a library reads, not fd's own.
    names, _ = _read_api("outside")
    assert "offset" not in names


def test_another_way_of_writing_a_known_item_is_that_item() -> None:
    # eza's "Images" for the category `Image`.
    names, _ = _read_api("known", same_as="Pinned")
    assert names.count("Pinned") == 2 and "offset" not in names
    names, _ = _read_api("known", same_as="Archived")  # not a current item: it stays
    assert "offset" in names


def test_an_answer_that_copies_the_line_header_still_counts() -> None:
    # Haiku named its answers ".gitignore (line 21)", as the mentions were shown.
    names, _ = _read_api("other", same_as="")
    assert "offset" not in names
    reader = _doc_reader("other")

    def with_line(request: Request) -> dict[str, Any]:
        data = reader(request)
        for a in data.get("answers", []):
            a["name"] = "offset (line 6)"
        return data

    config = Config(
        llm=default_llm(),
        fact_types={"note_field": NOTE},
        mappings=[Mapping(docs="docs/api.md", facts=["note_field"])],
    )
    router, _ = _router(with_line)
    claims, _ = read_claims(
        router, config, ["docs/api.md"], {"docs/api.md": API_DOC}.__getitem__, _note_facts()
    )
    assert "offset" not in [c.name for c in claims.for_doc("docs/api.md")]


def test_a_flag_spelled_differently_is_never_a_known_item() -> None:
    # eza's man page still said `--blocks` after the flag became `--blocksize`.
    from docnevis.read.claims import _plain_word

    assert _plain_word("Images") and _plain_word("Lossless music")
    assert not any(_plain_word(n) for n in ("--blocks", "kv_get", "nodeName", "a.b", "x2"))


def test_an_item_the_code_had_before_is_never_asked_about() -> None:
    readings = Readings()
    readings.values[("note_field", "offset")] = ("Offset", "w", {})
    names, provider = _read_api("other", readings)
    assert "offset" in names
    assert not any(
        "answers" in (r.json_schema or {}).get("properties", {}) for r in provider.requests
    )


# --- what a docs PR says about the stored readings ----------------------------------------


def test_readings_say_when_another_model_read_everything_again() -> None:
    old = Readings()
    old.read_with = "claude-haiku-5-5"
    old.put_file("a.py", "cmd", "k-haiku", [])
    loaded = Readings.from_json(old.to_json())
    loaded.read_with = "qwen3.5:4b"
    loaded.put_file("a.py", "cmd", "k-qwen", [])
    loaded.use_file("a.py", "cmd")
    (note,) = loaded.summary()
    assert "read again with qwen3.5:4b (they were read with claude-haiku-5-5)" in note
    assert "wording does not change" in note
    # Nothing to say when the stored readings were used.
    same = Readings.from_json(old.to_json())
    assert same.file_facts("a.py", "cmd", "k-haiku") == []
    assert same.summary() == []


def test_readings_say_when_values_moved_to_a_new_fingerprint() -> None:
    readings = Readings()
    fact = Fact("cmd", "list", {"name": "list"})
    readings.values[("cmd", "list")] = ("list", "old", {"description": "Lists."})
    readings.refingerprint(fact, "old", "new")
    readings.refingerprint(fact, "old", "new")  # only once
    assert readings.values[("cmd", "list")] == ("list", "new", {"description": "Lists."})
    assert readings.moved == 1 and "1 item moved" in readings.summary()[0]


def test_an_update_keeps_a_card_that_was_already_too_long_and_reports_it() -> None:
    edit = {"old": "GET key; SET key value", "new": "GET key; SET key value; TOUCH key"}
    router, provider = _router(_script({"edits": [edit], "reason": "new command"}))
    card = write_card(
        router,
        Module("src", list(SRC)),
        "c.md",
        "new",
        SRC.__getitem__,
        _card_facts(),
        50,  # the current card is already over this
        previous=CARD_TEXT,
    )
    assert card.text is not None and "TOUCH key" in card.text
    assert "---\n\n# src/" in card.text  # the header keeps its blank line
    assert len(provider.requests) == 1 and any("too long" in p for p in card.problems)


def test_edits_that_repeat_lines_are_rejected() -> None:
    from docnevis.write.edits import repeated

    before = "- a\n- b\n- c"
    assert repeated(before, "- a\n- b\n- c\n- d") == []
    assert repeated(before, "- a\n- b\n- c\n- b\n- c")
    assert repeated("x\n\ny", "x\n\ny\n\nz") == []  # blank lines do not count


def test_a_no_change_reason_that_says_the_missing_item_is_there_is_rejected() -> None:
    wrong = {
        "decision": "no_change",
        "reason": "The text already lists Sprocket.",
        "edits": [],
        "covers": [],
    }
    router, provider = _router(_script(wrong, _edit(OLD, NEW, ["Sprocket"])))
    edit = propose_edit(router, PROSE_CONFIG, INCOMPLETE, DOC, prose_facts(), "d")
    assert edit.status == "applied"
    assert "says the text names Sprocket" in provider.requests[1].messages[0].content
    fair = {**wrong, "reason": "The sentence names only the kinds that support pausing."}
    router, _ = _router(_script(fair))
    assert propose_edit(router, PROSE_CONFIG, INCOMPLETE, DOC, prose_facts(), "d").status == (
        "no_change"
    )


def test_a_no_change_reason_that_says_the_item_belongs_in_the_list_is_rejected() -> None:
    from docnevis.write.prose import _wrong_reason

    lines = DOC.splitlines()
    says = "The text does not name Sprocket. Sprocket is a kind, so it correctly belongs in it."
    assert "add it with an edit" in _wrong_reason(INCOMPLETE, lines, says)
    assert _wrong_reason(INCOMPLETE, lines, "The list shows only paused kinds.") == ""


def test_a_no_change_reason_that_agrees_the_items_are_missing_is_rejected() -> None:
    # Answers small local models gave in the drift replays: each agrees the list leaves the
    # item out, or finds it in what it was shown about the code, and still says no change.
    from docnevis.write.prose import _wrong_reason

    lines = DOC.splitlines()
    agrees = [
        "The text correctly lists the items in the block. It does not list Sprocket. The "
        "finding accurately reflects the discrepancy. No changes are needed.",
        "Looking at the block, Sprocket is indeed NOT present in the documentation. However, "
        "the instruction says: 'If the text is correct as it is (for example a list that is "
        "meant to show only some items), answer with decision",
        "The documentation already lists Sprocket in the 'FACTS' section of the finding.",
    ]
    for reason in agrees:
        assert _wrong_reason(INCOMPLETE, lines, reason), reason
    fair = [
        "The list is meant to show only the common kinds; Sprocket is missing on purpose.",
        "Sprocket is a hidden option, so the list rightly leaves it out.",
        "The list does not include the short aliases, which are not separate items.",
        "The finding is incorrect: the list is about widgets, Sprocket is missing because it "
        "is not one.",
        "The list shows only paused kinds.",
        # Seen live (monorepo sample): "already" in one sentence, the names in another.
        "The sentence is meant to list only the routes that change the board. Sprocket only "
        "reads the board. The next sentence already covers it correctly.",
    ]
    for reason in fair:
        assert _wrong_reason(INCOMPLETE, lines, reason) == "", reason


def test_an_update_that_narrates_a_change_is_rejected() -> None:
    # The name is still somewhere in the project (an old llms file), but not in this module.
    narrating = {
        "edits": [{"old": "GET key; SET key value", "new": "GET key; SET key value; TOUCH key"}],
        "reason": "x",
    }
    narrating["edits"].append(
        {
            "old": "A key-value store with an interactive shell.",
            "new": "A key-value store with an interactive shell. It no longer sets `OLD_SETTING`.",
        }
    )
    plain = {"edits": narrating["edits"][:1], "reason": "x"}
    router, provider = _router(_script(narrating, plain))
    card = write_card(
        router,
        Module("src", list(SRC)),
        "c.md",
        "new",
        SRC.__getitem__,
        _card_facts(),
        1500,
        project_words={"OLD_SETTING"},
        previous=CARD_TEXT,
    )
    assert card.text is not None and "OLD_SETTING" not in card.text and "TOUCH key" in card.text
    assert "this module's code does not have" in provider.requests[1].messages[0].content


def test_a_split_fill_asks_about_an_item_once_where_it_is_whole() -> None:
    from docnevis.read.chunks import split_file

    pad = "  # " + "x" * 70

    def build(n: int) -> str:
        head = [f"filler{i} = {i}{pad}" for i in range(n)]
        body = ['add = sub.add_parser("add")' + pad, "add.set_defaults(help='Adds.')" + pad]
        return "\n".join([*head, *body, *head])

    # A layout where a part ends on the item's line, and the next part shows it whole.
    n = next(
        n
        for n in range(10, 80)
        if any(c.last == n + 1 for c in split_file("cli.py", build(n), 500))
    )
    text = build(n)
    asked: list[str] = []

    def answer(request: Request) -> dict[str, Any]:
        content = request.messages[0].content
        if "- add (" in content:
            asked.append(content)
            whole = "Adds." in content
            return {
                "items": [{"name": "add", "fields": {"description": "Adds." if whole else "none"}}]
            }
        return {"items": []}

    router, _ = _router(answer)
    router.config.route["read"].max_input_tokens = 1
    facts, _ = read_code(
        router, ["cli.py"], {"cli.py": text}.__getitem__, {"cmd": CMD}, recipes=_recipes()
    )
    (add,) = facts.of_type("cmd")
    assert len(asked) == 1 and add.fields["description"] == "Adds."


def test_a_split_fill_shows_what_an_items_line_points_to_elsewhere_in_the_file() -> None:
    from docnevis.read.recipes import Recipe, RecipeBook

    pad = "  /* " + "x" * 70 + " */"
    handlers = [
        "static int handle_get(void)" + pad,
        "{",
        '    puts("prints the value");',
        "}",
    ]
    filler = [f"int filler{i} = {i};{pad}" for i in range(60)]
    table = ['    {"GET", handle_get},' + pad]
    text = "\n".join([*handlers, *filler, *table])
    cmd = FactType(describe="commands", fields=["name", "description"], look_in=["cmd.c"])
    book = RecipeBook(
        recipes=[Recipe(fact_type="cmd", glob="cmd.c", pattern=r'^\s*\{"(?P<name>[A-Z]+)", ')]
    )
    asked: list[str] = []

    def answer(request: Request) -> dict[str, Any]:
        content = request.messages[0].content
        if "- GET (" in content:
            asked.append(content)
            return {"items": [{"name": "GET", "fields": {"description": "Prints the value."}}]}
        return {"items": []}

    router, _ = _router(answer)
    router.config.route["read"].max_input_tokens = 1
    read_code(router, ["cmd.c"], {"cmd.c": text}.__getitem__, {"cmd": cmd}, recipes=book)
    (shown,) = asked
    assert "handle_get (line 1):" in shown and "prints the value" in shown


def test_definitions_that_do_not_fit_one_request_are_spread_over_several() -> None:
    from docnevis.read.recipes import Recipe, RecipeBook

    names = [f"f{i}" for i in range(12)]
    index = "\n".join(f"export {{ {n} }} from './a.js';" for n in names)
    body = "\n".join(f"  // step {j}: " + "y" * 60 for j in range(12))
    module = "\n\n".join(f"export function {n}(a, b) {{\n{body}\n}}" for n in names)
    files = {"index.js": index, "a.js": module}
    exp = FactType(describe="exports", fields=["name", "module", "signature"], look_in=["index.js"])
    book = RecipeBook(
        recipes=[
            Recipe(
                fact_type="exp",
                glob="index.js",
                pattern=r"^export \{ (?P<name>\w+) \} from '(?P<module>[^']+)'",
            )
        ]
    )
    asked: list[str] = []

    def answer(request: Request) -> dict[str, Any]:
        content = request.messages[0].content
        listed = [line[2:].split(" (line")[0] for line in content.splitlines() if line[:2] == "- "]
        if listed:
            asked.append(content)
        return {"items": [{"name": n, "fields": {"signature": f"{n}(a, b)"}} for n in listed]}

    router, _ = _router(answer)
    router.config.route["read"].max_input_tokens = 2000
    read_code(router, list(files), files.__getitem__, {"exp": exp}, recipes=book)
    assert len(asked) > 1
    for content in asked:
        listed = [line[2:].split(" (line")[0] for line in content.splitlines() if line[:2] == "- "]
        # Each item asked with its own definition.
        assert all(f"export function {n}(a, b)" in content for n in listed)
    every = {
        line[2:].split(" (line")[0] for c in asked for line in c.splitlines() if line[:2] == "- "
    }
    assert every == set(names)


def _store_repo(root: Path) -> Inventory:
    (root / "README.md").write_text("# kv\n\nA store with `kv_get`, `kv_set` and `kv_del`.\n")
    (root / "Makefile").write_text("test:\n\tcc -o t t.c\n")
    return Inventory.scan(root)


PREVIOUS = (
    "Overview:\nkv is a store with `kv_get` and `kv_set`.\n\n"
    "Commands:\n- `make test`: run the tests"
)
SWAP = {"old": "`kv_get` and `kv_set`", "new": "`kv_set` and `kv_del`"}
ADD = {"old": "`kv_get` and `kv_set`", "new": "`kv_get`, `kv_set` and `kv_del`"}


def test_an_update_that_takes_out_a_name_still_in_the_code_is_asked_again(tmp_path: Path) -> None:
    # Seen live (TypeScript sample): adding to the overview, the model swapped `loadConfig`
    # for `Config`. The name is still right, so the edits are asked again.
    router, provider = _router(
        _script({"edits": [SWAP], "reason": "x"}, {"edits": [ADD], "reason": "x"})
    )
    config = Config(llm=default_llm(), fact_types={}, mappings=[])
    overview, _, notes = write_ai_parts(
        router, config, _store_repo(tmp_path), FactSet(), previous=PREVIOUS
    )
    assert overview == "kv is a store with `kv_get`, `kv_set` and `kv_del`."
    assert len(provider.requests) == 2 and notes == []
    assert "take out `kv_get`, which the code still has" in provider.requests[1].messages[0].content


def test_a_second_update_that_takes_out_a_name_is_used_and_reported(tmp_path: Path) -> None:
    # Writing the whole text again would change more than one lost name: the edits are used.
    router, provider = _router(
        _script({"edits": [SWAP], "reason": "x"}, {"edits": [SWAP], "reason": "x"})
    )
    config = Config(llm=default_llm(), fact_types={}, mappings=[])
    overview, _, notes = write_ai_parts(
        router, config, _store_repo(tmp_path), FactSet(), previous=PREVIOUS
    )
    assert overview == "kv is a store with `kv_set` and `kv_del`."
    assert len(provider.requests) == 2
    assert notes == [
        "AGENTS.md: the update took out `kv_get`, which the code still has "
        "(asked again, the AI kept it out)"
    ]


def test_taking_out_a_removed_name_is_right(tmp_path: Path) -> None:
    router, provider = _router(_script({"edits": [SWAP], "reason": "x"}))
    config = Config(llm=default_llm(), fact_types={}, mappings=[])
    overview, _, _ = write_ai_parts(
        router, config, _store_repo(tmp_path), FactSet(), previous=PREVIOUS, removed={"kv_get"}
    )
    assert overview == "kv is a store with `kv_set` and `kv_del`." and len(provider.requests) == 1


def test_a_name_the_overview_always_had_is_not_new_when_its_line_changes(tmp_path: Path) -> None:
    # Seen live (TypeScript sample): the overview is one line; adding `GET /stats` to it made
    # `loadConfig`, there all along but not in the key files, look added by the edits.
    from docnevis.write.edits import added_names

    before = "kv is a store with `kv_get` and `kv_set`."
    after = "kv is a store with `kv_get`, `kv_set` and `kv_scan`."
    assert added_names(before, after, {"kv", "is", "a", "store"}) == ["kv_scan"]
    assert added_names(before, before, set()) == []


def test_details_are_filled_in_by_the_model_that_writes_the_recipes() -> None:
    """Filled values are kept word for word until the item's code changes, so they are asked
    of the stronger model: on fd, Haiku stored `--max-results` as shown in `fd -h` although
    its code says `hide_short_help = true`."""
    text = 'add = sub.add_parser("add")\nadd.set_defaults(help="Adds.")\n'

    def answer(request: Request) -> dict[str, Any]:
        if "- add (" in request.messages[0].content:
            return {"items": [{"name": "add", "fields": {"description": "Adds."}}]}
        return {"items": []}

    router, provider = _router(answer)
    routes = router.config.route
    assert routes["rules"].model != routes["read"].model
    facts, _ = read_code(
        router, ["cli.py"], {"cli.py": text}.__getitem__, {"cmd": CMD}, recipes=_recipes()
    )
    (add,) = facts.of_type("cmd")
    assert add.fields["description"] == "Adds."
    fills = [r for r in provider.requests if "- add (" in r.messages[0].content]
    assert fills and {r.model for r in fills} == {routes["rules"].model}
    # Outside filling, reading stays with the reading model.
    assert router.route("read") == routes["read"]
    with router.careful():
        assert router.route("read").effort == routes["read"].effort


def test_a_changed_file_asks_only_about_the_items_whose_code_changed() -> None:
    """When one command of a file changes, only that command's details are asked again: the
    others keep their stored values anyway (on fd, every option of cli.rs was asked again,
    about $0.40 a request with the stronger model)."""
    code = 'add = sub.add_parser("add")\n\nlist_ = sub.add_parser("list")\n'
    readings = Readings()
    router, provider = _router(_fill("First"))
    read_code(
        router,
        ["cli.py"],
        {"cli.py": code}.__getitem__,
        {"cmd": CMD},
        recipes=_recipes(),
        readings=readings,
    )
    changed = code.replace('"list")', '"list")  # newest first')
    router, provider = _router(_fill("Second"))
    facts, _ = read_code(
        router,
        ["cli.py"],
        {"cli.py": changed}.__getitem__,
        {"cmd": CMD},
        recipes=_recipes(),
        readings=readings,
    )
    asked = [r.messages[0].content for r in provider.requests]
    assert len(asked) == 1 and "- list (" in asked[0] and "- add (" not in asked[0]
    values = {f.name: f.fields["description"] for f in facts.of_type("cmd")}
    assert values == {"add": "First add", "list": "Second list"}
    # Nothing changed: nothing asked.
    router, provider = _router(_fill("Third"))
    read_code(
        router,
        ["cli.py"],
        {"cli.py": changed}.__getitem__,
        {"cmd": CMD},
        recipes=_recipes(),
        readings=readings,
    )
    assert provider.requests == []
