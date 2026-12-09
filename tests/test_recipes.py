"""Recipes: AI-written search rules, the agreement test, and reading with recipes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from docnevis import cli
from docnevis.config import Config, FactType, default_llm, dump_config
from docnevis.llm.base import Request
from docnevis.llm.router import Router
from docnevis.read import recipes as recipes_mod
from docnevis.read.code import read_code
from docnevis.read.facts import Evidence, Fact
from docnevis.read.learn import check_recipes, learn_recipes
from docnevis.read.readings import Readings, block
from docnevis.read.recipes import (
    Recipe,
    RecipeBook,
    RecipeError,
    apply_recipe,
    compare,
)
from tests.conftest import FakeProvider, factory_for

GO = {
    "api/widget_types.go": (
        "package v1\n\n// +kubebuilder:object:root=true\ntype Widget struct {}\n\n"
        "// +kubebuilder:object:root=true\ntype WidgetList struct {}\n"
    ),
    "api/gadget_types.go": (
        "package v1\n\n// +kubebuilder:object:root=true\ntype Gadget struct {}\n"
    ),
    "api/helpers.go": "package v1\n\ntype helper struct {}\n",
}
CRD = FactType(describe="CRD kinds", fields=["name"], look_in=["api/*.go"])
GOOD = Recipe(
    fact_type="crd",
    glob="api/*.go",
    pattern=r"^// \+kubebuilder:object:root=true\ntype (?P<name>\w+) struct",
    exclude={"name": ".*List"},
)


def _expected() -> list[Fact]:
    return [
        Fact(
            "crd",
            "Widget",
            {"name": "Widget"},
            [Evidence("api/widget_types.go", 4, "type Widget struct {}")],
        ),
        Fact(
            "crd",
            "Gadget",
            {"name": "Gadget"},
            [Evidence("api/gadget_types.go", 4, "type Gadget struct {}")],
        ),
    ]


def test_apply_recipe_with_evidence_and_exclude() -> None:
    facts = apply_recipe(GOOD, "api/widget_types.go", GO["api/widget_types.go"], ["name"])
    assert [(f.name, f.evidence[0].line) for f in facts] == [("Widget", 4)]


def test_recipe_validation() -> None:
    with pytest.raises(RecipeError, match="no \\(\\?P<name>"):
        Recipe(fact_type="crd", glob="*", pattern=r"type (\w+)").compiled()
    with pytest.raises(RecipeError, match="invalid pattern"):
        Recipe(fact_type="crd", glob="*", pattern=r"(?P<name>[").compiled()
    assert GOOD.covers("api/x.go") and not GOOD.covers("internal/x.go")


def test_slow_patterns_are_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recipes_mod, "MATCH_TIMEOUT", 0.2)
    slow = Recipe(fact_type="crd", glob="*", pattern=r"(?P<name>(x+x+)+y)")
    with pytest.raises(RecipeError, match="took too long"):
        apply_recipe(slow, "f", "x" * 5000, ["name"])


def test_recipe_book_round_trip(tmp_path: Path) -> None:
    book = RecipeBook()
    book.replace_type("crd", [GOOD])
    book.replace_type("crd", [GOOD, GOOD])
    assert len(book.for_type("crd")) == 2
    book.save(tmp_path)
    assert RecipeBook.load(tmp_path) == book
    assert RecipeBook.load(tmp_path / "none").recipes == []


def test_compare() -> None:
    found = [Fact("crd", "Widget", {"name": "Widget", "group": "a.io"}), Fact("crd", "Extra")]
    expected = [
        Fact("crd", "Widget", {"name": "Widget", "group": "b.io"}),
        Fact("crd", "Gadget"),
    ]
    agreement = compare(found, expected)
    assert agreement.missing == ["Gadget"] and agreement.extra == ["Extra"]
    assert agreement.mismatched == ["Widget.group: expected 'b.io', got 'a.io'"]
    assert not agreement.ok and "missing: Gadget" in agreement.summary()


def test_check_recipes_exact_match_and_guards() -> None:
    files = list(GO)
    assert check_recipes([GOOD], _expected(), files, GO.__getitem__, ["name"]).ok
    no_exclude = GOOD.model_copy(update={"exclude": {}})
    assert check_recipes([no_exclude], _expected(), files, GO.__getitem__, ["name"]).extra == [
        "WidgetList"
    ]
    hard = GOOD.model_copy(update={"pattern": r"type (?P<name>Widget|Gadget) struct"})
    result = check_recipes([hard], _expected(), files, GO.__getitem__, ["name"])
    assert any("lists expected names" in e for e in result.errors)
    elsewhere = GOOD.model_copy(update={"glob": "src/*.go"})
    result = check_recipes([elsewhere], _expected(), files, GO.__getitem__, ["name"])
    assert any("matches none" in e for e in result.errors)


def _learner(answers: list[dict[str, Any]]) -> tuple[Router, FakeProvider]:
    queue = list(answers)
    provider = FakeProvider(is_local=False, data=lambda request: queue.pop(0))
    return Router(
        default_llm(), Path("/x"), use_cache=False, factory=factory_for(provider)
    ), provider


def _answer(recipe: Recipe) -> dict[str, Any]:
    return {
        "recipes": [
            {
                "glob": recipe.glob,
                "pattern": recipe.pattern,
                "exclude": [{"field": k, "pattern": v} for k, v in recipe.exclude.items()],
            }
        ],
        "note": "",
    }


def test_learn_retries_with_feedback_until_exact() -> None:
    bad = GOOD.model_copy(update={"exclude": {}})
    router, provider = _learner([_answer(bad), _answer(GOOD)])
    result = learn_recipes(router, "crd", CRD, _expected(), list(GO), GO.__getitem__, commit="abc")
    assert result.accepted and result.attempts == 2
    assert "extra: WidgetList" in provider.requests[1].messages[0].content
    assert (
        result.recipes[0].verified["commit"] == "abc" and result.recipes[0].verified["facts"] == 2
    )
    assert "type Widget struct" in provider.requests[0].messages[0].content  # files are shown


def test_learn_gives_up_after_the_last_try() -> None:
    bad = GOOD.model_copy(update={"exclude": {}})
    router, _ = _learner([_answer(bad)] * 3)
    result = learn_recipes(router, "crd", CRD, _expected(), list(GO), GO.__getitem__)
    assert not result.accepted and result.attempts == 3


def test_learn_shows_a_big_file_as_excerpts_and_says_where_extras_are() -> None:
    """A big generated file is shown around the expected facts, not whole (each try would
    cost the whole file); the recipe is still tested on all of it, and a retry names the
    line of an extra match the writer could not see."""
    filler = "".join(f"// generated line {i}\n" for i in range(5000))
    big = (
        "package v1\n\n// +kubebuilder:object:root=true\ntype Widget struct {}\n"
        + filler
        + "// +kubebuilder:object:root=true\ntype WidgetList struct {}\n"
    )
    files = {"api/widget_types.go": big, "api/gadget_types.go": GO["api/gadget_types.go"]}
    bad = GOOD.model_copy(update={"exclude": {}})
    router, provider = _learner([_answer(bad), _answer(GOOD)])
    result = learn_recipes(router, "crd", CRD, _expected(), list(files), files.__getitem__)
    assert result.accepted and result.attempts == 2
    first = provider.requests[0].messages[0].content
    assert "type Widget struct" in first and "Excerpts of a 5,007-line file" in first
    assert "generated line 4000" not in first and "type WidgetList" not in first
    assert "type Gadget struct" in first  # a small file is shown whole
    second = provider.requests[1].messages[0].content
    assert "WidgetList: api/widget_types.go:5006: type WidgetList struct {}" in second


# --- reading with recipes ----------------------------------------------------------------


def _ai_kinds(request: Request) -> dict[str, Any]:
    found = []
    for line in request.messages[0].content.splitlines():
        if "| type " in line and "List" not in line and "helper" not in line:
            code = line.split("| ", 1)[1]
            found.append(
                {
                    "fields": {"name": code.split()[1]},
                    "line": int(line.split("|")[0]),
                    "quote": code,
                }
            )
    return {"facts": found}


def _router(answer: Any) -> tuple[Router, FakeProvider]:
    provider = FakeProvider(data=answer)
    return Router(
        default_llm(), Path("/x"), use_cache=False, factory=factory_for(provider)
    ), provider


def test_recipes_replace_ai_for_covered_files() -> None:
    book = RecipeBook(recipes=[GOOD])
    router, provider = _router(_ai_kinds)
    facts, report = read_code(router, list(GO), GO.__getitem__, {"crd": CRD}, recipes=book)
    assert provider.requests == []  # no AI at all
    assert [f.name for f in facts.of_type("crd")] == ["Gadget", "Widget"]
    assert report.recipe_files == 3 and report.parts == 0 and report.conflicts == []


def test_changed_files_are_cross_checked_and_differences_reported() -> None:
    # This recipe misses kinds whose marker has a trailing comment.
    files = dict(GO)
    files["api/gizmo_types.go"] = (
        "package v1\n\n// +kubebuilder:object:root=true // new\ntype Gizmo struct {}\n"
    )
    book = RecipeBook(
        recipes=[GOOD.model_copy(update={"pattern": GOOD.pattern.replace("true", "true$")})]
    )
    router, provider = _router(_ai_kinds)
    facts, report = read_code(
        router,
        list(files),
        files.__getitem__,
        {"crd": CRD},
        recipes=book,
        verify={"api/gizmo_types.go", "api/gadget_types.go"},
    )
    assert len(provider.requests) == 2  # only the two changed files are read by AI
    # The recipes decide which items exist; what only the AI found is reported, so a person
    # can re-learn the recipe (an AI extra is more often noise than a real item).
    assert "Gizmo" not in [f.name for f in facts.of_type("crd")]
    (conflict,) = report.conflicts
    assert conflict.file == "api/gizmo_types.go" and "only the AI found Gizmo" in conflict.detail


def test_broken_recipe_falls_back_to_ai(monkeypatch: pytest.MonkeyPatch) -> None:
    broken = RecipeBook(recipes=[Recipe(fact_type="crd", glob="api/*.go", pattern="(?P<name>[")])
    router, provider = _router(_ai_kinds)
    facts, report = read_code(router, list(GO), GO.__getitem__, {"crd": CRD}, recipes=broken)
    assert len(provider.requests) == 3 and len(report.conflicts) == 3
    assert [f.name for f in facts.of_type("crd")] == ["Gadget", "Widget"]


# --- commands ----------------------------------------------------------------------------


def test_recipes_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    for path, text in GO.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    (repo / ".docnevis.yml").write_text(
        dump_config(Config(llm=default_llm(), fact_types={"crd": CRD}))
    )

    def model(request: Request) -> dict[str, Any]:
        return (
            _answer(GOOD)
            if request.json_schema and "recipes" in request.json_schema["properties"]
            else _ai_kinds(request)
        )

    provider = FakeProvider(is_local=False, data=model)
    monkeypatch.setattr(
        cli, "Router", lambda llm, root: Router(llm, root, factory=factory_for(provider))
    )
    monkeypatch.setattr(cli, "out", Console(width=200))
    monkeypatch.setattr(cli, "head_commit", lambda root: None)
    runner = CliRunner()

    result = runner.invoke(cli.app, ["recipes", "list", str(repo)])
    assert "No recipes yet" in result.output
    result = runner.invoke(cli.app, ["recipes", "learn", str(repo)])
    assert result.exit_code == 0, result.output
    assert "accepted: 1 recipe finds exactly these items" in result.output
    assert (repo / ".docnevis" / "recipes.yml").exists()
    # The reading the recipes copy is made by the recipes' model, not the small reading
    # model: on fd, Haiku found 19 to 42 of 50 options and the recipes copied the gaps.
    config = Config(llm=default_llm())
    rules, read = config.llm.route["rules"].model, config.llm.route["read"].model
    readings = [
        r
        for r in provider.requests
        if not (r.json_schema or {}).get("properties", {}).get("recipes")
    ]
    assert readings and {r.model for r in readings} == {rules} and rules != read
    result = runner.invoke(cli.app, ["recipes", "check", str(repo)])
    assert result.exit_code == 0 and "crd: exact match" in result.output
    result = runner.invoke(cli.app, ["recipes", "list", str(repo)])
    assert "api/*.go" in result.output
    result = runner.invoke(cli.app, ["estimate", str(repo)])
    assert "without AI: recipes or stored readings" in result.output
    result = runner.invoke(cli.app, ["recipes", "learn", str(repo), "--type", "nope"])
    assert result.exit_code == 1 and "unknown kind of item" in result.output


def test_learn_keeps_the_recipes_accepted_before_the_cost_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A learn run that reaches its limit saves what it accepted and lists the rest as not
    done (exit code 3), so the next run goes on from there instead of paying again."""
    from docnevis.llm.base import BudgetExceeded

    repo = tmp_path / "repo"
    for path, text in GO.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    kinds = {"crd": CRD, "other": CRD}
    (repo / ".docnevis.yml").write_text(dump_config(Config(llm=default_llm(), fact_types=kinds)))

    def model(request: Request) -> dict[str, Any]:
        return (
            _answer(GOOD)
            if request.json_schema and "recipes" in request.json_schema["properties"]
            else _ai_kinds(request)
        )

    provider = FakeProvider(is_local=False, data=model)
    monkeypatch.setattr(
        cli, "Router", lambda llm, root: Router(llm, root, factory=factory_for(provider))
    )
    monkeypatch.setattr(cli, "out", Console(width=200))
    monkeypatch.setattr(cli, "head_commit", lambda root: None)

    def learn(router: Router, name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "other":
            raise BudgetExceeded("cost limit reached: $2.10 spent, limit $2.00")
        return learn_recipes(router, name, *args, **kwargs)

    monkeypatch.setattr(cli, "learn_recipes", learn)
    result = CliRunner().invoke(cli.app, ["recipes", "learn", str(repo)])
    assert result.exit_code == 3, result.output
    assert "not done this run" in result.output and "cost limit reached" in result.output
    saved = RecipeBook.load(repo)
    assert [r.fact_type for r in saved.recipes] == ["crd"]


def test_files_checked_to_hold_no_facts_are_read_without_ai(tmp_path: Path) -> None:
    # Only the *_types.go files need a recipe; helpers.go was part of the agreement test.
    narrow = GOOD.model_copy(update={"glob": "api/*_types.go"})
    router, _ = _learner([_answer(narrow)])
    result = learn_recipes(router, "crd", CRD, _expected(), list(GO), GO.__getitem__)
    assert result.accepted and result.no_facts == ["api/helpers.go"]

    book = RecipeBook()
    book.replace_type("crd", result.recipes, result.no_facts)
    book.save(tmp_path)
    book = RecipeBook.load(tmp_path)
    assert book.covers("crd", "api/helpers.go") and not book.covers("crd", "api/new.go")

    router, provider = _router(_ai_kinds)
    facts, report = read_code(router, list(GO), GO.__getitem__, {"crd": CRD}, recipes=book)
    assert provider.requests == [] and report.recipe_files == 3
    assert [f.name for f in facts.of_type("crd")] == ["Gadget", "Widget"]

    # Changed, it is read by AI too, and what the AI found there is reported.
    files = {**GO, "api/helpers.go": "package v1\n\ntype Sprocket struct {}\n"}
    router, provider = _router(_ai_kinds)
    facts, report = read_code(
        router,
        list(files),
        files.__getitem__,
        {"crd": CRD},
        recipes=book,
        verify={"api/helpers.go"},
    )
    assert len(provider.requests) == 1
    assert "Sprocket" not in [f.name for f in facts.of_type("crd")]
    (conflict,) = report.conflicts
    assert conflict.file == "api/helpers.go" and "only the AI found Sprocket" in conflict.detail

    book.replace_type("crd", [GOOD])  # re-learned: the list is replaced
    assert book.no_facts == {}


def test_an_ai_miss_does_not_drop_what_a_recipe_found() -> None:
    def misses_gadget(request: Request) -> dict[str, Any]:
        answer = _ai_kinds(request)
        return {"facts": [f for f in answer["facts"] if f["fields"]["name"] != "Gadget"]}

    router, _ = _router(misses_gadget)
    facts, report = read_code(
        router,
        list(GO),
        GO.__getitem__,
        {"crd": CRD},
        recipes=RecipeBook(recipes=[GOOD]),
        verify={"api/gadget_types.go"},
    )
    assert [f.name for f in facts.of_type("crd")] == ["Gadget", "Widget"]
    (conflict,) = report.conflicts
    assert (
        conflict.file == "api/gadget_types.go" and "only the recipe found Gadget" in conflict.detail
    )


def _with_group(wording: str) -> Any:
    """Answers the targeted requests that fill in fields of the recipe's items."""

    def answer(request: Request) -> dict[str, Any]:
        content = request.messages[0].content
        assert "items" in (request.json_schema or {})["properties"], "only fill requests"
        names = [line[2:].split(" (line")[0] for line in content.splitlines() if line[:2] == "- "]
        return {"items": [{"name": n, "fields": {"group": f"{wording} {n}"}} for n in names]}

    return answer


GROUPED = FactType(describe="CRD kinds", fields=["name", "group"], look_in=["api/*.go"])


def test_ai_fills_the_fields_recipes_do_not_capture() -> None:
    router, provider = _router(_with_group("kind"))
    facts, _ = read_code(
        router, list(GO), GO.__getitem__, {"crd": GROUPED}, recipes=RecipeBook(recipes=[GOOD])
    )
    assert len(provider.requests) == 2  # the files with items, for the group field
    assert "- Widget (line 4)" in provider.requests[1].messages[0].content
    assert {f.name: f.fields["group"] for f in facts.of_type("crd")} == {
        "Gadget": "kind Gadget",
        "Widget": "kind Widget",
    }


def test_stored_readings_make_every_run_read_the_same(tmp_path: Path) -> None:
    book = RecipeBook(recipes=[GOOD])
    readings = Readings()
    router, _ = _router(_with_group("first"))
    read_code(router, list(GO), GO.__getitem__, {"crd": GROUPED}, recipes=book, readings=readings)
    readings.save(tmp_path)

    # Another machine, no answer cache, a model that words things differently: same facts,
    # and no AI call at all.
    loaded = Readings.load(tmp_path)
    assert not loaded.changed
    router, provider = _router(_with_group("second"))
    facts, report = read_code(
        router, list(GO), GO.__getitem__, {"crd": GROUPED}, recipes=book, readings=loaded
    )
    assert provider.requests == [] and report.stored_files == 2  # helpers.go has no items
    assert {f.fields["group"] for f in facts.of_type("crd")} == {"first Gadget", "first Widget"}
    assert not loaded.changed

    # A changed file is read again, but an item whose own lines did not change keeps its
    # values word for word; a new item gets the new wording.
    files = {
        **GO,
        "api/gadget_types.go": GO["api/gadget_types.go"]
        + ("\n// +kubebuilder:object:root=true\ntype Gizmo struct {}\n"),
    }
    router, provider = _router(_with_group("second"))
    facts, _ = read_code(
        router, list(files), files.__getitem__, {"crd": GROUPED}, recipes=book, readings=loaded
    )
    assert len(provider.requests) == 1
    groups = {f.name: f.fields["group"] for f in facts.of_type("crd")}
    assert groups == {"Gadget": "first Gadget", "Gizmo": "second Gizmo", "Widget": "first Widget"}
    assert loaded.changed and '"second Gizmo"' in loaded.to_json()

    # Reading an old version (remember=False) uses the readings without changing them.
    before = loaded.to_json()
    router, _ = _router(_with_group("third"))
    read_code(
        router,
        list(GO),
        GO.__getitem__,
        {"crd": GROUPED},
        recipes=book,
        readings=loaded,
        remember=False,
    )
    assert loaded.to_json() == before


def test_readings_drop_entries_of_removed_code(tmp_path: Path) -> None:
    readings = Readings()
    router, _ = _router(_ai_kinds)  # no recipes: the AI reads every file
    read_code(router, list(GO), GO.__getitem__, {"crd": GROUPED}, readings=readings)
    readings.save(tmp_path)
    smaller = {k: v for k, v in GO.items() if k != "api/gadget_types.go"}
    loaded = Readings.load(tmp_path)
    read_code(router, list(smaller), smaller.__getitem__, {"crd": GROUPED}, readings=loaded)
    text = loaded.to_json()
    assert "gadget_types.go" not in text and "Gadget" not in text and "Widget" in text
    # A broken file is never trusted, nor dropped silently: the run stops and says why.
    from docnevis.formats import FormatError

    with pytest.raises(FormatError, match="is broken"):
        Readings.from_json("not json")


@pytest.mark.parametrize(
    ("text", "start", "expected"),
    [
        # JS: one entry of a command table, up to its closing bracket.
        (
            "const C = {\n  add: {\n    run() {\n      go();\n    },\n  },\n\n  list: {\n  },\n};",
            1,
            ["  add: {", "    run() {", "      go();", "    },", "  },"],
        ),
        # Go: the doc comment above the type is part of it; the next type is not.
        (
            "// Widget is a thing.\n// +marker\n"
            "type Widget struct {\n\tA int\n}\n\ntype B struct{}",
            2,
            ["// Widget is a thing.", "// +marker", "type Widget struct {", "\tA int", "}"],
        ),
        # C: a function whose brace is on its own line.
        (
            "int kv_set(void)\n{\n    return 0;\n}\n\nint kv_get(void)\n{\n}",
            0,
            ["int kv_set(void)", "{", "    return 0;", "}"],
        ),
        # Python and Makefile: an indented body.
        (
            "def run():\n    a = 1\n\n    return a\n\ndef other():\n    pass",
            0,
            ["def run():", "    a = 1", "", "    return a"],
        ),
        ("test: all\n\t./build/test\n\nclean:\n\trm -rf build", 0, ["test: all", "\t./build/test"]),
    ],
)
def test_an_items_own_lines(text: str, start: int, expected: list[str]) -> None:
    lines = text.splitlines()
    assert block(lines, start, 0, len(lines)) == expected


def test_field_meanings_reach_the_prompts() -> None:
    from docnevis.read.code import system_prompt

    ft = GROUPED.model_copy(update={"field_help": {"group": "the API group, e.g. x.io"}})
    assert "group (the API group, e.g. x.io)" in system_prompt("crd", ft)
    router, provider = _router(_with_group("kind"))
    read_code(router, list(GO), GO.__getitem__, {"crd": ft}, recipes=RecipeBook(recipes=[GOOD]))
    assert "group (the API group, e.g. x.io)" in provider.requests[0].system


def test_fields_are_filled_per_item_when_recipes_capture_different_fields() -> None:
    js = {
        "src/storage.js": (
            "export const LIMIT = 5;\n\nexport class Store {\n}\n\nexport function load(p) {}\n"
        )
    }
    ft = FactType(describe="exports", fields=["name", "kind"], look_in=["src/*.js"])
    book = RecipeBook(
        recipes=[
            Recipe(fact_type="x", glob="src/*.js", pattern=r"^export const (?P<name>\w+)"),
            Recipe(
                fact_type="x",
                glob="src/*.js",
                pattern=r"^export (?P<kind>class|function) (?P<name>\w+)",
            ),
        ]
    )

    def kinds(request: Request) -> dict[str, Any]:
        names = [
            line[2:].split(" (line")[0]
            for line in request.messages[0].content.splitlines()
            if line[:2] == "- "
        ]
        return {"items": [{"name": n, "fields": {"kind": "constant"}} for n in names]}

    router, provider = _router(kinds)
    facts, _ = read_code(router, list(js), js.__getitem__, {"x": ft}, recipes=book)
    assert {f.name: f.fields["kind"] for f in facts.of_type("x")} == {
        "LIMIT": "constant",  # filled: its recipe has no kind
        "Store": "class",  # kept from its recipe
        "load": "function",
    }
    assert "- LIMIT (line 1)" in provider.requests[0].messages[0].content
    assert "- Store" not in provider.requests[0].messages[0].content  # nothing to fill


@pytest.mark.parametrize(
    ("value", "kept"),
    [
        ("Thrown when no task has the given id.", True),
        ("no task with id ${id}", True),
        ("A subclass; the shown lines do not state when it is thrown.", False),
        ("Base class with no specific trigger condition shown.", False),
        # Seen live (TypeScript sample): "does not say" about the loan request, not the code.
        ("Days a loan runs when the request does not say.", True),
        ("The code does not say what it returns.", False),
        ("The comment doesn't state a unit.", False),
        ("Not stated in the code provided.", False),
        ("  ", False),
    ],
)
def test_commentary_about_the_request_is_not_a_value(value: str, kept: bool) -> None:
    from docnevis.read.code import clean_value

    assert (clean_value(value) != "") is kept


def test_new_field_meanings_refresh_stored_values() -> None:
    book = RecipeBook(recipes=[GOOD])
    readings = Readings()
    router, _ = _router(_with_group("first"))
    read_code(router, list(GO), GO.__getitem__, {"crd": GROUPED}, recipes=book, readings=readings)

    router, _ = _router(_with_group("second"))
    facts, _ = read_code(
        router, list(GO), GO.__getitem__, {"crd": GROUPED}, recipes=book, readings=readings
    )
    assert {f.fields["group"] for f in facts.of_type("crd")} == {"first Gadget", "first Widget"}

    clearer = GROUPED.model_copy(update={"field_help": {"group": "the API group"}})
    facts, _ = read_code(
        router, list(GO), GO.__getitem__, {"crd": clearer}, recipes=book, readings=readings
    )
    assert {f.fields["group"] for f in facts.of_type("crd")} == {"second Gadget", "second Widget"}


def test_filling_shows_where_a_re_exported_item_is_defined() -> None:
    js = {
        "src/index.js": "export { parseDueDate } from './task.js';\n",
        "src/task.js": (
            "import { x } from './x.js';\n\n// Parses a due date.\n"
            "export function parseDueDate(value, now) {\n  return value;\n}\n"
        ),
    }
    ft = FactType(describe="exports", fields=["name", "signature"], look_in=["src/*.js"])
    book = RecipeBook(
        recipes=[
            Recipe(fact_type="x", glob="src/index.js", pattern=r"^export \{ (?P<name>\w+) \}")
        ],
        no_facts={"x": ["src/task.js"]},
    )

    def answer(request: Request) -> dict[str, Any]:
        return {"items": [{"name": "parseDueDate", "fields": {"signature": "(value, now)"}}]}

    router, provider = _router(answer)
    facts, _ = read_code(router, list(js), js.__getitem__, {"x": ft}, recipes=book)
    prompt = provider.requests[0].messages[0].content
    assert "parseDueDate is defined in src/task.js:" in prompt
    assert "3 | // Parses a due date." in prompt and "5 |   return value;" in prompt
    assert "import { x }" not in prompt.split("defined in")[1]
    assert facts.of_type("x")[0].fields["signature"] == "(value, now)"


def test_an_empty_string_in_the_code_is_shown_as_such() -> None:
    py = 'add.add_argument("--description", default="")\nadd.add_argument("--note")\n'
    recipe = Recipe(
        fact_type="flag",
        glob="cli.py",
        pattern=r'add_argument\("(?P<name>[^"]+)"(?:, default="?(?P<default>[^",)]*))?',
    )
    facts = apply_recipe(recipe, "cli.py", py, ["name", "default"])
    assert {f.name: f.fields.get("default") for f in facts} == {
        "--description": '""',  # set to an empty string
        "--note": "",  # no default in the code: left for the AI to fill
    }


def test_different_wording_of_a_field_is_not_a_conflict() -> None:
    ft = FactType(describe="kinds", fields=["name", "group"], look_in=["api/*.go"])
    recipe = GOOD.model_copy(
        update={"pattern": GOOD.pattern.replace("struct", "(?P<group>struct)")}
    )

    def worded(request: Request) -> dict[str, Any]:
        answer = _ai_kinds(request)
        for fact in answer["facts"]:
            fact["fields"]["group"] = "a Go struct type"
        return answer

    router, _ = _router(worded)
    facts, report = read_code(
        router,
        list(GO),
        GO.__getitem__,
        {"crd": ft},
        recipes=RecipeBook(recipes=[recipe]),
        verify={"api/widget_types.go"},
    )
    assert report.conflicts == []
    assert {f.fields["group"] for f in facts.of_type("crd")} == {"struct"}  # the code's word


def test_filling_reads_the_file_an_items_own_field_names() -> None:
    js = {
        "src/index.js": "export { run } from './cli.js';\n",
        "src/cli.js": "export async function run(argv, io) {\n  return 0;\n}\n",
    }
    # cli.js is not one of the fact type's files, but the item's module field names it.
    ft = FactType(
        describe="exports", fields=["name", "module", "signature"], look_in=["src/index.js"]
    )
    book = RecipeBook(
        recipes=[
            Recipe(
                fact_type="x",
                glob="src/index.js",
                pattern=r"^export \{ (?P<name>\w+) \} from '(?P<module>[^']+)'",
            )
        ]
    )

    def answer(request: Request) -> dict[str, Any]:
        return {"items": [{"name": "run", "fields": {"signature": "(argv, io)"}}]}

    router, provider = _router(answer)
    read_code(router, ["src/index.js"], js.__getitem__, {"x": ft}, recipes=book, repo_files=set(js))
    prompt = provider.requests[0].messages[0].content
    assert "run is defined in src/cli.js:" in prompt and "function run(argv, io)" in prompt


def test_a_changed_definition_elsewhere_refreshes_the_value() -> None:
    js = {
        "src/index.js": "export { run } from './cli.js';\n",
        "src/cli.js": "export async function run(argv) {\n  return 0;\n}\n",
    }
    ft = FactType(
        describe="exports", fields=["name", "module", "signature"], look_in=["src/index.js"]
    )
    book = RecipeBook(
        recipes=[
            Recipe(
                fact_type="x",
                glob="src/index.js",
                pattern=r"^export \{ (?P<name>\w+) \} from '(?P<module>[^']+)'",
            )
        ]
    )

    def signature(request: Request) -> dict[str, Any]:
        content = request.messages[0].content
        sig = content.split("function run", 1)[1].split(")", 1)[0] + ")"
        return {"items": [{"name": "run", "fields": {"signature": sig}}]}

    readings = Readings()

    def read(files: dict[str, str]) -> str:
        router, _ = _router(signature)
        facts, _ = read_code(
            router,
            ["src/index.js"],
            files.__getitem__,
            {"x": ft},
            recipes=book,
            readings=readings,
            repo_files=set(files),
        )
        return facts.of_type("x")[0].fields["signature"]

    assert read(js) == "(argv)"
    assert read(js) == "(argv)"  # nothing changed: kept
    changed = {**js, "src/cli.js": "export async function run(argv, io) {\n  return 0;\n}\n"}
    assert read(changed) == "(argv, io)"  # index.js is the same, but the definition changed


def test_the_definition_is_preferred_over_other_mentions() -> None:
    from docnevis.read.code import _elsewhere

    cli = (
        "const COMMANDS = {\n  add: {\n    async run(manager, parsed, output) {\n"
        "    },\n  },\n};\n\n"
        "export async function run(argv, io) {\n  return 0;\n}\n"
    )
    text = _elsewhere("run", "src/index.js", ["src/cli.js"], {"src/cli.js": cli}.__getitem__)
    assert "export async function run(argv, io)" in text
    assert "run(manager" not in text


def test_a_value_the_recipe_cuts_short_is_reported() -> None:
    make = {"Makefile": "test:\n\tgo test ./...\n\ncover:\n\tmkdir -p bin\n\tgo tool cover\n"}
    ft = FactType(describe="targets", fields=["name", "command"], look_in=["Makefile"])
    book = RecipeBook(
        recipes=[
            Recipe(
                fact_type="t",
                glob="Makefile",
                pattern=r"^(?P<name>\w+):\n\t(?P<command>[^\n]+)",
            )
        ]
    )

    def full(request: Request) -> dict[str, Any]:
        facts = [
            {"fields": {"name": "test", "command": "go test ./..."}, "line": 1, "quote": "test:"},
            {
                "fields": {"name": "cover", "command": "mkdir -p bin && go tool cover"},
                "line": 4,
                "quote": "cover:",
            },
        ]
        return {"facts": facts}

    router, _ = _router(full)
    facts, report = read_code(
        router, ["Makefile"], make.__getitem__, {"t": ft}, recipes=book, verify={"Makefile"}
    )
    (conflict,) = report.conflicts
    assert conflict.detail == (
        "the recipe captures only the start of cover's command ('mkdir -p bin && go tool cover')"
    )
    assert facts.facts[("t", "cover")].fields["command"] == "mkdir -p bin"  # the recipe's


def test_a_stored_value_naming_a_removed_item_is_asked_again() -> None:
    js = {
        "src/cli.js": (
            "add: {\n  run() {}\n},\n\ncount: {\n  run() {}\n},\n\nall: {\n  flag: true\n},\n"
        )
    }
    ft = FactType(describe="items", fields=["name", "applies_to"], look_in=["src/*.js"])
    book = RecipeBook(
        recipes=[Recipe(fact_type="x", glob="src/*.js", pattern=r"^(?P<name>\w+): \{")]
    )
    readings = Readings()

    def applies(names: str) -> Any:
        def answer(request: Request) -> dict[str, Any]:
            listed = [
                line[2:].split(" (line")[0]
                for line in request.messages[0].content.splitlines()
                if line[:2] == "- "
            ]
            return {"items": [{"name": n, "fields": {"applies_to": names}} for n in listed]}

        return answer

    def read(files: dict[str, str], names: str) -> dict[str, str]:
        router, _ = _router(applies(names))
        facts, _ = read_code(
            router, list(files), files.__getitem__, {"x": ft}, recipes=book, readings=readings
        )
        return {f.name: f.fields["applies_to"] for f in facts.of_type("x")}

    assert read(js, "add, count")["all"] == "add, count"
    # The file changes elsewhere: `all`'s own lines are the same, so its value is kept...
    edited = {"src/cli.js": js["src/cli.js"] + "\n// a comment\n"}
    assert read(edited, "reworded")["all"] == "add, count"
    # ...but once `count` is removed, a value that names it is asked again.
    without = {"src/cli.js": js["src/cli.js"].replace("count: {\n  run() {}\n},\n\n", "")}
    assert read(without, "add")["all"] == "add"


def test_an_item_defined_in_several_places_is_listed_with_all_its_lines() -> None:
    js = {"src/cli.js": "list: {\n  all: true,\n},\nsearch: {\n  all: true,\n},\n"}
    ft = FactType(describe="options", fields=["name", "applies_to"], look_in=["src/*.js"])
    book = RecipeBook(
        recipes=[Recipe(fact_type="o", glob="src/*.js", pattern=r"^  (?P<name>\w+): ")]
    )

    def answer(request: Request) -> dict[str, Any]:
        return {"items": [{"name": "all", "fields": {"applies_to": "list, search"}}]}

    router, provider = _router(answer)
    read_code(router, list(js), js.__getitem__, {"o": ft}, recipes=book)
    assert "- all (lines 2, 5)" in provider.requests[0].messages[0].content


def test_only_the_field_that_names_a_removed_item_is_refreshed() -> None:
    from docnevis.read.facts import Evidence

    readings = Readings()
    fact = Fact("o", "all", {"name": "all"}, [Evidence("cli.js", 1, "all")])
    fact.fields.update({"applies_to": "list, count", "description": "Includes done tasks."})
    readings.stable_values(fact, {"applies_to", "description"}, "w", remember=True)

    readings.forget_stale(fact, {"count"})
    again = Fact("o", "all", {"name": "all", "applies_to": "list", "description": "Reworded."})
    readings.stable_values(again, {"applies_to", "description"}, "w", remember=True)
    assert again.fields["applies_to"] == "list"  # refreshed
    assert again.fields["description"] == "Includes done tasks."  # kept word for word


def test_a_flag_and_an_argument_of_the_same_word_stay_two_items() -> None:
    py = {
        "cli.py": 'listing.add_argument("-n", "--limit", type=int)\nbudget.add_argument("limit")\n'
    }
    ft = FactType(describe="flags", fields=["name"], look_in=["cli.py"])
    book = RecipeBook(
        recipes=[
            Recipe(
                fact_type="f",
                glob="cli.py",
                pattern=r'add_argument\((?:"-\w", )?"(?P<name>[^"]+)"',
            )
        ]
    )
    router, _ = _router(_ai_kinds)
    facts, _ = read_code(router, list(py), py.__getitem__, {"f": ft}, recipes=book)
    assert sorted(f.name for f in facts.of_type("f")) == ["--limit", "limit"]


def test_notes_skip_dash_spellings_and_lines_the_change_did_not_touch() -> None:
    from docnevis.read.code import RecipeConflict, _only
    from docnevis.read.facts import Evidence

    def fact(name: str, quote: str) -> Fact:
        return Fact("flag", name, {"name": name}, [Evidence("cli.py", 1, quote)])

    recipe = [
        fact("--skip-invalid", 'p.add_argument("--skip-invalid")'),
        fact("--max", 'p.add_argument("-n", "--max")'),
        fact("--to", 'p.add_argument("--to")'),
    ]
    ai = [fact("skip_invalid", 'p.add_argument("--skip-invalid")'), fact("--max", "x")]
    ai_only, recipe_only = _only(ai, recipe)
    # The same flag written without its dashes is not a difference.
    assert ai_only == () and [n for n, _ in recipe_only] == ["--to"]

    conflict = RecipeConflict("cli.py", "flag", ai_only=ai_only, recipe_only=recipe_only)
    assert conflict.detail == "only the recipe found --to"
    # "--to" was on the same line before the change: the AI read unchanged code differently.
    assert conflict.about_change('p.add_argument("--to")\n') is None
    assert conflict.about_change("p.add_argument('--until')\n") == conflict
    assert conflict.about_change(None) == conflict
    failed = RecipeConflict("cli.py", "flag", error="pattern took too long")
    assert failed.about_change('p.add_argument("--to")\n') == failed


def test_a_relearned_recipe_keeps_its_place() -> None:
    book = RecipeBook(
        recipes=[Recipe(fact_type=t, glob="*", pattern=r"(?P<name>\w+)") for t in ("a", "b", "c")]
    )
    book.replace_type("b", [Recipe(fact_type="b", glob="x/*", pattern=r"(?P<name>\w+)")])
    assert [(r.fact_type, r.glob) for r in book.recipes] == [("a", "*"), ("b", "x/*"), ("c", "*")]
    book.replace_type("d", [Recipe(fact_type="d", glob="*", pattern=r"(?P<name>\w+)")])
    assert [r.fact_type for r in book.recipes] == ["a", "b", "c", "d"]


def test_notes_skip_an_item_named_by_its_short_form() -> None:
    from docnevis.read.code import _only
    from docnevis.read.facts import Evidence

    quote = 'listing.add_argument("-n", "--max", type=int)'
    ai = [Fact("flag", "-n", {"name": "-n"}, [Evidence("cli.py", 5, quote)])]
    recipe = [Fact("flag", "--max", {"name": "--max"}, [Evidence("cli.py", 5, quote)])]
    assert _only(ai, recipe) == ((), ())
    other = [Fact("flag", "--to", {"name": "--to"}, [Evidence("cli.py", 6, 'p.add("--to")')])]
    assert [n for n, _ in _only(ai, other)[0]] == ["-n"]


JS_CLI = """const COMMANDS = {
  add: {
    options: {
      due: { short: 'd' },
    },
    run() {
      out('Added task');
    },
  },
  list: {
    run() {},
  },
};
"""
CMD = FactType(describe="commands", fields=["name", "description"], look_in=["cli.js"])
OPT = FactType(describe="options", fields=["name", "description"], look_in=["cli.js"])
NESTED = RecipeBook(
    recipes=[
        Recipe(fact_type="cmd", glob="cli.js", pattern=r"^  (?P<name>\w+): \{"),
        Recipe(fact_type="opt", glob="cli.js", pattern=r"^      (?P<name>\w+): \{ short"),
    ]
)


def _describe(wording: str) -> Any:
    def answer(request: Request) -> dict[str, Any]:
        content = request.messages[0].content
        names = [line[2:].split(" (line")[0] for line in content.splitlines() if line[:2] == "- "]
        return {"items": [{"name": n, "fields": {"description": f"{wording} {n}"}} for n in names]}

    return answer


def _read_nested(text: str, wording: str, readings: Readings) -> dict[str, str]:
    router, _ = _router(_describe(wording))
    facts, _ = read_code(
        router,
        ["cli.js"],
        {"cli.js": text}.__getitem__,
        {"cmd": CMD, "opt": OPT},
        recipes=NESTED,
        readings=readings,
    )
    return {f.name: f.fields["description"] for f in facts.of_type("cmd")}


def test_a_commands_own_lines_include_the_options_defined_inside_it() -> None:
    readings = Readings()
    assert _read_nested(JS_CLI, "first", readings) == {"add": "first add", "list": "first list"}
    # The command's run body changed, after its option: its description is asked again.
    changed = JS_CLI.replace("'Added task'", "'Added task #'")
    assert _read_nested(changed, "second", readings) == {"add": "second add", "list": "first list"}


def test_values_stored_under_the_older_fingerprint_move_over_word_for_word() -> None:
    from docnevis.read.code import _how_asked
    from docnevis.read.readings import digest, windows

    readings = Readings()
    _read_nested(JS_CLI, "first", readings)
    # As an earlier version stored them: lines up to the next item of any kind.
    lines = JS_CLI.splitlines()
    facts = [
        Fact("cmd", "add", {"name": "add"}, [Evidence("cli.js", 2, lines[1])]),
        Fact("opt", "due", {"name": "due"}, [Evidence("cli.js", 4, lines[3])]),
        Fact("cmd", "list", {"name": "list"}, [Evidence("cli.js", 10, lines[9])]),
    ]
    old = digest(windows(facts, "cli.js", JS_CLI)["add"], _how_asked(CMD))
    readings.values[("cmd", "add")] = ("add", old, {"description": "kept as it was"})
    assert _read_nested(JS_CLI, "second", readings)["add"] == "kept as it was"
    assert readings.values[("cmd", "add")][1] != old  # now under the new fingerprint


def test_other_lines_naming_an_item_count_but_lists_do_not() -> None:
    from docnevis.read.readings import mention_lines

    text = (
        'top = commands.add_parser("top")\n'
        'top.add_argument("-n", "--count", type=int, default=3)\n'
        'COMMANDS = ["top", "months"]\n'
        'months = commands.add_parser("months")\n'
    )
    facts = [
        Fact("cmd", n, {"name": n}, [Evidence("cli.py", i, f'add_parser("{n}")')])
        for i, n in ((1, "top"), (4, "months"))
    ]
    named = mention_lines(facts, text)
    # The default belongs to `top`; the list names both, so it is about neither.
    assert 'top.add_argument("-n", "--count", type=int, default=3)' in named["top"]
    assert not any("COMMANDS" in line for lines in named.values() for line in lines)


PY_CLI = (
    'top = commands.add_parser("top")\n'
    'top.add_argument("-n", "--count", type=int, default=3)\n'
    "\n"
    'months = commands.add_parser("months")\n'
    'NAMES = ["top", "months"]\n'
)
PY_CMD = FactType(describe="commands", fields=["name", "description"], look_in=["cli.py"])
PY_BOOK = RecipeBook(
    recipes=[
        Recipe(
            fact_type="cmd",
            glob="cli.py",
            pattern=r'^\w+ = commands\.add_parser\("(?P<name>\w+)"\)',
        )
    ]
)


def _read_py(text: str, wording: str, readings: Readings) -> dict[str, str]:
    router, _ = _router(_describe(wording))
    facts, _ = read_code(
        router,
        ["cli.py"],
        {"cli.py": text}.__getitem__,
        {"cmd": PY_CMD},
        recipes=PY_BOOK,
        readings=readings,
    )
    return {f.name: f.fields["description"] for f in facts.of_type("cmd")}


def test_a_changed_line_naming_the_item_asks_again_a_changed_list_does_not() -> None:
    readings = Readings()
    assert _read_py(PY_CLI, "first", readings) == {"months": "first months", "top": "first top"}
    # Its default changed on another line that names it: `top` is described again.
    changed = PY_CLI.replace("default=3", "default=5")
    assert _read_py(changed, "second", readings) == {"months": "first months", "top": "second top"}
    # A list that names both changed: about neither, so both keep their words.
    listed = changed.replace('["top", "months"]', '["months", "top"]')
    assert _read_py(listed, "third", readings) == {"months": "first months", "top": "second top"}


def test_other_code_calling_a_function_of_the_same_name_is_not_about_the_item() -> None:
    from docnevis.read.readings import mention_lines, writes_name

    assert not writes_name("GET", 'fputs(kv_get(store, key, &v) == KV_OK ? "1" : "0", out);')
    assert not writes_name("list", "const open = manager.list({ status: 'todo' });")
    assert writes_name("top", 'top.add_argument("-n", "--count", default=3)')
    assert writes_name("GET", '{"GET", 1, 1, "GET <key>", handle_get},')
    facts = [Fact("cmd", n, {"name": n}) for n in ("list", "oldest")]
    text = "  list: {\n  oldest: {\n    run() { manager.list(); },\n"
    assert mention_lines(facts, text)["list"] == ["list: {"]
    assert mention_lines(facts, text, legacy=True)["list"] == [
        "list: {",
        "run() { manager.list(); },",
    ]


def test_a_new_item_calling_an_old_ones_name_leaves_its_values_alone() -> None:
    readings = Readings()
    assert _read_nested(JS_CLI, "first", readings)["list"] == "first list"
    added = JS_CLI.replace(
        "  list: {\n", "  oldest: {\n    run() {\n      manager.list();\n    },\n  },\n  list: {\n"
    )
    described = _read_nested(added, "second", readings)
    assert described["list"] == "first list"  # not asked again: its own lines did not change
    assert described["oldest"] == "second oldest"


def test_values_stored_under_the_earlier_mention_rule_move_over_word_for_word() -> None:
    from docnevis.read.code import _how_asked, _item_print
    from docnevis.read.readings import mention_lines, windows

    text = JS_CLI.replace("out('Added task');", "out('Added task'); manager.list();")
    readings = Readings()
    _read_nested(text, "first", readings)
    lines = text.splitlines()
    facts = [
        Fact("cmd", "add", {"name": "add"}, [Evidence("cli.js", 2, lines[1])]),
        Fact("cmd", "list", {"name": "list"}, [Evidence("cli.js", 10, lines[9])]),
    ]
    window = windows(facts, "cli.js", text)["list"]
    then = mention_lines(facts, text, legacy=True)["list"]
    old = _item_print(window, _how_asked(CMD), None, then)
    readings.values[("cmd", "list")] = ("list", old, {"description": "kept as it was"})
    readings.moved = 0
    assert _read_nested(text, "second", readings)["list"] == "kept as it was"
    assert readings.values[("cmd", "list")][1] != old and readings.moved == 1


def test_values_move_over_even_when_the_change_adds_a_line_only_the_earlier_rule_counted() -> None:
    from docnevis.read.code import _how_asked, _item_print
    from docnevis.read.readings import mention_lines, windows

    # Before: `add` calls manager.list(), which only the earlier rule counted for `list`.
    text = JS_CLI.replace("out('Added task');", "out('Added task'); manager.list();")
    readings = Readings()
    _read_nested(text, "first", readings)
    lines = text.splitlines()
    facts = [
        Fact("cmd", "add", {"name": "add"}, [Evidence("cli.js", 2, lines[1])]),
        Fact("cmd", "list", {"name": "list"}, [Evidence("cli.js", 10, lines[9])]),
    ]
    old = _item_print(
        windows(facts, "cli.js", text)["list"],
        _how_asked(CMD),
        None,
        mention_lines(facts, text, legacy=True)["list"],
    )
    readings.values[("cmd", "list")] = ("list", old, {"description": "kept as it was"})
    # The same change adds a command whose body calls manager.list().
    added = text.replace(
        "  list: {\n", "  oldest: {\n    run() {\n      manager.list();\n    },\n  },\n  list: {\n"
    )
    assert _read_nested(added, "second", readings)["list"] == "kept as it was"


def test_values_move_over_when_the_new_rule_counts_more_lines() -> None:
    from docnevis.read.code import _earlier_prints, _item_print

    # The earlier rule skipped `echo "all tests passed"` (it read "tests" as the target test).
    earlier = ["all: $(TARGET)"]
    named = ["all: $(TARGET)", 'echo "all tests passed"']
    assert _item_print("w", "h", None, earlier) in _earlier_prints("w", "h", None, earlier, named)
    assert _earlier_prints("w", "h", None, named, named) == []


def test_a_name_written_in_parts_is_built_by_name_format(tmp_path: Path) -> None:
    from docnevis.read.recipes import Recipe, RecipeBook, apply_recipe, compare

    code = 'app.get(\n  "/books",\n  handler,\n);\napp.post("/loans/:id/return", x);\n'
    recipe = Recipe(
        fact_type="route",
        glob="src/*.ts",
        pattern=r'\bapp\.(?P<method>get|post)\(\s*"(?P<path>/[^"]*)"',
        name_format="{method|upper} {path}",
    )
    facts = apply_recipe(recipe, "src/app.ts", code, ["name", "method", "path"])
    assert [(f.name, f.evidence[0].line) for f in facts] == [
        ("GET /books", 1),
        ("POST /loans/:id/return", 5),
    ]
    # A recipe whose names only normalize to the same key does not pass the agreement test.
    garbled = Recipe(
        fact_type="route", glob="src/*.ts", pattern=r'\bapp\.(?P<name>get\(\s*"/[^"]*)"'
    )
    expected = [f.model_copy() if hasattr(f, "model_copy") else f for f in facts[:1]]
    result = compare(apply_recipe(garbled, "src/app.ts", code, ["name"]), expected)
    assert not result.ok and "name_format" in result.summary()
    # Saved recipes name the format only where they use one.
    book = RecipeBook(recipes=[recipe, garbled])
    text = book.save(tmp_path).read_text()
    assert text.count("name_format") == 1


def test_a_command_name_as_the_command_line_writes_it(tmp_path: Path) -> None:
    # Seen live (Rust sample): clap's `enum Command { Search, ShowStats }` is typed `search`
    # and `show-stats`; the AI reads the identifiers, the recipe writes the typed form.
    from docnevis.read.recipes import Recipe, apply_recipe, compare, kebab

    assert [kebab(v) for v in ("ShowStats", "show_stats", "HTTPServer", "search")] == [
        "show-stats",
        "show-stats",
        "http-server",
        "search",
    ]
    code = "pub enum Command {\n    Search {\n    },\n    ShowStats,\n}\n"
    recipe = Recipe(
        fact_type="cmd",
        glob="src/*.rs",
        pattern=r"(?m)^    (?P<variant>[A-Z]\w*)",
        name_format="{variant|kebab}",
    )
    facts = apply_recipe(recipe, "src/cli.rs", code, ["name"])
    assert [(f.name, f.evidence[0].line) for f in facts] == [("search", 2), ("show-stats", 4)]
    ai = [
        Fact("cmd", n, {"name": n}, f.evidence)
        for f, n in zip(facts, ["Search", "ShowStats"], strict=True)
    ]
    assert compare(facts, ai).ok  # the same names, written as typed


def test_a_built_name_is_named_only_in_quotes() -> None:
    # Seen live (Rust sample): the output format `text` (variant `Text`) was asked again when
    # a new test wrote `let text = render(&LogfmtFormatter);`.
    from docnevis.read.code import _earlier_prints, _item_print
    from docnevis.read.readings import mention_lines

    code = (
        "pub enum OutputFormat {\n"
        "    /// The record as in the file.\n"
        "    Text,\n"
        "}\n"
        'fn name(&self) -> &str { "text" }\n'
        "let text = render(&TextFormatter);\n"
        "fn add(x: i32) {}\n"
        "let y = add(1);\n"
    )
    built = Fact("fmt", "text", {}, [Evidence("f.rs", 2, "/// The record as in the file.")])
    written = Fact("fn", "add", {}, [Evidence("f.rs", 7, "fn add(x: i32) {}")])
    assert mention_lines([built], code)["text"] == ['fn name(&self) -> &str { "text" }']
    assert len(mention_lines([built], code, unquoted=True)["text"]) == 2
    assert mention_lines([written], code)["add"] == ["fn add(x: i32) {}", "let y = add(1);"]
    # Values stored under the earlier rule move over, also when the change adds a test line.
    stored = _item_print("w", "h", None, mention_lines([built], code, unquoted=True)["text"])
    later = code + "let text = render(&LogfmtFormatter);\n"
    earlier = mention_lines([built], later, unquoted=True)["text"]
    named = mention_lines([built], later)["text"]
    assert stored in _earlier_prints("w", "h", None, earlier, named)


def test_values_move_over_when_the_change_adds_two_of_many_earlier_lines() -> None:
    from docnevis.read.code import _earlier_prints, _item_print

    # Seen live (Rust sample): 10 lines only the earlier rule counted; the change added two.
    before = [f"let text = render({i});" for i in range(10)]
    stored = _item_print("w", "h", None, before)
    earlier = [*before[:4], "let text = new();", *before[4:], "text,"]
    assert stored in _earlier_prints("w", "h", None, earlier, [])


def test_a_failed_relearn_removes_earlier_recipes_that_no_longer_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # DocNevis on itself: a new `describe` made the AI read 63 options where the earlier recipe
    # found 37; the re-learn failed, and the earlier recipe kept reading the old 37.
    import shutil

    repo = tmp_path / "repo"
    for path, text in GO.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    (repo / ".docnevis.yml").write_text(
        dump_config(Config(llm=default_llm(), fact_types={"crd": CRD}))
    )
    reading: dict[str, Any] = {"read": _ai_kinds, "recipe": GOOD}

    def model(request: Request) -> dict[str, Any]:
        if request.json_schema and "recipes" in request.json_schema["properties"]:
            return _answer(reading["recipe"])
        return reading["read"](request)

    provider = FakeProvider(is_local=False, data=model)
    monkeypatch.setattr(
        cli, "Router", lambda llm, root: Router(llm, root, factory=factory_for(provider))
    )
    monkeypatch.setattr(cli, "out", Console(width=200))
    monkeypatch.setattr(cli, "head_commit", lambda root: None)
    learn = ["recipes", "learn", str(repo), "--attempts", "1"]
    assert "accepted: 1 recipe" in CliRunner().invoke(cli.app, learn).output

    # The same reading, a recipe that finds nothing: the earlier one still matches, kept.
    shutil.rmtree(repo / ".docnevis" / "cache")
    reading["recipe"] = GOOD.model_copy(update={"pattern": r"^never (?P<name>\w+)"})
    result = CliRunner().invoke(cli.app, learn)
    assert "the earlier recipes still match and are kept" in result.output
    assert RecipeBook.load(repo).for_type("crd")

    # The AI now also reads `helper`: the earlier recipe misses it, so it is removed.
    def with_helper(request: Request) -> dict[str, Any]:
        found = _ai_kinds(request)["facts"]
        for line in request.messages[0].content.splitlines():
            if "| type helper" in line:
                quote = line.split("| ", 1)[1]
                found.append(
                    {"fields": {"name": "helper"}, "line": int(line.split("|")[0]), "quote": quote}
                )
        return {"facts": found}

    shutil.rmtree(repo / ".docnevis" / "cache")
    reading["read"], reading["recipe"] = with_helper, GOOD
    result = CliRunner().invoke(cli.app, learn)
    assert "no longer match the AI's reading, so they are removed" in result.output
    assert RecipeBook.load(repo).for_type("crd") == []


def test_a_field_built_from_parts_and_names_that_differ_by_a_space() -> None:
    # DocNevis on itself: `@recipes_app.command("learn")` over `def recipes_learn` is the
    # command `recipes learn`; the recipe took `recipes_learn`, and the agreement test let it.
    from docnevis.read.recipes import _reads_alike

    code = '@recipes_app.command("learn")\ndef recipes_learn() -> None:\n    pass\n'
    recipe = Recipe(
        fact_type="cmd",
        glob="cli.py",
        pattern=r'^@(?P<group>\w+)_app\.command\("(?P<name>[\w-]+)"\)\ndef (?P<func>\w+)',
        field_formats={"parent": "{group}", "path": "{group} {name}"},
    )
    (fact,) = apply_recipe(recipe, "cli.py", code, ["parent", "path"])
    assert fact.fields["parent"] == "recipes" and fact.fields["path"] == "recipes learn"
    assert _reads_alike("show-stats", "ShowStats") and _reads_alike("GET /books", "get  /books")
    assert not _reads_alike("recipes_learn --type", "recipes learn --type")
    with pytest.raises(RecipeError, match="field_formats for path uses cmd"):
        Recipe(
            fact_type="cmd", glob="*", pattern=r"(?P<name>\w+)", field_formats={"path": "{cmd}"}
        ).compiled()


def test_a_recipe_writes_route_parameters_in_braces() -> None:
    """`router.GET(baseURL+"/:id/zones", ...)` is the route `GET /{id}/zones`, as docs write it."""
    from docnevis.read.learn import run_recipes

    text = 'router.GET(baseURL+"/:federationContextId/zones", wrapper.GetZones)\n'
    recipe = Recipe(
        fact_type="route",
        glob="server.go",
        pattern=r'router\.(?P<method>[A-Z]+)\(baseURL\+"(?P<path>[^"]*)"',
        name_format="{method} {path|braces}",
    )
    found, errors = run_recipes([recipe], ["server.go"], {"server.go": text}.__getitem__, ["name"])
    assert not errors and [f.name for f in found] == ["GET /{federationContextId}/zones"]
