"""Generated sections `docnevis init` proposes in docs that already exist."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from docnevis.config import FactType, Mapping, default_llm
from docnevis.handedits import describe_edit, doc_edits
from docnevis.init import AGENT_FILES, human_docs, render
from docnevis.initsections import (
    add_markers,
    apply_sections,
    candidates,
    propose_sections,
)
from docnevis.llm.base import Request
from docnevis.llm.router import Router
from docnevis.managed import find_regions
from docnevis.repo import Inventory
from tests.conftest import FakeProvider, factory_for

README = """\
# tool

Commands:

- `add`: adds a task
- `list`: lists tasks
- `done`: marks a task done

| Option | Meaning |
| --- | --- |
| `--all` | show every task |
| `--json` | print JSON |
| `--file` | the task file |

Some examples:

- run `tool add`
- then `tool list`
- and `tool done 1`

```text
tool
├── add
├── list
└── done
```
"""

TYPES = {
    "cmd": FactType(describe="commands", fields=["name", "help"], look_in=["src/*.py"]),
    "opt": FactType(describe="options", fields=["name"], look_in=["src/*.py"]),
}


def _answer(request: Request) -> dict[str, Any]:
    text = request.messages[0].content
    assert "## Block 0: list in README.md, lines 5-7" in text
    return {
        "sections": [
            {  # the command list: kept
                "block": 0,
                "fact_type": "cmd",
                "template": "list",
                "columns": [],
                "item": "`{{ name }}`: {{ help }}",
                "root": "",
                "new_fields": [],
                "why": "every command",
            },
            {  # the options table, with a field the kind lacks: kept, field added
                "block": 1,
                "fact_type": "opt",
                "template": "table",
                "columns": [
                    {"header": "Option", "value": "`{{ name }}`"},
                    {"header": "Meaning", "value": "{{ meaning }}"},
                ],
                "item": "",
                "root": "",
                "why": "every option",
                "new_fields": [{"field": "meaning", "meaning": "what the option does"}],
            },
            {  # the examples: the template does not fit their lines
                "block": 2,
                "fact_type": "cmd",
                "template": "list",
                "columns": [],
                "item": "`{{ name }}`: {{ help }}",
                "root": "",
                "new_fields": [],
                "why": "x",
            },
            {  # the tree
                "block": 3,
                "fact_type": "cmd",
                "template": "tree",
                "columns": [],
                "item": "{{ name }}",
                "root": "tool",
                "new_fields": [],
                "why": "tree",
            },
        ]
    }


def test_candidates_are_tables_lists_and_trees_outside_sections() -> None:
    found = candidates("README.md", README)
    assert [(c.kind, c.first, c.last) for c in found] == [
        ("list", 5, 7),
        ("table", 9, 13),
        ("list", 17, 19),
        ("tree", 21, 26),
    ]
    marked = "<!-- docnevis:begin id=x -->\n" + README + "<!-- docnevis:end -->\n"
    assert candidates("README.md", marked) == []


def test_proposals_are_checked_against_the_rows_and_marked(tmp_path: Path) -> None:
    provider = FakeProvider(is_local=False, data=_answer)
    router = Router(default_llm(), tmp_path, use_cache=False, factory=factory_for(provider))
    types = {k: v.model_copy(deep=True) for k, v in TYPES.items()}
    mappings = [Mapping(docs="README.md", facts=["cmd"])]
    proposal = propose_sections(router, types, mappings, {"README.md": README}, 100_000)
    assert [(s.region.id, s.first, s.last) for s in proposal.sections] == [
        ("readme-cmd", 5, 7),
        ("readme-opt", 9, 13),
        ("readme-cmd-2", 21, 26),
    ]
    assert any("does not fit its lines" in d for d in proposal.dropped)
    table = proposal.sections[1].region
    assert [c.value for c in table.columns] == ["`{{ name }}`", "{{ fields.meaning }}"]
    assert proposal.sections[2].region.fence == "text"

    apply_sections(proposal, types, mappings)
    assert types["opt"].fields == ["name", "meaning"]
    assert types["opt"].field_help == {"meaning": "what the option does"}
    assert mappings[0].facts == ["cmd", "opt"]
    assert [r.id for r in mappings[0].managed] == ["readme-cmd", "readme-opt", "readme-cmd-2"]

    marked = add_markers("README.md", README, proposal.sections)
    regions, problems = find_regions(marked.split("\n"))
    assert problems == [] and [r.id for r in regions] == [
        "readme-cmd",
        "readme-opt",
        "readme-cmd-2",
    ]
    # The text itself is unchanged: only the marker lines are added.
    assert [line for line in marked.split("\n") if "docnevis:" not in line] == README.split("\n")


def test_rejected_templates() -> None:
    from docnevis.initsections import _check

    (_, table, _, _) = candidates("README.md", README)
    base = {"block": 1, "fact_type": "opt", "template": "table", "item": "", "root": ""}
    bad_header = {
        **base,
        "columns": [
            {"header": "Flag", "value": "`{{ name }}`"},
            {"header": "Meaning", "value": "{{ name }}"},
        ],
    }
    assert "do not match the table's headers" in _check(bad_header, table, TYPES)[1]
    unknown = {
        **base,
        "columns": [
            {"header": "Option", "value": "`{{ name }}`"},
            {"header": "Meaning", "value": "{{ nope }}"},
        ],
    }
    assert "unknown field(s) nope" in _check(unknown, table, TYPES)[1]
    no_name = {
        **base,
        "columns": [
            {"header": "Option", "value": "{{ help }}"},
            {"header": "Meaning", "value": "{{ help }}"},
        ],
    }
    assert (
        "no column shows the item's name"
        in _check(no_name, table, {**TYPES, "opt": TYPES["cmd"]})[1]
    )


def test_rst_markers_leave_blank_lines() -> None:
    text = "Title\n=====\n\n* ``add``\n* ``list``\n* ``done``\n"
    (cand,) = candidates("docs/cli.rst", text)
    from docnevis.config import ManagedRegion
    from docnevis.initsections import ProposedSection

    section = ProposedSection(
        "docs/cli.rst", cand.first, cand.last, ManagedRegion(id="cli-cmd", template="list"), ""
    )
    marked = add_markers("docs/cli.rst", text, [section])
    assert ".. docnevis:begin id=cli-cmd\n\n* ``add``" in marked
    assert "* ``done``\n\n.. docnevis:end" in marked


def test_files_for_ai_agents_are_not_docs_to_map(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "ai-docs" / "cards").mkdir(parents=True)
    (tmp_path / "README.md").write_text("# x\n")
    (tmp_path / "docs" / "cli.md").write_text("# cli\n")
    for name in AGENT_FILES:
        (tmp_path / name).write_text("# agents\n")
    (tmp_path / "llms-full.txt").write_text(
        "# x\n\n<!-- generated by DocNevis from the docs; edit the docs, not this file -->\n"
    )
    (tmp_path / "ai-docs" / "cards" / "src.md").write_text("---\ngenerated_by: DocNevis (m)\n---\n")
    assert sorted(human_docs(Inventory.scan(tmp_path))) == ["README.md", "docs/cli.md"]


def test_the_config_says_why() -> None:
    from docnevis.config import Config, ManagedRegion

    mapping = Mapping(docs="README.md", facts=["cmd"], managed=[ManagedRegion(id="readme-cmd")])
    config = Config(llm=default_llm(local=False), fact_types=dict(TYPES), mappings=[mapping])
    why = {
        "cmd": "Docs list every command.",
        "README.md": "It lists them.",
        "#readme-cmd": "A full list.",
    }
    text = render(config, "test", why)
    assert "  # Docs list every command.\n  cmd:\n" in text
    assert "# It lists them.\n- docs: README.md\n" in text
    assert "  # A full list.\n  - id: readme-cmd\n" in text


def test_the_first_rebuild_keeps_the_wording_people_wrote() -> None:
    from docnevis.config import Column, Config, ManagedRegion
    from docnevis.read.facts import Fact, FactSet
    from docnevis.read.readings import Readings

    region = ManagedRegion(
        id="readme-cmd",
        fact_type="cmd",
        columns=[
            Column(header="Command", value="`{{ name }}`"),
            Column(header="Help", value="{{ fields.help }}"),
        ],
    )
    config = Config(
        llm=default_llm(local=False),
        fact_types=dict(TYPES),
        mappings=[Mapping(docs="README.md", facts=["cmd"], managed=[region])],
    )
    doc = (
        "<!-- docnevis:begin id=readme-cmd -->\n| Command | Help |\n| --- | --- |\n"
        "| `add` | Adds one task to the list |\n| `list` | - |\n<!-- docnevis:end -->\n"
    )
    facts = FactSet()
    facts.add(Fact("cmd", "add", {"name": "add", "help": "Add a task"}))
    facts.add(Fact("cmd", "list", {"name": "list", "help": "List tasks"}))
    readings = Readings()
    for fact in facts.of_type("cmd"):  # values the AI filled
        readings.values[("cmd", fact.name)] = (fact.name, "w", {"help": fact.fields["help"]})
    (edit,) = doc_edits(config, {"README.md": doc}, facts, readings)
    assert facts.of_type("cmd")[0].fields["help"] == "Adds one task to the list"
    assert "keeps the text the doc already had" in describe_edit(edit)
    assert readings.values[("cmd", "add")][2]["help"] == "Adds one task to the list"
    # Once DocNevis has written the section, this is no longer done (normal hand edits).
    readings.written["README.md#readme-cmd"] = "x"
    assert all(not e.existing for e in doc_edits(config, {"README.md": doc}, facts, readings))


def test_the_row_of_an_item_is_the_one_that_starts_with_it() -> None:
    from docnevis.handedits import _row_for
    from docnevis.read.facts import Fact

    rows = [["`NotFoundError`", "TaskflowError"], ["`TaskflowError`", "Error"], ["`all`", "x"]]
    assert _row_for(Fact("e", "TaskflowError"), rows) == rows[1]
    assert _row_for(Fact("o", "--all"), rows) == rows[2]  # written without its dashes
    assert _row_for(Fact("r", "GET /notes"), [["GET", "/notes"]]) == ["GET", "/notes"]


def test_rebuilt_items_keep_the_order_of_their_own_rows() -> None:
    from docnevis.managed import order_facts
    from docnevis.read.facts import Fact

    table = "| Class | Extends |\n| `NotFoundError` | TaskflowError |\n| `TaskflowError` | Error |"
    facts = [Fact("e", "TaskflowError"), Fact("e", "NotFoundError")]
    assert [f.name for f in order_facts(facts, table, "keep", {})] == [
        "NotFoundError",
        "TaskflowError",
    ]
    options = "| Option |\n| `all` |\n| `due` |"
    flags = [Fact("o", "--due"), Fact("o", "--all")]
    assert [f.name for f in order_facts(flags, options, "keep", {})] == ["--all", "--due"]


def test_new_pages_match_the_peoples_docs_not_the_ai_docs(tmp_path: Path) -> None:
    from docnevis.write.generate import project_format

    (tmp_path / "docs").mkdir()
    (tmp_path / "ai-docs" / "cards").mkdir(parents=True)
    (tmp_path / "README.md").write_text("# x\n")
    (tmp_path / "docs" / "a.rst").write_text("A\n=\n")
    (tmp_path / "docs" / "b.rst").write_text("B\n=\n")
    (tmp_path / "AGENTS.md").write_text("# agents\n")
    for card in ("one", "two"):
        (tmp_path / "ai-docs" / "cards" / f"{card}.md").write_text(
            "---\ngenerated_by: DocNevis (m)\n---\n"
        )
    assert project_format(Inventory.scan(tmp_path)) == "rst"


def test_commentary_about_code_not_shown() -> None:
    from docnevis.write.grounding import commentary

    text = (
        "The storage module manages it, and that code is not shown on this page. "
        "The password is not shown in the output. Run `ledger` to start."
    )
    assert commentary(text) == [
        "The storage module manages it, and that code is not shown on this page."
    ]


def test_a_page_shows_the_writer_the_files_its_plan_names(tmp_path: Path) -> None:
    from docnevis.read.facts import FactSet
    from docnevis.write.generate import Page, PageSection, _excerpts

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "storage.py").write_text("DEFAULT = 'ledger.json'\n")
    (tmp_path / "src" / "other.py").write_text("x = 1\n")
    page = Page(
        "docs/data.md",
        "Data",
        "",
        [],
        [PageSection("File", "prose", about="How storage.py finds the file")],
    )
    shown = _excerpts(page, FactSet(), Inventory.scan(tmp_path), 10_000)
    assert "### src/storage.py" in shown and "other.py" not in shown


def _init_answers(request: Request) -> dict[str, Any]:
    props = (request.json_schema or {}).get("properties", {})
    if "sections" in props:
        return {
            "sections": [
                {
                    "block": 0,
                    "fact_type": "k8s_resource",
                    "template": "table",
                    "columns": [{"header": "Resource", "value": "{{ name }}"}],
                    "item": "",
                    "root": "",
                    "new_fields": [],
                    "why": "every resource",
                }
            ]
        }
    if "pages" in props:
        return {
            "pages": [
                {
                    "path": "docs/controllers.md",
                    "title": "Controllers",
                    "summary": "s",
                    "fact_types": ["reconciler"],
                    "sections": [],
                }
            ]
        }
    return {
        "fact_types": [
            {
                "name": "k8s_resource",
                "describe": "CRD kinds",
                "fields": ["kind"],
                "field_help": [],
                "look_in": ["api/**/*_types.go"],
                "why": "docs list them",
            },
            {
                "name": "reconciler",
                "describe": "reconcilers",
                "fields": [],
                "field_help": [],
                "look_in": ["internal/controller/*.go"],
                "why": "one per kind",
            },
        ],
        "mappings": [{"docs": "docs/components.md", "facts": ["k8s_resource"], "why": "the table"}],
    }


def _init_repo(sample_repo: Path, monkeypatch: Any) -> FakeProvider:
    from docnevis import cli, init

    (sample_repo / "docs/components.md").write_text(
        "# Components\n\n| Resource |\n|---|\n| Widget |\n| Gadget |\n| Gizmo |\n"
    )
    provider = FakeProvider(is_local=False, data=_init_answers)
    monkeypatch.setattr(
        cli, "Router", lambda llm, root: Router(llm, root, factory=factory_for(provider))
    )
    monkeypatch.setattr(init, "ollama_running", lambda base_url="": False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    return provider


def test_init_asks_before_writing(sample_repo: Path, monkeypatch: Any) -> None:
    from typer.testing import CliRunner

    from docnevis import cli

    _init_repo(sample_repo, monkeypatch)
    monkeypatch.setattr(cli, "_can_ask", lambda: True)
    # Keep every kind and doc, the section and the page, then say yes.
    result = CliRunner().invoke(cli.app, ["init", str(sample_repo)], input="\n\n\n\ny\n")
    assert result.exit_code == 0, result.output
    assert "Leave any out?" in result.output
    assert (
        "Write .docnevis.yml, add .github/workflows/docs.yml, add .github/dependabot.yml, mark 1 "
        "section(s) in 1 doc(s), save the layout of 1 new page(s)?" in result.output
    )
    assert (
        "docnevis:begin id=components-k8s-resource"
        in (sample_repo / "docs/components.md").read_text()
    )
    assert (sample_repo / ".docnevis/layout.json").is_file()
    config = (sample_repo / ".docnevis.yml").read_text()
    assert "# docs list them\n  k8s_resource:" in config
    assert "set the secret ANTHROPIC_API_KEY: `gh secret set ANTHROPIC_API_KEY`" in result.output
    # The workflow it added passes doctor's checks of the file.
    from docnevis.actioncheck import check_workflow, find_workflows

    (wf,), _ = find_workflows(sample_repo)
    checks = check_workflow(wf, sample_repo, sample_repo / ".docnevis.yml")
    assert [c.text for c in checks if c.level != "ok"] == []


def test_init_leaves_out_what_the_person_names(sample_repo: Path, monkeypatch: Any) -> None:
    from typer.testing import CliRunner

    from docnevis import cli

    _init_repo(sample_repo, monkeypatch)
    monkeypatch.setattr(cli, "_can_ask", lambda: True)
    # Leave out kind 2 (reconciler: no page is planned then), answer badly once, leave out the
    # section, then decline: nothing is written.
    result = CliRunner().invoke(cli.app, ["init", str(sample_repo)], input="2\n\n7\n1\nn\n")
    assert result.exit_code == 0, result.output
    assert "Numbers from 1 to 1" in result.output
    # No section left, no page planned.
    assert (
        "Write .docnevis.yml, add .github/workflows/docs.yml, add .github/dependabot.yml?"
        in result.output
    )
    assert "Nothing written." in result.output
    assert not (sample_repo / ".docnevis.yml").exists()
    assert not (sample_repo / ".github").exists()
    assert "docnevis:" not in (sample_repo / "docs/components.md").read_text()


def test_init_needs_yes_without_a_terminal(sample_repo: Path, monkeypatch: Any) -> None:
    from typer.testing import CliRunner

    from docnevis import cli

    provider = _init_repo(sample_repo, monkeypatch)
    monkeypatch.setattr(cli, "_can_ask", lambda: False)
    result = CliRunner().invoke(cli.app, ["init", str(sample_repo)])
    assert result.exit_code == 1 and "Pass --yes" in result.output
    assert provider.requests == []  # stopped before any AI call
    result = CliRunner().invoke(cli.app, ["init", str(sample_repo), "--yes"])
    assert result.exit_code == 0, result.output
    assert (sample_repo / ".docnevis.yml").exists() and (
        sample_repo / ".docnevis/layout.json"
    ).exists()


def test_parse_numbers() -> None:
    from docnevis.review import parse_numbers

    assert parse_numbers("", 3) == set()
    assert parse_numbers("1 3", 3) == {0, 2}
    assert parse_numbers("1-2, 3", 3) == {0, 1, 2}
    assert parse_numbers("4", 3) is None and parse_numbers("x", 3) is None
