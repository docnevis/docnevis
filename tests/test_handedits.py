"""Edits people make inside generated sections and the docs for AI agents."""

from __future__ import annotations

from pathlib import Path

from docnevis.config import Column, Config, FactType, ManagedRegion, Mapping, default_llm
from docnevis.handedits import (
    ai_doc_edits,
    describe_edit,
    doc_edits,
    record_ai_doc,
    record_doc,
)
from docnevis.read.facts import Fact, FactSet
from docnevis.read.readings import Readings

COLUMNS = [
    Column(header="Command", value="`{{ name }}`"),
    Column(header="Default", value="{{ default }}"),
    Column(header="Description", value="{{ description }}"),
]
CONFIG = Config(
    llm=default_llm(),
    fact_types={
        "cmd": FactType(
            describe="commands", fields=["name", "default", "description"], look_in=["*"]
        )
    },
    mappings=[
        Mapping(
            docs="docs/cli.md",
            facts=["cmd"],
            managed=[ManagedRegion(id="cmds", template="table", columns=COLUMNS)],
        )
    ],
)
TABLE = [
    "| Command | Default | Description |",
    "| --- | --- | --- |",
    "| `add` | none | Adds a task. |",
    "| `list` | all | Lists tasks. |",
]


def _doc(rows: list[str]) -> str:
    return "\n".join(
        ["# CLI", "", "<!-- docnevis:begin id=cmds -->", *rows, "<!-- docnevis:end -->", ""]
    )


def _setup() -> tuple[FactSet, Readings]:
    facts = FactSet()
    readings = Readings()
    for name, default, desc in (("add", "none", "Adds a task."), ("list", "all", "Lists tasks.")):
        facts.add(Fact("cmd", name, {"name": name, "default": default, "description": desc}))
        # The description is AI-written (stored per item); the default comes from a recipe.
        readings.values[("cmd", name)] = (name, "w", {"description": desc})
    record_doc(readings, "docs/cli.md", _doc(TABLE))
    return facts, readings


def test_an_edited_description_is_adopted_and_a_code_value_is_put_back() -> None:
    facts, readings = _setup()
    edited = list(TABLE)
    edited[2] = "| `add` | none | Adds a new task with a title. |"
    edited[3] = "| `list` | open | Lists tasks. |"
    edits = doc_edits(CONFIG, {"docs/cli.md": _doc(edited)}, facts, readings)
    kept = [e for e in edits if e.kept]
    put_back = [e for e in edits if not e.kept]
    assert [(e.item, e.field) for e in kept] == [("add", "description")]
    add = next(f for f in facts.of_type("cmd") if f.name == "add")
    assert add.fields["description"] == "Adds a new task with a title."
    assert readings.values[("cmd", "add")][2]["description"] == "Adds a new task with a title."
    assert [(e.item, e.field, e.before, e.after) for e in put_back] == [
        ("list", "default", "all", "open")
    ]
    assert "Kept, and used from now on" in describe_edit(kept[0])
    assert "comes from the code, so it is put back" in describe_edit(put_back[0])


def test_deleted_and_added_rows_and_untouched_tables() -> None:
    facts, readings = _setup()
    assert doc_edits(CONFIG, {"docs/cli.md": _doc(TABLE)}, facts, readings) == []
    edited = [*TABLE[:3], "| `zap` | none | Not a command. |"]
    edits = doc_edits(CONFIG, {"docs/cli.md": _doc(edited)}, facts, readings)
    assert {(e.item, bool(e.after)) for e in edits} == {("list", False), ("", True)}
    assert any("was deleted by hand" in describe_edit(e) for e in edits)


def test_a_new_item_from_the_code_is_not_a_hand_edit() -> None:
    facts, readings = _setup()
    facts.add(Fact("cmd", "done", {"name": "done", "default": "none", "description": "Done."}))
    # The doc does not have the new row yet: that is the code, not a person.
    assert doc_edits(CONFIG, {"docs/cli.md": _doc(TABLE)}, facts, readings) == []


def test_lists_and_ai_docs(tmp_path: Path) -> None:
    readings = Readings()
    agents = "\n".join(
        [
            "# AGENTS.md",
            "<!-- docnevis:begin id=agents-overview source=abc -->",
            "A tool.",
            "<!-- docnevis:end -->",
            "<!-- docnevis:begin id=agents-facts -->",
            "- **cmd** (2)",
            "<!-- docnevis:end -->",
            "",
        ]
    )
    record_ai_doc(readings, "AGENTS.md", agents)
    record_ai_doc(readings, "llms.txt", "# Tool\n")
    edited = agents.replace("A tool.", "A small tool.").replace("(2)", "(2, see also x)")
    edits = ai_doc_edits(readings, {"AGENTS.md": edited, "llms.txt": "# Tool!\n"})
    by_section = {(e.path, e.section): e for e in edits}
    overview = by_section[("AGENTS.md", "agents-overview")]
    assert "the update starts from your text" in describe_edit(overview)
    computed = by_section[("AGENTS.md", "agents-facts")]
    assert computed.after == "- **cmd** (2, see also x)"
    assert "write it outside the generated section" in describe_edit(computed)
    assert "edit the docs or code instead" in describe_edit(by_section[("llms.txt", "")])


def test_what_was_written_is_pruned_per_part() -> None:
    readings = Readings()
    readings.written = {"docs/a.md#x": "old", "ai:llms.txt": "f1", "ai:gone.md": "f2"}
    readings.put_written("ai:llms.txt", "f3")
    data = Readings.from_json(readings.to_json()).written
    # A run that wrote the AI docs drops their gone files, and keeps the docs' parts.
    assert data == {"docs/a.md#x": "old", "ai:llms.txt": "f3"}


def test_a_file_from_docnevis_own_merged_pr_is_not_a_hand_edit(tmp_path: Path) -> None:
    # Docs in another repository: the code repository's PR (cards, llms files) was merged
    # before the docs repository's, which holds the record of what DocNevis wrote.
    import subprocess

    from docnevis.handedits import ai_doc_edits, written_by_docnevis

    def git(*args: str, who: tuple[str, str] = ("A Person", "a@example.com")) -> None:
        name, email = who
        env = {"GIT_COMMITTER_NAME": name, "GIT_COMMITTER_EMAIL": email}
        subprocess.run(
            [
                "git",
                "-C",
                str(tmp_path),
                "-c",
                f"user.name={name}",
                "-c",
                f"user.email={email}",
                *args,
            ],
            check=True,
            capture_output=True,
            env={**__import__("os").environ, **env},
        )

    git("init", "-q")
    card = tmp_path / "card.md"
    card.write_text("old\n")
    git("add", "card.md")
    git("commit", "-q", "-m", "start")
    card.write_text("new\n")
    git("add", "card.md")
    ours = ("DocNevis", "docnevis@users.noreply.github.com")
    git("commit", "-q", "-m", "docs: sync\n\nDocNevis-Proposal: abc", who=ours)

    readings = Readings()
    readings.put_written("ai:card.md", "0000")  # the docs repository's older record
    assert written_by_docnevis(tmp_path, "card.md", "new\n")
    assert ai_doc_edits(readings, {"card.md": "new\n"}, tmp_path) == []
    assert ai_doc_edits(Readings(), {"card.md": "edited\n"}, tmp_path) == []  # nothing known
    readings.put_written("ai:card.md", "0000")
    assert ai_doc_edits(readings, {"card.md": "edited\n"}, tmp_path)  # changed since
    card.write_text("by hand\n")
    git("commit", "-q", "-am", "edit the card")  # a person's commit
    assert not written_by_docnevis(tmp_path, "card.md", "by hand\n")


def test_an_llms_file_that_reads_as_built_is_no_hand_edit(tmp_path: Path) -> None:
    # sample-go: a local run refreshed llms.txt in a code pull request, while the record of
    # what DocNevis wrote lives in the docs repository and was not merged yet.
    from docnevis.handedits import AI_PREFIX, HandEdit
    from docnevis.pipeline import drop_built_edits
    from docnevis.read.readings import digest

    (tmp_path / "llms.txt").write_text("# notes\n\n> notes is a small HTTP service.\n")
    (tmp_path / "llms-full.txt").write_text("someone's edit\n")
    readings = Readings()
    edits = [HandEdit("llms.txt"), HandEdit("llms-full.txt"), HandEdit("AGENTS.md", "agents-facts")]
    kept = drop_built_edits(edits, ["llms-full.txt"], readings, tmp_path)
    assert [e.path for e in kept] == ["llms-full.txt", "AGENTS.md"]  # differs, or not llms
    assert readings.written[AI_PREFIX + "llms.txt"] == digest(
        "# notes\n\n> notes is a small HTTP service.\n"
    )


def test_a_list_people_wrote_keeps_their_wording_and_wrapping_on_the_first_rebuild() -> None:
    """fd's `--exec` placeholder list, marked by init: the first rebuild keeps the authors'
    explanation of each placeholder (not the AI's) and the line they wrapped."""
    from docnevis.managed import update_doc

    item = "`{{ name }}`: {{ fields.meaning }} (`{{ fields.example }}`)."
    region = ManagedRegion(id="ph", template="list", fact_type="ph", item=item)
    config = Config(
        llm=default_llm(),
        fact_types={
            "ph": FactType(describe="p", fields=["name", "meaning", "example"], look_in=["*"])
        },
        mappings=[Mapping(docs="README.md", facts=["ph"], managed=[region])],
    )
    body = [
        "- `{}`: A placeholder token that will be replaced with the path of the search result",
        "  (`documents/images/party.jpg`).",
        "- `{.}`: Like `{}`, but without the file extension (`documents/images/party`).",
    ]
    text = "\n".join(
        ["# fd", "", "<!-- docnevis:begin id=ph -->", *body, "<!-- docnevis:end -->", ""]
    )
    facts, readings = FactSet(), Readings()
    for name, meaning, example in (
        ("{}", "the full search result path (Token::Placeholder)", "documents/images/party.jpg"),
        ("{.}", "the path without its extension (Token::NoExt)", "documents/images/party"),
    ):
        facts.add(Fact("ph", name, {"name": name, "meaning": meaning, "example": example}))
        readings.values[("ph", "=" + name)] = (name, "w", {"meaning": meaning})
    edits = doc_edits(config, {"README.md": text}, facts, readings)
    assert sorted(e.item for e in edits if e.kept) == ["{.}", "{}"]
    update = update_doc("README.md", text, config.mappings[0], facts, {"ph": ["name"]}, Path("."))
    assert update.new == text  # wording and wrapping as the authors wrote them
