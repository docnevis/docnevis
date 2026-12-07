"""Phase 1a step 1: facts, evidence checks, file parts, and the AI code reader."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

from docnevis.config import Config, FactType, default_llm
from docnevis.llm.base import Request, estimate_tokens
from docnevis.llm.router import Router
from docnevis.read import run as run_mod
from docnevis.read.chunks import OVERLAP_LINES, split_file
from docnevis.read.code import fact_schema, read_code, types_for
from docnevis.read.evidence import Checked, check, has_whole_name
from docnevis.read.facts import (
    Evidence,
    Fact,
    FactSet,
    diff_facts,
    normalize_name,
    same_value,
)
from docnevis.read.run import read_repo
from docnevis.repo import Inventory
from tests.conftest import FakeProvider, factory_for

GO = """\
package v1beta1

// +kubebuilder:object:root=true
// +kubebuilder:resource:shortName=wid
type Widget struct {
	Spec WidgetSpec `json:"spec"`
}

// +kubebuilder:object:root=true
type WidgetList struct {
	Items []Widget `json:"items"`
}
"""

# --- facts -------------------------------------------------------------------------------


def test_normalize_name() -> None:
    assert normalize_name("Availability Zone") == normalize_name("AvailabilityZone")
    assert normalize_name("availability_zone") == "availabilityzone"


def test_factset_merges_and_round_trips() -> None:
    facts = FactSet(commit="abc")
    facts.add(Fact("crd", "Widget", {"name": "Widget", "group": ""}, [Evidence("a.go", 5, "q")]))
    facts.add(Fact("crd", "widget", {"group": "x.io"}, [Evidence("b.yaml", 1, "kind: Widget")]))
    (fact,) = facts.facts.values()
    assert fact.fields["group"] == "x.io" and len(fact.evidence) == 2
    again = FactSet.from_json(facts.to_json())
    assert again.commit == "abc" and again.facts == facts.facts
    only_b = facts.without_files({"a.go"})
    assert [e.file for e in only_b.of_type("crd")[0].evidence] == ["b.yaml"]


def test_diff_facts() -> None:
    before, after = FactSet(), FactSet()
    for name in ("Widget", "Gadget", "Gizmo"):
        before.add(Fact("crd", name, {"name": name, "version": "v1"}))
    for name in ("Widget", "Gadget", "Sprocket"):
        after.add(Fact("crd", name, {"name": name, "version": "v1"}))
    after.facts[("crd", "gadget")].fields["version"] = "v2"
    diff = diff_facts(before, after)
    assert [f.name for f in diff.added] == ["Sprocket"]
    assert [f.name for f in diff.removed] == ["Gizmo"]
    assert [(c.after.name, c.fields) for c in diff.changed] == [
        ("Gadget", {"version": ("v1", "v2")})
    ]
    assert diff.types() == {"crd"} and not diff.empty


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("Federation", "v1beta1.Federation", True),
        ("AvailabilityZone", "&v1beta1.AvailabilityZone{}", True),
        ("Availability Zone", "AvailabilityZone", True),
        ("pkg::Thing", "Thing", True),
        ("Federation", "Image", False),
        ("1.2", "2.2", False),
        ("v1", "v2", False),
    ],
)
def test_same_value(a: str, b: str, same: bool) -> None:
    assert same_value(a, b) is same


def test_diff_ignores_qualifier_noise() -> None:
    before, after = FactSet(), FactSet()
    before.add(Fact("ctrl", "FedReconciler", {"name": "FedReconciler", "watches": "Federation"}))
    after.add(
        Fact("ctrl", "FedReconciler", {"name": "FedReconciler", "watches": "v1beta1.Federation"})
    )
    assert diff_facts(before, after).empty


# --- evidence ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "quote", "line", "expected"),
    [
        ("Widget", "type Widget struct {", 5, 5),
        ("Widget", "type Widget struct {", 7, 5),  # off by two: corrected
        ("Widget", "type   Widget struct {", 1, 5),  # extra spaces are fine
        ("Widget", "// +kubebuilder:resource:shortName=wid\ntype Widget struct {", 4, 4),  # 2 lines
        ("WidgetList", "type WidgetList struct {", 40, 10),  # far off: found by search
    ],
)
def test_evidence_accepted(name: str, quote: str, line: int, expected: int) -> None:
    result = check(name, quote, line, GO.splitlines())
    assert isinstance(result, Checked) and result.line == expected


@pytest.mark.parametrize(
    ("name", "quote", "reason"),
    [
        ("Gadget", "type Gadget struct {", "quote not found"),  # invented fact
        ("Gadget", "type Widget struct {", "does not appear"),  # real quote, wrong name
        ("Widget", "", "quote not found"),
        ("", "type Widget struct {", "no name"),
    ],
)
def test_evidence_rejected(name: str, quote: str, reason: str) -> None:
    result = check(name, quote, 5, GO.splitlines())
    assert isinstance(result, str) and reason in result


@pytest.mark.parametrize(
    ("name", "text", "found"),
    [
        ("AvailabilityZone", "type AvailabilityZone struct {", True),
        ("Availability Zone", "| Availability Zone | `AvailabilityZone` |", True),
        ("availability_zone", "the AvailabilityZone kind", True),
        ("ApplicationDeployment", "type ApplicationDeploymentReconciler struct {", False),
        ("Zone", "type AvailabilityZone struct {", False),
    ],
)
def test_has_whole_name(name: str, text: str, found: bool) -> None:
    assert has_whole_name(name, text) is found


def test_partial_name_is_rejected_with_a_clear_reason() -> None:
    lines = ["package x", "", "type ApplicationDeploymentReconciler struct {", "}"]
    result = check(
        "ApplicationDeployment", "type ApplicationDeploymentReconciler struct {", 3, lines
    )
    assert result == (
        "name 'ApplicationDeployment' is only part of "
        "'ApplicationDeploymentReconciler' in the quote"
    )


def test_retry_fixes_a_shortened_name() -> None:
    lines = "package x\n\ntype WidgetReconciler struct {\n}\n"

    def answer(request: Request) -> dict[str, Any]:
        retried = "failed the check" in request.messages[0].content
        name = "WidgetReconciler" if retried else "Widget"
        return {
            "facts": [
                {
                    "fields": {"name": name, "watches": "Widget"},
                    "line": 3,
                    "quote": "type WidgetReconciler struct {",
                }
            ]
        }

    router, _ = _reader(answer)
    facts, report = read_code(router, ["ctrl/w.go"], lambda p: lines, TYPES)
    assert [f.name for f in facts.of_type("ctrl")] == ["WidgetReconciler"]
    assert report.retries == 1 and report.rejected == []


# --- file parts --------------------------------------------------------------------------


def test_split_small_file_is_one_numbered_part() -> None:
    (chunk,) = split_file("a.go", GO, 10_000)
    assert chunk.first == 1 and chunk.last == len(GO.splitlines()) and chunk.total == 1
    assert " 5 | type Widget struct {" in chunk.text
    assert chunk.label == "a.go (lines 1-12)"


def test_split_big_file_covers_every_line_with_overlap() -> None:
    text = "\n".join(f"line number {i} with some words" for i in range(1, 1001))
    chunks = split_file("big.txt", text, 1500)
    assert len(chunks) > 3
    assert chunks[0].first == 1 and chunks[-1].last == 1000
    for prev, nxt in pairwise(chunks):
        assert nxt.first == prev.last - OVERLAP_LINES + 1
    assert all(estimate_tokens(len(c.text)) <= 1500 * 1.1 for c in chunks)
    assert chunks[1].label.endswith(f"part 2 of {len(chunks)})")


def test_split_handles_huge_single_line_and_empty_file() -> None:
    line = "".join(f"name{i:05d}," for i in range(5_000))  # one 50,000-character line
    chunks = split_file("min.js", line + "\nok", 1000)
    assert len(chunks) > 10 and all(estimate_tokens(len(c.text)) <= 1100 for c in chunks)
    assert chunks[0].first == 1 and chunks[-1].last == 2
    # Every piece is part of the real line, and the pieces overlap: no name is lost at a cut.
    pieces = [
        row.split(" | ", 1)[1]
        for c in chunks
        for row in c.text.split("\n")
        if row.startswith("1 |")
    ]
    assert all(p in line for p in pieces)
    assert all(any(f"name{i:05d}," in p for p in pieces) for i in range(5_000))
    assert split_file("empty", "", 1000) == []


# --- AI code reader ----------------------------------------------------------------------

TYPES = {
    "crd": FactType(describe="CRD kinds", fields=["name", "short_name"], look_in=["api/**/*.go"]),
    "ctrl": FactType(describe="reconcilers", fields=["name", "watches"], look_in=["ctrl/*.go"]),
}


def test_types_for_and_schema() -> None:
    assert types_for("api/v1/a.go", TYPES) == ["crd"]
    assert types_for("README.md", TYPES) == []
    schema = fact_schema(TYPES["crd"])
    item = schema["properties"]["facts"]["items"]
    assert item["properties"]["fields"]["required"] == ["name", "short_name"]
    assert item["additionalProperties"] is False


def _reader(answer: Any) -> tuple[Router, FakeProvider]:
    provider = FakeProvider(data=answer)
    return Router(
        default_llm(), Path("/nonexistent"), use_cache=False, factory=factory_for(provider)
    ), provider


def test_read_code_keeps_proven_facts_and_rejects_invented_ones() -> None:
    def answer(request: Request) -> dict[str, Any]:
        return {
            "facts": [
                {
                    "fields": {"name": "Widget", "short_name": "wid"},
                    "line": 5,
                    "quote": "type Widget struct {",  # part of the line
                },
                {
                    "fields": {"name": "Gadget", "short_name": ""},
                    "line": 9,
                    "quote": "type Gadget struct {",
                },
            ]
        }

    router, provider = _reader(answer)
    files = {"api/v1/widget.go": GO, "README.md": "# hi"}
    facts, report = read_code(router, list(files), files.__getitem__, TYPES)

    # README matches no fact type, so it is not read. The invented Gadget triggers one retry.
    assert len(provider.requests) == 2 and report.retries == 1
    assert "failed the check" in provider.requests[1].messages[0].content
    request = provider.requests[0]
    assert request.model == "qwen3.5:4b" and "CRD kinds" in request.system
    assert " 5 | type Widget struct {" in request.messages[0].content
    assert [f.name for f in facts.of_type("crd")] == ["Widget"]
    assert facts.of_type("crd")[0].evidence == [
        Evidence("api/v1/widget.go", 5, "type Widget struct {")
    ]
    assert [(r.name, r.reason) for r in report.rejected] == [
        ("Gadget", "quote not found in the file")
    ]
    assert report.files == 1 and report.parts == 1


def test_read_code_reads_big_files_in_parts_and_merges(monkeypatch: pytest.MonkeyPatch) -> None:
    body = "\n".join(f"// filler line {i}" for i in range(3000))
    text = GO + body + "\ntype Widget struct {} // redeclared further down\n"

    def answer(request: Request) -> dict[str, Any]:
        content = request.messages[0].content
        found = []
        for line in content.splitlines():
            if "type Widget struct" in line:
                n = int(line.split("|")[0])
                found.append(
                    {
                        "fields": {"name": "Widget", "short_name": ""},
                        "line": n,
                        "quote": line.split("| ", 1)[1],
                    }
                )
        return {"facts": found}

    router, provider = _reader(answer)
    router.config.route["read"].max_input_tokens = 4000
    facts, report = read_code(router, ["api/big.go"], lambda p: text, TYPES)
    assert report.parts == len(provider.requests) > 1
    (widget,) = facts.of_type("crd")
    assert [e.line for e in widget.evidence] == [5, len(text.splitlines())]


# --- read_repo: from scratch and since a commit ------------------------------------------


def _config() -> Config:
    return Config(llm=default_llm(), fact_types={"crd": TYPES["crd"]})


def _kinds_answer(request: Request) -> dict[str, Any]:
    found = []
    for line in request.messages[0].content.splitlines():
        if "| type " in line and " struct" in line:
            code = line.split("| ", 1)[1]
            found.append(
                {
                    "fields": {"name": code.split()[1], "short_name": ""},
                    "line": int(line.split("|")[0]),
                    "quote": code,
                }
            )
    return {"facts": found}


def test_read_repo_from_scratch(sample_repo: Path) -> None:
    provider = FakeProvider(data=_kinds_answer)
    router = Router(default_llm(), sample_repo, factory=factory_for(provider))
    config = Config(
        llm=default_llm(),
        fact_types={"crd": FactType(describe="d", fields=["name"], look_in=["api/**/*_types.go"])},
    )
    result = read_repo(router, config, Inventory.scan(sample_repo))
    assert result.mode == "from scratch" and result.diff is None
    assert [f.name for f in result.current.of_type("crd")] == ["Gadget", "Widget"]


def test_read_repo_since_commit(sample_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    old_gadget = "// +kubebuilder:object:root=true\ntype Gizmo struct {}\n"
    monkeypatch.setattr(run_mod, "resolve_commit", lambda root, rev: "a" * 40)
    monkeypatch.setattr(run_mod, "head_commit", lambda root: "b" * 40)
    monkeypatch.setattr(
        run_mod, "changed_since", lambda root, sha: ["api/v1/gadget_types.go", "README.md"]
    )
    monkeypatch.setattr(
        run_mod,
        "file_at",
        lambda root, sha, p: old_gadget if p.endswith("gadget_types.go") else None,
    )
    provider = FakeProvider(data=_kinds_answer)
    router = Router(default_llm(), sample_repo, factory=factory_for(provider))
    config = Config(
        llm=default_llm(),
        fact_types={"crd": FactType(describe="d", fields=["name"], look_in=["api/**/*_types.go"])},
    )
    result = read_repo(router, config, Inventory.scan(sample_repo), since="HEAD~1")
    assert result.changed == ["api/v1/gadget_types.go"]
    assert result.diff is not None
    assert [f.name for f in result.diff.added] == ["Gadget"]
    assert [f.name for f in result.diff.removed] == ["Gizmo"]
    assert result.current.commit == "b" * 40 and result.before is not None
    assert result.before.commit == "a" * 40
    assert sorted(f.name for f in result.before.of_type("crd")) == ["Gizmo", "Widget"]


def test_read_repo_needs_fact_types(sample_repo: Path) -> None:
    router = Router(default_llm(), sample_repo, factory=factory_for(FakeProvider()))
    with pytest.raises(run_mod.ReadError, match="docnevis init"):
        read_repo(router, Config(llm=default_llm()), Inventory.scan(sample_repo))


def test_a_kind_whose_files_are_gone_is_not_removed(
    sample_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The config still looks in legacy/, which the change moved: its items are unknown now,
    # not deleted from the code.
    monkeypatch.setattr(run_mod, "resolve_commit", lambda root, rev: "a" * 40)
    monkeypatch.setattr(run_mod, "head_commit", lambda root: "b" * 40)
    monkeypatch.setattr(run_mod, "changed_since", lambda root, sha: ["legacy/old_types.go"])
    monkeypatch.setattr(
        run_mod, "file_at", lambda root, sha, p: "type Gizmo struct {}\n" if "legacy" in p else None
    )
    provider = FakeProvider(data=_kinds_answer)
    router = Router(default_llm(), sample_repo, factory=factory_for(provider))
    config = Config(
        llm=default_llm(),
        fact_types={
            "crd": FactType(describe="d", fields=["name"], look_in=["api/**/*_types.go"]),
            "old": FactType(describe="d", fields=["name"], look_in=["legacy/*_types.go"]),
        },
    )
    result = read_repo(router, config, Inventory.scan(sample_repo), since="HEAD~1")
    assert result.diff is not None and result.diff.removed == []


def test_the_ais_wording_of_a_field_is_not_a_code_change() -> None:
    from docnevis.read.facts import diff_facts

    def fact(args: str, desc: str) -> Fact:
        return Fact(
            "cmd",
            "add",
            {"name": "add", "default": args, "description": desc},
            filled={"description"},
        )

    before, after = FactSet(), FactSet()
    before.add(fact("none", "Adds a task."))
    after.add(fact("none", "Creates a task and prints its id."))
    assert diff_facts(before, after).changed == []  # only the AI's description differs
    after = FactSet()
    after.add(fact("3", "Adds a task."))
    (change,) = diff_facts(before, after).changed
    assert change.fields == {"default": ("none", "3")}  # what a recipe read from the code


def test_an_item_cut_at_a_parts_end_takes_its_fields_from_where_it_is_whole() -> None:
    # The definition starts near the end of part 1; part 2 repeats it whole (the overlap).
    def build(n: int) -> str:
        filler = [f"// filler line {i:03d} " + "x" * 60 for i in range(n)]
        body = ["type Widget struct { // " + "y" * 60, "\t// +shortName=wid " + "z" * 64, "}"]
        return "\n".join([*filler, *body, *filler])

    # A layout where a part ends right on the definition's first line.
    n = next(
        n
        for n in range(20, 80)
        if any(c.last == n + 1 for c in split_file("api/w.go", build(n), 500))
    )
    text, start = build(n), n + 1

    def answer(request: Request) -> dict[str, Any]:
        content = request.messages[0].content
        if "| type Widget struct" not in content:
            return {"facts": []}
        whole = "+shortName=wid" in content
        return {
            "facts": [
                {
                    "fields": {"name": "Widget", "short_name": "wid" if whole else "none"},
                    "line": start,
                    "quote": "type Widget struct {",  # part of the line
                }
            ]
        }

    router, _ = _reader(answer)
    router.config.route["read"].max_input_tokens = 1
    facts, _ = read_code(router, ["api/w.go"], lambda p: text, TYPES)
    (widget,) = facts.of_type("crd")
    assert widget.fields["short_name"] == "wid"


def test_an_unusable_retry_keeps_what_the_first_answer_proved() -> None:
    from docnevis.llm.base import BadAnswer

    lines = "package x\n\ntype WidgetReconciler struct {\n}\n\ntype GadgetReconciler struct {\n}\n"

    def answer(request: Request) -> dict[str, Any]:
        if "failed the check" in request.messages[0].content:
            raise BadAnswer("local: answer was cut off at max_tokens=4096")
        return {
            "facts": [
                {
                    "fields": {"name": "WidgetReconciler", "watches": "Widget"},
                    "line": 3,
                    "quote": "type WidgetReconciler struct {",
                },
                {
                    "fields": {"name": "Gizmo", "watches": "Gizmo"},
                    "line": 6,
                    "quote": "type GadgetReconciler struct {",
                },
            ]
        }

    router, _ = _reader(answer)
    facts, report = read_code(router, ["ctrl/w.go"], lambda p: lines, TYPES)
    # The run goes on: the proved item is kept, the unproved one stays rejected.
    assert [f.name for f in facts.of_type("ctrl")] == ["WidgetReconciler"]
    assert [r.name for r in report.rejected] == ["Gizmo"]


def test_names_re_exported_with_export_star_are_items() -> None:
    from docnevis.config import FactType
    from docnevis.read.code import star_exports

    files = {
        "src/index.ts": 'export { createApp } from "./app.js";\nexport * from "./types.js";\n',
        "src/types.ts": (
            'export type Genre = "fiction" | "poetry";\n'
            "export interface Book {\n  id: string;\n}\n"
            "const hidden = 1;\n"
            "export { hidden as shown };\n"
            'export * from "./more.js";\n'
        ),
        "src/more.ts": "export const GENRES = [];\nexport default function helper() {}\n",
    }
    kinds = {
        "public_export": FactType(
            describe="Names the package exports", fields=["name"], look_in=["src/index.ts"]
        ),
        "route": FactType(describe="HTTP routes", fields=["name"], look_in=["src/index.ts"]),
    }
    found = star_exports(["src/index.ts"], files.__getitem__, kinds, set(files))
    assert sorted(found) == [("src/more.ts", "public_export"), ("src/types.ts", "public_export")]
    names = {f.name: f.evidence[0] for fs in found.values() for f in fs}
    assert sorted(names) == ["Book", "GENRES", "Genre", "helper", "shown"]
    assert (names["Book"].file, names["Book"].line) == ("src/types.ts", 2)


def test_a_reading_of_the_re_exported_file_alone_gets_its_items() -> None:
    # The old version of a changed src/types.ts, read without src/index.ts (unchanged):
    # its re-exported items are found from index.ts's chain; more.ts is not being read.
    from docnevis.config import FactType
    from docnevis.read.code import star_exports

    files = {
        "src/index.ts": 'export * from "./types.js";\nexport * from "./more.js";\n',
        "src/types.ts": "export interface Book {\n  id: string;\n}\n",
        "src/more.ts": "export const GENRES = [];\n",
    }
    kinds = {
        "public_export": FactType(
            describe="Names the package exports", fields=["name"], look_in=["src/index.ts"]
        )
    }
    found = star_exports(["src/types.ts"], files.__getitem__, kinds, set(files))
    assert sorted(found) == [("src/types.ts", "public_export")]
    assert [f.name for f in found[("src/types.ts", "public_export")]] == ["Book"]


def _ts_repo(root: Path) -> Inventory:
    (root / "src").mkdir(parents=True)
    (root / "src/index.ts").write_text('export * from "./types.js";\n')
    (root / "src/types.ts").write_text(
        "export interface Book {\n  id: string;\n}\nexport interface Stats {\n  books: number;\n}\n"
    )
    return Inventory.scan(root)


def test_a_change_to_a_re_exported_file_adds_only_its_new_items(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only src/types.ts changed (Stats added), and no kind looks in it: the PR check still
    # sees the change, and Book, re-exported before too, is not new.
    code = _ts_repo(tmp_path)
    monkeypatch.setattr(run_mod, "resolve_commit", lambda root, rev: "a" * 40)
    monkeypatch.setattr(run_mod, "head_commit", lambda root: "b" * 40)
    monkeypatch.setattr(run_mod, "changed_since", lambda root, sha: ["src/types.ts"])
    old = "export interface Book {\n  id: string;\n}\n"
    monkeypatch.setattr(
        run_mod, "file_at", lambda root, sha, p: old if p == "src/types.ts" else None
    )
    router = Router(default_llm(), tmp_path, factory=factory_for(FakeProvider(data={"facts": []})))
    config = Config(
        llm=default_llm(),
        fact_types={
            "public_export": FactType(
                describe="Names the package exports", fields=["name"], look_in=["src/index.ts"]
            )
        },
    )
    result = read_repo(router, config, code, since="HEAD~1")
    assert result.diff is not None
    assert [f.name for f in result.diff.added] == ["Stats"]
    assert result.diff.removed == [] and result.changed == ["src/types.ts"]


def test_old_versions_read_unchanged_files_as_they_are(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A definition or re-export the old version of a changed file points to: an unchanged
    # file is read as it is now, a changed one from git, an added one is not there.
    code = _ts_repo(tmp_path)
    monkeypatch.setattr(
        run_mod, "file_at", lambda root, sha, p: "old\n" if p == "src/x.ts" else None
    )
    text = run_mod._old_text_of(code, "a" * 40, ["src/x.ts", "src/new.ts"], {"src/index.ts": "i"})
    assert text("src/index.ts") == "i"
    assert text("src/types.ts").startswith("export interface Book")
    assert text("src/x.ts") == "old\n"
    with pytest.raises(KeyError):
        text("src/new.ts")


def test_a_typescript_import_names_its_source_file() -> None:
    from docnevis.read.paths import resolve

    files = {"src/app.ts", "src/types.ts", "src/view.tsx", "src/x.mts"}
    assert resolve("./types.js", "src/index.ts", files) == "src/types.ts"
    assert resolve("./view.js", "src/index.ts", files) == "src/view.tsx"
    assert resolve("./x.mjs", "src/index.ts", files) == "src/x.mts"
    assert resolve("./gone.js", "src/index.ts", files) is None


def test_a_new_reading_prompt_does_not_reword_stored_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stored values are tied to how they were asked; a change to the reading prompt alone
    must not ask them again (that would reword every AI-written table value)."""
    from docnevis.config import FactType
    from docnevis.read import code

    ft = FactType(describe="CLI commands", fields=["name", "description"], look_in=["*.py"])
    before = code._how_asked(ft)
    monkeypatch.setattr(code, "PROMPT_VERSION", "read-code-v999")
    assert code._how_asked(ft) == before
    monkeypatch.setattr(code, "FILL_PROMPT_VERSION", "fill-fields-v999")
    assert code._how_asked(ft) != before
