"""Items per package in a monorepo (`scope: package`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docnevis.config import Config, FactType, default_llm
from docnevis.impact import match_fact
from docnevis.llm.base import Request
from docnevis.llm.router import Router
from docnevis.read.facts import Evidence, Fact
from docnevis.read.packages import ROOT, Packages, manifest_name
from docnevis.read.readings import Readings
from docnevis.read.run import read_repo
from docnevis.repo import Inventory
from tests.conftest import FakeProvider, factory_for


def test_manifest_names() -> None:
    assert manifest_name("package.json", '{"name": "@pinboard/core"}') == "@pinboard/core"
    assert manifest_name("a/Cargo.toml", '[package]\nname = "logq"\n') == "logq"
    assert manifest_name("pyproject.toml", '[project]\nname = "ledger"\n') == "ledger"
    assert manifest_name("svc/go.mod", "module example.com/notes\n\ngo 1.24\n") == (
        "example.com/notes"
    )
    assert manifest_name("package.json", "{not json") == ""


def test_a_file_belongs_to_its_nearest_package() -> None:
    files = {
        "package.json": '{"name": "pinboard"}',
        "packages/core/package.json": '{"name": "@pinboard/core"}',
        "packages/core/src/board.ts": "",
        "packages/tools/src/x.ts": "",
        "packages/noname/package.json": "{}",
        "packages/noname/src/y.ts": "",
    }
    packages = Packages(set(files), files.__getitem__)
    assert packages.of("packages/core/src/board.ts") == "@pinboard/core"
    assert packages.of("packages/core/package.json") == "@pinboard/core"
    assert packages.of("packages/tools/src/x.ts") == "pinboard"  # no manifest of its own
    assert packages.of("packages/noname/src/y.ts") == "packages/noname"
    assert Packages({"a.py"}, files.__getitem__).of("a.py") == ROOT


def _monorepo(root: Path) -> Inventory:
    (root / "packages/core").mkdir(parents=True)
    (root / "package.json").write_text(
        json.dumps({"name": "pinboard", "scripts": {"build": "npm run build --workspaces"}})
    )
    (root / "packages/core/package.json").write_text(
        json.dumps({"name": "@pinboard/core", "scripts": {"build": "tsc -b"}})
    )
    return Inventory.scan(root)


def _scripts(request: Request) -> dict[str, Any]:
    found = []
    for line in request.messages[0].content.splitlines():
        if '"build"' in line and "|" in line:
            n, code = line.split("|", 1)
            command = json.loads(code.strip())["scripts"]["build"]
            fields = {"name": "build", "command": command}
            found.append({"fields": fields, "line": int(n), "quote": code.strip()})
    return {"facts": found}


def test_the_same_name_in_two_packages_is_two_items(tmp_path: Path) -> None:
    code = _monorepo(tmp_path)
    kind = FactType(
        describe="npm scripts",
        fields=["name", "command"],
        look_in=["package.json", "packages/*/package.json"],
        scope="package",
    )
    config = Config(llm=default_llm(), fact_types={"script": kind})
    router = Router(default_llm(), tmp_path, factory=factory_for(FakeProvider(data=_scripts)))
    readings = Readings()
    facts = read_repo(router, config, code, readings=readings).current.of_type("script")
    assert {f.name: f.fields["command"] for f in facts} == {
        "build (@pinboard/core)": "tsc -b",
        "build (pinboard)": "npm run build --workspaces",
    }
    # A doc's bare `build` is the root package's, or the one its line names.
    assert match_fact("build", facts).name == "build (pinboard)"  # type: ignore[union-attr]
    core = match_fact("build", facts, "npm run build -w @pinboard/core")
    assert core is not None and core.name == "build (@pinboard/core)"
    assert match_fact("deploy", facts) is None


def test_a_scoped_item_keeps_its_key_when_it_takes_its_package() -> None:
    fact = Fact(
        "script", "build", {"name": "build"}, [Evidence("p/package.json", 1, "x")], scope="@a/b"
    )
    key = fact.key
    fact.take_scope()
    assert (fact.name, fact.bare, fact.package, fact.key) == ("build (@a/b)", "build", "@a/b", key)


def test_init_keeps_scope_only_where_files_span_packages(tmp_path: Path) -> None:
    from docnevis.config import dump_config
    from docnevis.init import check_proposal, make_config

    code = _monorepo(tmp_path)

    def kind(name: str, look_in: list[str]) -> dict[str, Any]:
        return {
            "name": name,
            "describe": "d",
            "fields": ["name"],
            "field_help": [],
            "formats": [],
            "scope": "package",
            "look_in": look_in,
            "why": "x",
        }

    raw = {
        "fact_types": [
            kind("script", ["package.json", "packages/*/package.json"]),
            kind("root_script", ["package.json"]),
        ],
        "mappings": [],
    }
    proposal = check_proposal(raw, code, code)
    assert proposal.fact_types["script"].scope == "package"
    assert proposal.fact_types["root_script"].scope is None  # one package only
    assert dump_config(make_config(default_llm(), proposal)).count("scope:") == 1
