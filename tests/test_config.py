from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from docnevis.config import (
    Config,
    ConfigError,
    default_llm,
    dump_config,
    find_config,
    load_config,
    parse_config,
)

PLAN_EXAMPLE = """
version: 1
code:
  repo: .
docs:
  repo: github.com/neonephos-katalis/opg-ewbi-documentation
  branch: main
  root: docs/
llm:
  providers:
    claude: { type: anthropic }
    local:  { type: ollama, base_url: http://localhost:11434 }
    mine:   { type: openai-compatible, base_url: "http://gpu:8000/v1" }
  route:
    read:  { provider: local,  model: qwen3.5:4b }
    rules: { provider: claude, model: claude-opus-5-5, effort: high }
    write: { provider: mine,   model: claude-opus-5-5 }
    embed: { provider: local,  model: embeddinggemma }
  privacy: allow-remote
  budget: { max_usd_per_run: 2.00 }
fact_types:
  k8s_resource:
    describe: "Kubernetes Custom Resource kinds defined by the operator"
    fields: [kind, group, version, short_name]
    look_in: ["api/**/*_types.go", "config/crd/bases/*.yaml"]
  reconciler:
    describe: "controller-runtime reconcilers and the resource each one watches"
    fields: [name, watches]
    look_in: ["internal/controller/*_controller.go"]
mappings:
  - docs: docs/components.md
    facts: [k8s_resource, reconciler]
    managed:
      - { id: resource-table, fact_type: k8s_resource, template: table }
    display_names: { AvailabilityZone: "Availability Zone" }
"""


def test_plan_example_is_valid() -> None:
    config = parse_config(yaml.safe_load(PLAN_EXAMPLE))
    assert config.llm.route["read"].model == "qwen3.5:4b"
    assert config.fact_types["reconciler"].fields == ["name", "watches"]
    assert config.mappings[0].managed[0].id == "resource-table"


def test_round_trip(tmp_path: Path) -> None:
    config = parse_config(yaml.safe_load(PLAN_EXAMPLE))
    path = tmp_path / ".docnevis.yml"
    path.write_text(dump_config(config))
    assert load_config(path) == config


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"surprise": 1}, "surprise"),
        ({"llm": {"providers": {}, "route": {"read": {"provider": "x", "model": "m"}}}}, "unknown"),
        (
            {"llm": {"providers": {"o": {"type": "openai-compatible"}}, "route": {}}},
            "base_url",
        ),
        (
            {"fact_types": {"Bad-Name": {"describe": "d", "fields": ["name"], "look_in": ["*"]}}},
            "snake_case",
        ),
        ({"mappings": [{"docs": "a.md", "facts": ["missing"]}]}, "unknown fact types"),
    ],
)
def test_invalid_configs_are_explained(patch: dict[str, object], message: str) -> None:
    data = {"llm": default_llm().model_dump(mode="json"), **patch}
    with pytest.raises(ConfigError, match=message):
        parse_config(data)


def test_invalid_yaml(tmp_path: Path) -> None:
    path = tmp_path / ".docnevis.yml"
    path.write_text("llm: [unclosed")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(path)


def test_find_config_walks_up(tmp_path: Path) -> None:
    (tmp_path / ".docnevis.yml").write_text("x")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    assert find_config(nested) == tmp_path / ".docnevis.yml"


def test_default_llm_variants() -> None:
    both = default_llm()
    assert set(both.route) == {"read", "rules", "write"}
    assert both.route["read"].provider == "local"
    assert both.route["write"].model == "claude-opus-5-5"

    claude_only = default_llm(local=False)
    assert claude_only.route["read"].model == "claude-haiku-5-5"
    assert "embed" not in claude_only.route

    local_only = default_llm(claude_provider=None)
    assert {r.provider for r in local_only.route.values()} == {"local"}
    Config(llm=local_only)


def test_a_mapping_can_keep_its_doc_in_the_code_repo() -> None:
    from docnevis.config import CODE_PREFIX, dump_config, parse_config

    data = {
        "llm": default_llm().model_dump(mode="json"),
        "fact_types": {"cmd": {"describe": "commands", "fields": ["name"], "look_in": ["*"]}},
        "mappings": [
            {"docs": "README.md", "facts": ["cmd"], "in": "code"},
            {"docs": "docs/cli.md", "facts": ["cmd"]},
        ],
    }
    config = parse_config(data, "test")
    assert [m.in_repo for m in config.mappings] == ["code", "docs"]
    separate = config.with_code_docs()
    assert [m.docs for m in separate.mappings] == [CODE_PREFIX + "README.md", "docs/cli.md"]
    # Stored as written: the prefix is only for one run, and the default is left out.
    for written in (dump_config(config), dump_config(separate)):
        mappings = yaml.safe_load(written)["mappings"]
        assert mappings[0]["docs"] == "README.md" and mappings[0]["in"] == "code"
        assert "in" not in mappings[1]


def test_only_settings_that_differ_from_the_defaults_are_written() -> None:
    config = parse_config(yaml.safe_load(PLAN_EXAMPLE))
    text = dump_config(config)
    assert text.startswith("version: 1\n")
    assert "null" not in text and "max_tokens: 16000" not in text and "extensions" not in text
    assert "branch: main" not in text  # the default
    assert "effort: high" in text and "AvailabilityZone" in text


def test_settings_no_longer_used_are_dropped_with_a_note(tmp_path: Path) -> None:
    from docnevis.config import removed_settings

    path = tmp_path / ".docnevis.yml"
    old = PLAN_EXAMPLE + "delivery:\n  mode: pr\n  check_run: docs-impact\n  labels: [docs]\n"
    path.write_text(old)
    config = load_config(path)  # code.repo, delivery.mode and check_run no longer exist
    assert config.delivery.labels == ["docs"]
    assert removed_settings(path) == ["code.repo", "delivery.mode", "delivery.check_run"]
    path.write_text(dump_config(config))
    assert removed_settings(path) == []


def test_generated_mappings_are_added_to_the_file_as_it_is() -> None:
    from docnevis.config import Mapping, add_mappings

    text = (
        "version: 1\n"
        "fact_types:\n  cmd: {describe: commands, fields: [name], look_in: [cli.py]}\n"
        "mappings:\n"
        "# The README lists the commands.\n"
        "- docs: README.md\n  facts: [cmd]\n"
        "\n# Comment about recipes.\nrecipes:\n  enabled: false\n"
    )
    added = add_mappings(text, [Mapping(docs="docs/cli.md", facts=["cmd"])])
    assert "# The README lists the commands.\n- docs: README.md\n  facts:\n  - cmd\n" in (
        added.replace("  facts: [cmd]\n", "  facts:\n  - cmd\n")
    )
    assert "- docs: docs/cli.md\n  facts:\n  - cmd\n\n# Comment about recipes.\nrecipes:" in added
    data = yaml.safe_load(added)
    assert [m["docs"] for m in data["mappings"]] == ["README.md", "docs/cli.md"]
    # Indented items and an empty list.
    indented = "mappings:\n  - docs: a.md\n    facts: [cmd]\n"
    out = yaml.safe_load(add_mappings(indented, [Mapping(docs="b.md", facts=["cmd"])]))
    assert [m["docs"] for m in out["mappings"]] == ["a.md", "b.md"]
    empty = yaml.safe_load(add_mappings("mappings: []\n", [Mapping(docs="b.md")]))
    assert empty["mappings"] == [{"docs": "b.md"}]
