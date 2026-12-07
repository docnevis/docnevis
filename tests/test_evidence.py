"""The proof check: where a fact's quote is, and the line that names it."""

from __future__ import annotations

from docnevis.read.evidence import Checked, check


def test_a_quote_of_the_markers_above_an_item_is_proved_by_the_line_below() -> None:
    from docnevis.read.evidence import Checked, check

    lines = [
        "package v1beta1",
        "",
        "// +kubebuilder:object:root=true",
        "// +kubebuilder:subresource:status",
        '// +kubebuilder:printcolumn:name="state",type="string",JSONPath=".status.state"',
        "",
        "// Federation is the Schema for the federations API",
        "type Federation struct {",
        "}",
        "",
        "// +kubebuilder:object:root=true",
        "type FederationList struct {",
    ]
    markers = "// +kubebuilder:object:root=true\n// +kubebuilder:subresource:status"
    found = check("Federation", markers, 3, lines)
    assert (
        isinstance(found, Checked) and found.line == 8 and "type Federation struct" in found.quote
    )
    # A slip in a later line of a long quote (dropped quote marks): its first lines count.
    slipped = markers + "\n// +kubebuilder:printcolumn:name=state,type=string"
    found = check("Federation", slipped, 3, lines)
    assert isinstance(found, Checked) and found.line == 8
    # Not for a longer name below (FederationList is not Federation), nor below code.
    assert not isinstance(
        check("Federation", "// +kubebuilder:object:root=true", 11, lines), Checked
    )
    assert not isinstance(check("Federation", "package v1beta1", 1, lines), Checked)


VALUES = [
    "# [MANAGER]: settings",
    "manager:",
    "  enabled: true",
    "  image:",
    "    repository: ghcr.io/x/op",
    "    tag: v1.1.0",
    "  env:",
    "    - name: NAMESPACE",
    "federation:",
    "  services:",
    "    federation:",
    "      nodePort: 30080",
    "  notes: |",
    "    image:",
    "      tag: in a text block",
    "clusterWide: false",
    "",
]


def test_a_nested_yaml_key_is_proved_by_the_keys_that_enclose_it() -> None:
    """`federation.services.federation.nodePort` is on no single line: its last part is the
    quoted line's key and the earlier parts are the keys above it, by indentation."""
    ok = check("federation.services.federation.nodePort", "nodePort: 30080", 12, VALUES)
    assert isinstance(ok, Checked) and ok.line == 12
    ok = check("manager.image.tag", "tag: v1.1.0", 6, VALUES)
    assert isinstance(ok, Checked) and ok.line == 6
    # The wrong path, a path not from the top, a key inside a text block: rejected.
    assert isinstance(check("federation.image.tag", "tag: v1.1.0", 6, VALUES), str)
    assert isinstance(check("image.tag", "tag: v1.1.0", 6, VALUES), str)
    assert isinstance(check("federation.notes.image.tag", "tag: in a text block", 15, VALUES), str)


def test_a_values_file_spells_a_nested_key_also_when_commented_out() -> None:
    """A chart shows an optional value as a commented key; docs that `--set` it do not name
    a value the code lacks."""
    from docnevis.read.evidence import spells_nested_key

    text = "federation:\n  services:\n    federation:\n      # nodePort: 30081  # optional\n"
    assert spells_nested_key("federation.services.federation.nodePort", text)
    assert not spells_nested_key("federation.services.nodePort", text)
    assert not spells_nested_key("federation.services.federation.port", text)


def test_a_route_is_proved_by_its_method_and_path_in_any_parameter_syntax() -> None:
    """Routes are named as docs write them (`POST /{federationContextId}/artefact`), while
    the code registers `router.POST(baseURL+"/:federationContextId/artefact", ...)`."""
    lines = [
        "func Register(router EchoRouter, baseURL string) {",
        '\trouter.POST(baseURL+"/:federationContextId/artefact", wrapper.UploadArtefact)',
        '\trouter.GET(baseURL+"/partner", wrapper.GetPartner)',
        "}",
        '@app.route("/books/<int:book_id>", methods=["DELETE"])',
        '\trouter.GET(baseURL+"/:fcid/network-events/:nw-event-subs-id", wrapper.Get)',
    ]
    quote = lines[1].strip()
    assert isinstance(check("POST /{federationContextId}/artefact", quote, 2, lines), Checked)
    assert isinstance(check("DELETE /books/{book_id}", lines[4], 5, lines), Checked)
    name = "GET /{fcid}/network-events/{nw-event-subs-id}"
    assert isinstance(check(name, lines[5].strip(), 6, lines), Checked)
    # Another method, another path, a path only part of the literal: rejected.
    assert isinstance(check("GET /{federationContextId}/artefact", quote, 2, lines), str)
    assert isinstance(check("POST /{federationContextId}", quote, 2, lines), str)
    assert isinstance(check("POST /artefact", quote, 2, lines), str)


def test_a_key_built_from_a_prefix_constant_is_proved_by_both_literals() -> None:
    """A label key the code builds as prefix + "/" + key: `opg.ewbi.katalis.com/id`."""
    lines = [
        'const opgLabelKeyPrefix = "opg.ewbi.katalis.com"',
        'idLabel labelKey = "id"',
        'kindLabel labelKey = "kind"',
    ]
    assert isinstance(check("opg.ewbi.katalis.com/id", lines[1], 2, lines), Checked)
    assert isinstance(check("opg.ewbi.katalis.com/kind", lines[2], 3, lines), Checked)
    # A prefix the file does not have, or a key from another line: rejected.
    assert isinstance(check("example.com/id", lines[1], 2, lines), str)
    assert isinstance(check("opg.ewbi.katalis.com/kind", lines[1], 2, lines), str)
