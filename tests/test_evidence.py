"""The proof check: where a fact's quote is, and the line that names it."""

from __future__ import annotations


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
