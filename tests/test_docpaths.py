"""Paths written in the docs must exist; moved ones are replaced without AI."""

from __future__ import annotations

from pathlib import Path

from docnevis.docpaths import PathIndex, fix_paths, path_findings
from docnevis.report import describe

NOW = ["src/command.c", "test/test_kvstore.c", "Makefile", "internal/notes/note.go"]
BEFORE = ["src/command.c", "tests/test_kvstore.c", "Makefile", "internal/note/note.go"]
MOVES = {
    "tests/test_kvstore.c": "test/test_kvstore.c",
    "internal/note/note.go": "internal/notes/note.go",
}
DOC = [
    "- `tests/` holds the test program.",  # 1: a moved folder
    "Tests live in `tests/test_kvstore.c`.",  # 2: a moved file
    "Code is in `src/command.c` and `internal/note`.",  # 3: one fine, one moved
    "Send `application/json`, see `https://example.com/a/b`.",  # 4: not repo paths
    "- **internal/note/** holds the Note type.",  # 5: bold
    "Old docs mention `docs/old/guide.md`.",  # 6: never existed: no repo path
]


def test_moved_paths_are_found_with_their_new_place() -> None:
    index = PathIndex(NOW, BEFORE, MOVES)
    found = {
        (f.first, f.names[0]): (f.detail, f.fixable, f.from_change)
        for f in path_findings({"README.md": DOC}, index)
    }
    assert found == {
        (1, "tests/"): ("test/", True, True),
        (2, "tests/test_kvstore.c"): ("test/test_kvstore.c", True, True),
        (3, "internal/note"): ("internal/notes", True, True),
        (5, "internal/note/"): ("internal/notes/", True, True),
    }


def test_moved_paths_are_replaced_only_where_marked() -> None:
    index = PathIndex(NOW, BEFORE, MOVES)
    findings = path_findings({"README.md": DOC}, index)
    fixed = fix_paths("\n".join(DOC), findings).split("\n")
    assert fixed[0] == "- `test/` holds the test program."
    assert fixed[1] == "Tests live in `test/test_kvstore.c`."
    assert fixed[2] == "Code is in `src/command.c` and `internal/notes`."
    assert fixed[4] == "- **internal/notes/** holds the Note type."
    assert fixed[3] == DOC[3] and fixed[5] == DOC[5]


def test_without_git_history_a_close_path_is_suggested() -> None:
    index = PathIndex(NOW, [], {})
    (finding,) = path_findings({"README.md": ["See `internal/note/note.go`."]}, index)
    assert not finding.fixable and finding.detail == "internal/notes/note.go"
    assert "maybe `internal/notes/note.go`" in describe(finding)


def test_paths_of_a_separate_docs_repo_exist(tmp_path: Path) -> None:
    index = PathIndex(
        ["src/a.c"], [], {}, root=tmp_path, docs_files=["docs/api.md"], docs_root=tmp_path
    )
    assert index.exists("docs/api.md") and index.exists("docs") and index.exists("src/a.c")
    assert index.is_repo_path("docs/gone.md") and not index.exists("docs/gone.md")


def test_a_path_the_ignore_rules_cover_counts_as_there(tmp_path: Path) -> None:
    # pipx's docs name `testdata/tests_packages/primary_packages.txt`, which its .gitignore
    # covers: on the laptop the file was there, in CI it was not, and only CI flagged it.
    import subprocess

    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("/testdata/tests_packages/*.txt\n")
    index = PathIndex(["testdata/README.md", ".gitignore"], [], {}, root=tmp_path)
    doc = {"docs/c.rst": ["Add it to ``testdata/tests_packages/primary_packages.txt``."]}
    assert index.exists("testdata/tests_packages/primary_packages.txt")
    assert path_findings(doc, index) == []
    gone = {"docs/c.rst": ["See ``testdata/other/list.txt``."]}
    assert [f.names for f in path_findings(gone, index)] == [["testdata/other/list.txt"]]


def test_docnevis_own_files_exist_wherever_the_docs_name_them() -> None:
    # DocNevis's docs (and a user's) describe `.docnevis/layout.json` and the saved facts in
    # `.docnevis/cache/` whether or not the repository has them right now; a misspelled one is
    # still flagged.
    index = PathIndex(NOW, [], {})
    for path in (".docnevis/layout.json", ".docnevis/decisions.json", ".docnevis/cache/facts.json"):
        assert index.exists(path), path
    assert not index.exists(".docnevis/recipe.yml")
