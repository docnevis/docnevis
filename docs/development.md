# Development

How to work on DocNevis itself: the checks to run, how it is tested, and how a release is made.
[CONTRIBUTING.md](../CONTRIBUTING.md) has the setup.

```bash
uv run pytest --cov     # tests, with line and branch coverage
uv run ruff check src tests bench scripts && uv run ruff format --check src tests bench scripts
uv run mypy
```

CI runs the tests on Linux with Python 3.12 to 3.15 and on Windows with 3.12 and 3.14; the
macOS tests (`ci-macos.yml`) run only when started by hand, as GitHub's free Macs are often
queued for many minutes. It fails when coverage (lines and branches together) drops below 90% (`fail_under` in
`pyproject.toml`); it is about 93%. The tests make no AI calls: providers are fakes that
answer from the request; delivery is tested with real git on temporary repositories and a
fake `gh`. `tests/test_fuzz.py` throws random and almost-valid Markdown, reST and AsciiDoc at
the parsers (Hypothesis): they must never crash, and every table DocNevis writes must read
back as written and never look edited by hand; `DOCNEVIS_FUZZ=deep uv run pytest
tests/test_fuzz.py` tries 3,000 cases per test instead of 150.

`bench/` measures how well reading works on real repositories (precision, recall, stability,
cost and time); see [bench/README.md](../bench/README.md).

Every error message says what to do next. An error DocNevis did not expect is a bug: it is
shown as one line with where to report it, and `DOCNEVIS_DEBUG=1` shows the full traceback.
Ctrl+C stops a run; the AI answers received so far are kept, so running again reuses them.

## Versions and releases

DocNevis uses [semantic versioning](https://semver.org). The version is set in one place,
`version` in `pyproject.toml`.

- **While the version is 0.x:** the minor number (0.1.0 to 0.2.0) goes up for new features
  and for any change that asks something of users: a setting renamed or removed, an Action
  input changed, a stored file that an older DocNevis can no longer read. The patch number
  (0.1.0 to 0.1.1) goes up for fixes only.
- **From 1.0:** the major number goes up for changes that ask something of users, the minor
  for new features, the patch for fixes.
- **Stored files** (`.docnevis.yml` and the files in `.docnevis/`) have their own format
  numbers, which change only when a file's layout changes. A newer DocNevis upgrades older
  files; an older one stops with a message instead of misreading a newer file.

To release:

1. Add a `## X.Y.Z` section at the top of [CHANGELOG.md](../CHANGELOG.md) with what changed.
2. Set `version = "X.Y.Z"` in `pyproject.toml` and run `uv lock`.
3. Write the new version in the workflow examples of
   [docs/github-action.md](github-action.md) (`docnevis/docnevis@vX.Y.Z`; a test checks it).
4. Commit, then tag that commit `vX.Y.Z` and push the tag. That tag is also the Action's
   version: there is no moving tag, and users get the release through Dependabot.
5. List the release on GitHub Marketplace: once the workflow has created the GitHub release,
   edit it on github.com, tick "Publish this Action to the GitHub Marketplace", keep the
   categories (Code quality, then AI Assisted) and update it. Each release is listed this way;
   the listing shows the newest. The first time, an owner of the `docnevis` organization
   accepts the GitHub Marketplace Developer Agreement (the release form links to it), and
   publishing needs two-factor authentication.

The tag starts `.github/workflows/release.yml`, which:

1. checks that the tag matches the version and that the changelog has its section;
2. runs the lint, type check and tests;
3. builds the packages and checks that they hold only files of the repository;
4. builds the single programs (`.github/workflows/binaries.yml`) on Linux x86_64 and Arm and on
   Windows, and tries each one (version, help, and a cost estimate of this
   repository, which needs no AI);
5. publishes the packages to PyPI;
6. creates the GitHub release with the changelog section, the programs, their `SHA256SUMS` and
   the install scripts (`scripts/install.sh`, `scripts/install.ps1`).

A single program (`scripts/build_binary.py`) holds a Python build (python-build-standalone)
with DocNevis and exactly the dependency versions in `uv.lock`, wrapped by
[PyApp](https://ofek.dev/pyapp/): it installs nothing and needs no network on its first run.
`gh workflow run binaries.yml` builds and tries the programs without releasing.

Publishing uses PyPI's [Trusted Publishing](https://docs.pypi.org/trusted-publishers/): PyPI
accepts uploads only from this workflow in the `pypi` environment, so no PyPI token exists to
leak. Packages are built and published only by the workflow, never from a laptop.

## Roadmap

| Stage | What it adds | Status |
|---|---|---|
| Setup | Config, AI connections, `init`, `estimate`, `doctor` | done |
| Find drift | Facts, doc mentions, findings, generated sections, run modes, docs PRs, GitHub Action | done |
| Recipes | AI-written search rules that read code without AI | done |
| AI writes | Prose fixes, new sections, docs from scratch, all in one `docnevis run` and docs PR | done |
| Docs for AI | `AGENTS.md`, `CLAUDE.md`, `llms.txt`, a context card per module, kept current by `check` and `run` | done |
| Grow | MCP server, GitHub App, GitLab and Bitbucket, many repos into one docs repo | planned |

Later ideas: docs written inside code (docstrings) treated as docs, doc coverage metrics,
release notes.
