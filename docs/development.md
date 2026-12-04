# Development


```bash
uv run pytest --cov     # tests, with line and branch coverage
uv run ruff check src tests bench && uv run ruff format --check src tests bench
uv run mypy
```

CI fails when coverage (lines and branches together) drops below 90% (`fail_under` in
`pyproject.toml`); it is about 92%. The tests make no AI calls: providers are fakes that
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
