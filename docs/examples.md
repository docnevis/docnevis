# Examples

Eight sample projects show DocNevis at work. Each has its `.docnevis.yml`, its recipes
(`.docnevis/recipes.yml`), docs kept in sync, the docs for AI agents, and the workflow that
checks every pull request and opens docs pull requests. Look at their pull requests to see a
check that caught drift and the docs pull request that fixed it.

| Sample | What it is | What it shows |
|---|---|---|
| [sample-c](https://github.com/docnevis/sample-c) | kvstore, a key-value store in C with a command interpreter and a C library | Public functions and types, store commands, a file format and Makefile targets; docs in Markdown and AsciiDoc; 6 generated sections |
| [sample-js](https://github.com/docnevis/sample-js) | taskflow, a task-list command line tool in JavaScript | Commands and options, exports re-exported by an index file, error classes; 7 generated sections |
| [sample-python](https://github.com/docnevis/sample-python) | ledger, a command line ledger in Python | Subcommands and flags, data models, CSV columns; docs in Markdown and reStructuredText; 9 generated sections |
| [sample-go](https://github.com/docnevis/sample-go) | notes, an HTTP service in Go | Routes, flags with environment variables, a store interface; the docs in a separate repository ([sample-go-docs](https://github.com/docnevis/sample-go-docs)), with the README checked next to the code |
| [sample-ts](https://github.com/docnevis/sample-ts) | shelf, a lending-library REST API in TypeScript with Express | Routes built from parts (`GET /books`), types re-exported with `export *`, settings from environment variables |
| [sample-rust](https://github.com/docnevis/sample-rust) | logq, a log search command line tool in Rust with clap | Subcommands and flags read as users type them (`show-stats`), flags per subcommand, exit codes, cargo aliases |
| [sample-mono](https://github.com/docnevis/sample-mono) | pinboard, a kanban board as three npm workspace packages | Items per package (`build (@pinboard/core)`), one docs folder for all of them |
| [sample-pipx](https://github.com/docnevis/sample-pipx) | A copy of [pipx](https://github.com/pypa/pipx) 1.19.2 (MIT) with its own hand-written docs | About 30 Sphinx pages kept as they are: only small fixes, a CLI reference built from the code, nested subcommands (`interpreter list`) |

The first seven were written for these tests, and their docs (except a few hand-written
lines) were written by `docnevis generate`. pipx is a real project with mature docs, copied
with its license to show that DocNevis only fixes what is wrong.

## What to look at

- **`.docnevis.yml`**: the kinds of items `init` proposed, each with why, and which docs talk
  about them.
- **A generated section**: the marker lines around a table in the docs, such as the command
  table in sample-js's command-line reference page.
- **A pull request that changes the code**: the DocNevis comment and the annotations on the
  lines the docs no longer match.
- **The docs pull request after it**: what it rebuilt from the code, what the AI fixed and why,
  each with a link to the code it comes from.
- **`AGENTS.md` and `ai-docs/cards/`**: the docs for AI agents, kept current by the same runs.
