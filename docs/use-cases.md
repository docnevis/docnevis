# Use cases

What DocNevis does in common situations. Each one was tested on the [sample projects](examples.md).

## A pull request adds something and forgets the docs

A pull request adds a `tags` command (or a route, a flag, an environment variable) and touches
no docs.

- **On the pull request**, the check fails and the comment lists every place that should name
  it: the command table in the CLI page, the list in the README, the sentence that names
  every command. "Not documented anywhere" if no doc mentions it at all.
- **After the merge**, the docs pull request adds a row to the table (rebuilt from the code if
  it is a generated section, else a small AI edit), the item to the README list, and the name
  to the sentence, each with a link to the code it comes from. A list that only shows
  examples ("such as `add` and `list`") is left as it is, and the reason is recorded.

## Something is renamed or removed

A pull request renames `--limit` to `--max`, removes the `categories` command, and moves
`tests/` to `test/`.

- Every place that still names `--limit` or `categories` is reported, also in docs not mapped
  to that kind of item (a README that names a flag).
- The rename is recognized: the docs pull request writes `--max` where the docs said `--limit`
  without AI, and the table row keeps its description word for word.
- Mentions of `categories` are taken out with small AI edits.
- Paths in the docs (`test_kvstore.c` under `tests/`, links to pages) are updated to their new place
  without AI.

## Docs that live in another repository

The code is in `my-org/app` and the docs in `my-org/app-docs`. Set `docs.repo` and give the
Action `docs-repository` and a `docs-token`. Pull requests in the code repository are checked
against the docs repository, and a merge opens the docs pull request there. A README that stays
next to the code is mapped with `in: code` and gets its own pull request on the code
repository. See [Docs in a separate repository](github-action.md#docs-in-a-separate-repository).

## Existing, hand-written docs

A mature project with its own docs (pipx: about 30 Sphinx pages in reStructuredText). DocNevis
never rewrites them: it adds a missing row to a table, a missing item to a list, fixes a name
in a sentence, in the doc's own style and format. Where the docs cover an item apart on purpose
(a note under a table), it leaves the table as it is and records why. A reference page built
from the code at build time (`.. sphinx_argparse_cli::`, `.. click::`) counts as documenting
every command and flag.

## A project with no docs yet

`docnevis init` sees that no doc covers the commands, settings or routes and plans pages for
them; `docnevis generate --write` writes them: explanations written from the code, and
reference tables that are generated sections, so they stay current from then on.

## A monorepo

Three packages in one repository, each with its own `build` script, some reading the same
environment variable. With `scope: package` the scripts are separate items, shown as
`build (@pinboard/core)`, and a doc's `npm run build -w @pinboard/core` means that package's.
The shared environment variable stays one item. See [`scope`](configuration.md#fact_types).

## Docs for AI coding agents

`docnevis ai-docs --write` writes `AGENTS.md` (build and test commands, layout, what the code
defines, where the docs are), `llms.txt` and a context card per module. From then on every
docs pull request keeps them in step with the code. See [Docs for AI agents](ai-docs.md).

## Private code

Run the models yourself: Ollama on your machine, or a model server on your network, with
`llm.privacy: local-only` so no request can go anywhere else. Small local models read well
(with recipes, exactly) but write weaker text; DocNevis's checks reject wrong edits, and what
is left goes to a person. See [AI providers](providers.md).

## A big repository

`docnevis estimate` shows the calls, cost and time of the first full run before you start.
`--batch` sends it through the Anthropic Batch API at half price. After that, recipes and
stored readings make most runs cheap or free: only changed files are read again.
