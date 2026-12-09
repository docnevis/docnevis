# GitHub Action

The Action runs DocNevis in GitHub Actions:

- **On every pull request** it checks the docs against the change. The report goes to the job
  summary and to one comment on the pull request (updated on every push), each finding shows
  on its line in "Files changed", and the check fails until the docs are right.
- **On every push to the main branch** it opens or updates one docs pull request with the
  fixes, for a person to review and merge.

## Set it up

`docnevis init` adds this workflow as `.github/workflows/docs.yml` (`--no-workflow` skips it):

```yaml
name: Docs

on:
  pull_request:
  push:
    branches: [main]

permissions:
  contents: write
  pull-requests: write

concurrency:
  # One run per branch at a time: a newer push waits, and replaces an older waiting run.
  group: docs-${{ github.ref }}
  cancel-in-progress: ${{ github.event_name == 'pull_request' }}

jobs:
  docnevis:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
        with:
          fetch-depth: 0 # needed to compare a pull request with its base
      - uses: docnevis/docnevis@v0.1.9
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
        with:
          # On pull requests: report and fail when docs need attention.
          # On pushes to main: open or update a pull request with the doc fixes.
          mode: ${{ github.event_name == 'push' && 'pr' || 'report' }}
          fail-on: ${{ github.event_name == 'push' && 'never' || 'any' }}
```

It also adds `.github/dependabot.yml` when the repository has none, so new DocNevis releases
come as pull requests (see [Versions](#versions)). Then, once per repository:

1. Set the API key as a secret: `gh secret set ANTHROPIC_API_KEY`.
2. In Settings, Actions, General, turn on "Allow GitHub Actions to create and approve pull
   requests" (needed for the docs pull requests).
3. Commit `.docnevis.yml`, `.docnevis/`, the workflow and the Dependabot file.

`docnevis doctor` checks all of it: the workflow (the Action, a checkout with `fetch-depth: 0`,
known inputs, the permissions), the API key in the step's env, and on GitHub (with `gh`) that
Actions may run `docnevis/docnevis`, the pull request setting, and every secret the step uses.
Settings it cannot read (they need admin access) are a note, not a problem.

`init` adds no workflow when one already runs the Action, when the AI routes use a model server
that a GitHub-hosted runner cannot reach (Ollama on your machine, chosen with `init --local` or
when no Claude key is set; use a self-hosted runner, or Claude), or when the docs repository is not on GitHub. It never
overwrites another workflow of the same name.

## Versions

Each release of DocNevis has one tag, `vX.Y.Z`: the same version as on PyPI and in
[CHANGELOG.md](../CHANGELOG.md). A tag never moves, so a workflow runs exactly the DocNevis it
names; `init` writes the release it is itself (`docnevis/docnevis@v0.1.9`).

New releases come to you as pull requests. With this in `.github/dependabot.yml` (`init` adds
it to a repository without one), Dependabot opens a small pull request when a new release comes
out; read the changelog and merge it:

```yaml
version: 2
updates:
  - package-ecosystem: github-actions
    directory: /
    schedule:
      interval: weekly
```

`docnevis doctor` notes a repository without such an entry, and a workflow on an older release
than the DocNevis you run. `docnevis/docnevis@main` runs the newest code before it is released;
`doctor` notes that too.

## Inputs

| Input | Default | What it does |
|---|---|---|
| `mode` | `report` | `report`: report only. `pr`: also open or update a pull request with the fixes on the docs repository |
| `fail-on` | `any` | `any`: fail the check when docs need attention. `never`: report only |
| `ai-fixes` | `true` | In `pr` mode, also fix outdated text and add missing sections with AI. `false` keeps the pull request to the sections rebuilt from the code |
| `comment` | `true` | Post the report as a comment on the pull request, updated in place on later runs |
| `docs-repository` | | `owner/name` of the docs repository, when the docs live outside this one |
| `docs-ref` | the default branch | The branch of the docs repository to check and to target with docs pull requests |
| `docs-token` | the workflow's token | A token that can read the docs repository, and push and open pull requests there for `mode: pr` |
| `args` | | More options for `docnevis run`, such as `--scratch` or `--batch` |

The output `findings` is the number of open findings (those a merged "no change needed"
decision accepted do not count).

The AI providers come from `.docnevis.yml`; give the step the keys they need in its `env`
(`ANTHROPIC_API_KEY`, or the variable a provider's `api_key_env` names).
`DOCNEVIS_PROVIDER_<NAME>_<SETTING>` variables in the step's env change a provider for CI only.

## What a pull request check shows

On a pull request, DocNevis checks only what the pull request changes (from its base commit).
A change to `.docnevis.yml` or `.docnevis/recipes.yml` makes it check everything, since those
decide what the docs should say too.

The report starts with one line (how many findings, in which docs) and what needs doing,
grouped by who does it: rebuilt from the code, fixed by AI for you to review, or needs a
person. Then the commands that do it, and every finding in a folded list.

Each open finding is also an annotation on its line: an error for something to fix, a warning
for a list in prose that may leave items out on purpose. An item no doc mentions is marked on
its definition in the code. GitHub shows up to 10 of each per run; the rest are in the summary.

## Docs pull requests

With `mode: pr`, a push opens or updates one pull request per code repository, from the branch
`docnevis/sync-<repository>`. Its description starts with the code it matches (linked to the
commit and the compare view) and what kind of change each part is: from the code without AI
(generated sections, moved paths, renamed items), written by AI (read these), decisions that
merging records ("no change needed", lists that leave items out on purpose), the docs for AI
agents, and what still needs a person. Then each part: every generated section says which
items it adds, updates, renames or removes, and every AI edit shows its reason, its sources
(linked to the code lines) and the edit as a small diff. The check it answers is folded at the
end. It carries the labels in [`delivery.labels`](configuration.md#delivery).

Merging it moves the sync point (`.docnevis/state.json`), so the next run checks only what
changed after that. No pull request is opened when nothing needs to change, with one
exception: after people edit the docs on the default branch, a small pull request stores the
new readings of those docs (`.docnevis/readings.json`), so later runs read them without AI
and always the same way.

**Edits on the docs pull request.** You can edit it like any other pull request: DocNevis never
pushes over your commits. Its next update is a new commit on top of yours, merged line by line
(git's own merge), so your edits stay and its new changes are added. Where you and DocNevis
changed the same lines, your version is kept, and the description and a comment list those
files. The docs for AI agents in it were written before your edits; after you merge, the next
run updates them to your text (`llms.txt` quotes each page's first sentence, for example).

**Closed without merging.** DocNevis does not open the same proposal again; it opens a new pull
request only when the proposal changes (after new code changes). The report still lists
everything that is out of date.

**Pushes close together.** Each docs pull request records the code commit it was built from. A
run for an older commit leaves a pull request that a newer run already updated, and its branch
is only ever force-pushed over what that run saw there. The `concurrency` setting above also
makes runs wait for each other, so no work is wasted.

**Pull requests from Dependabot and forks.** GitHub gives them no repository secrets, so
DocNevis has no API key there. Their check says so in a notice and passes; the run after the
merge checks the docs. To have Dependabot's pull requests checked too, give Dependabot its own
copy of the key: `gh secret set ANTHROPIC_API_KEY --app dependabot`.

**Its own check.** GitHub does not start workflows for a pull request opened with the
workflow's own token (so workflows cannot trigger each other in a loop), so DocNevis's pull
requests show their check as waiting for approval. They need no DocNevis check; if your branch
rules require one, approve the run, or let DocNevis open its pull requests with a GitHub App or
personal token (`docs-token`).

## Docs in a separate repository

```yaml
      - uses: docnevis/docnevis@v0.1.9
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
        with:
          docs-repository: my-org/my-docs
          docs-token: ${{ secrets.DOCS_TOKEN }}
          mode: ${{ github.event_name == 'push' && 'pr' || 'report' }}
          fail-on: ${{ github.event_name == 'push' && 'never' || 'any' }}
```

The workflow's own token cannot reach another repository, so `docs-token` must be one that
can: a fine-grained token with Contents and Pull requests (read and write) on the docs
repository, stored as a secret (`DOCS_TOKEN`). DocNevis runs only in the code repository; the
docs repository needs no workflow and no API key.

The sync state, the stored AI readings and the review decisions live in the docs repository,
so they move only when its docs pull request is merged. A doc that stays next to the code,
such as the code repository's README, is mapped with `in: code` and is checked and fixed in
the same run (reports call it `code:README.md`). `docnevis init --docs` proposes such
mappings for the docs it finds next to the code:

```yaml
docs:
  repo: github.com/my-org/my-docs
mappings:
- docs: README.md
  in: code              # in the code repository
  facts: [cli_command]
- docs: docs/cli.md     # in the docs repository
  facts: [cli_command, cli_flag]
```

A push then opens up to two pull requests: one on the docs repository (its pages and the sync
state) and one on the code repository (the docs kept there and the docs for AI agents, which
stay next to the code where agents work), targeting [`code.branch`](configuration.md#code).
They can be merged in either order.

## Costs

Most runs cost nothing or cents:

- **Unchanged code and docs cost nothing.** What the AI read is kept in
  `.docnevis/readings.json` (in the docs repository, through the docs pull requests), and kinds
  with [recipes](how-it-works.md#recipes-reading-without-ai) are read without AI. A main run
  after merging a docs pull request typically makes 0 AI calls.
- **A pull request check** reads the files the pull request changed and the docs they touch:
  on the sample projects, 5 to 30 calls and $0.01 to $0.10 with Claude Haiku reading. The docs
  pull request after the merge adds the AI fixes (Claude Opus), usually a few cents more.
- **The first run from scratch** reads everything once. `docnevis estimate` shows its calls,
  cost and time before you run it; on a big repository, `args: --batch` halves the price.

The Action keeps the AI answer cache between runs (also when a run fails), so nothing is paid
for twice. `llm.budget.max_usd_per_run` (default $2.00) stops a run before it spends more: the
job summary and the comment say so, the check fails (`fail-on: never` makes it a warning), and
running the job again continues from the saved answers. See [AI providers](providers.md) for
prices and models.
