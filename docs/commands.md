# Commands

Every command takes the code repository's path as its argument (default: the current folder)
and reads `.docnevis.yml` from it. From a checkout of DocNevis, run them as
`uv run docnevis ...`. `docnevis <command> --help` shows the same options; `docnevis --version`
prints the version.

| Command | What it does |
|---|---|
| [`init`](#init) | Proposes `.docnevis.yml`, marks the tables and lists it can keep up to date, plans missing pages, adds the GitHub workflow |
| [`estimate`](#estimate) | AI calls, cost and time of a run, before you run it |
| [`doctor`](#doctor) | Checks the config, the AI providers and the GitHub Action setup |
| [`check`](#check) | Reports docs the code has made outdated or incomplete |
| [`run`](#run) | Checks and fixes, locally or in a docs pull request |
| [`update`](#update) | Rebuilds the marked sections from the code, without AI |
| [`fix`](#fix) | Fixes outdated text and adds missing sections with AI |
| [`generate`](#generate) | Writes pages for kinds of items no doc covers yet |
| [`ai-docs`](#ai-docs) | Writes the docs for AI coding agents |
| [`read`](#read) | Reads the code into facts |
| [`diff`](#diff) | Compares two saved facts files |
| [`recipes`](#recipes) | Learns, checks and lists the search rules that read code without AI |
| [`self`](#self) | Removes or reinstalls the single program's unpacked files (only in the single program) |

**Exit codes:** `0` done; `1` findings with `--fail-on any`, a check that found sections out
of date, or a problem `doctor` found; `2` a wrong option; `3` the run stopped at its cost or
token limit (what it did is kept; run it again to continue); `4` an AI provider has no
credentials at all (no key, token or profile).

**Which part of the code is checked.** `check`, `run` and `fix` check what changed since the
docs were last synced (the commit recorded in `.docnevis/state.json`), or everything when
there is no record. `--scratch` checks everything; `--from <commit>` checks what changed since
that commit. A change to `.docnevis.yml` or `.docnevis/recipes.yml` makes them check
everything.

**Docs in another repository.** Pass a local checkout of it with `--docs <folder>`.

## init

```bash
docnevis init path/to/repo
```

The AI looks at the folder tree, the key files (README, build and task files) and an outline of
every code file, and proposes the kinds of items worth keeping in sync, the docs that talk
about each, the tables and lists that name every item of a kind (marked as generated
sections, after checking that their rows can be rebuilt), and pages for kinds no doc covers.
It shows each group as a numbered list, asks which to leave out, and asks once more before it
writes `.docnevis.yml`, the markers, `.docnevis/layout.json` (the planned pages), the
workflow and, when the repository has none, a Dependabot file that proposes new DocNevis
releases.

It keeps only what the repository proves: every proposed glob must match real files and every
mapped doc must exist; anything else is listed as dropped. A repository too big for one request
is shown to the AI in parts (one call per part, then one to merge), so nothing is skipped.

| Option | Default | What it does |
|---|---|---|
| `--docs <folder>` | | Local checkout of the docs, when they live in a separate repository |
| `--docs-repo <url>` | | Where that repository lives, as written to the config (`github.com/org/docs`) |
| `--claude auto\|api\|none` | `auto` | How to reach Claude: `api` uses `ANTHROPIC_API_KEY`, `auto` uses it when set |
| `--local` / `--no-local` | only if no Claude key is set and Ollama runs | Use local models through Ollama |
| `--no-ai` | | Write a starting config without asking the AI |
| `--max-input-tokens <n>` | | Largest input per AI request; bigger repositories are read in parts |
| `--max-file-bytes <n>` | no limit | Skip files bigger than this |
| `--doc-ext <.ext>` | | Another extension that counts as documentation, such as `.html` (repeatable) |
| `--doc-include <glob>` | | Files that count as documentation, such as `'wiki/**'` (repeatable) |
| `--force` | | Replace an existing `.docnevis.yml` (its generated sections that still have markers are kept) |
| `--dry-run` | | Show the config instead of writing anything |
| `--yes`, `-y` | | Accept everything without asking (needed without a terminal) |
| `--no-workflow` | | Do not add `.github/workflows/docs.yml` (nor `.github/dependabot.yml`) |

## estimate

```bash
docnevis estimate path/to/repo
```

Counts the AI calls a reading run would make, with their cost and time, by a dry run of the
real reading: recipes and stored readings count as free.

| Option | What it does |
|---|---|
| `--from <commit>` | Count only the changes since this commit (default: from scratch) |
| `--docs <folder>` | Local checkout of the docs |
| `--reread` | Count a run with `--reread` |
| `--batch` | Count at batch prices (half) |

## doctor

```bash
docnevis doctor path/to/repo --ping
```

Checks the config, that every AI provider is reachable, and the GitHub Action setup: the
workflow file, its permissions, and (with `gh` logged in) the repository's Actions settings
and secrets. Exits `1` when it finds a problem.

| Option | What it does |
|---|---|
| `--ping` | Also send one tiny request through each route (costs a little) |
| `--no-github` | Skip the checks on GitHub |

## check

```bash
docnevis check path/to/repo --report report.md
```

Reports docs the code has made outdated or incomplete: lists and tables that leave items out,
names the code no longer has, items that changed, items no doc mentions, generated sections
out of date, paths that moved, docs for AI agents out of date. Nothing is changed.

| Option | Default | What it does |
|---|---|---|
| `--scratch` | | Check everything |
| `--from <commit>` | | Check what changed since this commit |
| `--docs <folder>` | | Local checkout of the docs |
| `--report <file>` | | Also write the report as Markdown |
| `--json <file>` | | Also write the findings as JSON |
| `--fail-on never\|any` | `never` | Exit `1` when there are open findings (for CI) |
| `--annotations` | | Also print GitHub annotations, so each finding shows on its line in a pull request |
| `--reread` | | Read all code and docs again with the current reading model |
| `--batch` | | Send the big steps as batches (half price, slower) |

## run

```bash
docnevis run path/to/repo --mode write
```

Checks the docs, then, depending on `--mode`, fixes them: generated sections rebuilt from the
code, outdated text fixed and missing sections written by AI, "no change needed" decisions
recorded, the docs for AI agents refreshed (where a repository has them), and the sync point
moved.

| Option | Default | What it does |
|---|---|---|
| `--mode report\|write\|pr` | `report` | `report`: only report. `write`: change the files here. `pr`: commit to a branch of the docs repository and open or update a pull request |
| `--no-ai-fixes` | | Only rebuild the generated sections (no AI edits) |
| `--refresh <target>` | | Ask the AI again past stored answers: an item, a code file or glob, a doc, a module or card, or `AGENTS.md` (repeatable) |
| `--scratch`, `--from`, `--docs`, `--report`, `--json`, `--fail-on`, `--annotations`, `--reread`, `--batch` | | As for `check` |

## update

```bash
docnevis update path/to/repo --write
```

Rebuilds the marked sections (tables, lists, trees) from the facts, without AI.

| Option | What it does |
|---|---|
| `--write` | Write the changes (default: only show them) |
| `--check` | Exit `1` when a section is out of date |
| `--facts <file>` | Use saved facts instead of reading the code |
| `--docs <folder>` | Local checkout of the docs |

## fix

```bash
docnevis fix path/to/repo --write
```

Fixes outdated sentences and lists with small AI edits, each checked against the code and
citing it, and writes sections for new items where their siblings have one. Does not rebuild
generated sections (that is `update`, and `run` does both).

| Option | What it does |
|---|---|
| `--write` | Write the edits (default: only show them) |
| `--no-sections` | Do not write new sections |
| `--scratch`, `--from`, `--docs` | As for `check` |

## generate

```bash
docnevis generate path/to/repo --write
```

Writes pages for kinds of items that no doc covers yet: explanations written from the code,
and reference tables and lists as generated sections that `update` keeps current. It follows
the page plan `init` saved when there is one. New pages are added to `.docnevis.yml`; existing
files are never overwritten.

| Option | What it does |
|---|---|
| `--write` | Write the pages and add them to the config (default: only show them) |
| `--docs <folder>` | Local checkout of the docs |

## ai-docs

```bash
docnevis ai-docs path/to/repo --write
```

Writes `AGENTS.md`, `CLAUDE.md`, `llms.txt`, `llms-full.txt` and a context card per module,
from the same facts and docs. See [Docs for AI agents](ai-docs.md).

| Option | What it does |
|---|---|
| `--write` | Write the files (default: only show what would change) |
| `--check` | No AI: exit `1` if the parts built from facts are out of date |
| `--refresh <target>` | As for `run` |
| `--docs <folder>`, `--batch` | As for `check` |

## read

```bash
docnevis read path/to/repo
```

Reads the code into facts and saves them in `.docnevis/cache/facts.json`. Every fact is checked
against the line it cites. `check` and `run` read the code themselves; this is for looking at
what DocNevis sees.

| Option | What it does |
|---|---|
| `--from <commit>` | Also show what changed since this commit |
| `--out <file>` | Where to save the facts (default: `.docnevis/cache/facts.json`, which git ignores) |
| `--verbose` | List every rejected fact |
| `--batch` | Send the big steps as batches |

## diff

```bash
docnevis diff before.json after.json
```

Compares two saved facts files: items added, removed and changed.

## recipes

Recipes are search rules the AI writes once, kept only when they find exactly the facts the AI
found; from then on those files are read without AI. See
[How it works](how-it-works.md#recipes-reading-without-ai).

```bash
docnevis recipes learn path/to/repo     # write and test rules (saved in .docnevis/recipes.yml)
docnevis recipes check path/to/repo     # compare the rules with a fresh AI reading
docnevis recipes list path/to/repo      # show them
```

| Command | Option | What it does |
|---|---|---|
| `learn` | `--type <kind>` | Only this kind (repeatable) |
| `learn` | `--attempts <n>` | Tries per kind (default 3) |
| `check` | `--type <kind>` | Only this kind (repeatable); exits `1` when a rule disagrees |

## self

Only in the single program from the install script or the releases page (with `uv` or
`pipx`, those tools install and remove DocNevis instead):

```bash
docnevis self remove                # delete the files the first run unpacked
docnevis self cache dist --remove   # delete the packed copy kept next to them
docnevis self restore               # unpack again (after a broken or interrupted first run)
```

Running the install script again updates the program and frees the older version's files.
