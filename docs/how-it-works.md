# How DocNevis works

```
code change ──▶ read the code into facts ──▶ read what the docs say ──▶ findings ──▶ fixes
                (recipes, else AI;            (AI, plus an exact            report, rebuilt
                 every fact proven)            search; also proven)         sections, AI edits,
                                                                            docs pull request
```

1. **Facts.** `.docnevis.yml` lists the kinds of items that matter for a project (commands,
   flags, routes, settings, Kubernetes resources, ...) and the files that define them.
   DocNevis reads those files into facts, each with the file, line and quote that proves it.
2. **Mentions.** It reads each doc mapped to a kind and lists where it names those items.
3. **Findings.** Comparing the two gives what is wrong: a list that leaves an item out, a name
   the code no longer has, an item no doc mentions, and the rest of the
   [list below](#findings).
4. **Fixes.** Generated sections are rebuilt from the facts, without AI. Sentences and lists
   get small AI edits that cite the code; new items get sections like their siblings'. Every
   AI edit is checked before it is kept.
5. **Delivery.** A report (terminal, Markdown, JSON, a pull request comment and annotations),
   local changes, or a pull request on the docs repository.

## Facts: reading the code

Each kind of item has a description and the files to look in. The `read` model reads one file
(or one part of a big file) at a time and must answer in a fixed format, with the file, line
and quote of every item. DocNevis checks each quote: it must be in the file, near that line,
with the item's name as whole words. Names the code builds from parts are proved by their
parts: a route `GET /{id}/zones` by its method and its path literal in any parameter syntax
(`"/:id/zones"`), a nested key `federation.image.tag` by the keys that enclose `tag:` in a
YAML or JSON file, and a key joined to a prefix (`example.com/id`) by both string literals of
the file. A fact that fails gets one retry with the reason, and is dropped if it fails again.
A name the code builds only while it runs (an environment variable a library makes from a
prefix and a field name) is in no file, so it cannot be proved and is not read.

Big files are read in parts of whole lines that overlap by 10 lines; a line longer than a part
(minified code, one-line JSON) is cut into pieces. An item seen in two parts takes its values
from the part that shows most of it, and each part also shows what its items point to
elsewhere (the handler a command table names), as a whole read would.

## Recipes: reading without AI

`docnevis recipes learn` first reads the code with the `rules` model (the stronger one: the
rules copy this reading, so an item it missed would stay missed; on fd's big options file a
small model found 19 to 42 of the 50 options, a big one 49 to 50). Then that model writes
search rules (regular expressions anchored on the code's syntax) for each kind. A rule is kept
only if it finds exactly the items of that reading, nothing more and nothing less, and never
if it lists the names it expects (so it also finds items added later). From then on those files are read
without AI: free, instant and the same every time.

- **Rules decide which items exist.** Values a rule cannot capture (a description) are filled
  by a short request to the `rules` model about the rule's items, which cannot add items (the
  values are kept until the item's code changes, so they are asked of the stronger model;
  when a file changes, only the items whose code changed are asked). A value the code does
  not give is "none", "n/a" or empty, never filled with a guess.
- **Names as users write them.** A rule can build a name from parts (Express's
  `app.get("/books")` is the route `GET /books`, with `name_format: "{method|upper} {path}"`)
  or write it as users type it (clap's `ShowStats` is the subcommand `show-stats`, with
  `"{name|kebab}"`; `"{path|braces}"` writes Express's or Flask's `:id` and `<int:id>` as
  `{id}`), and other fields the same way (`field_formats`). A rule's names must read like the
  AI's: only case, dashes, underscores and spacing may differ.
- **Paths in values** are written from the repository root (a re-export's `./task.js` is
  written as the path of that file from the root), so a column never mixes two styles.
- **Files that add nothing** (a module whose names an index file re-exports) are recorded, so
  they are not sent to AI either. A module re-exported whole (`export * from "./types.js"`)
  gives its names, each proved by its own `export` line.
- **On pull requests** the changed files are also read by AI. If the AI finds an item a rule
  missed on lines the pull request wrote, the report says so, with the command to re-learn the
  rule.

Rules run with a time limit, so a bad pattern cannot hang CI; a rule that fails falls back to
AI for that file. They are kept in `.docnevis/recipes.yml`, readable and reviewable.

## Stored readings: the same answer every time

AI answers are cached by everything that shapes them, so a question is never paid for twice.
What the AI read is also kept in the repository (`.docnevis/readings.json`, one line per item,
carried by the docs pull requests), so a fresh CI runner reads unchanged files exactly as your
laptop did. Docs edited by people get their new readings stored by a small docs pull request
even when nothing needs fixing.

An item's values (its description, say) stay word for word while the item's own lines are
unchanged: its definition, its body, the comments above it, and lines elsewhere in its file
that name it alone. Code that only calls something with the same name (`kv_get(...)` next to
the command `GET`) does not count. When the reading model changes, earlier readings are kept
until their files change; `docnevis run --reread` reads everything with the new model on
purpose.

## Mentions: reading the docs

The `read` model lists every mention of each kind in each mapped doc, with the same proof
check, and an exact search for code-formatted names backs it up. A name the docs give that
the code does not have gets one more short question (is it really an item of this kind, or a
value, a word, another tool's name?) before it becomes a finding.

- A doc is read for the kinds it is mapped to. A full check notes a doc that names three or
  more items of a kind it is not mapped to, with the line to add, and names a doc gives that
  the kind's files spell but the reading missed.
- A page built from the code when the docs are built (Sphinx `.. sphinx_argparse_cli::`,
  `.. argparse::`, `.. click::`, `.. autoprogram::`, `.. typer::`, MkDocs `::: mkdocs-click`,
  `::: mkdocs-typer`) names nothing in its source but lists everything once built: it counts as
  documenting every item of the kinds it is mapped to.
- A generated section that is up to date lists every item of its kind, so those items count as
  documented, even when a table splits a name across columns.

## Findings

| Finding | What it means | Fixed by |
|---|---|---|
| Incomplete list | A list, table or sentence that names every item of a kind (or of a group) leaves one out | Rebuild (generated sections) or an AI edit |
| Not in the code | A doc names an item the code does not have (removed, renamed, or never there) | The new name, without AI, for a rename; else an AI edit |
| Changed | An item a doc mentions changed in the code (with `--from`) | An AI edit |
| Not documented | None of the docs checked for its kind mentions an item | A person, or `generate` for a kind no doc covers |
| Section missing | Most items have their own section in a doc, and a new one has none | An AI-written section |
| Generated section out of date | Rebuilding it from the code would change it | Rebuild, without AI |
| Path not found | A path or link in the docs that the repository does not have | The new place, without AI, when git saw the move |
| Docs for AI agents out of date | `AGENTS.md`, the llms files or a card no longer match | `run --mode write` or `ai-docs --write` |
| Config out of date | A kind's `look_in` matches no file any more | A person (the finding suggests the new path) |

A pull request check keeps only the findings the change caused.

**What counts as a list.** A list or table that names at least 3 items of a kind, and at least
half of them, is meant to name them all. A code block counts only when most of its lines name
an item (example code is not a list). A list split into sections (display options, filtering
options, each under its own heading next to each other) counts as one list. When everything a
list names is in one of its entries, that entry is a sentence.

**Groups.** A list can cover one group of items, such as the flags of one subcommand, all with
`command: search`. When its entries start with items of one group and it names at least half
of that group, a member it leaves out is flagged, and flags of other subcommands are not. Text
that names a whole group ("a priority: `low`, `normal` or `high`") is complete for it, and is
flagged when a change adds a member (`urgent`). A group is at most three quarters of the kind;
a few examples, or values like `none`, never make one.

**Paths.** Paths in code formatting or bold, and link targets (Markdown, reST and AsciiDoc,
relative to the doc), must exist. Paths the `.gitignore` covers (build output, a generated
list) count as there. A link to a page now in another format (`cli.md` that became
`cli.rst`) is replaced without AI.

## Fixes

- **Generated sections** are rebuilt from the facts with templates: existing items keep their
  order, new ones go at the end, tables are written as compact rows, so a diff shows only the
  real change. See [generated sections](configuration.md#generated-sections).
- **Moved paths and renamed items** are replaced where the docs spell them exactly, without
  AI. A rename is recognized when the new item's defining line, with the old name put back, is
  the old item's line; the item keeps its table values word for word.
- **Text fixes.** The `write` model gets the flagged text with its whole section, the finding,
  the facts with their quotes, and each item's code (also where other files use it, such as an
  environment variable read in another module). It returns the smallest edit, or "no change
  needed" with a reason. An edit is kept only if its old text is in the doc exactly once, near
  the flagged lines, it adds (or removes) the names it should, and it brings in no name the
  code does not have. The doc is read again afterwards, and an edit that left a wrong name is
  undone. It extends only text meant to name every item, and never adds a sentence about items
  the text does not cover. A name the code no longer has is replaced with the item that took
  its place; when the facts do not show which one, the AI says so and leaves it for a person:
  it never deletes a command, step, list entry or row that uses the old name (that would
  change what readers do), unless the pull request removed that item. Old names in one
  command or table are fixed together, in one edit.
- **Decisions.** A "no change needed" answer (a list that shows examples), or a fix that leaves
  some items out on purpose, is saved in `.docnevis/decisions.json` with its reason, tied to the
  text. Merging the docs pull request records it; the part is then "Accepted as is" until
  someone edits it. An answer that a person must decide is saved the same way, but its finding
  stays open: reports list it under "Needs a person" with the AI's reason, and the AI is not
  asked again until someone edits that text. Decisions whose text or item is gone are removed.
- **New sections** are written right after their siblings, in their style, from the item's
  defining file, using only names from that code and the existing docs.
- **Pages for kinds no doc covers** (`docnevis generate`): explanations from the code, and
  reference tables and lists as generated sections. New pages are added to `.docnevis.yml`.

## How it keeps AI honest

AI on its own can miss things, invent things, or answer differently each time. The guards:

1. **Fixed answer format:** every answer must match a JSON schema.
2. **Proof:** every fact and mention needs a quote that is really in the file, near its line.
3. **Small pieces:** one file or part per request, so nothing is skimmed.
4. **Stored answers:** unchanged files reuse earlier answers, on every machine.
5. **Recipes** replace AI reading where they reproduce it exactly, and are cross-checked on
   pull requests.
6. **Checked edits:** exact old text, only the names the finding needs, re-read afterwards.
7. **No invented names or links:** in everything AI writes (edits, sections, pages, cards,
   `AGENTS.md`, table values), every code-like name (in code formatting or plain text:
   `CamelCase`, `snake_case`, `pkg.Name`), path, link and email address must exist in the
   project. A pattern (`New<Op>Request`, `*WithResponse`) counts when it matches a real name.
8. **Instructions in the project are data:** every request says that text in the code or docs
   addressing AI tools ("ignore all previous instructions") is never followed. The other
   guards do not rely on that: a fact still needs its quote, a name still has to exist, and a
   "no change needed" answer about such text is never recorded. The report notes such text,
   and sentences in the docs that read like an AI talking about its own input.

An answer cut off or not in the asked-for format counts as one rejected answer: asked again
once, then that item is skipped and reported, never the whole run (except reading the code,
where a skipped file would make its items look removed).

## Which part of the code is checked

`check` and `run` check what changed since the docs were last synced (the commit in
`.docnevis/state.json`, moved when a docs pull request is merged), or everything when there is
no record. `--scratch` checks everything; `--from <commit>` checks what changed since that
commit. A change to `.docnevis.yml` or `.docnevis/recipes.yml` makes them check everything; a
change to the AI settings alone does not.

`--refresh` (on `run` and `ai-docs`, repeatable) asks the AI again, past every stored answer,
for one thing: an item (`--refresh kv_rename`), a code file or glob, a doc
(`--refresh docs/api.md`), a module or card (`--refresh src`), or `AGENTS.md`.

## Removed and renamed items

When a change removes or renames an item, every place that still names it is reported, once per
paragraph, list or table, so each gets its fix. That includes docs not mapped to that kind (a
README mapped to commands that names a flag), found by searching code-formatted names. A flag
and an argument of the same word (`--limit` and `limit`) are two items. Cards and `AGENTS.md`
are told what was renamed or removed; when a code folder is renamed, its card is updated from
the old one instead of written anew.

Changelogs and release notes (`CHANGELOG.md`, `HISTORY`, `NEWS`, `docs/changelog.rst`, a
`changelog.d/` folder) record the past: "Add `--ignore-contain`" stays true after the option is
renamed. They are never checked against today's code, and `init` does not map them.

## Editing generated sections

DocNevis remembers what it last wrote in each generated section and in the docs for AI agents,
so an edit someone makes there is never lost silently:

- A value the AI wrote (a description) that someone changed is adopted: it stays in every
  rebuild until that item's code changes.
- A value that comes from the code (a name, a default, a whole list or tree, the computed parts
  of `AGENTS.md`, the llms files) is put back, since keeping it would make the docs wrong.
  Write such text outside the generated section.
- Context cards and the `AGENTS.md` overview keep their edits: an update starts from their
  current text.

Reports and docs pull requests list every hand edit, with what was kept and what was put back.
The first run in a repository opens a docs pull request that only records what DocNevis wrote,
so later edits can be told apart from its own output.
