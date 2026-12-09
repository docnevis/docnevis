# Configuration

DocNevis reads `.docnevis.yml` at the root of the code repository. `docnevis init` writes it,
with the reason for each choice as a comment, and it holds only the settings that differ from
the defaults below. A setting DocNevis does not know is an error ("not a known setting (a
typo?)"), so a typo never goes unnoticed; `docnevis doctor` checks the file.

A small example:

```yaml
version: 1
llm:
  providers:
    claude: {type: anthropic}
  route:
    read:  {provider: claude, model: claude-haiku-5-5, effort: low}
    rules: {provider: claude, model: claude-opus-5-5, effort: high}
    write: {provider: claude, model: claude-opus-5-5, effort: medium}
fact_types:
  cli_command:
    describe: A subcommand of the taskflow CLI
    fields: [description, arguments]
    look_in: [src/cli.js]
mappings:
- docs: README.md
  facts: [cli_command]
- docs: docs/cli.md
  facts: [cli_command]
  managed:
  - id: commands
    columns:
    - {header: Command, value: "`{{ name }}`"}
    - {header: What it does, value: "{{ description }}"}
```

| Setting | What it is |
|---|---|
| `version` | The format of this file: `1` |
| [`code`](#code) | The code repository |
| [`docs`](#docs) | Where the docs are and which files count as docs |
| [`llm`](#llm) | The AI providers, which model does which task, limits, privacy |
| [`fact_types`](#fact_types) | The kinds of items to keep in sync, and where the code defines them |
| [`mappings`](#mappings) | Which docs talk about which kinds, and their generated sections |
| [`recipes`](#recipes) | Reading the code without AI |
| [`ai_docs`](#ai_docs) | The docs for AI coding agents |
| [`delivery`](#delivery) | Docs pull requests |

## code

| Setting | Default | What it does |
|---|---|---|
| `branch` | the repository's default branch | The code repository's main branch. With docs in another repository, pull requests for the docs kept next to the code (a README, the docs for AI agents) target it |
| `max_file_bytes` | none | Skip text files bigger than this many bytes. By default every file is read, whatever its size; big files are read in parts |

Binary files, files git ignores, `vendor/`, `node_modules/`, `venv/` and `.venv/`,
`__pycache__/` and DocNevis's own `.docnevis/` are never read as code.

## docs

| Setting | Default | What it does |
|---|---|---|
| `repo` | `.` | `.` when the docs are in the code repository; else the docs repository, as `github.com/org/docs` |
| `branch` | the repository's default branch | The docs repository's main branch (`main`, `master`, ...): docs pull requests target it, and links to its pages use it |
| `root` | `docs/` | The folder most docs are in (`init` sets it) |
| `extensions` | `.md`, `.mdx`, `.rst`, `.adoc`, `.txt` | File extensions that count as docs |
| `include` | none | Globs whose files count as docs whatever their extension, such as `wiki/**` |

Headings are read from Markdown, reStructuredText, AsciiDoc and HTML.

## llm

```yaml
llm:
  providers:
    claude: {type: anthropic}
    local:  {type: ollama, base_url: http://localhost:11434, threads: 10}
  route:
    read:  {provider: local,  model: qwen3.5:4b, max_tokens: 4096}
    rules: {provider: claude, model: claude-opus-5-5, effort: high}
    write: {provider: claude, model: claude-opus-5-5, effort: medium}
  privacy: allow-remote
  budget: {max_usd_per_run: 2.00}
```

| Setting | Default | What it does |
|---|---|---|
| `providers` | | The AI services, each under a name of your choice (below) |
| `route` | | Which provider and model does each task (below) |
| `privacy` | `allow-remote` | `local-only` refuses every provider outside this machine and the private network (`localhost`, `10.x`, `172.16.x` to `172.31.x`, `192.168.x`, `fc00::/7`, link-local, or a host name whose addresses are all private), and reaches those without the environment's proxy |
| `budget.max_usd_per_run` | `2.00` | Stop a run before it spends more than this (dollars at list price). `null` for no limit |
| `budget.max_tokens_per_run` | none | Stop a run before it uses more tokens than this |
| `cache` | `true` | Keep AI answers in `.docnevis/cache/`, so the same question is never paid for twice |
| `retries` | `5` | How many more times a call is made after a temporary error (rate limit, overload, server error, dropped connection), with growing waits; 0 to 20 |
| `batch` | `false` | Send the steps that run side by side to the Anthropic Batch API: half price, results usually within an hour. `--batch` turns it on for one run |

A run that reaches its limit stops with exit code 3, keeps what it did, and does not move the
sync point; running it again continues from the saved answers. See [AI providers](providers.md)
for which models to choose.

### Providers

| Setting | Default | What it does |
|---|---|---|
| `type` | | `anthropic` (Claude through the API), `ollama`, `openai-compatible` (vLLM, LM Studio, llama.cpp, OpenRouter), or a type a [provider plugin](providers.md) adds |
| `base_url` | the service's | Where the server is. Required for `openai-compatible` (`http://host:8000/v1`) |
| `api_key_env` | the service's | The name of the environment variable that holds the key (never the key itself). `anthropic` uses `ANTHROPIC_API_KEY` or an `ant auth login` profile |
| `executable` | the plugin's | For a plugin provider that runs a program: which program |
| `timeout` | `600` | Seconds to wait for one answer |
| `threads` | Ollama decides | Ollama only: CPU threads (Ollama alone may use only some cores) |
| `parallel` | 4 for the Anthropic API, 1 for a model server | Requests sent at once (1 to 32). Raise it for a server that answers several at a time |
| `input_tps`, `output_tps` | measured defaults | Speed in tokens per second, for the time `estimate` shows |

Any of `type`, `base_url`, `api_key_env` and `executable` can be set from the environment,
so one file serves a laptop and CI: `DOCNEVIS_PROVIDER_<NAME>_<SETTING>`, for example
`DOCNEVIS_PROVIDER_LOCAL_BASE_URL=http://gpu-box:11434`.

### Routes

The tasks are `read` (reading code and docs), `rules` (writing recipes, the reading they must
match, and the item details recipes do not capture), `write` (text fixes,
new sections and pages, the docs for AI agents) and `cards` (context cards; the `write` route
when not set, see [`ai_docs.cards`](#ai_docs)). `embed` is accepted but not used yet.

| Setting | Default | What it does |
|---|---|---|
| `provider` | | A name from `providers` |
| `model` | | The model id (`claude-haiku-5-5`, `qwen3.5:4b`) |
| `effort` | the model's | `low`, `medium`, `high`, `xhigh` or `max`, where the model supports it |
| `max_tokens` | `16000` | The longest answer. Each kind of request also has its own smaller limit, so a stuck model stops early |
| `max_input_tokens` | 200,000 for Claude, 24,000 for local models | The largest input per request; bigger work is split into parts and the answers merged |

## fact_types

Each kind of item to keep in sync, under a `snake_case` name:

```yaml
fact_types:
  make_target:
    describe: A Makefile target or overridable variable
    fields: [kind, default, description]
    field_help:
      kind: target or variable
      default: the default value (variables only)
    look_in: [Makefile]
```

| Setting | Default | What it does |
|---|---|---|
| `describe` | | What an item of this kind is, in one sentence: the reading AI follows it, so say what to leave out too (hidden or internal items) |
| `fields` | | The values to read for each item, `name` first (`init` always lists it); they become table columns |
| `look_in` | | Globs of the files that define these items |
| `field_help` | none | What a field means, when its name alone does not say |
| `formats` | none | How users write a field's values when the code spells them differently (below) |
| `scope` | none | When the same name is a different item per package or per parent (below) |
| `keep_out_of_docs` | none | Items meant to stay out of the docs, by a field's value: never reported as not documented or missing from a list (below) |

**`formats`.** `kebab`, `lower` or `upper`, per field (`name` included), applied after reading
whatever read the item. clap's enum variant `ShowStats` is the subcommand `show-stats`, and a
default written `OutputFormat::Text` is typed `text`:

```yaml
fact_types:
  cli_flag:
    formats: {name: kebab, default: kebab}
```

Values that are not one identifier (`100`, `127.0.0.1`, `--level`) stay as they are.
`oneline` is for a field read from text wrapped over several source lines, such as a
docstring or help text: its lines are joined with spaces (`{description: oneline}`), so a
table cell does not keep the source's line breaks.

**`scope: package`.** In a monorepo every package can have its own `build` script. With
`scope: package` they are separate items, shown as `build (@pinboard/core)`, each with its own
values. A package is the nearest folder with a `package.json`, `Cargo.toml`, `pyproject.toml`
or `go.mod`, named as that file names it. A doc that writes just `npm run build` means the
package its line names (`-w @pinboard/core`), else the root package. Leave out `scope` for
kinds that are one thing wherever they are read (an environment variable two packages read).

**`scope: <field>`.** For names that repeat under different parents: pipx's `list` is a
command and also a subcommand of `interpreter`. With `scope: parent`, the nested one is
`interpreter list`, and `list` alone is the top-level command:

```yaml
fact_types:
  cli_command:
    fields: [parent, description]
    scope: parent
```

**`keep_out_of_docs`.** Some items are left out of the docs on purpose: fd's README shows
the output of `fd -h`, which leaves out the options marked hidden from short help. With a
field that marks them, say which values to leave out, and DocNevis never reports those items
as not documented, nor as missing from a list:

```yaml
fact_types:
  cli_flag:
    fields: [short_help, description]
    keep_out_of_docs: {short_help: no}
```

A field can list several values (`{stability: [internal, experimental]}`); `yes`/`no` and
`true`/`false` are the same.

`init` proposes `field_help`, `formats`, `scope` and `keep_out_of_docs` where they apply.

## mappings

Which docs talk about which kinds. A doc is checked for the kinds it is mapped to; a full
check notes a doc that names three or more items of a kind it is not mapped to.

| Setting | Default | What it does |
|---|---|---|
| `docs` | | The doc's path, from the root of its repository |
| `facts` | none | The kinds of items it talks about |
| `in` | `docs` | `code` for a doc that stays in the code repository (its README) while the other docs live in a separate one |
| `managed` | none | Its generated sections (below) |
| `display_names` | none | How to write some names in `{{ display }}`: `{AvailabilityZone: "Availability Zone"}` |

### Generated sections

A generated section is the part of a doc between two marker lines that DocNevis rebuilds from
the code. `init` finds the tables and lists that name every item of one kind and marks them,
after checking that its templates write those very rows; only the marker lines are added, and
the first write run rebuilds the text (keeping the wording people wrote for descriptions,
each until its item's code changes). You can also mark one by hand:

```markdown
<!-- docnevis:begin id=resource-table -->
| Resource | Kubernetes type |
| -------- | --------------- |
| Image    | `Image`         |
<!-- docnevis:end -->
```

```yaml
mappings:
- docs: docs/components.md
  facts: [k8s_resource]
  managed:
  - id: resource-table
    template: table
    columns:
    - {header: Resource, value: "{{ display }}"}
    - {header: Kubernetes type, value: "`{{ name }}`"}
```

| Setting | Default | What it does |
|---|---|---|
| `id` | | The id in the begin marker |
| `template` | `table` | `table`, `list`, `tree`, or the path (in the code repository) of a Jinja2 template |
| `fact_type` | the mapping's kind | Which kind fills it; needed when the mapping has more than one |
| `columns` | one per field | For `table`: each column's `header` and `value` (a template) |
| `item` | `` `{{ name }}` `` | For `list` and `tree`: how each item is written |
| `root` | none | For `tree`: the top line |
| `fence` | none | Wrap the section in a code block with this language (`text`) |
| `order` | `keep` | `keep`: existing items keep their place and new ones go at the end, so a diff stays small. `name`: sorted by name |

In a template, `{{ name }}` is the item's name, `{{ display }}` the name in words
(`AvailabilityZone` becomes "Availability Zone", or as `display_names` says), and each field by
its name (`{{ description }}`, or `{{ fields.description }}`). The `anchor` filter writes a
name as a heading's link target: `[{{ name }}](#{{ name | anchor }})` links `recipes learn` to
`#recipes-learn`. A template file gets `facts` (the
items, each with those values) and `region` (the id). Templates run in Jinja's sandbox.

Tables are written as compact rows (no padding), so adding an item changes one line. An empty
value shows as "none" (the item has none), "n/a" (the field does not apply) or "-" (the code
does not say); a column with no value in any row is left out. A value over several lines (a
Make recipe) keeps its lines (`<br>` in Markdown, a line block in reST, ` +` in AsciiDoc).
What happens to an edit made by hand inside a generated section is in
[How it works](how-it-works.md#editing-generated-sections).

**reStructuredText and AsciiDoc.** The markers are comments of the format
(`.. docnevis:begin id=...` and `.. docnevis:end` in reST, `// docnevis:begin id=...` and
`// docnevis:end` in AsciiDoc), and what DocNevis writes between them is in the doc's format.
A table keeps the form the section has: in reST a `list-table`, a grid table or a simple
table; in AsciiDoc a `|===` table with one row per line or one cell per line. A new section
gets a `list-table` (reST) or one row per line (AsciiDoc), so a new row changes only new lines.
`` `x` `` in a template is written as ``` ``x`` ``` in reST. Lists are `- item` (reST) and
`* item` (AsciiDoc); a `fence` is a `code-block` directive or a `----` listing.

## recipes

| Setting | Default | What it does |
|---|---|---|
| `enabled` | `true` | Read files with learned recipes without AI |
| `verify_changed` | `true` | On a pull request, also read the changed files with AI and report where a recipe disagrees, with the command to re-learn it |

The recipes themselves are in `.docnevis/recipes.yml`, written by `docnevis recipes learn`.

## ai_docs

| Setting | Default | What it does |
|---|---|---|
| `out` | `ai-docs/` | The folder for the context cards (`ai-docs/cards/<module>.md`) |
| `agents_md` | `true` | Write `AGENTS.md` |
| `claude_md` | `true` | Make `CLAUDE.md` import `AGENTS.md`, so Claude Code reads the same guidance |
| `llms_txt` | `true` | Write `llms.txt` |
| `llms_full` | `true` | Write `llms-full.txt` |
| `cards.enabled` | `true` | Write context cards |
| `cards.model` | the `write` route's | A model just for cards, often a cheaper one: they are the biggest cost on large repositories |
| `cards.provider` | the `write` route's | The provider for `cards.model` |
| `cards.effort` | none | The effort for `cards.model` |
| `cards.per` | `module` | One card per module (the only value for now) |
| `cards.max_tokens` | `1500` | The longest card |
| `cards.max_module_files` | `12` | A folder with more code files than this gets one card per subfolder |

See [Docs for AI agents](ai-docs.md).

## delivery

| Setting | Default | What it does |
|---|---|---|
| `labels` | `documentation`, `docnevis` | Labels put on the docs pull requests |

## Files DocNevis keeps

| File | What it is | Where it lives |
|---|---|---|
| `.docnevis/recipes.yml` | Search rules written by AI and verified | code repository (commit it) |
| `.docnevis/cache/` | Saved AI answers, and the facts `read` saves to look at | local: DocNevis puts a `.gitignore` in it, so git ignores it without setup |
| `.docnevis/state.json` | The code commit the docs were last synced with | docs repository |
| `.docnevis/decisions.json` | Parts reviewed as "no change needed", with the reason | docs repository |
| `.docnevis/readings.json` | What the AI read from each version of the code and docs, so every machine reads the same | docs repository |
| `.docnevis/layout.json` | Pages `init` planned, until `generate --write` writes them | docs repository |

Each says which format it is in: an older one is upgraded when read, a newer one stops the run
with a message to update DocNevis, and a broken one (often a merge conflict) stops it with what
to do.

Settings earlier versions wrote that DocNevis never used (`code.repo`, `delivery.mode`,
`delivery.check_run`) are ignored; commands print a note to delete them.
