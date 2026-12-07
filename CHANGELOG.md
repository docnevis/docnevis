# Changelog

What changed in each release of DocNevis. Versions follow the rules in
[docs/development.md](docs/development.md#versions-and-releases).

## Unreleased

- With the docs in their own repository, `init` also maps the docs kept next to the code (its
  README, a docs folder) as `in: code`; before, it never looked at them.
- `init` makes something docs name on their own (a resource's controller) a kind of its own,
  not a field of another kind, so its lists and trees can be generated and checked.
- Names the code builds from parts are read as users write them: a route `POST /{id}/zones`
  registered as `router.POST(baseURL+"/:id/zones")`, a nested Helm value
  `federation.image.tag`, a label `example.com/id` joined from a prefix constant. Their proof
  was refused before, so the AI fell back to code identifiers (`CreateFederation`, `idLabel`)
  and kept only the first key of each YAML section. Recipes write route parameters as `{id}`
  (`{path|braces}`), and a doc's `{fcid}` is the route's `{federationContextId}`.
- A key left commented out in a values file (`# nodePort: 30081`, an optional value) is not
  "not in the code" when docs `--set` it.
- `recipes learn` keeps the recipes it accepted when it reaches the cost limit, lists the
  rest as not done and exits with code `3`; before, it saved nothing.
- `recipes learn` shows a big file (generated code) as excerpts around the expected items,
  and a retry says where any extra match is: each try cost the whole file before.
- An AI fix for a name the code no longer has (a resource a test guide still uses) no longer
  deletes the commands, steps, list entries or rows that use it: it writes the item that
  took its place, or leaves it for a person. Before, it shortened manual test procedures.
  (A name a pull request removed may still be dropped from lists.)
- Old names in one command or table (each `--set` line of a `helm install`) are fixed in one
  edit; fixed one by one, the edits overlapped and only the first was kept.
- An AI answer that a person must decide is remembered with its reason: reports list the
  finding under "Needs a person" (it still fails the check), not as "Fixed by AI", and the AI
  is not asked again until the text changes.
- A fix that writes `manager.image.tag` for `image.tag`, or `manager.image.pullPolicy` for
  `imagePullPolicy`, is no longer taken as still naming the old value.
- Reports suggest `docnevis generate --write` only for kinds no doc is mapped to.
- A padded table rebuilt as compact rows also gets a compact separator row (`| --- |`), with
  its alignment, instead of keeping the padded one under a compact header.

## 0.1.3

- The single program's help says `Usage: docnevis ...` (it said `Usage: -c ...`, as the
  program starts Python with `-c`).
- With the docs in their own repository, the docs repository's pull request no longer
  claims the docs for AI agents it does not hold: it points to the code repository's pull
  request, where they are.

## 0.1.2

The first release. (0.1.0 and 0.1.1, published earlier the same day, were withdrawn before
they were announced: DocNevis checking its own docs, and its first Dependabot pull request,
found the bugs below, fixed here.)

Fixed against 0.1.0 and 0.1.1:

- A pull request from Dependabot or a fork, which GitHub gives no repository secrets, no
  longer fails the DocNevis check for lack of an API key: the check says so and passes, and
  the run after the merge checks the docs. No credentials at all is exit code `4`.

- Two "not in the code" answers about one sentence no longer contradict each other: when the
  AI keeps one name and would delete another from the same lines, the deletion is dropped and
  both are left for a person.
- A docs pull request no longer lists a "no change needed" answer that a fix of the same run
  made void, as reviewed and as an old decision removed at once.
- An item of another kind a doc is checked for (an install script's variable on a page also
  checked for the program's variables) is not reported as missing from the code.
- DocNevis's own files (`.docnevis/layout.json`, `.docnevis/cache/...`) named in docs count as
  existing, whether or not the repository has them yet.
- A negated flag written after its command (`init --no-local`) is that command's flag
  (`--local`), not an unknown option an AI fix would replace.

What 0.1.2 does:

- **Checks:** `docnevis check` finds docs a change made outdated (lists and tables that leave
  out items, names the code no longer has, changed values, items no doc mentions, missing
  sections, moved paths, stale docs for AI agents), for a whole repository or only what a
  change caused.
- **Fixes:** `docnevis run --mode write|pr` rebuilds generated sections from the code, makes
  small AI edits to sentences (with their sources), writes sections for new items in the style
  of their neighbours, and opens one docs pull request. `docnevis generate` writes pages for
  kinds of items no doc covers.
- **Keeps the AI honest:** every fact carries a quote of the code that is checked; every name,
  path and link the AI writes must exist in the project; recipes (search rules the AI writes
  and DocNevis tests) read known patterns exactly and for free; stored readings make runs
  repeatable.
- **Docs for AI agents:** `AGENTS.md`, `CLAUDE.md`, `llms.txt`, `llms-full.txt` and a context
  card per module (`docnevis ai-docs`).
- **Setup:** `docnevis init` proposes the config, marks the tables and lists it can keep up to
  date, plans missing pages and adds the GitHub workflow; `docnevis estimate` and
  `docnevis doctor` before the first run.
- **GitHub Action:** checks every pull request (summary, comment, annotations on the doc
  lines) and opens a docs pull request after each merge; docs may live in another repository.
- **Install:** one line installs a single program for Linux, macOS or Windows that needs
  nothing else (no Python); or `uv tool install docnevis`, `pipx install docnevis`.
- **Formats and models:** Markdown, reStructuredText and AsciiDoc; Claude through the API (with
  the Batch API for big runs) or local models through Ollama and OpenAI-compatible servers,
  with a `local-only` privacy mode; provider plugins.
