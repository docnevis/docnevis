# Troubleshooting

Every error DocNevis reports says what to do next. This page collects the common ones. An error
it did not expect is shown as one line that says it is a bug; set `DOCNEVIS_DEBUG=1` to see the
full traceback, and please report it.

Start with `docnevis doctor path/to/repo --ping`: it checks the config, every AI provider and
the GitHub setup in one go.

## Install

**`docnevis: command not found` after the install script.** The script says where it put the
program (`~/.local/bin` by default) and whether that folder is on your PATH; add it (for
example `export PATH="$HOME/.local/bin:$PATH"` in `~/.profile`) or open a new terminal. On
Windows the script adds its folder to your PATH; open a new terminal.

**macOS: "cannot be opened because the developer cannot be verified".** The program is not
signed with a paid Apple certificate, and macOS checks programs downloaded with a browser. Use
the install script (which downloads with `curl`, so macOS does not ask), or allow it once:
`xattr -d com.apple.quarantine docnevis`, or in System Settings, Privacy & Security, "Open
Anyway".

**Windows: "Windows protected your PC".** The same for Windows: click "More info", then "Run
anyway", or use the install script.

**"the ready-made program needs glibc"** (Alpine and other musl systems), or no program for
your processor: install with `uv tool install docnevis` or `pipx install docnevis`.

## Setup

**"no AI available"** (from `init`). Set `ANTHROPIC_API_KEY` (or run `ant auth login`) for
Claude, or start Ollama (`ollama serve`) for local models, and run `init` again. `--no-ai`
writes a starting config without AI.

**"Set ANTHROPIC_API_KEY or run `ant auth login`"**, or "invalid credentials". The key is
missing or wrong. In GitHub Actions, check that the secret exists and that the step's `env`
passes it: `ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}`.

**A model server cannot be reached, or lacks a model.** Start Ollama (`ollama serve`), check
`base_url` in `.docnevis.yml`, and pull the model the route names (`ollama pull qwen3.5:4b`).

**".docnevis.yml is not valid"**. The message lists each problem as `where: what`. "not a known
setting (a typo?)" means a misspelled key; every setting is in
[Configuration](configuration.md). "invalid YAML" names the line: indentation and quotes are
the usual cause.

**"... which DocNevis no longer uses; delete those lines"**. An older config has `code.repo`,
`delivery.mode` or `delivery.check_run`. They are ignored; delete them.

## Checks and findings

**A finding is wrong.** DocNevis can be wrong too. Options, from lightest to strongest:

- A list that leaves items out on purpose: the AI fix usually answers "no change needed" and
  the docs pull request records that decision; merging it makes the finding "Accepted as is"
  until someone edits that text.
- A wrong value or description that DocNevis keeps (it keeps AI answers so runs stay the
  same): `docnevis run --mode write --refresh <item>` asks again for that one item. `--refresh`
  also takes a code file, a doc, a module or `AGENTS.md`.
- A name read as an item that is not one, or an item missed: make the kind's `describe` in
  `.docnevis.yml` say what counts (and what to leave out), then
  `docnevis recipes learn --type <kind>`.
- A doc that should not be checked for a kind: take the kind out of its mapping's `facts`.

**"Config out of date"**. A kind's `look_in` matches no file any more (a folder was renamed).
The finding suggests the new path; fix `look_in` and re-learn its recipe.

**"Not documented anywhere" for items a page does document.** The page may not be mapped to
that kind (a full check notes docs that name items of kinds they are not mapped to, with the
line to add). For a reference built from the code when the docs are built, map the page to
the kinds it lists.

**A recipe conflict on a pull request** ("only the AI found X"). A changed file no longer reads
the way its recipe expects. Run the command the report gives (`docnevis recipes learn --type
<kind>`) and commit the new `.docnevis/recipes.yml`.

**"... was written by a newer DocNevis"**. A file in `.docnevis/` comes from a newer version: update
DocNevis, and the version the workflow uses. DocNevis never overwrites it.

**".docnevis/readings.json is broken: it has merge conflict markers"**. Two docs pull requests
changed it. Keep one side (either is fine; the next run brings it up to date), or delete the
file: everything is then read again once, and paid for.

## Costs and limits

**The run stopped at its cost limit** (exit code 3). The run reached `llm.budget.max_usd_per_run`
(default $2.00). What it did is kept and the sync point was not moved; run it again (or raise
the limit) to continue from the saved answers. `docnevis estimate` shows the cost before a run.

**Rate limits and overloaded servers.** DocNevis waits and tries again (`llm.retries`, default
5), printing each wait. If it still fails, the run stops with what happened; the answers so far
are cached, so running again pays only for the rest.

**After changing the reading model**, DocNevis says so and keeps the earlier readings until
their files change. `docnevis run --reread` reads everything with the new model on purpose;
`docnevis estimate --reread` shows what that costs.

## GitHub Action

**The check fails on its base commit, or reads everything on every push.** The checkout has no
history: add `fetch-depth: 0` to `actions/checkout`.

**No docs pull request is opened.** Turn on "Allow GitHub Actions to create and approve pull
requests" (Settings, Actions, General), and give the workflow `contents: write` and
`pull-requests: write`. With a separate docs repository, `docs-token` must be a token that can
push and open pull requests there; the workflow's own token cannot.

**"DocNevis did not check this pull request: it has no access to the repository's secrets"**.
A pull request from Dependabot or a fork: GitHub gives it no secrets, so there is no API key.
The check passes and the run after the merge checks the docs. For Dependabot's pull requests,
`gh secret set ANTHROPIC_API_KEY --app dependabot` gives Dependabot a copy of the key.

**DocNevis's own pull request shows its check as waiting.** GitHub does not start workflows for
pull requests opened with the workflow's token. It needs no DocNevis check; approve the run if
your branch rules require one.

**The docs pull request was closed and does not come back.** DocNevis does not open the same
proposal again; it opens a new one when the code changes.

**"`git push` failed"** or **"`gh ...` failed"** while delivering. The message says whether the
token lacks a permission, the Actions setting is off, or the docs repository is missing.
`docnevis doctor` checks all three.
