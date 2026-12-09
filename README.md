# DocNevis

**Keep your docs in sync with your code, with AI that has to prove what it writes.**

DocNevis (doc + نویس, *nevis*, Persian for "writer") checks every pull request for docs the
change made outdated, and opens a pull request that fixes them. A person reviews and merges.

- **Finds drift on every pull request.** A new flag, a renamed command, a removed route: every
  place in the docs that no longer matches the code is reported on the pull request, on its line.
- **Fixes it.** Tables and lists are rebuilt from the code; sentences get small AI edits that
  link to the code they come from; new items get sections in the style of their neighbours.
- **Keeps your docs, and keeps the AI honest.** It edits the docs you already have (Markdown,
  reStructuredText, AsciiDoc, also in another repository), and every fact, name and link it
  writes must exist in the code.
- **Writes docs for AI agents too:** `AGENTS.md`, `llms.txt` and a context card per module,
  from the same facts.
- **Any language, any model.** No parsers to maintain per language. Claude, any
  OpenAI-compatible server, or free local models through Ollama for private code.

## Example

A small command-line tool, [ledger](https://github.com/docnevis/sample-python), gets a new
`categories` command. Its pull request changes the code but forgets the README, which lists
what the tool can do.

1. **On that pull request**, DocNevis comments with what is now out of date
   ([see it](https://github.com/docnevis/sample-python/pull/1)):

   > **README.md** (lines 9-17): This list names 13 `cli_command` items, but not
   > `categories` (new).

2. **After the merge**, it opens a docs pull request that adds the missing line, with a link to
   the code it comes from ([see it](https://github.com/docnevis/sample-python/pull/2)):

   ```diff
    - list the largest expenses (`top`)
   +- print totals by category for expenses, or for income (`categories`)
    - import transactions from CSV files and export them to CSV (`import`, `export`)
   ```

3. **A person reviews it and merges.** Nothing reaches your docs without that.

## Quick start

**1. Install** (one line; on Linux and Windows it needs nothing else, not even Python):

```bash
curl -LsSf https://docnevis.dev/install.sh | sh
```

On Windows (PowerShell): `irm https://docnevis.dev/install.ps1 | iex`. On macOS, or if you use
Python tools: `uv tool install docnevis` or `pipx install docnevis`.

**2. Give it an AI model:** a Claude API key, or [Ollama](https://ollama.com) running on your
machine for free local models.

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

**3. Try it in your repository:**

```bash
cd your-repo
docnevis init                 # proposes what to keep in sync, and asks before writing
docnevis check                # lists the docs that are out of date
docnevis run --mode write     # fixes them; see the changes with `git diff`
```

**4. Turn it on for every pull request.** `init` also added a GitHub workflow. Commit it with
the settings, and give the workflow your key:

```bash
git add .docnevis.yml .docnevis .github
git commit -m "Keep the docs in sync with DocNevis"
git push
gh secret set ANTHROPIC_API_KEY
```

Then, on GitHub, turn on **Settings > Actions > General > "Allow GitHub Actions to create and
approve pull requests"**. From now on every pull request is checked, and every merge gets a
docs pull request for you to review.

The full walkthrough is in [Getting started](docs/getting-started.md).

## Documentation

| Page | What it covers |
|---|---|
| [Getting started](docs/getting-started.md) | Install, set up, first check and fix, the GitHub workflow |
| [Use cases](docs/use-cases.md) | What DocNevis does in common situations |
| [Examples](docs/examples.md) | Eight sample projects, in six languages, kept in sync by DocNevis |
| [How it works](docs/how-it-works.md) | Facts, findings, recipes, run modes, and how it keeps AI honest |
| [Commands](docs/commands.md) | Every command |
| [Configuration](docs/configuration.md) | `.docnevis.yml`, generated sections, reST and AsciiDoc |
| [GitHub Action](docs/github-action.md) | The workflow, its inputs, docs pull requests, docs in another repository, costs |
| [Docs for AI agents](docs/ai-docs.md) | `AGENTS.md`, `CLAUDE.md`, `llms.txt`, context cards |
| [AI providers](docs/providers.md) | Claude and local models, cost limits, privacy, secrets |
| [Comparison](docs/comparison.md) | Against asking an AI assistant by hand, and similar tools |
| [Troubleshooting](docs/troubleshooting.md) and [FAQ](docs/faq.md) | Common problems and questions |
| [Development](docs/development.md) | Tests, benchmarks, releases, roadmap |

## Status

Early (version 0.x): everything above works and is tested on eight sample projects in C,
JavaScript, TypeScript, Python, Go and Rust, but settings may still change between minor
versions; [CHANGELOG.md](CHANGELOG.md) says what changed. Next: an MCP server, a GitHub App,
GitLab and Bitbucket.

## Contributing

Issues and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md), the
[code of conduct](CODE_OF_CONDUCT.md) and, for security problems, [SECURITY.md](SECURITY.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
