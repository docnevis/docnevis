# Getting started

This takes about five minutes on a small repository. You end with your docs checked, fixed
on your machine, and a GitHub workflow that keeps them in sync from then on.

## 1. Install

**One program, nothing else to install.** Each release has DocNevis as a single program for
Linux (x86_64 and Arm) and Windows, with Python and everything it uses inside:

```bash
# Linux
curl -LsSf https://docnevis.dev/install.sh | sh
```

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://docnevis.dev/install.ps1 | iex"
```

The script picks the program for your system, checks it against the release's published
checksums, and puts it in `~/.local/bin` (Windows: `%LOCALAPPDATA%\Programs\docnevis`, added to
your PATH). `DOCNEVIS_VERSION=0.1.9` installs a given release, `DOCNEVIS_INSTALL_DIR` another
folder, and `DOCNEVIS_DOWNLOAD_URL` downloads from a mirror (a folder with a release's files)
instead of GitHub. Run the line again to update.

The program is 36 to 53 MB; its first run unpacks it (a few seconds, 120 to 180 MB in your user
data folder). To uninstall, run `docnevis self remove` and `docnevis self cache dist --remove`,
then delete the program. You can also download the program from the
[releases page](https://github.com/docnevis/docnevis/releases) yourself: `docnevis.dev/install.sh`
and `install.ps1` are short addresses of the scripts attached to the newest release.

**On macOS**, and anywhere else, install it with Python tools (the same line also works on a Mac:
it uses uv or pipx when you have one). DocNevis needs Python 3.12 to 3.15. Install it as a
command with
[uv](https://docs.astral.sh/uv/) (0.13.4 or newer, which brings Python too) or
[pipx](https://pipx.pypa.io):

```bash
uv tool install docnevis      # or: pipx install docnevis
docnevis --help
```

Either way, DocNevis uses `git` (and `gh` for docs pull requests made from your machine).

To run it from a checkout instead (to try unreleased changes, or to work on DocNevis), see
[CONTRIBUTING.md](../CONTRIBUTING.md#set-up) and put `uv run` before each command.

## 2. Choose an AI

- **Claude (recommended):** set an API key from the [Claude Console](https://console.anthropic.com).

  ```bash
  export ANTHROPIC_API_KEY=sk-ant-...       # Windows PowerShell: $env:ANTHROPIC_API_KEY = "sk-ant-..."
  ```

- **Local models (free, private):** run [Ollama](https://ollama.com) and pull the models.
  DocNevis reads with `qwen3.5:4b` and writes with Claude when it has a key, or with
  `qwen3.5:9b` when it does not.

  ```bash
  ollama pull qwen3.5:4b
  ollama pull qwen3.5:9b
  ```

With a Claude key set, `init` uses Claude for everything, also when Ollama runs: a GitHub
runner can reach it, and a laptop without a GPU is slow for local models. To read locally and
write with Claude, run `docnevis init --local`. Without a Claude key, `init` uses Ollama when it
runs.
[AI providers](providers.md) compares the models.

## 3. Set it up

```bash
docnevis init path/to/repo
```

`init` looks at the code and the docs and proposes:

- the **kinds of items** worth keeping in sync (commands, flags, routes, settings, ...),
  with where to find them in the code;
- which **docs** talk about each kind;
- which **tables and lists** in those docs name every item of a kind, so DocNevis can rebuild
  them from the code;
- **pages** for kinds no doc covers yet.

It shows each group as a numbered list and asks which to leave out, then asks once more
before it writes anything. It writes `.docnevis.yml` (with the reason for each choice as a
comment), marks the tables and lists, and adds `.github/workflows/docs.yml` and, when the
repository has none, `.github/dependabot.yml` (so new DocNevis releases come as pull requests).

Then let the AI write recipes, search patterns that find the same items in the code without
AI. From then on the code is read exactly and for free:

```bash
docnevis recipes learn path/to/repo
```

Docs in another repository? Pass its checkout and its address:

```bash
docnevis init path/to/code --docs path/to/docs --docs-repo github.com/my-org/my-docs
```

## 4. Check before you spend

```bash
docnevis estimate path/to/repo    # AI calls, cost and time of a full run
docnevis doctor path/to/repo --ping    # every AI reachable, and the GitHub setup
```

## 5. Check the docs

```bash
docnevis check path/to/repo
```

The report lists what is out of date, grouped by who fixes it: rebuilt from the code with no
AI needed, fixed by AI for you to review, or needs a person.

## 6. Fix them

```bash
docnevis run path/to/repo --mode write
git -C path/to/repo diff
```

This rebuilds the marked tables and lists from the code, fixes outdated sentences with small
AI edits (each checked against the code), and records what it decided to leave as it is.
Review the diff like any change.

Kinds that no doc covers yet get pages with `docnevis generate path/to/repo --write`.

## 7. Turn on the GitHub workflow

Commit what DocNevis wrote (the saved AI answers in `.docnevis/cache/` stay out of git by
themselves), and give the workflow its key:

```bash
cd path/to/repo
git add .docnevis.yml .docnevis/ .github/   # and the fixed docs
git commit -m "Add DocNevis"
gh secret set ANTHROPIC_API_KEY
```

In the repository's settings (Actions, General), turn on "Allow GitHub Actions to create and
approve pull requests". `docnevis doctor path/to/repo` checks all of this.

From then on:

- every **pull request** is checked: the comment and line annotations show the docs it makes
  outdated, and the check fails until they are right;
- every **push to the main branch** opens or updates one docs pull request with the fixes,
  for a person to review and merge.

## Next

- [Use cases](use-cases.md) and [examples](examples.md): what DocNevis does in common situations.
- [How it works](how-it-works.md): facts, recipes, and how it keeps AI honest.
- [Commands](commands.md) and [configuration](configuration.md).
- [GitHub Action](github-action.md): inputs, permissions, docs in another repository.
- [Troubleshooting](troubleshooting.md) when something does not work.
