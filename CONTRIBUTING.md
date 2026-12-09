# Contributing to DocNevis

Thanks for helping. Bug reports, ideas, docs fixes and code are all welcome.

## Before you start

- **A bug or an idea:** open an issue first, using the templates. For a bug, the command you
  ran, what you expected and what happened are the most useful parts; `DOCNEVIS_DEBUG=1` shows
  the full traceback of an unexpected error. Remove secrets and private code before you paste.
- **A security problem:** do not open an issue. See [SECURITY.md](SECURITY.md).
- **A larger change:** say in an issue what you plan, so we can agree on the approach before
  you spend time on it.

Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md).

## Set up

You need [uv](https://docs.astral.sh/uv/) 0.13.4 or newer; it brings the Python DocNevis uses
(3.12 to 3.15).

```bash
git clone https://github.com/docnevis/docnevis
cd docnevis
uv sync
uv run docnevis --help
```

## Before you open a pull request

```bash
uv run pytest --cov     # tests, with line and branch coverage (CI needs 90% or more)
uv run ruff check src tests bench scripts && uv run ruff format --check src tests bench scripts
uv run mypy
```

- **Tests make no AI calls.** Providers are fakes that answer from the request, and delivery is
  tested with real git on temporary repositories. Add a test for every fix: one that fails
  without it.
- **Docs change with the code.** A new command option, setting or Action input must be in
  [docs/commands.md](docs/commands.md), [docs/configuration.md](docs/configuration.md) or
  [docs/github-action.md](docs/github-action.md): `tests/test_docs.py` fails otherwise.
  DocNevis also checks its own docs on every pull request, so its check shows what else your
  change made outdated.
- **Prompts are versioned.** When you change what a prompt asks, change its `PROMPT_VERSION`
  too, so cached answers to the old prompt are not reused.
- **Keep changes small and focused**, with a clear commit message that says what the change
  does (not how you found it).

## How the code is organized

[docs/how-it-works.md](docs/how-it-works.md) explains the design: facts read from the code,
mentions read from the docs, findings, fixes, and the checks that keep the AI honest.
[docs/development.md](docs/development.md) has the tests, the fuzz tests and the benchmarks.

## Writing docs

Plain, short sentences. Say what something does and what to do, with an example where it
helps. Use code formatting for names users type (`--fail-on`, `.docnevis.yml`).

## License

By contributing, you agree that your contributions are licensed under the
[Apache License 2.0](LICENSE), like the rest of the project.
