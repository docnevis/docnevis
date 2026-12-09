# AI providers

DocNevis works with Claude, with local models, and with any OpenAI-compatible server. Each task
is routed to a provider and model in `.docnevis.yml` (see [`llm`](configuration.md#llm)):

| Task | What it does | Default with Claude | Default with local models only |
|---|---|---|---|
| `read` | Reads code and docs, fills table values | `claude-haiku-5-5` (or `qwen3.5:4b` when Ollama runs) | `qwen3.5:4b` |
| `rules` | Writes recipes; also reads the code they must match and fills in item details | `claude-opus-5-5`, effort high | `qwen3.5:9b` |
| `write` | Text fixes, new sections and pages, docs for AI agents | `claude-opus-5-5`, effort medium | `qwen3.5:9b` |
| `cards` | Context cards (optional) | the `write` route | the `write` route |

<!-- docnevis:begin id=providers-llm-provider-type -->
| Provider type | What it is |
|---|---|
| `anthropic` | Claude through the API. Uses `ANTHROPIC_API_KEY` or an `ant auth login` profile |
| `ollama` | Local models through [Ollama](https://ollama.com), on your machine or your network |
| `openai-compatible` | Any OpenAI-style server: vLLM, LM Studio, llama.cpp, OpenRouter |
<!-- docnevis:end -->

## Which models

Measured on five repositories in [bench/README.md](../bench/README.md):

- **Reading:** Claude Haiku 5.5 reads as accurately as Sonnet, Opus and Fable (precision and
  recall about 0.97 with AI alone) at a seventeenth of Sonnet's cost. With recipes, reading
  is exact whichever model learned them.
- **Writing:** Opus 5.5 and Sonnet 5.5 fixed the same cases; Opus wrote fuller text, Sonnet was
  about 30% cheaper.
- **Local models** (qwen3.5 4b and 9b, on a 48-thread CPU server) are free and private but miss
  more when reading with AI alone (recall about 0.85); recipes close that gap for the kinds they
  cover. For writing, `qwen3.5:9b` fixed 4 of the cases Claude fixed 9 of, and smaller models
  almost none. Where the code may leave the machine, write with Claude. DocNevis's checks
  reject a small model's wrong edits, and what is left goes to a person.

On a CPU-only laptop a local model reads at about 27 input tokens per second, so a full first
reading of a small project takes 25 to 55 minutes; a server with many cores is about 15 times
faster. Claude reads the same in about a minute. A good mix: Claude for the first full run and
for writing, a local model for daily reading of small changes, or for everything when the code
must stay private.

## Speed: parallel requests and batches

Requests to one provider go out side by side: up to 4 at once for the Anthropic API, one at a
time for a model server (a local model answers one request at a time). A provider's `parallel`
setting changes that; raise it for a server that serves several requests, such as vLLM.
Answers are used in the order of the requests, so the results are the same as one by one. On a
Kubernetes operator (84 calls), a full reading took 4.6 minutes instead of about 10.

**Batch mode** (`--batch` on `run`, `check`, `read`, `ai-docs` and `estimate`, or
`llm.batch: true`) sends the steps that run side by side to the Anthropic Batch API: half price,
with results usually within an hour (at most 24 hours). It is meant for big runs from scratch,
such as a first full run or `--reread`. Single follow-up requests (a retry, a re-check) stay
immediate at the normal price. Batches a run sent are recorded in `.docnevis/cache/`, so a run
that stops while waiting (a CI time limit) picks them up next time instead of paying again.

## Safety in every call

- **Cache:** answers are stored in `.docnevis/cache/` as soon as they arrive, by a hash of
  everything that shapes them, so the same question is never paid for twice, also after a run
  that stopped halfway. The GitHub Action keeps the cache between runs, also when a run fails.
- **Temporary errors:** a call that is rate limited, finds the service overloaded, gets a server
  error or loses its connection is made again after growing waits (about 2, 4, 8 seconds, at
  most a minute each), or after the wait the server asks for, up to `llm.retries` times (5). A
  server that does not answer at all, or a request that timed out, is asked again once or
  twice. Each wait is printed; when the tries run out the run stops and says what happened.
- **Cost limit:** `llm.budget.max_usd_per_run` (default $2.00) and `max_tokens_per_run` stop a
  run before it crosses the limit (by at most the answers already on their way). A run that
  stops while reading reports no findings, since a partial reading would make items look
  removed; one that stops while writing keeps the fixes it made and checked. Either way the
  sync point stays, the exit code is 3, and running again continues from the saved answers.
- **Secrets:** before anything goes to a remote model, keys, tokens and passwords are replaced
  with `[REDACTED:...]`: API keys of common services (Anthropic, OpenAI, GitHub, GitLab, AWS,
  Google, Stripe, Slack, npm, PyPI, Hugging Face, SendGrid, Azure), private keys, JWTs, `Bearer`
  tokens, passwords in URLs, and values given to names such as `DB_PASSWORD`, `client_secret`
  or `api-key`. Model answers are cleaned the same way, also from local models, and so are
  values recipes copy from the code, so no secret reaches a table, a card, `readings.json` or a
  docs pull request.
- **Privacy:** `llm.privacy: local-only` refuses every provider outside this machine and the
  private network (`localhost`, private addresses, or a host name whose addresses are all
  private), and reaches those directly, never through a proxy set in the environment.
- **Unusable answers:** an answer cut off at its limit (a small model can repeat itself until it
  runs out) or not in the asked-for format is asked again once, then that one item is skipped
  and reported. Each kind of request has an answer limit that fits it, so a stuck model stops
  early.
- **A new model:** when the reading model changes, nothing is read again just for that: code
  and docs are read with the new model as they change, and the run says what reading
  everything again would cost (`docnevis run --reread` does it). The docs' wording does not
  change either way.

## Provider plugins

Other provider types come from plugins: Python modules that call
`docnevis.llm.plugins.register_provider` when imported. DocNevis imports the modules named in
the `DOCNEVIS_PLUGINS` environment variable (separated by commas or spaces) and those installed
packages declare under the `docnevis.providers` entry point group. A plugin says how to build
its provider and, optionally, which Claude models it serves (request size and prices), how it
is billed and how fast it is (for `estimate`), how many requests it takes at once, how
`doctor` checks it, and whether it may run in CI (a provider tied to one person's login may
not). An unknown type, or a plugin that cannot be imported, is an error that names it.
