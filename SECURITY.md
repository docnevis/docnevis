# Security policy

## Reporting a vulnerability

Please do not report security problems in public issues or pull requests.

Write to **security@docnevis.dev**, or use GitHub's private vulnerability reporting (the
repository's **Security** tab, **Report a vulnerability**). Include what you found, how to
reproduce it, and what an attacker could do with it. We answer within a few days, keep you
informed while we fix it, and credit you in the release notes unless you prefer not to be
named.

## Supported versions

DocNevis is young: fixes go into the latest release only. Please update before reporting.

## What counts

DocNevis reads your code and docs, sends them to the AI provider you configure, and can open
pull requests with the token you give it. These are especially worth reporting:

- **Secrets reaching an AI provider, a docs pull request or `.docnevis/readings.json`**:
  DocNevis replaces keys, tokens and passwords before anything leaves your machine and in
  everything it writes (see [AI providers](docs/providers.md#safety-in-every-call)).
- **Code or docs leaving the machine under `llm.privacy: local-only`.**
- **Text in a repository that makes DocNevis act on it**: instructions hidden in code or docs
  that change what DocNevis writes, links or does (prompt injection).
- **The GitHub Action** doing more than its inputs and permissions say, or exposing a token.
- **Templates** (generated sections) escaping Jinja's sandbox.

Problems in an AI provider itself (its service, its API) belong to that provider.
