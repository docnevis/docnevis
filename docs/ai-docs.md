# Docs for AI agents

Coding agents (Claude Code, Codex, Cursor and others) work better when the repository tells
them how it is built and where things are. `docnevis ai-docs --write` writes those files in the
code repository, where agents work, from the same facts and docs as the human docs, so the two
never disagree.

| File | What it is |
|---|---|
| `AGENTS.md` | What agents read first: an overview, build and test commands, the project layout, what the code defines, where the docs are |
| `CLAUDE.md` | Imports `AGENTS.md` (`@AGENTS.md`), so Claude Code reads the same guidance |
| `llms.txt` | An index of the docs with a short description each ([llmstxt.org](https://llmstxt.org)), built without AI |
| `llms-full.txt` | The full text of all docs in one file, built without AI |
| `ai-docs/cards/<module>.md` | A context card per module: purpose, key files, public surface, how it works, what to watch out for |

Once a repository has them, `docnevis check` reports them when they no longer match the code,
`docnevis run --mode write` (and every docs pull request) refreshes them with the human docs,
and `docnevis ai-docs --check` fails when they are out of date, without AI or cost.
Repositories without them never get them uninvited.

## AGENTS.md and CLAUDE.md

DocNevis writes only its own sections of `AGENTS.md` and `CLAUDE.md` and keeps everything else
people wrote there. The layout, the facts and the docs sections are built without AI. The
overview and the commands are written by AI from the key files (README, build and task files,
package files, CI workflows): a command is kept only if the project's own files show it. They
are rewritten only when those files or the facts change, so runs do not reword them.

## Context cards

A module is a folder; a folder with more than `ai_docs.cards.max_module_files` code files (12)
gets a card per subfolder. Each card is written from every file of its module (a big module in
parts), and every code name, path and link in it must exist in the project. When a name still
cannot be found after one retry, only the sentences that use it are left out (and reported).

A card stores a fingerprint of its module, so only cards whose code changed are rewritten. A
card of a module that is gone is deleted; a renamed folder's card is updated from the old one.

## Updates keep their wording

An update of a card or of the overview asks the AI for edits to the current text (the old
words copied exactly, and the new ones), not for a new text, so everything still right stays
word for word. The edits pass the same checks as a full text; only when they fail twice is the
text written whole. A card must name new items of a kind it already lists, and an edit must not
take out a name the code still has (unless the change removed or renamed it). Names an edit
adds must come from the module's code or the key files. A string that contains the quote mark
it is wrapped in (`'ERR command 'FLY''`) is re-quoted, so quotes from the code stay readable.

## Cost

Cards are the biggest cost on large repositories (on a Kubernetes operator, 35 cards cost
about $1.57 with Claude Haiku), so they can use their own, cheaper model; by default they use
the `write` route:

```yaml
ai_docs:
  cards:
    model: claude-haiku-5-5    # provider: the write route's, unless set
```

## Do they help?

In [bench/README.md](../bench/README.md), a coding agent (Claude Code with Sonnet) did 15 tasks
in five repositories with and without these files. It did every task either way, but answered
questions about the code with about a fifth fewer turns when they were there; for writing
features the turns were about the same.
