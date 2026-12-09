# How DocNevis compares

## With asking an AI assistant yourself

You can ask an AI coding assistant to "update the docs for this change". It often does well.
What DocNevis adds:

| | AI assistant, asked by hand | DocNevis |
|---|---|---|
| **When** | When someone remembers to ask | On every pull request, automatically |
| **Finding every place** | What it happens to look at | Every mapped doc, every list, table and sentence that names the items, also in docs not mapped to them |
| **Facts** | What it believes the code says | Read from the code with an exact quote that is checked against the file |
| **Invented names and links** | Possible | Rejected: every name, path and link it writes must exist in the project |
| **Edits** | Often rewrites whole paragraphs | The smallest edit, in the author's style, with a link to the code it comes from |
| **Same answer twice** | Not guaranteed | Stored readings and recipes give identical results on every machine |
| **Review** | Whatever the person checks | A pull request with every change explained, and decisions to leave text as it is recorded |
| **Cost** | Reads the code again each time | Unchanged code and docs cost nothing; known patterns are read without AI |

## With similar tools

From the tools' public descriptions in late 2026; check them yourself, they change quickly.

| Tool | Keeps your existing docs | Checks every change | Docs in another repository | Local models | Docs for AI agents |
|---|---|---|---|---|---|
| **DocNevis** | Yes, any Markdown, reST or AsciiDoc | Yes, on pull requests and pushes | Yes | Yes | Yes |
| Swimm | Its own docs format | Yes (outdated snippets) | Partly | No | Limited |
| Mintlify Autopilot | Mintlify-hosted docs | Yes | Yes | No | `llms.txt` |
| DeepDocs | Yes (Markdown, OpenAPI) | Yes | Unclear | No | No |
| Google Code Wiki, DeepWiki | No, writes its own wiki | Regenerates | n/a | No | A chat agent |
| deepwiki-open, repowise | No, writes its own wiki | On demand or per change | No | Yes or partly | Chat or MCP |
| OpenWiki | No, its own folder | On a schedule | No | Through OpenAI-compatible servers | Edits `AGENTS.md` |

What DocNevis does that none of them combines:

1. **It maintains the docs you already have**, also in another repository, instead of writing
   its own wiki.
2. **Every fact is proven** by a quote from the code, and every name it writes must exist.
   There are no parsers per language to maintain: the AI writes its own search rules, kept
   only when they reproduce its verified reading exactly.
3. **Any model**, offline included, so private code can stay private.
4. **One source for people and agents**: the human docs and the docs for AI agents come from
   the same facts.
5. **Open source**, with a CI check and a docs pull request that a person reviews.

## Why it works this way

- **People stay in charge.** DocNevis proposes changes in a pull request; a person reviews and
  merges. It never pushes to a protected branch.
- **Every file counts.** Nothing is skipped to save cost or time; big repositories are read in
  parts, and `docnevis estimate` shows the cost and time up front.
- **Small, explained changes.** A reviewer should be able to check every change in seconds:
  what changed, why, and where in the code it comes from.
