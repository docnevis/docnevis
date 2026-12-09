# FAQ

**Does DocNevis rewrite my docs?**
No. It makes the smallest edit that fixes what is wrong (a row, a list item, a name in a
sentence), in the doc's own style, and only in a pull request that a person reviews. Only the
sections you mark as generated are rebuilt whole, and those from the code without AI.

**Which languages does it support?**
Any. There are no parsers per language: AI reads the code, every fact is checked against the
file, and the AI writes search rules for the patterns it finds. It is tested on C, JavaScript,
TypeScript, Python, Go and Rust projects, a monorepo, and a Kubernetes operator.

**Which doc formats?**
Markdown, reStructuredText and AsciiDoc, including their tables and lists. Other text files
can count as docs (`docs.extensions`, `docs.include`).

**Does my code leave my machine?**
Only if you use a remote model. With local models (Ollama, or any OpenAI-compatible server on
your network) and `llm.privacy: local-only`, every request stays on your machine or network.
With a remote model, secrets (keys, tokens, passwords) are replaced before anything is sent.

**What does it cost?**
With Claude, a pull request check on the sample projects costs $0.01 to $0.10. Unchanged code
and docs cost nothing, because what the AI read is stored, and kinds with recipes are read
without AI. The first full run reads everything once: `docnevis estimate` shows what it costs,
and `--batch` halves it. Local models are free. See [GitHub Action](github-action.md#costs).

**What if the AI gets something wrong?**
Most mistakes never reach you: facts need a quote that is in the file, names and links must
exist, and edits are re-read and undone if they bring in a wrong name. What is left is in a
pull request with the reason and the code source of every change. A wrong stored answer is
asked again with `--refresh`.

**Can I edit DocNevis's pull request?**
Yes. Its next update is built on top of your commits; where you both changed the same lines,
your version wins.

**Can I edit text inside a generated section?**
A description you rewrite is kept until that item's code changes. A value that comes from the
code (a name, a default) is put back, since keeping it would make the docs wrong; write such
text outside the section.

**Do I need GitHub?**
No for the command line: `check`, `run --mode write` and the rest work in any git repository,
or none. Yes for the Action and the docs pull requests; GitLab and Bitbucket are planned.

**Does my project need Python?**
No. The Action installs DocNevis by itself, and the single program from the install script has
Python inside. Only `uv tool install` and `pipx install` use a Python on your machine (`uv`
brings one).

**Can the docs live in another repository?**
Yes, with a README next to the code checked too. See
[Docs in a separate repository](github-action.md#docs-in-a-separate-repository).

**Does it work in a monorepo?**
Yes. Items can be per package (`scope: package`), so each package's `build` script is its own
item.

**Is there anything it cannot read?**
A name the code only builds while it runs. An environment variable read through a library
that makes its name from a prefix and a field (Go's envconfig turns `HostAgentAddr` with the
prefix `camara` into `CAMARA_HOST_AGENT_ADDR`) is in no file as written, so it cannot be
proved, and DocNevis leaves it out rather than guess. Names written in parts that are each in
the code are read: a route `POST /{id}/zones` registered as `"/:id/zones"`, a nested Helm value
`federation.image.tag`, a label built from a prefix constant and a key. Items the docs leave
out on purpose can be marked so they are not reported (`keep_out_of_docs` in
[Configuration](configuration.md)).

**Does it read docstrings and code comments as docs?**
Not yet; it is on the list of later ideas.

**Is it open source?**
Yes, Apache-2.0.
