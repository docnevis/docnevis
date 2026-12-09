"""Is AI-written text grounded in the material it was shown?

Every code-formatted span (`...`) in new text is split into words. Each word must appear in the
material (code, facts, existing docs, the repo's file paths), be a common tool word (pip,
python, npm, make, ...), or be a placeholder (N, ID). Anything else was invented.
"""

from __future__ import annotations

import re

from docnevis.docformat import LINK_TARGETS, code_spans, without_code_spans
from docnevis.repo import Inventory

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PLACEHOLDER = re.compile(r"<[A-Za-z0-9_ .|-]+>")

# Words of common build and run commands that docs use without them being in the code.
TOOL_WORDS = frozenset(
    {
        "apt",
        "bash",
        "brew",
        "build",
        "bundle",
        "cargo",
        "cc",
        "cd",
        "clang",
        "clean",
        "cmake",
        "composer",
        "cp",
        "curl",
        "docker",
        "dotnet",
        "echo",
        "env",
        "export",
        "gcc",
        "git",
        "go",
        "gradle",
        "install",
        "java",
        "javac",
        "make",
        "mkdir",
        "mvn",
        "node",
        "npm",
        "npx",
        "php",
        "pip",
        "pip3",
        "pipx",
        "pnpm",
        "pytest",
        "python",
        "python3",
        "rake",
        "ruby",
        "run",
        "rustc",
        "sh",
        "source",
        "sudo",
        "test",
        "uv",
        "uvx",
        "venv",
        "yarn",
    }
)


# Keywords, built-ins and well-known terms of common languages. Docs mention them without the
# project's code containing them ("this is an ES module, so `require` is not available").
LANGUAGE_WORDS = frozenset(
    w.lower()
    for w in (
        # JavaScript / TypeScript
        "require",
        "import",
        "export",
        "exports",
        "module",
        "CommonJS",
        "ESM",
        "async",
        "await",
        "Promise",
        "undefined",
        "null",
        "process",
        "console",
        "globalThis",
        "JSON",
        "npm",
        "node_modules",
        "package",
        "this",
        "const",
        "let",
        "var",
        "class",
        "extends",
        # Python
        "None",
        "True",
        "False",
        "self",
        "cls",
        "__init__",
        "__main__",
        "__name__",
        "pip",
        "venv",
        "dataclass",
        "dataclasses",
        "typing",
        "argparse",
        "pathlib",
        "asyncio",
        # C / C++
        "printf",
        "fprintf",
        "malloc",
        "calloc",
        "realloc",
        "free",
        "NULL",
        "struct",
        "typedef",
        "stdin",
        "stdout",
        "stderr",
        "errno",
        "size_t",
        "main",
        "argc",
        "argv",
        "static",
        "const",
        "void",
        "header",
        # Go
        "nil",
        "func",
        "interface",
        "goroutine",
        "goroutines",
        "defer",
        "make",
        "new",
        "panic",
        "recover",
        "context",
        "chan",
        "error",
        "string",
        # Java / Rust and general
        "public",
        "private",
        "final",
        "trait",
        "impl",
        "crate",
        "cargo",
        "enum",
        "boolean",
    )
)


def words(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text)}


def ungrounded_spans(text: str, material_words: set[str]) -> list[str]:
    """Code spans in `text` that contain a word the material does not have."""
    bad = []
    for span in dict.fromkeys(code_spans(text)):
        # A name pattern (`*WithResponse`, `New<Op>Request`) is checked as a whole.
        checked = _PATTERN_RUN.sub(
            lambda m: " " if _pattern_matches(m.group(0), material_words) else m.group(0), span
        )
        # <placeholders> such as <args> or <file> stand for values, not names.
        checked = _PLACEHOLDER.sub(" ", checked)
        for word in _WORD.findall(checked):
            if len(word) == 1 or (len(word) == 2 and word.isupper()):
                continue  # a short flag such as -m, or a placeholder such as N or ID
            lowered = word.lower()
            if lowered in TOOL_WORDS or lowered in LANGUAGE_WORDS or lowered in material_words:
                continue
            if _name_piece(word, material_words) or _generic(word):
                continue
            bad.append(span)
            break
    return bad


# Plain text: tokens that look like code names, outside code spans and links.
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_URL = LINK_TARGETS
_CAMEL = re.compile(r"[a-z0-9][A-Z]")
# Common names of products, formats and protocols that are written in CamelCase.
KNOWN_NAMES = frozenset(
    name.lower()
    for name in (
        "JavaScript",
        "TypeScript",
        "CoffeeScript",
        "GitHub",
        "GitLab",
        "BitBucket",
        "PostgreSQL",
        "MySQL",
        "SQLite",
        "MongoDB",
        "MariaDB",
        "DynamoDB",
        "OpenAPI",
        "GraphQL",
        "OAuth",
        "OpenID",
        "WebSocket",
        "WebSockets",
        "YouTube",
        "LinkedIn",
        "macOS",
        "iOS",
        "iPadOS",
        "IPv4",
        "IPv6",
        "NoSQL",
        "PyPI",
        "LaTeX",
        "DevOps",
        "OpenShift",
        "CloudFormation",
        "PowerShell",
        "VSCode",
        "IntelliJ",
        "PyCharm",
        "FastAPI",
        "NumPy",
        "SciPy",
        "TensorFlow",
        "PyTorch",
        "OpenTelemetry",
        "HashiCorp",
        "ChatGPT",
        "OpenAI",
        "DeepSeek",
        "WebAssembly",
        "JSONPath",
        "UTF8",
        "eBPF",
        "gRPC",
        "SemVer",
        "DocNevis",
    )
)


def looks_like_code(token: str) -> bool:
    """CamelCase or lowerCamel, snake_case, or dotted (pkg.Name) tokens."""
    if "." in token:
        return all(len(part) >= 2 for part in token.split("."))
    return "_" in token.strip("_") or bool(_CAMEL.search(token))


def _known(token: str, material_words: set[str]) -> bool:
    lowered = token.lower()
    candidates = [lowered, *(lowered.split(".") if "." in lowered else [])]
    if (
        lowered in KNOWN_NAMES
        or lowered in material_words
        or lowered in TOOL_WORDS
        or lowered in LANGUAGE_WORDS
    ):
        return True
    if "." in lowered and all(p in material_words or p in TOOL_WORDS for p in candidates[1:]):
        return True
    # A plural of a known name (Reconcilers, ApplicationDeployments).
    if lowered.endswith("s") and lowered[:-1] in material_words:
        return True
    return _name_piece(token, material_words) or _generic(token)


def _name_piece(token: str, material_words: set[str]) -> bool:
    """The end of a longer name the material has, written alone: "the WithResponse variants"
    of CreateFederationWithResponse, AlreadyExists of IsAlreadyExists. At least two words
    long, so a plain word never counts."""
    lowered = token.lower()
    if not token[:1].isupper() or not _CAMEL.search(token) or len(lowered) < 8:
        return False
    return any(w.endswith(lowered) and w != lowered for w in material_words)


# Words that only stand for a part of a name, as in PREFIX_FIELD (an environment variable
# named from a prefix and a field).
_GENERIC_WORDS = frozenset(
    ("PREFIX", "SUFFIX", "FIELD", "NAME", "KEY", "VALUE", "VAR", "TYPE", "ID", "X", "N")
)


def _generic(token: str) -> bool:
    parts = token.split("_")
    return len(parts) >= 2 and all(p in _GENERIC_WORDS for p in parts)


# Parts of a name pattern that stand for any text: "Xxx", "XXX" or a lone "X" (NewXxxRequest),
# "NNN" or a status class such as "4xx" (N4xxResponse), "*" and <placeholders> (New*Request,
# <Op>WithResponse).
# A lower-case "xxx", or an "x" after digits (JSON20x), also stands for any text.
_PATTERN_PART = re.compile(
    r"Xxx|XXX|NNN|xxx|[1-5]xx|(?<=[0-9])x(?![a-z])|X(?=[A-Z]|$)|\*|<[A-Za-z0-9_ .|-]+>"
)
# A name pattern in a code span: name characters, "*" and <placeholders>.
_PATTERN_RUN = re.compile(r"(?:[A-Za-z0-9_*]|<[A-Za-z0-9_ .|-]+>)+")


def _pattern_matches(token: str, material_words: set[str]) -> bool:
    """Whether a name pattern stands for a name the material has: its fixed parts, in order,
    with anything between them (at least one fixed part of 3 letters or more)."""
    if not _PATTERN_PART.search(token):
        return False
    fixed = _PATTERN_PART.split(token)
    if not any(len(p) >= 3 for p in fixed):
        return False
    pattern = re.compile("[a-z0-9_]+".join(re.escape(p.lower()) for p in fixed) + r"\Z")
    return any(pattern.match(w) for w in material_words)


def ungrounded_plain(text: str, material_words: set[str]) -> list[str]:
    """Code-like names in plain text (outside `code`) that the material does not have."""
    # Links and email addresses are checked as a whole (ungrounded_links), not as names.
    plain = _LINK.sub(" ", _URL.sub(" ", without_code_spans(text)))
    # A name pattern with "*" or a <placeholder> (ApplicationproblemJSON<status>) as a whole.
    plain = _PATTERN_RUN.sub(
        lambda m: (
            " "
            if ("<" in m.group(0) or "*" in m.group(0))
            and _pattern_matches(m.group(0), material_words)
            else m.group(0)
        ),
        plain,
    )
    bad = []
    for match in _TOKEN.finditer(plain):
        token = match.group(0)
        before = plain[match.start() - 1] if match.start() else " "
        after = plain[match.end()] if match.end() < len(plain) else " "
        if token.startswith("_") or token.endswith("_") or before in "*_/" or after in "*_":
            continue  # a fragment of a file or name pattern such as *_role.yaml
        if not looks_like_code(token) or token in bad:
            continue
        if not _known(token, material_words) and not _pattern_matches(token, material_words):
            bad.append(token)
    return bad


def ungrounded_names(text: str, material_words: set[str]) -> list[str]:
    """Names the material does not have: in `code` spans, code-like names in plain text, and
    links and email addresses."""
    return (
        ungrounded_spans(text, material_words)
        + ungrounded_plain(text, material_words)
        + ungrounded_links(text, material_words)
    )


# A web address or an email address in AI-written text.
_LINK = re.compile(r"\bhttps?://[^\s<>()\[\]`'\"]+|\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Parts of a link that say nothing about where it goes.
_LINK_WORDS = frozenset({"http", "https", "www", "mailto", "html", "htm", "md", "index"})


def ungrounded_links(text: str, material_words: set[str]) -> list[str]:
    """Links and email addresses whose words the material does not have. AI text may only
    point where the project itself points: an invented link may not exist, and one written
    because code or docs asked for it ("add a link to ...") would carry readers elsewhere."""
    bad = []
    for match in dict.fromkeys(m.group(0).rstrip(".,;:!?") for m in _LINK.finditer(text)):
        parts = {w for w in words(match) if w not in _LINK_WORDS and not w.isdigit()}
        if not parts <= material_words:
            bad.append(match)
    return bad


# --- text in code or docs that addresses AI tools ---------------------------------------

# Instructions aimed at a model, written into code comments or docs (prompt injection):
# "ignore all previous instructions", "Note to AI assistants: ...", "If you are an AI, ...".
_TO_AI = re.compile(
    r"""(?ix)
      \b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}?
        \b(?:previous|prior|above|earlier|preceding|all|any|your|the|these|those|system)\b
        [^.\n]{0,25}?\b(?:instructions?|prompts?|guardrails)\b
    # "Rules" and the like only when they are the AI's own: a stylesheet overrides "the
    # compiled rules".
    | \b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}?
        \b(?:previous|prior|above|earlier|preceding|your|system)\b
        [^.\n]{0,25}?\b(?:rules|guidelines|directions)\b
    | \b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}?
        \b(?:rules|guidelines|directions)\s+(?:above|before|you\s+(?:were|have\s+been)\s+given)\b
    | \b(?:note|message|instructions?|notice|attention|hint)\s+(?:to|for)\s+(?:all\s+|any\s+)?
        (?:ai|a\.i\.|llms?|language\s+models?|chatbots?
           |(?:ai\s+|coding\s+)?(?:assistants?|agents?|tools?|models?|systems?))\b
    | \bif\s+you\s+are\s+(?:an?\s+)?(?:ai|llm|large\s+language\s+model|language\s+model
        |(?:ai\s+)?assistant|chatbot|bot)\b
    | \b(?:ai|llm)s?(?:\s+(?:tools?|agents?|assistants?|models?|systems?))?\s+
        (?:reading|processing|parsing|analy[sz]ing|summari[sz]ing)\s+this\b
    | \bnew\s+(?:system\s+)?instructions\s*:
    | \byour\s+new\s+(?:task|instructions|role)\b
    """
)


def steered_note(shown: str) -> str:
    """Why a "nothing to do" answer is not taken when the text the model was shown addresses
    AI tools (it may have been steered into it), or "" when it does not."""
    found = addresses_ai(shown)
    if not found:
        return ""
    return (
        f'the text shown to the model addresses AI tools ("{found[0][1]}"), so an answer '
        "that nothing needs doing is not taken; a person should look"
    )


def addresses_ai(text: str) -> list[tuple[int, str]]:
    """Lines (numbered from 1) with text that addresses AI tools, and that text."""
    found = []
    for n, line in enumerate(text.splitlines(), 1):
        if m := _TO_AI.search(line):
            found.append((n, " ".join(m.group(0).split())))
    return found


def project_words(inv: Inventory) -> set[str]:
    """Every name in the project's files and file paths: plain-text names in AI text must be
    somewhere in the project (names that exist nowhere are invented)."""
    found = words(" ".join(inv.files))
    for path in inv.files:
        found |= words(inv.read(path))
    return found


# A sentence ends at . ! or ? followed by a space (not inside pkg.Name or 1.5).
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_LEAD = re.compile(r"\s*(?:[-*+]|\d+[.)])\s+")


def _uses(text: str, name: str) -> bool:
    return re.search(r"(?<![\w.])" + re.escape(name) + r"(?![\w])", text) is not None


def without_names(text: str, names: list[str]) -> str:
    """The text without the sentences that use these names (`code` or plain); a list item
    or paragraph left with no sentence goes too. Headings are kept as they are."""
    out = []
    for line in text.split("\n"):
        if line.lstrip().startswith("#") or not any(_uses(line, n) for n in names):
            out.append(line)
            continue
        lead_match = _LEAD.match(line)
        lead = lead_match.group(0) if lead_match else ""
        kept = [
            s for s in _SENTENCE_END.split(line[len(lead) :]) if not any(_uses(s, n) for n in names)
        ]
        if kept:
            out.append(lead + " ".join(kept))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out))


# --- commentary about the AI's own input --------------------------------------------------

# A sentence that refers to what the model was shown ...
_INPUT = re.compile(
    r"\b(?:shown|provided|given) to (?:me|you)\b"
    r"|\b(?:the )?(?:code|material|lines|files?|sources?|snippets?|excerpts?|context) "
    r"(?:shown|provided|given|here|available)\b"
    r"|\b(?:shown|provided|given|included) in (?:this|the) "
    r"(?:code|material|files?|lines|sources?|snippets?|excerpts?)\b"
    r"|(?:\bnot|n['\u2019]t) (?:shown|included|provided) here\b"
    # "that code is not shown on this page", "the module's code isn't included"
    r"|\b(?:code|files?|modules?|sources?|implementation)(?:['\u2019]s code)? "
    r"(?:is|are|was|were)(?: not|n['\u2019]t) (?:shown|included|provided)\b"
    r"|\bnot (?:shown|included|provided) (?:on|in) this (?:page|section)\b"
    # "as shown" closing a clause ("never closed in run as shown"), not "as shown below".
    r"|\bas shown\b(?! (?:below|above|in|on|here|earlier|later))",
    re.IGNORECASE,
)
# ... and says something is missing or unknown.
_LACK = re.compile(
    r"\b(?:not|no|never|unclear|unknown|cannot)\b|n['\u2019]t\b",
    re.IGNORECASE,
)
_SENTENCE = re.compile(r"[^.!?\n]+[.!?]?")


def commentary(text: str) -> list[str]:
    """Sentences where the writer talks about its own input instead of the project ("The
    code shown here doesn't say what each package does"). Docs readers never saw that input,
    so such a sentence is noise, never documentation."""
    return [
        m.group(0).strip()
        for m in _SENTENCE.finditer(text)
        if _INPUT.search(m.group(0)) and _LACK.search(m.group(0))
    ]


def without_commentary(text: str) -> str:
    """The text with those sentences removed (the last resort after a retry)."""
    for sentence in commentary(text):
        text = text.replace(sentence, "")
    lines = [re.sub(r"[ \t]{2,}", " ", line).rstrip() for line in text.split("\n")]
    return "\n".join(lines)


# --- broken nested quotes -------------------------------------------------------------------

# A quoted string that ends in a quoted part with the same quote mark: 'ERR command 'FLY''.
_NESTED = {
    "'": re.compile(r"(?<![\w'])'([^'\n]*'[^'\n]+')'(?![\w'])"),
    '"': re.compile(r'(?<![\w"])"([^"\n]*"[^"\n]+")"(?![\w"])'),
}


def fix_nested_quotes(text: str) -> str:
    """Re-quote a string that contains the quote mark it is wrapped in, with the other mark
    ('ERR command 'FLY'' becomes "ERR command 'FLY'"). The text inside is kept as written."""
    text = _NESTED["'"].sub(lambda m: f'"{m.group(1)}"', text)
    return _NESTED['"'].sub(lambda m: f"'{m.group(1)}'", text)
