"""Secret redaction on real-looking keys, in the files they usually sit in, on every path a
secret could leave the machine or reach a docs PR."""

from __future__ import annotations

import hashlib
import string
from pathlib import Path

import pytest

from docnevis.config import default_llm
from docnevis.llm.base import Request, Response
from docnevis.llm.redact import redact, redact_request
from docnevis.llm.router import Router
from docnevis.read.evidence import check
from docnevis.read.recipes import Recipe, apply_recipe
from tests.conftest import FakeProvider, factory_for


def fake(seed: str, length: int, alphabet: str = string.ascii_letters + string.digits) -> str:
    """A key-shaped string, the same on every run (never a real key)."""
    out, block = "", seed.encode()
    while len(out) < length:
        block = hashlib.sha256(block).digest()
        out += "".join(alphabet[b % len(alphabet)] for b in block)
    return out[:length]


UPPER = string.ascii_uppercase + string.digits
B64 = string.ascii_letters + string.digits + "+/"

# (where it sits, the text, the secret that must not survive)
SECRETS = [
    (".env", f"ANTHROPIC_API_KEY=sk-ant-api03-{fake('a', 93)}\n", f"sk-ant-api03-{fake('a', 93)}"),
    (".env", f"OPENAI_API_KEY=sk-proj-{fake('o', 48)}\n", f"sk-proj-{fake('o', 48)}"),
    (".env", f"DB_PASSWORD={fake('p', 20)}\n", fake("p", 20)),
    ("shell", f"export GITHUB_TOKEN=ghp_{fake('g', 36)}\n", f"ghp_{fake('g', 36)}"),
    ("shell", f"git clone https://x:github_pat_{fake('f', 82)}@github.com/o/r", fake("f", 82)),
    (
        "~/.aws/credentials",
        f"[default]\naws_access_key_id = AKIA{fake('k', 16, UPPER)}\n"
        f"aws_secret_access_key = {fake('s', 40, B64)}\n",
        fake("s", 40, B64),
    ),
    ("~/.aws/credentials", f"aws_access_key_id = AKIA{fake('k', 16, UPPER)}\n", "AKIA"),
    ("config.py", f'STRIPE_KEY = "sk_live_{fake("st", 24)}"\n', f"sk_live_{fake('st', 24)}"),
    ("settings.py", f'SECRET_KEY = "{fake("dj", 50)}"\n', fake("dj", 50)),
    ("main.go", f'const slackToken = "xoxb-{fake("sl", 40)}"\n', fake("sl", 40)),
    (
        "notify.py",
        f'URL = "https://hooks.slack.com/services/T{fake("t", 8, UPPER)}/B{fake("b", 8, UPPER)}'
        f'/{fake("w", 24)}"\n',
        fake("w", 24),
    ),
    ("app.js", f"const key = 'AIza{fake('gk', 35)}';\n", f"AIza{fake('gk', 35)}"),
    ("client.json", f'{{"client_secret": "GOCSPX-{fake("gc", 28)}"}}\n', fake("gc", 28)),
    (".npmrc", f"//registry.npmjs.org/:_authToken=npm_{fake('n', 36)}\n", fake("n", 36)),
    (".pypirc", f"password = pypi-AgEIcHlwaS5vcmc{fake('py', 60)}\n", fake("py", 60)),
    ("hf.py", f'login(token="hf_{fake("h", 34)}")\n', fake("h", 34)),
    ("mail.py", f'SG_KEY = "SG.{fake("sg1", 22)}.{fake("sg2", 43)}"\n', fake("sg2", 43)),
    (
        "auth_test.go",
        f'jwt := "eyJ{fake("j1", 30)}.eyJ{fake("j2", 40)}.{fake("j3", 43)}"\n',
        fake("j2", 40),
    ),
    (
        "service-account.json",
        '{"private_key": "-----BEGIN PRIVATE KEY-----\\n'
        + fake("pk", 64, B64)
        + '\\n-----END PRIVATE KEY-----\\n"}\n',
        fake("pk", 64, B64),
    ),
    (
        "appsettings.json",
        '"Storage": "DefaultEndpointsProtocol=https;AccountName=acme;AccountKey='
        + fake("az", 86, B64)
        + '==;EndpointSuffix=core.windows.net"\n',
        fake("az", 86, B64),
    ),
    ("docker-compose.yml", f"  POSTGRES_PASSWORD: {fake('pg', 24)}\n", fake("pg", 24)),
    ("k8s secret", f"stringData:\n  api-token: {fake('kt', 32)}\n", fake("kt", 32)),
    ("README", f"DATABASE_URL=postgres://app:{fake('du', 18)}@db:5432/app\n", fake("du", 18)),
    ("curl", f'curl -H "Authorization: Bearer {fake("br", 40)}" https://api.x/v1', fake("br", 40)),
]


@pytest.mark.parametrize(("where", "text", "secret"), SECRETS, ids=[s[0] for s in SECRETS])
def test_real_looking_secrets_are_hidden(where: str, text: str, secret: str) -> None:
    hidden, found = redact(text)
    assert found >= 1 and secret not in hidden and "[REDACTED:" in hidden


def test_redaction_keeps_what_is_around_the_secret() -> None:
    text = f"# Database\nDB_HOST=db.internal\nDB_PASSWORD={fake('p', 20)}\nDB_PORT=5432\n"
    hidden, _ = redact(text)
    assert hidden == (
        "# Database\nDB_HOST=db.internal\nDB_PASSWORD=[REDACTED:assigned-secret]\nDB_PORT=5432\n"
    )


ORDINARY = [
    "token = match.group(0)",
    "password: str = Field(min_length=8)",
    'api_key = os.environ["API_KEY"]',
    "GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}",
    "secretName: docnevis-tls-2",
    "tokenUrl: https://auth.example.com/token",
    "max_tokens: 4096",
    "PWD=/home/user1/project",
    "password: required",
    "PASSWORD_MIN_LENGTH = 12",
    "commit 4606af0c5db02c1c39fb6d3a8e1f2b7c9d0e1f2a",
    "id: 123e4567-e89b-12d3-a456-426614174000",
    "sha256: 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    'url = re.sub(r"^(?:https?://|ssh://)?(?:[^@/]+@)?", "", url)',
    "Authorization: Bearer <token>",
    "export ANTHROPIC_API_KEY=sk-ant-...",
]


@pytest.mark.parametrize("line", ORDINARY)
def test_ordinary_code_is_left_alone(line: str) -> None:
    assert redact(line) == (line, 0)


# --- every path ---------------------------------------------------------------------------

KEY = f"sk-ant-api03-{fake('path', 93)}"


def _router(tmp_path: Path, provider: FakeProvider) -> Router:
    return Router(default_llm(), tmp_path, use_cache=False, factory=factory_for(provider))


def test_remote_requests_are_hidden_and_local_ones_are_not(tmp_path: Path) -> None:
    remote = FakeProvider(is_local=False)
    _router(tmp_path, remote).complete("write", f"key = '{KEY}'", system=f"token: {KEY}")
    sent = remote.requests[0]
    assert KEY not in sent.messages[0].content and KEY not in sent.system
    local = FakeProvider(is_local=True)
    _router(tmp_path, local).complete("read", f"key = '{KEY}'")
    assert KEY in local.requests[0].messages[0].content  # nothing leaves the machine


def test_answers_are_cleaned_too(tmp_path: Path) -> None:
    # A local model reads the code as it is and may copy a key into a card or a table value.
    local = FakeProvider(is_local=True, text=f"Uses {KEY}.", data={"value": f"Bearer {KEY}"})
    router = _router(tmp_path, local)
    response: Response = router.complete("read", "x")
    assert KEY not in response.text and KEY not in str(response.data)
    assert router.log.redactions == 2


def test_embeddings_and_token_counts_sent_away_are_hidden(tmp_path: Path) -> None:
    seen: list[str] = []

    class Remote(FakeProvider):
        def embed(self, model: str, texts: list[str]) -> list[list[float]]:
            seen.extend(texts)
            return [[0.0] for _ in texts]

        def count_tokens(self, request: Request) -> int:
            seen.append(request.messages[0].content)
            return 1

    from docnevis.config import RouteConfig

    provider = Remote(is_local=False)
    llm = default_llm()
    llm.route["embed"] = RouteConfig(provider="local", model="embeddinggemma")
    router = Router(llm, tmp_path, use_cache=False, factory=factory_for(provider))
    router.embed([f"token: {KEY}"])
    router.provider("write").count_tokens(Request.single("m", f"token: {KEY}"))
    assert seen and all(KEY not in text for text in seen)


def test_recipe_values_and_quotes_never_hold_a_secret() -> None:
    # An env var whose default is a key: the generated table and readings.json show it hidden.
    text = f'flag.String("token", "{KEY}", "API token")\n'
    recipe = Recipe(
        fact_type="flag",
        glob="*.go",
        pattern=r'flag\.String\("(?P<name>\w+)", "(?P<default>[^"]*)"',
    )
    (fact,) = apply_recipe(recipe, "main.go", text, ["name", "default"])
    assert fact.fields["default"] == "[REDACTED:anthropic-key]"
    assert KEY not in fact.evidence[0].quote and "[REDACTED:" in fact.evidence[0].quote


def test_a_quote_with_a_hidden_secret_still_matches_its_line() -> None:
    lines = ["package main", f'const apiToken = "{KEY}"']
    request, _ = redact_request(Request.single("m", lines[1]))
    quote = request.messages[0].content  # what a remote model saw, and quotes back
    result = check("apiToken", quote, 2, lines)
    assert not isinstance(result, str) and result.line == 2 and KEY not in result.quote
