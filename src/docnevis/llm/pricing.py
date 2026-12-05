"""List prices for Claude models, used for budgets and `docnevis estimate`.

Prices are USD per million tokens, from Anthropic's model table as of 2026-11-23.
Check https://platform.claude.com/docs/en/about-claude/pricing for current values.
"""

from __future__ import annotations

from dataclasses import dataclass

from docnevis.llm.base import Usage
from docnevis.llm.plugins import plugin


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float
    # Prompts above this many input tokens bill at the long-context rates below.
    long_context_threshold: int | None = None
    long_input: float | None = None
    long_output: float | None = None

    @property
    def cache_write(self) -> float:
        # 5-minute cache writes bill at 1.25x the input rate.
        return self.input * 1.25


PRICES: dict[str, Price] = {
    "claude-fable-5-2": Price(input=8.00, output=40.00, cache_read=0.20),
    "claude-fable-5-1": Price(input=10.00, output=50.00, cache_read=0.25),
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_read=0.20),
    "claude-opus-5": Price(input=5.00, output=25.00, cache_read=0.50),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cache_read=0.10),
    "claude-sonnet-5": Price(input=2.00, output=10.00, cache_read=0.20),
    "claude-haiku-5-5": Price(
        input=0.10,
        output=0.50,
        cache_read=0.01,
        long_context_threshold=100_000,
        long_input=0.50,
        long_output=2.50,
    ),
}

# Unknown Claude models are priced like the current Opus so budgets err on the safe side.
CONSERVATIVE_DEFAULT = PRICES["claude-opus-5-5"]


def price_for(model: str) -> Price | None:
    """Price for a Claude model, or None for models that cost nothing per token (local)."""
    if model in PRICES:
        return PRICES[model]
    if model.startswith("claude-"):
        return CONSERVATIVE_DEFAULT
    return None


def cost(model: str, usage: Usage) -> float:
    price = price_for(model)
    if price is None:
        return 0.0
    in_rate, out_rate = price.input, price.output
    total_in = usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
    if price.long_context_threshold is not None and total_in > price.long_context_threshold:
        in_rate = price.long_input or in_rate
        out_rate = price.long_output or out_rate
    per_token = 1 / 1_000_000
    return (
        usage.input_tokens * in_rate
        + usage.output_tokens * out_rate
        + usage.cache_read_tokens * price.cache_read
        + usage.cache_write_tokens * price.cache_write
    ) * per_token


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    provider_type: str = "anthropic",
    cached_tokens: int = 0,
) -> float:
    """`cached_tokens`: input expected to be read from the prompt cache (a system prompt and
    output schema shared by many requests)."""
    # A provider plugin may bill input at another rate (a prompt cache that is always written).
    extra = plugin(provider_type)
    factor = extra.input_factor if extra is not None else 1.0
    if extra is not None:  # its own caching: everything counts as input at its rate
        input_tokens, cached_tokens = input_tokens + cached_tokens, 0
    return cost(
        model,
        Usage(
            input_tokens=round(input_tokens * factor),
            output_tokens=output_tokens,
            cache_read_tokens=cached_tokens,
        ),
    )
