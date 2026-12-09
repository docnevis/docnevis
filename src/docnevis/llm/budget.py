"""Per-run spending limit shared by every provider in a run."""

from __future__ import annotations

from dataclasses import dataclass, field

from docnevis.llm import pricing
from docnevis.llm.base import BudgetExceeded, Request, Usage, estimate_tokens


@dataclass
class Budget:
    max_usd: float | None = None
    max_tokens: int | None = None
    spent: Usage = field(default_factory=Usage)
    # Why the run stopped at a limit (set by the first refused call), else None.
    stopped: str | None = None

    def check(self, request: Request, price: float = 1.0) -> None:
        """Refuse a call whose input alone would cross a limit.

        The answer's size is unknown before the call, so a run can end slightly over the
        limit by at most one answer.
        """
        try:
            self._check(request, price)
        except BudgetExceeded as e:
            self.stopped = self.stopped or str(e)
            raise

    def _check(self, request: Request, price: float = 1.0) -> None:
        input_tokens = estimate_tokens(request.text_size())
        if self.max_tokens is not None:
            used = self.spent.input_tokens + self.spent.output_tokens
            if used + input_tokens > self.max_tokens:
                raise BudgetExceeded(
                    f"token limit reached: {used:,} used, next call needs ~{input_tokens:,}, "
                    f"limit {self.max_tokens:,}"
                )
        if self.max_usd is not None:
            next_cost = pricing.estimate_cost(request.model, input_tokens, 0) * price
            if self.spent.cost_usd + next_cost > self.max_usd:
                raise BudgetExceeded(
                    f"cost limit reached: ${self.spent.cost_usd:.4f} spent, next call needs "
                    f"~${next_cost:.4f}, limit ${self.max_usd:.2f}"
                )

    def record(self, usage: Usage) -> None:
        self.spent.add(usage)
