"""Gated external LLM-as-a-Judge client enforcing explicit config and cumulative cost cap."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from aiinfra.config_schema import JudgeConfig


class JudgeDisabledError(RuntimeError):
    """Raised when attempting to construct or invoke the external judge while disabled."""


class JudgeBudgetExceededError(RuntimeError):
    """Raised when an external judge call would exceed `JudgeConfig.max_budget_usd`."""


class JudgeVerdict(BaseModel):
    """Structured verdict and metered cost returned by an external judge call."""

    score: float
    rationale: str
    estimated_cost_usd: float


class GatedJudgeClient:
    """External LLM judge strictly gated on explicit config enablement and budget ceiling."""

    is_free_api: bool = False

    def __init__(
        self,
        config: JudgeConfig,
        api_caller: Callable[..., JudgeVerdict | dict[str, Any]] | None = None,
    ) -> None:
        # Never inspect os.environ to auto-enable external paid APIs.
        if not config.enabled:
            raise JudgeDisabledError(
                "External LLM-as-a-Judge is disabled by default; set judge.enabled=True with "
                "explicit provider, model, and max_budget_usd > 0 to enable."
            )
        if not config.provider or not config.provider.strip():
            raise JudgeDisabledError("judge.provider must be explicitly set.")
        if not config.model or not config.model.strip():
            raise JudgeDisabledError("judge.model must be explicitly set.")
        if config.max_budget_usd <= 0.0:
            raise JudgeDisabledError("judge.max_budget_usd must be > 0.")

        self.config = config
        self.api_caller = api_caller
        self.spent_usd: float = 0.0
        self.call_count: int = 0

    @property
    def remaining_budget_usd(self) -> float:
        """Remaining USD budget before hitting `config.max_budget_usd`."""
        return max(0.0, self.config.max_budget_usd - self.spent_usd)

    def evaluate(
        self,
        prompt: str,
        response: str,
        reference: str | None = None,
        estimated_cost_usd: float = 0.01,
    ) -> JudgeVerdict:
        """Execute a budgeted judge evaluation call after enforcing cumulative cost caps."""
        if not self.config.enabled:
            raise JudgeDisabledError("External judge is disabled.")
        if estimated_cost_usd < 0.0:
            raise ValueError("estimated_cost_usd must be >= 0.0")
        if self.spent_usd + estimated_cost_usd > self.config.max_budget_usd + 1e-12:
            raise JudgeBudgetExceededError(
                f"Projected spend ${self.spent_usd + estimated_cost_usd:.4f} exceeds "
                f"max_budget_usd=${self.config.max_budget_usd:.4f} "
                f"(external API calls are metered and paid, never free)."
            )
        if self.api_caller is None:
            raise RuntimeError(
                "No api_caller supplied to GatedJudgeClient; implicit network calls are disabled."
            )

        raw = self.api_caller(
            provider=self.config.provider,
            model=self.config.model,
            prompt=prompt,
            response=response,
            reference=reference,
        )
        verdict = raw if isinstance(raw, JudgeVerdict) else JudgeVerdict.model_validate(raw)
        if verdict.estimated_cost_usd < 0.0:
            raise ValueError("Returned estimated_cost_usd must be >= 0.0")

        actual_cost = verdict.estimated_cost_usd if verdict.estimated_cost_usd > 0.0 else estimated_cost_usd
        if self.spent_usd + actual_cost > self.config.max_budget_usd + 1e-12:
            raise JudgeBudgetExceededError(
                f"Reported call cost ${actual_cost:.4f} would push spend to "
                f"${self.spent_usd + actual_cost:.4f} > max_budget_usd=${self.config.max_budget_usd:.4f}"
            )

        self.spent_usd += actual_cost
        self.call_count += 1
        return verdict
