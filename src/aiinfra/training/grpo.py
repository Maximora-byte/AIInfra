"""Verifiable code-security reward protocol and honest GRPO stage skeleton."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from aiinfra.config_schema import RunConfig


class RewardResult(BaseModel):
    """Structured verifiable reward output grounded in real test & regression checks."""

    score: float
    passed_tests: bool
    security_regression_passed: bool
    normal_functionality_preserved: bool
    details: dict[str, Any] = Field(default_factory=dict)


@runtime_checkable
class VerifiableRewardFn(Protocol):
    """Protocol for GRPO verifiable reward functions grounded in execution outcomes."""

    def __call__(
        self, prompt: str, completion: str, context: dict[str, Any]
    ) -> RewardResult: ...


class CompositeCodeSecurityReward:
    """Scores strictly from real tests, security regression checks, and non-regression."""

    def __init__(self, partial_functional_score: float = 0.25) -> None:
        if not 0.0 <= partial_functional_score < 1.0:
            raise ValueError(
                f"partial_functional_score must be in [0.0, 1.0), got {partial_functional_score}"
            )
        self.partial_functional_score = partial_functional_score

    def __call__(
        self, prompt: str, completion: str, context: dict[str, Any]
    ) -> RewardResult:
        del prompt, completion
        passed_tests = bool(context.get("passed_tests", False))
        security_regression_passed = bool(context.get("security_regression_passed", False))
        normal_functionality_preserved = bool(
            context.get("normal_functionality_preserved", False)
        )

        ignored_vanity = [
            key
            for key in ("valid_json_format", "format_valid", "json_only")
            if key in context
        ]

        if not passed_tests or not normal_functionality_preserved:
            score = 0.0
            outcome = "rejected_failed_tests_or_functionality_regression"
        elif security_regression_passed:
            score = 1.0
            outcome = "verified_tests_security_and_functionality"
        else:
            score = self.partial_functional_score
            outcome = "functional_tests_passed_security_regression_failed"

        return RewardResult(
            score=score,
            passed_tests=passed_tests,
            security_regression_passed=security_regression_passed,
            normal_functionality_preserved=normal_functionality_preserved,
            details={
                "outcome": outcome,
                "ignored_vanity_metrics": ignored_vanity,
            },
        )


def run_grpo(
    config: RunConfig,
    reward_fn: VerifiableRewardFn | None = None,
    prompts: Any = None,
    work_dir: Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """GRPO stage skeleton: never reports succeeded in v1."""
    del prompts, work_dir, kwargs
    if config.stage.stage != "grpo":
        raise ValueError(f"Expected stage='grpo', got {config.stage.stage!r}")

    reward_fn_name = type(reward_fn).__name__ if reward_fn is not None else None
    if not config.stage.enabled:
        return {
            "stage": "grpo",
            "run_name": config.stage.run_name,
            "status": "disabled",
            "reason": "GRPO stage is disabled in StageConfig (enabled=False).",
            "implemented": False,
            "reward_fn": reward_fn_name,
        }

    return {
        "stage": "grpo",
        "run_name": config.stage.run_name,
        "status": "not_implemented",
        "reason": (
            "TRL GRPOTrainer sandboxed rollout execution is deferred in v1 until SFT "
            "baseline evaluations justify RL refinement."
        ),
        "implemented": False,
        "reward_fn": reward_fn_name,
    }
