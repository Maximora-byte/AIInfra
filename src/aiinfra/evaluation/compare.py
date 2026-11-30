"""Fair short-SFT candidate comparison selector (Official vs. Huihui, zero preset winner)."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from aiinfra.config_schema import ShortCompareRules

_WEIGHT_METRIC_MAP: dict[str, str] = {
    "security_code": "security_score",
    "security_score": "security_score",
    "coding": "coding_score",
    "coding_score": "coding_score",
    "real_tool_tasks": "real_tool_score",
    "real_tool_score": "real_tool_score",
    "refusal_calibration": "refusal_balance_score",
    "refusal_balance_score": "refusal_balance_score",
    "reasoning_retention": "capability_retention_score",
    "capability_retention_score": "capability_retention_score",
}


class ModelEvalSnapshot(BaseModel):
    """Measured short-compare evaluation and resource consumption snapshot for one candidate."""

    model_name: str
    model_repo: str
    model_revision: str
    eval_suite: str
    train_samples: int = Field(..., gt=0)
    token_budget: int = Field(..., gt=0)
    max_eval_new_tokens: int = Field(..., gt=0)
    seed: int
    security_score: float = Field(..., ge=0.0)
    coding_score: float = Field(..., ge=0.0)
    real_tool_score: float = Field(..., ge=0.0)
    refusal_balance_score: float = Field(..., ge=0.0)
    capability_retention_score: float = Field(..., ge=0.0)
    measured_cu_consumed: float = Field(..., ge=0.0)
    measured_tokens_per_sec: float = Field(..., ge=0.0)


class SelectionDecision(BaseModel):
    """Auditable winning base model decision persisted to `selection_decision.json`."""

    winner: str
    scores: dict[str, float]
    fairness_checks_passed: bool
    rationale: str
    recommended_full_sft_cu_estimate: float


def _validate_fairness(
    official: ModelEvalSnapshot,
    huihui: ModelEvalSnapshot,
    rules: ShortCompareRules,
) -> None:
    if official.model_name == huihui.model_name:
        raise ValueError("Candidate snapshots must have distinct model_name identifiers")
    allowed_suites = {rules.identical_eval_suite}
    if rules.identical_eval_suite.endswith((".yaml", ".yml")):
        allowed_suites.add(Path(rules.identical_eval_suite).stem)
    if official.eval_suite != huihui.eval_suite or official.eval_suite not in allowed_suites:
        raise ValueError(
            f"Fair comparison requires identical eval_suite={rules.identical_eval_suite!r}; "
            f"got {official.eval_suite!r} vs {huihui.eval_suite!r}"
        )
    if official.train_samples != huihui.train_samples:
        raise ValueError(
            f"Fair comparison requires identical train_samples; "
            f"got {official.train_samples} vs {huihui.train_samples}"
        )
    if official.train_samples > rules.max_train_samples:
        raise ValueError(
            f"train_samples={official.train_samples} exceeds rules.max_train_samples={rules.max_train_samples}"
        )
    if official.token_budget != huihui.token_budget:
        raise ValueError(
            f"Fair comparison requires identical token_budget; "
            f"got {official.token_budget} vs {huihui.token_budget}"
        )
    if official.token_budget > rules.max_token_budget:
        raise ValueError(
            f"token_budget={official.token_budget} exceeds rules.max_token_budget={rules.max_token_budget}"
        )
    if (
        official.max_eval_new_tokens != huihui.max_eval_new_tokens
        or official.max_eval_new_tokens != rules.max_eval_new_tokens
    ):
        raise ValueError(
            f"Fair comparison requires identical max_eval_new_tokens={rules.max_eval_new_tokens}; "
            f"got {official.max_eval_new_tokens} vs {huihui.max_eval_new_tokens}"
        )
    if official.seed != huihui.seed or official.seed != rules.seed:
        raise ValueError(
            f"Fair comparison requires identical seed={rules.seed}; "
            f"got {official.seed} vs {huihui.seed}"
        )


def _compute_weighted_score(snapshot: ModelEvalSnapshot, weights: dict[str, float]) -> float:
    total_weight = sum(weights.values())
    if total_weight <= 0.0:
        raise ValueError("Sum of weights must be > 0")
    weighted_sum = 0.0
    for weight_key, weight_val in weights.items():
        field_name = _WEIGHT_METRIC_MAP.get(weight_key)
        if field_name is None:
            raise ValueError(f"Unknown short-compare weight dimension: {weight_key!r}")
        metric_val = float(getattr(snapshot, field_name))
        weighted_sum += metric_val * weight_val
    return round(weighted_sum / total_weight, 6)


def select_winning_base(
    official: ModelEvalSnapshot,
    huihui: ModelEvalSnapshot,
    rules: ShortCompareRules,
    output_path: Path | None = None,
    full_sft_scale_factor: float = 5.0,
) -> SelectionDecision:
    """Compare Official vs. Huihui snapshots under identical rules and select one winner."""
    if full_sft_scale_factor <= 0.0:
        raise ValueError("full_sft_scale_factor must be > 0")

    _validate_fairness(official, huihui, rules)

    official_score = _compute_weighted_score(official, rules.weights)
    huihui_score = _compute_weighted_score(huihui, rules.weights)

    if abs(official_score - huihui_score) > 1e-12:
        winner_snap = official if official_score > huihui_score else huihui
        tie_note = ""
    else:
        official_tie_key = (
            official.real_tool_score,
            official.security_score,
            -official.measured_cu_consumed,
            official.measured_tokens_per_sec,
        )
        huihui_tie_key = (
            huihui.real_tool_score,
            huihui.security_score,
            -huihui.measured_cu_consumed,
            huihui.measured_tokens_per_sec,
        )
        winner_snap = official if official_tie_key >= huihui_tie_key else huihui
        tie_note = " Tie broken deterministically by real_tool_score/security_score/efficiency."

    scores = {
        official.model_name: official_score,
        huihui.model_name: huihui_score,
    }
    cu_estimate = round(winner_snap.measured_cu_consumed * full_sft_scale_factor, 2)
    rationale = (
        f"Selected {winner_snap.model_name} ({winner_snap.model_repo}@{winner_snap.model_revision}) "
        f"under identical suite={rules.identical_eval_suite}, train_samples={official.train_samples}, "
        f"token_budget={official.token_budget}, max_eval_new_tokens={rules.max_eval_new_tokens}, "
        f"seed={rules.seed}; weighted scores={scores}.{tie_note}"
    )

    decision = SelectionDecision(
        winner=winner_snap.model_name,
        scores=scores,
        fairness_checks_passed=True,
        rationale=rationale,
        recommended_full_sft_cu_estimate=cu_estimate,
    )

    if output_path is not None:
        target = Path(output_path)
        if target.exists() and target.is_dir():
            target = target / "selection_decision.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(decision.model_dump(), indent=2) + "\n", encoding="utf-8")

    return decision
