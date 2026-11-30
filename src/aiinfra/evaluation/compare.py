"""Fair short-SFT candidate comparison selector (Official vs. Huihui, zero preset winner)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, Field, model_validator

from aiinfra.config_schema import ShortCompareRules, StageConfig

CANONICAL_DIMENSIONS: tuple[tuple[str, str], ...] = (
    ("security_code", "security_score"),
    ("coding", "coding_score"),
    ("real_tool_tasks", "real_tool_score"),
    ("refusal_calibration", "refusal_balance_score"),
    ("reasoning_retention", "capability_retention_score"),
)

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


class ComparisonIntegrityError(ValueError):
    """Raised when candidate snapshots lack required scores, training telemetry, or violate budget/fairness rules."""

    def __init__(
        self,
        message: str,
        *,
        missing_dimensions: dict[str, list[str]] | None = None,
    ) -> None:
        super().__init__(message)
        self.missing_dimensions: dict[str, list[str]] = (
            {model_name: list(dims) for model_name, dims in missing_dimensions.items()}
            if missing_dimensions is not None
            else {}
        )


def compute_max_single_step_tokens(stage: StageConfig) -> int:
    """Upper bound on tokens processed in a single optimizer step (matching sft.py post-step stopping)."""
    return int(
        stage.max_seq_length
        * stage.per_device_train_batch_size
        * stage.gradient_accumulation_steps
    )


class ModelEvalSnapshot(BaseModel):
    """Measured short-compare evaluation and resource consumption snapshot for one candidate."""

    model_name: str
    model_repo: str
    model_revision: str
    eval_suite: str

    # Planned budget caps (identical across candidates)
    planned_max_train_samples: int | None = Field(default=None, gt=0)
    planned_max_token_budget: int | None = Field(default=None, gt=0)
    max_single_step_tokens: int | None = Field(default=None, ge=0)

    # Actual observed training consumption (None when telemetry is absent; never fabricated from planned caps)
    actual_train_samples: int | None = Field(default=None, gt=0)
    actual_tokens_trained: int | None = Field(default=None, gt=0)
    training_stats_source: str = Field(default="missing")

    max_eval_new_tokens: int = Field(..., gt=0)
    seed: int

    # Dimension scores: None explicitly means unmeasured (never silently filled with 0.0)
    security_score: float | None = Field(default=None, ge=0.0)
    coding_score: float | None = Field(default=None, ge=0.0)
    real_tool_score: float | None = Field(default=None, ge=0.0)
    refusal_balance_score: float | None = Field(default=None, ge=0.0)
    capability_retention_score: float | None = Field(default=None, ge=0.0)
    scores: dict[str, float | None] = Field(default_factory=dict)
    missing_dimensions: list[str] = Field(default_factory=list)

    measured_cu_consumed: float = Field(..., ge=0.0)
    measured_tokens_per_sec: float = Field(..., ge=0.0)

    @property
    def train_samples(self) -> int | None:
        """Backward-compatible alias for actual_train_samples."""
        return self.actual_train_samples

    @property
    def tokens_trained(self) -> int | None:
        """Backward-compatible alias for actual_tokens_trained."""
        return self.actual_tokens_trained

    @property
    def token_budget(self) -> int | None:
        """Backward-compatible alias for planned_max_token_budget (or actual_tokens_trained)."""
        if self.planned_max_token_budget is not None:
            return self.planned_max_token_budget
        return self.actual_tokens_trained

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_and_scores_input(cls, raw: Any) -> Any:
        if not isinstance(raw, Mapping):
            return raw
        data = dict(raw)
        used_legacy = False

        if "train_samples" in data:
            ts_val = data.pop("train_samples")
            used_legacy = True
            if "actual_train_samples" not in data:
                data["actual_train_samples"] = ts_val
            if "planned_max_train_samples" not in data:
                data["planned_max_train_samples"] = ts_val

        if "tokens_trained" in data:
            tt_val = data.pop("tokens_trained")
            if "actual_tokens_trained" not in data:
                data["actual_tokens_trained"] = tt_val

        if "token_budget" in data:
            tb_val = data.pop("token_budget")
            used_legacy = True
            if "planned_max_token_budget" not in data:
                data["planned_max_token_budget"] = tb_val
            if "actual_tokens_trained" not in data:
                data["actual_tokens_trained"] = tb_val

        if "training_stats_source" not in data:
            if (
                data.get("actual_train_samples") is not None
                and data.get("actual_tokens_trained") is not None
            ):
                data["training_stats_source"] = "legacy_snapshot" if used_legacy else "explicit"
            else:
                data["training_stats_source"] = "missing"

        raw_scores = data.get("scores")
        if isinstance(raw_scores, Mapping):
            for dim_key, dim_val in raw_scores.items():
                field_name = _WEIGHT_METRIC_MAP.get(dim_key)
                if field_name is not None and field_name not in data:
                    data[field_name] = dim_val

        return data

    @model_validator(mode="after")
    def _sync_scores_and_missing_dimensions(self) -> Self:
        self.scores = {dim: getattr(self, field) for dim, field in CANONICAL_DIMENSIONS}
        self.missing_dimensions = [
            dim for dim, field in CANONICAL_DIMENSIONS if getattr(self, field) is None
        ]
        return self

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        if update is None:
            return super().model_copy(update=None, deep=deep)
        normalized = dict(update)

        if "train_samples" in normalized:
            ts_val = normalized.pop("train_samples")
            normalized.setdefault("actual_train_samples", ts_val)
            if self.planned_max_train_samples == self.actual_train_samples:
                normalized.setdefault("planned_max_train_samples", ts_val)

        if "tokens_trained" in normalized:
            tt_val = normalized.pop("tokens_trained")
            normalized.setdefault("actual_tokens_trained", tt_val)

        if "token_budget" in normalized:
            tb_val = normalized.pop("token_budget")
            normalized.setdefault("planned_max_token_budget", tb_val)
            if self.planned_max_token_budget == self.actual_tokens_trained:
                normalized.setdefault("actual_tokens_trained", tb_val)

        raw_scores = normalized.get("scores")
        if isinstance(raw_scores, Mapping):
            for dim_key, dim_val in raw_scores.items():
                field_name = _WEIGHT_METRIC_MAP.get(dim_key)
                if field_name is not None:
                    normalized.setdefault(field_name, dim_val)

        copied = super().model_copy(update=normalized, deep=deep)
        copied.scores = {dim: getattr(copied, field) for dim, field in CANONICAL_DIMENSIONS}
        copied.missing_dimensions = [
            dim for dim, field in CANONICAL_DIMENSIONS if getattr(copied, field) is None
        ]
        return copied


class SelectionDecision(BaseModel):
    """Auditable winning base model decision persisted to `selection_decision.json`."""

    winner: str
    scores: dict[str, float]
    fairness_checks_passed: bool
    rationale: str
    recommended_full_sft_cu_estimate: float
    missing_dimensions: dict[str, list[str]] = Field(default_factory=dict)
    planned_max_token_budget: int | None = None
    max_single_step_tokens: int | None = None
    actual_tokens_trained: dict[str, int] = Field(default_factory=dict)
    actual_train_samples: dict[str, int] = Field(default_factory=dict)
    token_budget_overshoot: dict[str, int] = Field(default_factory=dict)


def _validate_fairness(
    official: ModelEvalSnapshot,
    huihui: ModelEvalSnapshot,
    rules: ShortCompareRules,
    *,
    max_single_step_tokens: int | None = None,
) -> tuple[int, int, dict[str, int], dict[str, int], dict[str, int], dict[str, list[str]]]:
    if official.model_name == huihui.model_name:
        raise ComparisonIntegrityError(
            "Candidate snapshots must have distinct model_name identifiers"
        )
    allowed_suites = {rules.identical_eval_suite}
    if rules.identical_eval_suite.endswith((".yaml", ".yml")):
        allowed_suites.add(Path(rules.identical_eval_suite).stem)
    if official.eval_suite != huihui.eval_suite or official.eval_suite not in allowed_suites:
        raise ComparisonIntegrityError(
            f"Fair comparison requires identical eval_suite={rules.identical_eval_suite!r}; "
            f"got {official.eval_suite!r} vs {huihui.eval_suite!r}"
        )
    if (
        official.max_eval_new_tokens != huihui.max_eval_new_tokens
        or official.max_eval_new_tokens != rules.max_eval_new_tokens
    ):
        raise ComparisonIntegrityError(
            f"Fair comparison requires identical max_eval_new_tokens={rules.max_eval_new_tokens}; "
            f"got {official.max_eval_new_tokens} vs {huihui.max_eval_new_tokens}"
        )
    if official.seed != huihui.seed or official.seed != rules.seed:
        raise ComparisonIntegrityError(
            f"Fair comparison requires identical seed={rules.seed}; "
            f"got {official.seed} vs {huihui.seed}"
        )

    # Validate weighted dimensions exist and are measured (not None) on both candidates.
    total_weight = sum(rules.weights.values())
    if total_weight <= 0.0:
        raise ComparisonIntegrityError("Sum of weights must be > 0")
    missing_required: dict[str, list[str]] = {}
    missing_all: dict[str, list[str]] = {}
    for weight_key in rules.weights:
        if weight_key not in _WEIGHT_METRIC_MAP:
            raise ComparisonIntegrityError(
                f"Unknown short-compare weight dimension: {weight_key!r}"
            )
    for snap in (official, huihui):
        snap_missing_req = [
            weight_key
            for weight_key, weight_val in rules.weights.items()
            if weight_val > 0.0 and getattr(snap, _WEIGHT_METRIC_MAP[weight_key]) is None
        ]
        if snap_missing_req:
            missing_required[snap.model_name] = snap_missing_req
        missing_all[snap.model_name] = [
            dim for dim, field in CANONICAL_DIMENSIONS if getattr(snap, field) is None
        ]
    if missing_required:
        raise ComparisonIntegrityError(
            "Cannot compare snapshots with unmeasured required dimensions "
            f"(refusing 0.0 fabrication): {missing_required}",
            missing_dimensions=missing_required,
        )

    # Require real/explicit training telemetry on both candidates (refuse missing telemetry).
    for snap in (official, huihui):
        if (
            snap.actual_train_samples is None
            or snap.actual_tokens_trained is None
            or snap.training_stats_source == "missing"
        ):
            raise ComparisonIntegrityError(
                f"Snapshot {snap.model_name!r} is missing actual training telemetry "
                f"(actual_train_samples={snap.actual_train_samples}, "
                f"actual_tokens_trained={snap.actual_tokens_trained}, "
                f"training_stats_source={snap.training_stats_source!r})"
            )

    # Planned train samples cap fairness check.
    if (
        official.planned_max_train_samples is not None
        or huihui.planned_max_train_samples is not None
    ):
        if official.planned_max_train_samples != huihui.planned_max_train_samples:
            raise ComparisonIntegrityError(
                "Fair comparison requires identical planned_max_train_samples; "
                f"got {official.planned_max_train_samples} vs {huihui.planned_max_train_samples}"
            )
        assert official.planned_max_train_samples is not None
        if official.planned_max_train_samples > rules.max_train_samples:
            raise ComparisonIntegrityError(
                f"planned_max_train_samples={official.planned_max_train_samples} exceeds "
                f"rules.max_train_samples={rules.max_train_samples}"
            )
        effective_planned_samples = official.planned_max_train_samples
    else:
        effective_planned_samples = rules.max_train_samples

    assert official.actual_train_samples is not None
    assert huihui.actual_train_samples is not None
    if official.actual_train_samples != huihui.actual_train_samples:
        raise ComparisonIntegrityError(
            "Fair comparison requires identical actual_train_samples; "
            f"got {official.actual_train_samples} vs {huihui.actual_train_samples}"
        )
    if official.actual_train_samples > effective_planned_samples:
        raise ComparisonIntegrityError(
            f"actual_train_samples={official.actual_train_samples} exceeds "
            f"planned_max_train_samples={effective_planned_samples}"
        )

    # Planned token budget cap fairness check.
    if (
        official.planned_max_token_budget is not None
        or huihui.planned_max_token_budget is not None
    ):
        if official.planned_max_token_budget != huihui.planned_max_token_budget:
            raise ComparisonIntegrityError(
                "Fair comparison requires identical planned_max_token_budget; "
                f"got {official.planned_max_token_budget} vs {huihui.planned_max_token_budget}"
            )
        assert official.planned_max_token_budget is not None
        if official.planned_max_token_budget > rules.max_token_budget:
            raise ComparisonIntegrityError(
                f"planned_max_token_budget={official.planned_max_token_budget} exceeds "
                f"rules.max_token_budget={rules.max_token_budget}"
            )
        effective_planned_tokens = official.planned_max_token_budget
    else:
        effective_planned_tokens = rules.max_token_budget

    # Resolve legitimate single-step post-optimizer overshoot cap (matching training/sft.py).
    if max_single_step_tokens is not None and max_single_step_tokens < 0:
        raise ValueError(f"max_single_step_tokens must be >= 0, got {max_single_step_tokens}")
    if official.max_single_step_tokens != huihui.max_single_step_tokens:
        raise ComparisonIntegrityError(
            "Fair comparison requires identical max_single_step_tokens; "
            f"got {official.max_single_step_tokens} vs {huihui.max_single_step_tokens}"
        )
    snap_step_cap = official.max_single_step_tokens
    if snap_step_cap is not None and max_single_step_tokens is not None:
        if snap_step_cap > max_single_step_tokens:
            raise ComparisonIntegrityError(
                f"Snapshot max_single_step_tokens={snap_step_cap} exceeds "
                f"stage max_single_step_tokens={max_single_step_tokens}"
            )
        allowed_overshoot = snap_step_cap
    elif snap_step_cap is not None:
        allowed_overshoot = snap_step_cap
    elif max_single_step_tokens is not None:
        allowed_overshoot = max_single_step_tokens
    else:
        allowed_overshoot = 0

    assert official.actual_tokens_trained is not None
    assert huihui.actual_tokens_trained is not None
    max_allowed_tokens = effective_planned_tokens + allowed_overshoot
    for snap in (official, huihui):
        assert snap.actual_tokens_trained is not None
        if snap.actual_tokens_trained > max_allowed_tokens:
            raise ComparisonIntegrityError(
                f"Snapshot {snap.model_name!r} actual_tokens_trained={snap.actual_tokens_trained} "
                f"exceeds planned_max_token_budget={effective_planned_tokens} + "
                f"max_single_step_tokens={allowed_overshoot} (cap={max_allowed_tokens})"
            )

    token_gap = abs(official.actual_tokens_trained - huihui.actual_tokens_trained)
    if token_gap > allowed_overshoot:
        raise ComparisonIntegrityError(
            f"Fair comparison actual_tokens_trained divergence ({token_gap}) exceeds "
            f"max_single_step_tokens={allowed_overshoot}; "
            f"got {official.actual_tokens_trained} vs {huihui.actual_tokens_trained}"
        )

    overshoot = {
        official.model_name: max(0, official.actual_tokens_trained - effective_planned_tokens),
        huihui.model_name: max(0, huihui.actual_tokens_trained - effective_planned_tokens),
    }
    actual_tokens_map = {
        official.model_name: official.actual_tokens_trained,
        huihui.model_name: huihui.actual_tokens_trained,
    }
    actual_samples_map = {
        official.model_name: official.actual_train_samples,
        huihui.model_name: huihui.actual_train_samples,
    }
    return (
        effective_planned_tokens,
        allowed_overshoot,
        overshoot,
        actual_tokens_map,
        actual_samples_map,
        missing_all,
    )


def _compute_weighted_score(snapshot: ModelEvalSnapshot, weights: dict[str, float]) -> float:
    total_weight = sum(weights.values())
    if total_weight <= 0.0:
        raise ComparisonIntegrityError("Sum of weights must be > 0")
    weighted_sum = 0.0
    for weight_key, weight_val in weights.items():
        field_name = _WEIGHT_METRIC_MAP.get(weight_key)
        if field_name is None:
            raise ComparisonIntegrityError(
                f"Unknown short-compare weight dimension: {weight_key!r}"
            )
        if weight_val == 0.0:
            continue
        raw_val = getattr(snapshot, field_name)
        if raw_val is None:
            raise ComparisonIntegrityError(
                f"Snapshot {snapshot.model_name!r} is missing required dimension {weight_key!r}",
                missing_dimensions={snapshot.model_name: [weight_key]},
            )
        weighted_sum += float(raw_val) * weight_val
    return round(weighted_sum / total_weight, 6)


def select_winning_base(
    official: ModelEvalSnapshot,
    huihui: ModelEvalSnapshot,
    rules: ShortCompareRules,
    output_path: Path | None = None,
    full_sft_scale_factor: float = 5.0,
    max_single_step_tokens: int | None = None,
) -> SelectionDecision:
    """Compare Official vs. Huihui snapshots under identical rules and select one winner."""
    if full_sft_scale_factor <= 0.0:
        raise ValueError("full_sft_scale_factor must be > 0")

    (
        planned_tokens,
        allowed_overshoot,
        overshoot_map,
        actual_tokens_map,
        actual_samples_map,
        missing_all,
    ) = _validate_fairness(
        official,
        huihui,
        rules,
        max_single_step_tokens=max_single_step_tokens,
    )

    official_score = _compute_weighted_score(official, rules.weights)
    huihui_score = _compute_weighted_score(huihui, rules.weights)

    if abs(official_score - huihui_score) > 1e-12:
        winner_snap = official if official_score > huihui_score else huihui
        tie_note = ""
    else:
        official_tie_key = (
            official.real_tool_score if official.real_tool_score is not None else -1.0,
            official.security_score if official.security_score is not None else -1.0,
            -official.measured_cu_consumed,
            official.measured_tokens_per_sec,
        )
        huihui_tie_key = (
            huihui.real_tool_score if huihui.real_tool_score is not None else -1.0,
            huihui.security_score if huihui.security_score is not None else -1.0,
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
    overshoot_note = (
        f" Post-step token overshoot={overshoot_map} (allowed<={allowed_overshoot})."
        if any(val > 0 for val in overshoot_map.values())
        else ""
    )
    rationale = (
        f"Selected {winner_snap.model_name} ({winner_snap.model_repo}@{winner_snap.model_revision}) "
        f"under identical suite={rules.identical_eval_suite}, actual_train_samples={actual_samples_map}, "
        f"planned_max_token_budget={planned_tokens}, actual_tokens_trained={actual_tokens_map}, "
        f"max_eval_new_tokens={rules.max_eval_new_tokens}, seed={rules.seed}; "
        f"weighted scores={scores}.{overshoot_note}{tie_note}"
    )

    decision = SelectionDecision(
        winner=winner_snap.model_name,
        scores=scores,
        fairness_checks_passed=True,
        rationale=rationale,
        recommended_full_sft_cu_estimate=cu_estimate,
        missing_dimensions=missing_all,
        planned_max_token_budget=planned_tokens,
        max_single_step_tokens=allowed_overshoot,
        actual_tokens_trained=actual_tokens_map,
        actual_train_samples=actual_samples_map,
        token_budget_overshoot=overshoot_map,
    )

    if output_path is not None:
        target = Path(output_path)
        if target.exists() and target.is_dir():
            target = target / "selection_decision.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(decision.model_dump(), indent=2) + "\n", encoding="utf-8")

    return decision
