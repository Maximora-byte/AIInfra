"""Honest DPO stage skeleton explicitly reporting disabled or not_implemented status."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aiinfra.config_schema import RunConfig


def run_dpo(
    config: RunConfig,
    preference_examples: Any = None,
    work_dir: Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """DPO stage skeleton: never reports succeeded in v1."""
    del preference_examples, work_dir, kwargs
    if config.stage.stage != "dpo":
        raise ValueError(f"Expected stage='dpo', got {config.stage.stage!r}")

    if not config.stage.enabled:
        return {
            "stage": "dpo",
            "run_name": config.stage.run_name,
            "status": "disabled",
            "reason": "DPO stage is disabled in StageConfig (enabled=False).",
            "implemented": False,
        }

    return {
        "stage": "dpo",
        "run_name": config.stage.run_name,
        "status": "not_implemented",
        "reason": (
            "TRL DPOTrainer execution is deferred in v1 until SFT baseline evaluations "
            "identify concrete alignment gaps."
        ),
        "implemented": False,
    }
