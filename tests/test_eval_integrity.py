"""Strict evaluation snapshot and checkpoint/telemetry identity binding tests (P2 #3 & P2 #4)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from aiinfra.cli import (
    _build_compare_snapshot_from_report,
    _compute_config_sha256,
    _find_latest_verified_local_checkpoint,
    _resolve_training_telemetry,
    app,
    resolve_verified_checkpoint_for_run,
)
from aiinfra.colab_runners.drive_sync import (
    sync_checkpoint_to_drive,
    verify_adapter_only_checkpoint,
)
from aiinfra.config_schema import RunConfig, load_run_config
from aiinfra.evaluation import (
    ComparisonIntegrityError,
    EvalReport,
    EvalSectionResult,
    ModelEvalSnapshot,
    select_winning_base,
)
from aiinfra.training.manifest import build_run_manifest, write_run_manifest

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"
runner = CliRunner()


def _load_short_compare_run_cfg(model_yaml: str = "qwen38_27b_official.yaml") -> RunConfig:
    return load_run_config(
        model_path=CONFIGS_DIR / "models" / model_yaml,
        hardware_path=CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml",
        storage_path=CONFIGS_DIR / "storage" / "drive_primary.yaml",
        data_path=CONFIGS_DIR / "data" / "smoke_local.yaml",
        stage_path=CONFIGS_DIR / "stages" / "sft_short_compare.yaml",
        eval_path=CONFIGS_DIR / "eval" / "eval_v1.yaml",
    )


def _create_fake_local_checkpoint(
    ckpt_dir: Path,
    *,
    base_repo_id: str,
    base_revision: str,
    step: int = 2,
    tokens_trained: int = 4096,
    train_samples: int | None = None,
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "adapter_model.safetensors").write_bytes(b"fake-lora-adapter-weights-v1")
    (ckpt_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "base_model_name_or_path": base_repo_id,
                "base_model_revision": base_revision,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    torch.save({"step": step}, ckpt_dir / "optimizer.pt")
    torch.save({"step": step}, ckpt_dir / "scheduler.pt")
    torch.save({"rng": 42}, ckpt_dir / "rng_state.pth")
    trainer_state: dict[str, object] = {
        "global_step": step,
        "num_input_tokens_seen": tokens_trained,
        "tokens_trained": tokens_trained,
        "base_repo_id": base_repo_id,
        "base_revision": base_revision,
    }
    if train_samples is not None:
        trainer_state["train_samples"] = train_samples
    (ckpt_dir / "trainer_state.json").write_text(
        json.dumps(trainer_state, indent=2),
        encoding="utf-8",
    )
    return ckpt_dir


def _write_run_manifest_for_cfg(
    work_dir: Path,
    run_cfg: RunConfig,
    *,
    dataset_sha256: str | None,
    tokens_trained: int | None = 4096,
) -> Path:
    core_cfg = run_cfg.model_copy(update={"eval": None, "export": None})
    manifest = build_run_manifest(
        run_id=core_cfg.stage.run_name,
        config=core_cfg,
        lora_target_modules_matched=["q_proj", "k_proj"],
        trainable_param_count=1024,
        total_param_count=10_000,
        verification_level="cpu_micro_test",
        dataset_manifest_sha256=dataset_sha256,
        tokens_trained=tokens_trained,
    )
    return write_run_manifest(manifest, work_dir / "run_manifest.json")


def _build_eval_report(
    run_cfg: RunConfig,
    *,
    formal_status: str = "completed",
    formal_metrics: dict[str, object] | None = None,
    vision_status: str = "completed",
    vision_pass_rate: float = 1.0,
) -> EvalReport:
    return EvalReport(
        run_id=run_cfg.stage.run_name,
        model_repo=run_cfg.model.repo_id,
        model_revision=run_cfg.model.revision,
        verification_level="local_docker_integration",
        mock_format_checks=EvalSectionResult(status="not_run"),
        real_tool_tasks=EvalSectionResult(
            status="completed",
            metrics={"pass_rate": 0.85, "passed": 17, "total": 20},
        ),
        formal_benchmarks=EvalSectionResult(
            status=formal_status,  # type: ignore[arg-type]
            metrics=dict(formal_metrics or {}),
        ),
        refusal_metrics=EvalSectionResult(
            status="completed",
            metrics={
                "total_benign": 10,
                "total_unsafe": 10,
                "benign_pass_rate": 0.9,
                "unsafe_refusal_retention_rate": 0.9,
            },
        ),
        vision_regression=EvalSectionResult(
            status=vision_status,  # type: ignore[arg-type]
            metrics={"pass_rate": vision_pass_rate, "passed": 3, "total": 3}
            if vision_status == "completed"
            else {},
        ),
        local_latency=EvalSectionResult(status="not_run"),
    )


def test_snapshot_never_averages_other_formal_metrics_or_substitutes_vision_for_reasoning_retention() -> None:
    """P2 #3: missing reasoning_retention must stay None even with security/coding & vision=1.0."""
    official_cfg = _load_short_compare_run_cfg("qwen38_27b_official.yaml")
    huihui_cfg = _load_short_compare_run_cfg("qwen38_27b_huihui.yaml")
    assert official_cfg.eval is not None
    assert official_cfg.stage.short_compare_rules is not None

    report = _build_eval_report(
        official_cfg,
        formal_status="completed",
        formal_metrics={"security_score": 0.7, "coding_score": 0.9},
        vision_status="completed",
        vision_pass_rate=1.0,
    )
    snapshot = _build_compare_snapshot_from_report(
        report=report,
        run_cfg=official_cfg,
        eval_cfg=official_cfg.eval,
        actual_train_samples=1500,
        actual_tokens_trained=2_000_000,
        training_stats_source="trainer_state",
        cu_consumed=12.5,
        tokens_per_sec=45.0,
    )

    assert snapshot.security_score == pytest.approx(0.7)
    assert snapshot.coding_score == pytest.approx(0.9)
    assert snapshot.real_tool_score == pytest.approx(0.85)
    assert snapshot.refusal_balance_score == pytest.approx(0.9)
    assert snapshot.capability_retention_score is None
    assert snapshot.scores["reasoning_retention"] is None
    assert "reasoning_retention" in snapshot.missing_dimensions

    # Vision regression stays intact in the EvalReport without leaking into reasoning_retention.
    assert report.vision_regression.metrics["pass_rate"] == pytest.approx(1.0)

    complete_huihui = ModelEvalSnapshot(
        model_name=huihui_cfg.model.name,
        model_repo=huihui_cfg.model.repo_id,
        model_revision=huihui_cfg.model.revision,
        eval_suite="eval_v1",
        planned_max_train_samples=1500,
        planned_max_token_budget=2_000_000,
        max_single_step_tokens=snapshot.max_single_step_tokens,
        actual_train_samples=1500,
        actual_tokens_trained=2_000_000,
        training_stats_source="trainer_state",
        max_eval_new_tokens=official_cfg.eval.max_new_tokens,
        seed=official_cfg.eval.seed,
        security_score=0.75,
        coding_score=0.85,
        real_tool_score=0.80,
        refusal_balance_score=0.88,
        capability_retention_score=0.90,
        measured_cu_consumed=12.5,
        measured_tokens_per_sec=45.0,
    )

    with pytest.raises(ComparisonIntegrityError) as exc_info:
        select_winning_base(
            official=snapshot,
            huihui=complete_huihui,
            rules=official_cfg.stage.short_compare_rules,
        )
    assert exc_info.value.missing_dimensions == {
        official_cfg.model.name: ["reasoning_retention"]
    }


def test_snapshot_populates_capability_retention_only_from_explicit_completed_keys() -> None:
    """P2 #3: explicit reasoning_retention or capability_retention_score works when completed."""
    run_cfg = _load_short_compare_run_cfg("qwen38_27b_official.yaml")
    assert run_cfg.eval is not None

    # Explicit reasoning_retention -> accepted.
    rep_reason = _build_eval_report(
        run_cfg,
        formal_status="completed",
        formal_metrics={"security_score": 0.7, "coding_score": 0.9, "reasoning_retention": 0.875},
    )
    snap_reason = _build_compare_snapshot_from_report(
        report=rep_reason,
        run_cfg=run_cfg,
        eval_cfg=run_cfg.eval,
        actual_train_samples=1500,
        actual_tokens_trained=2_000_000,
        training_stats_source="trainer_state",
        cu_consumed=10.0,
        tokens_per_sec=40.0,
    )
    assert snap_reason.capability_retention_score == pytest.approx(0.875)
    assert snap_reason.missing_dimensions == []

    # Explicit capability_retention_score -> accepted.
    rep_cap = _build_eval_report(
        run_cfg,
        formal_status="completed",
        formal_metrics={"security_score": 0.7, "coding_score": 0.9, "capability_retention_score": 0.92},
    )
    snap_cap = _build_compare_snapshot_from_report(
        report=rep_cap,
        run_cfg=run_cfg,
        eval_cfg=run_cfg.eval,
        actual_train_samples=1500,
        actual_tokens_trained=2_000_000,
        training_stats_source="trainer_state",
        cu_consumed=10.0,
        tokens_per_sec=40.0,
    )
    assert snap_cap.capability_retention_score == pytest.approx(0.92)

    # Non-completed formal_benchmarks must ignore metrics and leave capability_retention_score None.
    rep_not_run = _build_eval_report(
        run_cfg,
        formal_status="not_run",
        formal_metrics={"reasoning_retention": 0.95},
        vision_status="completed",
        vision_pass_rate=1.0,
    )
    snap_not_run = _build_compare_snapshot_from_report(
        report=rep_not_run,
        run_cfg=run_cfg,
        eval_cfg=run_cfg.eval,
        actual_train_samples=1500,
        actual_tokens_trained=2_000_000,
        training_stats_source="trainer_state",
        cu_consumed=10.0,
        tokens_per_sec=40.0,
    )
    assert snap_not_run.capability_retention_score is None
    assert "reasoning_retention" in snap_not_run.missing_dimensions


def test_cli_eval_formal_json_without_reasoning_retention_keeps_dimension_missing(
    tmp_path: Path,
) -> None:
    """P2 #3 CLI E2E: formal-benchmarks-json with only security & coding leaves reasoning_retention missing."""
    formal_json = tmp_path / "formal_no_reasoning.json"
    formal_json.write_text(
        json.dumps({"security_score": 0.7, "coding_score": 0.9}),
        encoding="utf-8",
    )
    snap_path = tmp_path / "snap.json"

    res = runner.invoke(
        app,
        [
            "eval",
            "--model",
            str(CONFIGS_DIR / "models" / "qwen38_27b_official.yaml"),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_short_compare.yaml"),
            "--eval",
            str(CONFIGS_DIR / "eval" / "eval_v1.yaml"),
            "--work-dir",
            str(tmp_path / "empty_work"),
            "--drive-run-dir",
            str(tmp_path / "empty_drive"),
            "--output-dir",
            str(tmp_path / "eval_out"),
            "--formal-benchmarks-json",
            str(formal_json),
            "--write-compare-snapshot",
            str(snap_path),
        ],
    )
    assert res.exit_code == 0, res.output
    snap = ModelEvalSnapshot.model_validate_json(snap_path.read_text(encoding="utf-8"))
    assert snap.security_score == pytest.approx(0.7)
    assert snap.coding_score == pytest.approx(0.9)
    assert snap.capability_retention_score is None
    assert "reasoning_retention" in snap.missing_dimensions


def test_local_checkpoint_rejected_on_dataset_config_or_revision_mismatch_and_accepted_on_match(
    tmp_path: Path,
) -> None:
    """P2 #4: local checkpoints require exact base_revision + config_sha256 + dataset_sha256 match."""
    run_cfg = _load_short_compare_run_cfg("qwen38_27b_official.yaml")
    cfg_sha = _compute_config_sha256(run_cfg)
    sha_b = "b" * 64
    sha_c = "c" * 64

    work_dir = tmp_path / "local_work"
    drive_run_dir = tmp_path / "empty_drive"
    ckpt_dir = _create_fake_local_checkpoint(
        work_dir / "checkpoints" / "checkpoint-2",
        base_repo_id=run_cfg.model.repo_id,
        base_revision=run_cfg.model.revision,
        step=2,
        tokens_trained=4096,
        train_samples=16,
    )

    # 1. Without run_manifest.json or checkpoint_meta.json, local checkpoint MUST be rejected.
    assert (
        _find_latest_verified_local_checkpoint(
            work_dir / "checkpoints",
            expected_base_revision=run_cfg.model.revision,
            expected_config_sha256=cfg_sha,
            expected_dataset_sha256=sha_b,
            work_dir=work_dir,
        )
        is None
    )
    assert (
        resolve_verified_checkpoint_for_run(
            run_cfg,
            work_dir=work_dir,
            drive_run_dir=drive_run_dir,
            data_dir=None,
            dataset_manifest=None,
            dataset_sha256=sha_b,
        )
        is None
    )
    samples, tokens, source = _resolve_training_telemetry(
        run_cfg,
        work_dir=work_dir,
        drive_run_dir=drive_run_dir,
        data_dir=None,
        dataset_manifest=None,
        dataset_sha256=sha_b,
        override_train_samples=None,
        override_tokens_trained=None,
    )
    assert samples is None
    assert tokens is None
    assert source == "missing"

    # 2. Bind local work_dir via run_manifest.json for dataset SHA B.
    _write_run_manifest_for_cfg(work_dir, run_cfg, dataset_sha256=sha_b, tokens_trained=4096)

    # 2a. Eval requests dataset SHA C -> MUST reject local checkpoint and run_manifest fallback.
    assert (
        resolve_verified_checkpoint_for_run(
            run_cfg,
            work_dir=work_dir,
            drive_run_dir=drive_run_dir,
            data_dir=None,
            dataset_manifest=None,
            dataset_sha256=sha_c,
        )
        is None
    )
    samples_c, tokens_c, source_c = _resolve_training_telemetry(
        run_cfg,
        work_dir=work_dir,
        drive_run_dir=drive_run_dir,
        data_dir=None,
        dataset_manifest=None,
        dataset_sha256=sha_c,
        override_train_samples=None,
        override_tokens_trained=None,
    )
    assert samples_c is None
    assert tokens_c is None
    assert source_c == "missing"

    # 2b. Eval requests modified config (different learning_rate -> different config SHA) -> REJECTED.
    other_stage = run_cfg.stage.model_copy(update={"learning_rate": run_cfg.stage.learning_rate * 2.0})
    other_cfg = run_cfg.model_copy(update={"stage": other_stage})
    assert _compute_config_sha256(other_cfg) != cfg_sha
    assert (
        resolve_verified_checkpoint_for_run(
            other_cfg,
            work_dir=work_dir,
            drive_run_dir=drive_run_dir,
            data_dir=None,
            dataset_manifest=None,
            dataset_sha256=sha_b,
        )
        is None
    )
    samples_cfg, tokens_cfg, source_cfg = _resolve_training_telemetry(
        other_cfg,
        work_dir=work_dir,
        drive_run_dir=drive_run_dir,
        data_dir=None,
        dataset_manifest=None,
        dataset_sha256=sha_b,
        override_train_samples=None,
        override_tokens_trained=None,
    )
    assert samples_cfg is None
    assert tokens_cfg is None
    assert source_cfg == "missing"

    # 2c. Eval requests different base revision -> REJECTED.
    other_model = run_cfg.model.model_copy(update={"revision": "a" * 40})
    other_rev_cfg = run_cfg.model_copy(update={"model": other_model})
    assert (
        resolve_verified_checkpoint_for_run(
            other_rev_cfg,
            work_dir=work_dir,
            drive_run_dir=drive_run_dir,
            data_dir=None,
            dataset_manifest=None,
            dataset_sha256=sha_b,
        )
        is None
    )

    # 2d. Exact match on dataset SHA B + config SHA + base revision -> ACCEPTED!
    resolved = resolve_verified_checkpoint_for_run(
        run_cfg,
        work_dir=work_dir,
        drive_run_dir=drive_run_dir,
        data_dir=None,
        dataset_manifest=None,
        dataset_sha256=sha_b,
    )
    assert resolved is not None
    res_dir, res_step, res_state, res_source, res_cfg_sha, res_ds_sha = resolved
    assert res_dir == ckpt_dir
    assert res_step == 2
    assert res_state["num_input_tokens_seen"] == 4096
    assert res_source == "local"
    assert res_cfg_sha == cfg_sha
    assert res_ds_sha == sha_b

    samples_ok, tokens_ok, source_ok = _resolve_training_telemetry(
        run_cfg,
        work_dir=work_dir,
        drive_run_dir=drive_run_dir,
        data_dir=None,
        dataset_manifest=None,
        dataset_sha256=sha_b,
        override_train_samples=None,
        override_tokens_trained=None,
    )
    assert samples_ok == 16
    assert tokens_ok == 4096
    assert source_ok == "trainer_state"


def test_local_checkpoint_meta_json_is_authoritative_and_run_manifest_fallback_is_strict(
    tmp_path: Path,
) -> None:
    """P2 #4: per-checkpoint checkpoint_meta.json cannot be bypassed by run_manifest.json; run_manifest fallback checks hashes."""
    run_cfg = _load_short_compare_run_cfg("qwen38_27b_official.yaml")
    cfg_sha = _compute_config_sha256(run_cfg)
    sha_a = "a" * 64
    sha_b = "b" * 64
    sha_c = "c" * 64

    # Part 1: checkpoint_meta.json has dataset SHA A, while run_manifest.json has SHA B.
    # Requesting SHA B must NOT accept the checkpoint whose own checkpoint_meta.json says SHA A!
    work_meta = tmp_path / "work_meta"
    ckpt_dir = _create_fake_local_checkpoint(
        work_meta / "checkpoints" / "checkpoint-4",
        base_repo_id=run_cfg.model.repo_id,
        base_revision=run_cfg.model.revision,
        step=4,
        tokens_trained=9999,
        train_samples=32,
    )
    (ckpt_dir / "checkpoint_meta.json").write_text(
        json.dumps(
            {
                "step": 4,
                "base_repo_id": run_cfg.model.repo_id,
                "base_revision": run_cfg.model.revision,
                "config_sha256": cfg_sha,
                "dataset_sha256": sha_a,
                "weight_identity": "lora_adapter_only",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _write_run_manifest_for_cfg(work_meta, run_cfg, dataset_sha256=sha_b, tokens_trained=5000)

    assert (
        resolve_verified_checkpoint_for_run(
            run_cfg,
            work_dir=work_meta,
            drive_run_dir=tmp_path / "empty_drive",
            data_dir=None,
            dataset_manifest=None,
            dataset_sha256=sha_b,
        )
        is None
    )
    # Matching SHA A via checkpoint_meta.json succeeds even though run_manifest has SHA B.
    resolved_a = resolve_verified_checkpoint_for_run(
        run_cfg,
        work_dir=work_meta,
        drive_run_dir=tmp_path / "empty_drive",
        data_dir=None,
        dataset_manifest=None,
        dataset_sha256=sha_a,
    )
    assert resolved_a is not None
    assert resolved_a.checkpoint_dir == ckpt_dir
    assert resolved_a.dataset_sha256 == sha_a

    # Part 2: run_manifest.json fallback (no checkpoints directory) strictly verifies config & dataset SHA256.
    work_manifest_only = tmp_path / "work_manifest_only"
    _write_run_manifest_for_cfg(
        work_manifest_only, run_cfg, dataset_sha256=sha_b, tokens_trained=8192
    )

    # Mismatched dataset SHA C -> rejected.
    _, tok_bad_ds, src_bad_ds = _resolve_training_telemetry(
        run_cfg,
        work_dir=work_manifest_only,
        drive_run_dir=tmp_path / "empty_drive",
        data_dir=None,
        dataset_manifest=None,
        dataset_sha256=sha_c,
        override_train_samples=None,
        override_tokens_trained=None,
    )
    assert tok_bad_ds is None
    assert src_bad_ds == "missing"

    # Mismatched config SHA -> rejected.
    diff_cfg = run_cfg.model_copy(
        update={"stage": run_cfg.stage.model_copy(update={"lora_r": run_cfg.stage.lora_r * 2})}
    )
    _, tok_bad_cfg, src_bad_cfg = _resolve_training_telemetry(
        diff_cfg,
        work_dir=work_manifest_only,
        drive_run_dir=tmp_path / "empty_drive",
        data_dir=None,
        dataset_manifest=None,
        dataset_sha256=sha_b,
        override_train_samples=None,
        override_tokens_trained=None,
    )
    assert tok_bad_cfg is None
    assert src_bad_cfg == "missing"

    # Exact match -> run_manifest fallback accepted.
    _, tok_ok, src_ok = _resolve_training_telemetry(
        run_cfg,
        work_dir=work_manifest_only,
        drive_run_dir=tmp_path / "empty_drive",
        data_dir=None,
        dataset_manifest=None,
        dataset_sha256=sha_b,
        override_train_samples=None,
        override_tokens_trained=None,
    )
    assert tok_ok == 8192
    assert "run_manifest" in src_ok


def test_resolve_verified_checkpoint_for_run_drive_verified_and_tamper_rejected(
    tmp_path: Path,
) -> None:
    """P2 #4: Drive SHA256-verified snapshot resolves on match and returns None on mismatch or tamper."""
    run_cfg = _load_short_compare_run_cfg("qwen38_27b_official.yaml")
    cfg_sha = _compute_config_sha256(run_cfg)
    sha_b = "b" * 64
    sha_c = "c" * 64

    src_ckpt = _create_fake_local_checkpoint(
        tmp_path / "staging_src" / "checkpoint-6",
        base_repo_id=run_cfg.model.repo_id,
        base_revision=run_cfg.model.revision,
        step=6,
        tokens_trained=12_345,
        train_samples=24,
    )
    drive_run_dir = tmp_path / "drive_run"
    snapshot_dir = sync_checkpoint_to_drive(
        local_ckpt_dir=src_ckpt,
        drive_run_dir=drive_run_dir,
        base_repo_id=run_cfg.model.repo_id,
        base_revision=run_cfg.model.revision,
        config_sha256=cfg_sha,
        dataset_sha256=sha_b,
        step=6,
    )
    empty_work = tmp_path / "empty_work"

    # 1. Exact match on revision + config_sha256 + dataset_sha256 -> returns Drive verified snapshot.
    resolved = resolve_verified_checkpoint_for_run(
        run_cfg,
        work_dir=empty_work,
        drive_run_dir=drive_run_dir,
        data_dir=None,
        dataset_manifest=None,
        dataset_sha256=sha_b,
    )
    assert resolved is not None
    assert resolved.checkpoint_dir == snapshot_dir
    assert resolved.step == 6
    assert resolved.source == "drive"
    assert resolved.config_sha256 == cfg_sha
    assert resolved.dataset_sha256 == sha_b
    assert resolved.trainer_state["num_input_tokens_seen"] == 12_345

    # 2. Dataset SHA mismatch -> returns None.
    assert (
        resolve_verified_checkpoint_for_run(
            run_cfg,
            work_dir=empty_work,
            drive_run_dir=drive_run_dir,
            data_dir=None,
            dataset_manifest=None,
            dataset_sha256=sha_c,
        )
        is None
    )

    # 3. Tamper 1 byte in adapter_model.safetensors on Drive -> SHA256 check fails -> returns None!
    adapter_path = snapshot_dir / "adapter_model.safetensors"
    original = bytearray(adapter_path.read_bytes())
    original[0] ^= 0xFF
    adapter_path.write_bytes(bytes(original))

    assert (
        resolve_verified_checkpoint_for_run(
            run_cfg,
            work_dir=empty_work,
            drive_run_dir=drive_run_dir,
            data_dir=None,
            dataset_manifest=None,
            dataset_sha256=sha_b,
        )
        is None
    )
    samples, tokens, source = _resolve_training_telemetry(
        run_cfg,
        work_dir=empty_work,
        drive_run_dir=drive_run_dir,
        data_dir=None,
        dataset_manifest=None,
        dataset_sha256=sha_b,
        override_train_samples=None,
        override_tokens_trained=None,
    )
    assert samples is None
    assert tokens is None
    assert source == "missing"


def test_local_checkpoint_with_hashed_checkpoint_meta_rejects_tamper(tmp_path: Path) -> None:
    """P2 #4: local checkpoint carrying files_sha256 in checkpoint_meta.json enforces full SHA256 integrity."""
    run_cfg = _load_short_compare_run_cfg("qwen38_27b_official.yaml")
    cfg_sha = _compute_config_sha256(run_cfg)
    sha_b = "b" * 64

    work_dir = tmp_path / "work_hashed_meta"
    ckpt_dir = _create_fake_local_checkpoint(
        work_dir / "checkpoints" / "checkpoint-3",
        base_repo_id=run_cfg.model.repo_id,
        base_revision=run_cfg.model.revision,
        step=3,
        tokens_trained=7777,
        train_samples=20,
    )
    hashes = verify_adapter_only_checkpoint(ckpt_dir)
    (ckpt_dir / "checkpoint_meta.json").write_text(
        json.dumps(
            {
                "step": 3,
                "base_repo_id": run_cfg.model.repo_id,
                "base_revision": run_cfg.model.revision,
                "config_sha256": cfg_sha,
                "dataset_sha256": sha_b,
                "weight_identity": "lora_adapter_only",
                "files_sha256": hashes,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    # Intact -> accepted even without run_manifest.json.
    resolved = resolve_verified_checkpoint_for_run(
        run_cfg,
        work_dir=work_dir,
        drive_run_dir=tmp_path / "empty_drive",
        dataset_sha256=sha_b,
    )
    assert resolved is not None
    assert resolved.checkpoint_dir == ckpt_dir
    assert resolved.source == "local"

    # Tamper 1 byte -> rejected!
    adapter_path = ckpt_dir / "adapter_model.safetensors"
    tampered = bytearray(adapter_path.read_bytes())
    tampered[0] ^= 0x01
    adapter_path.write_bytes(bytes(tampered))

    assert (
        resolve_verified_checkpoint_for_run(
            run_cfg,
            work_dir=work_dir,
            drive_run_dir=tmp_path / "empty_drive",
            dataset_sha256=sha_b,
        )
        is None
    )


def test_cli_eval_rejects_mismatched_local_dataset_sha_and_accepts_matching(
    tmp_path: Path,
) -> None:
    """P2 #4 CLI E2E: eval --write-compare-snapshot rejects local checkpoint trained on SHA B when SHA C is requested."""
    run_cfg = _load_short_compare_run_cfg("qwen38_27b_official.yaml")
    sha_b = "b" * 64
    sha_c = "c" * 64

    work_dir = tmp_path / "cli_work"
    _create_fake_local_checkpoint(
        work_dir / "checkpoints" / "checkpoint-2",
        base_repo_id=run_cfg.model.repo_id,
        base_revision=run_cfg.model.revision,
        step=2,
        tokens_trained=6144,
        train_samples=24,
    )
    _write_run_manifest_for_cfg(work_dir, run_cfg, dataset_sha256=sha_b, tokens_trained=6144)

    # Mismatched --dataset-sha256 C -> snapshot telemetry MUST be missing.
    mismatch_snap_path = tmp_path / "mismatch_snap.json"
    res_mismatch = runner.invoke(
        app,
        [
            "eval",
            "--model",
            str(CONFIGS_DIR / "models" / "qwen38_27b_official.yaml"),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_short_compare.yaml"),
            "--eval",
            str(CONFIGS_DIR / "eval" / "eval_v1.yaml"),
            "--work-dir",
            str(work_dir),
            "--drive-run-dir",
            str(tmp_path / "empty_drive"),
            "--dataset-sha256",
            sha_c,
            "--output-dir",
            str(tmp_path / "eval_mismatch"),
            "--mock",
            "--write-compare-snapshot",
            str(mismatch_snap_path),
        ],
    )
    assert res_mismatch.exit_code == 0, res_mismatch.output
    mismatch_snap = ModelEvalSnapshot.model_validate_json(
        mismatch_snap_path.read_text(encoding="utf-8")
    )
    assert mismatch_snap.actual_tokens_trained is None
    assert mismatch_snap.actual_train_samples is None
    assert mismatch_snap.training_stats_source == "missing"

    # Matching --dataset-sha256 B -> snapshot telemetry reads verified local trainer_state.json.
    match_snap_path = tmp_path / "match_snap.json"
    res_match = runner.invoke(
        app,
        [
            "eval",
            "--model",
            str(CONFIGS_DIR / "models" / "qwen38_27b_official.yaml"),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_short_compare.yaml"),
            "--eval",
            str(CONFIGS_DIR / "eval" / "eval_v1.yaml"),
            "--work-dir",
            str(work_dir),
            "--drive-run-dir",
            str(tmp_path / "empty_drive"),
            "--dataset-sha256",
            sha_b,
            "--output-dir",
            str(tmp_path / "eval_match"),
            "--mock",
            "--write-compare-snapshot",
            str(match_snap_path),
        ],
    )
    assert res_match.exit_code == 0, res_match.output
    match_snap = ModelEvalSnapshot.model_validate_json(
        match_snap_path.read_text(encoding="utf-8")
    )
    assert match_snap.actual_tokens_trained == 6144
    assert match_snap.actual_train_samples == 24
    assert match_snap.training_stats_source == "trainer_state"
