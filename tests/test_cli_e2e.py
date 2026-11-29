from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from aiinfra.cli import app
from aiinfra.colab_runners.notebook_gen import build_colab_notebook_dict
from aiinfra.config_schema import ColabTrainPinsConfig, load_yaml_model
from aiinfra.data_pipeline.schema import DatasetManifest
from aiinfra.evaluation.compare import ModelEvalSnapshot, SelectionDecision
from aiinfra.evaluation.runner import EvalReport

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"
COMMITTED_NOTEBOOK = REPO_ROOT / "notebooks" / "colab_runner.ipynb"

runner = CliRunner()


def _create_valid_adapter_checkpoint(
    ckpt_dir: Path,
    *,
    base_revision: str = "f8da4afee6ecfe80f98795d2685d1569a5a74a57",
    step: int = 10,
    payload: bytes = b"adapter-weights-v1",
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 32,
                "base_model_name_or_path": "Qwen/Qwen3.8-27B",
                "base_model_revision": base_revision,
            }
        ),
        encoding="utf-8",
    )
    (ckpt_dir / "adapter_model.safetensors").write_bytes(payload)
    (ckpt_dir / "optimizer.pt").write_bytes(b"opt:" + payload)
    (ckpt_dir / "scheduler.pt").write_bytes(b"sched:" + payload)
    (ckpt_dir / "rng_state.pth").write_bytes(b"rng:" + payload)
    (ckpt_dir / "trainer_state.json").write_text(
        json.dumps({"global_step": step, "base_revision": base_revision}),
        encoding="utf-8",
    )
    return ckpt_dir


def test_cli_help_lists_all_9_subcommands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0, result.output

    expected_subcommands = (
        "preflight",
        "prepare-data",
        "train",
        "sync",
        "restore",
        "eval",
        "export",
        "colab-launch",
        "generate-notebook",
    )
    for cmd in expected_subcommands:
        assert cmd in result.output, f"Missing subcommand {cmd!r} in --help output"

    module_help = subprocess.run(
        [sys.executable, "-m", "aiinfra", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert module_help.returncode == 0, module_help.stderr
    for cmd in expected_subcommands:
        assert cmd in module_help.stdout


def test_cli_preflight_zero_cost_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "preflight_out"
    result = runner.invoke(
        app,
        [
            "preflight",
            "--data",
            str(CONFIGS_DIR / "data" / "smoke_local.yaml"),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            "--output-dir",
            str(out_dir),
        ],
    )
    assert result.exit_code == 0, result.output

    summary = json.loads(result.output)
    assert summary["status"] == "passed"
    assert summary["zero_cost_offline"] is True
    assert summary["uv_lock_present"] is True
    assert summary["template_validation"]["all_valid"] is True
    assert summary["template_validation"]["samples_checked"] > 0
    assert summary["collator_check"]["batch_size"] > 0
    assert summary["collator_check"]["supervised_tokens"] > 0
    assert summary["notebook_sync"]["in_sync"] is True

    manifest_path = out_dir / "dataset_manifest.json"
    summary_path = out_dir / "preflight_summary.json"
    assert manifest_path.is_file()
    assert summary_path.is_file()

    manifest = DatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    assert manifest.leakage_violations == 0
    assert manifest.thinking_ratio >= 0.70
    assert manifest.total_kept > 0

    # Notebook default remote data config (sft_short_compare.yaml) must also pass preflight
    # zero-network by validating schema + running local smoke checks without HF downloads.
    remote_cfg_preflight = runner.invoke(
        app,
        [
            "preflight",
            "--data",
            str(CONFIGS_DIR / "data" / "sft_short_compare.yaml"),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_short_compare.yaml"),
        ],
    )
    assert remote_cfg_preflight.exit_code == 0, remote_cfg_preflight.output
    remote_summary = json.loads(remote_cfg_preflight.output)
    assert remote_summary["status"] == "passed"

    # Drifted notebook must fail preflight non-zero.
    drifted_nb = tmp_path / "drifted.ipynb"
    drifted_nb.write_text('{"cells": []}\n', encoding="utf-8")
    drifted_res = runner.invoke(
        app,
        [
            "preflight",
            "--data",
            str(CONFIGS_DIR / "data" / "smoke_local.yaml"),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            "--notebook-path",
            str(drifted_nb),
        ],
    )
    assert drifted_res.exit_code != 0


def test_cli_prepare_data_and_cpu_micro_smoke_train(tmp_path: Path) -> None:
    prepared_dir = tmp_path / "prepared"
    prep_res = runner.invoke(
        app,
        [
            "prepare-data",
            "--data",
            str(CONFIGS_DIR / "data" / "smoke_local.yaml"),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            "--output-dir",
            str(prepared_dir),
        ],
    )
    assert prep_res.exit_code == 0, prep_res.output
    assert (prepared_dir / "train.jsonl").is_file()
    assert (prepared_dir / "val.jsonl").is_file()
    assert (prepared_dir / "test.jsonl").is_file()
    assert (prepared_dir / "dataset_manifest.json").is_file()
    manifest = DatasetManifest.model_validate_json(
        (prepared_dir / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest.leakage_violations == 0
    assert manifest.thinking_ratio >= 0.70

    micro_work = tmp_path / "micro_work"
    micro_drive = tmp_path / "micro_drive"
    train_res = runner.invoke(
        app,
        [
            "train",
            "--model",
            str(CONFIGS_DIR / "models" / "qwen38_27b_official.yaml"),
            "--hardware",
            str(CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml"),
            "--storage",
            str(CONFIGS_DIR / "storage" / "drive_primary.yaml"),
            "--data",
            str(CONFIGS_DIR / "data" / "smoke_local.yaml"),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            "--data-dir",
            str(prepared_dir),
            "--work-dir",
            str(micro_work),
            "--drive-run-dir",
            str(micro_drive),
            "--sync-to-drive",
            "--cpu-micro-smoke",
            "--micro-steps",
            "2",
        ],
    )
    assert train_res.exit_code == 0, train_res.output
    payload = json.loads(train_res.output)
    assert payload["global_step"] == 2
    assert payload["verification_level"] == "cpu_micro_test"
    assert (micro_work / "run_manifest.json").is_file()
    assert (micro_work / "checkpoints" / "checkpoint-2" / "adapter_model.safetensors").is_file()
    assert (micro_drive / "checkpoint-2" / "checkpoint_meta.json").is_file()
    assert (micro_drive / "latest_verified.json").is_file()

    # Post-train notebook sync pattern (`sync --skip-if-verified`) succeeds cleanly.
    post_sync_res = runner.invoke(
        app,
        [
            "sync",
            "--model",
            str(CONFIGS_DIR / "models" / "qwen38_27b_official.yaml"),
            "--hardware",
            str(CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml"),
            "--storage",
            str(CONFIGS_DIR / "storage" / "drive_primary.yaml"),
            "--data",
            str(CONFIGS_DIR / "data" / "smoke_local.yaml"),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            "--work-dir",
            str(micro_work),
            "--drive-run-dir",
            str(micro_drive),
            "--skip-if-verified",
        ],
    )
    assert post_sync_res.exit_code == 0, post_sync_res.output
    assert json.loads(post_sync_res.output)["status"] == "already_verified"


def test_cli_sync_and_restore_roundtrip(tmp_path: Path) -> None:
    local_ckpt = _create_valid_adapter_checkpoint(
        tmp_path / "local" / "checkpoint-10",
        step=10,
        payload=b"step-10-weights",
    )
    drive_run = tmp_path / "drive" / "checkpoints" / "sft_smoke"

    sync_res = runner.invoke(
        app,
        [
            "sync",
            "--model",
            str(CONFIGS_DIR / "models" / "qwen38_27b_official.yaml"),
            "--hardware",
            str(CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml"),
            "--storage",
            str(CONFIGS_DIR / "storage" / "drive_primary.yaml"),
            "--data",
            str(CONFIGS_DIR / "data" / "smoke_local.yaml"),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            "--local-ckpt-dir",
            str(local_ckpt),
            "--drive-run-dir",
            str(drive_run),
            "--step",
            "10",
        ],
    )
    assert sync_res.exit_code == 0, sync_res.output
    sync_payload = json.loads(sync_res.output)
    assert sync_payload["status"] == "synced"
    assert sync_payload["step"] == 10
    expected_snapshot = drive_run / "checkpoint-10"
    assert Path(sync_payload["snapshot_path"]) == expected_snapshot
    assert (drive_run / "latest_verified.json").is_file()
    assert (expected_snapshot / "checkpoint_meta.json").is_file()

    restore_res = runner.invoke(
        app,
        [
            "restore",
            "--model",
            str(CONFIGS_DIR / "models" / "qwen38_27b_official.yaml"),
            "--hardware",
            str(CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml"),
            "--storage",
            str(CONFIGS_DIR / "storage" / "drive_primary.yaml"),
            "--data",
            str(CONFIGS_DIR / "data" / "smoke_local.yaml"),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            "--drive-run-dir",
            str(drive_run),
            "--require",
        ],
    )
    assert restore_res.exit_code == 0, restore_res.output
    restore_payload = json.loads(restore_res.output)
    assert restore_payload["status"] == "restored"
    assert Path(restore_payload["checkpoint_path"]) == expected_snapshot
    assert restore_payload["step"] == 10

    # Incompatible base revision (huihui vs official) with --require must exit non-zero.
    mismatch_res = runner.invoke(
        app,
        [
            "restore",
            "--model",
            str(CONFIGS_DIR / "models" / "qwen38_27b_huihui.yaml"),
            "--hardware",
            str(CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml"),
            "--storage",
            str(CONFIGS_DIR / "storage" / "drive_primary.yaml"),
            "--data",
            str(CONFIGS_DIR / "data" / "smoke_local.yaml"),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            "--drive-run-dir",
            str(drive_run),
            "--require",
        ],
    )
    assert mismatch_res.exit_code != 0

    # Re-syncing immutable step 10 without --skip-if-verified fails.
    dup_res = runner.invoke(
        app,
        [
            "sync",
            "--model",
            str(CONFIGS_DIR / "models" / "qwen38_27b_official.yaml"),
            "--hardware",
            str(CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml"),
            "--storage",
            str(CONFIGS_DIR / "storage" / "drive_primary.yaml"),
            "--data",
            str(CONFIGS_DIR / "data" / "smoke_local.yaml"),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            "--local-ckpt-dir",
            str(local_ckpt),
            "--drive-run-dir",
            str(drive_run),
            "--step",
            "10",
        ],
    )
    assert dup_res.exit_code != 0

    # Without --require, missing/incompatible checkpoint exits 0 cleanly (used on fresh Colab runs).
    optional_res = runner.invoke(
        app,
        [
            "restore",
            "--model",
            str(CONFIGS_DIR / "models" / "qwen38_27b_huihui.yaml"),
            "--hardware",
            str(CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml"),
            "--storage",
            str(CONFIGS_DIR / "storage" / "drive_primary.yaml"),
            "--data",
            str(CONFIGS_DIR / "data" / "smoke_local.yaml"),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            "--drive-run-dir",
            str(drive_run),
        ],
    )
    assert optional_res.exit_code == 0, optional_res.output
    optional_payload = json.loads(optional_res.output)
    assert optional_payload["status"] == "not_found"
    assert optional_payload["checkpoint_path"] is None


def test_cli_train_reports_honest_disabled_for_optional_dpo_grpo(tmp_path: Path) -> None:
    for stage_file, expected_stage in (
        ("dpo_optional.yaml", "dpo"),
        ("grpo_optional.yaml", "grpo"),
    ):
        res = runner.invoke(
            app,
            [
                "train",
                "--stage",
                str(CONFIGS_DIR / "stages" / stage_file),
            ],
        )
        assert res.exit_code == 0, res.output
        payload = json.loads(res.output)
        assert payload["stage"] == expected_stage
        assert payload["status"] == "disabled"
        assert payload["implemented"] is False

    enabled_dpo_yaml = tmp_path / "dpo_enabled.yaml"
    enabled_dpo_yaml.write_text(
        (CONFIGS_DIR / "stages" / "dpo_optional.yaml")
        .read_text(encoding="utf-8")
        .replace("enabled: false", "enabled: true"),
        encoding="utf-8",
    )
    enabled_res = runner.invoke(app, ["train", "--stage", str(enabled_dpo_yaml)])
    assert enabled_res.exit_code != 0
    enabled_payload = json.loads(enabled_res.output)
    assert enabled_payload["status"] == "not_implemented"
    assert enabled_payload["implemented"] is False


def test_cli_eval_mock_marks_real_and_formal_as_not_run(tmp_path: Path) -> None:
    eval_out = tmp_path / "eval_out"
    res = runner.invoke(
        app,
        [
            "eval",
            "--eval",
            str(CONFIGS_DIR / "eval" / "eval_v1.yaml"),
            "--output-dir",
            str(eval_out),
            "--mock",
        ],
    )
    assert res.exit_code == 0, res.output

    report_json_path = eval_out / "eval_report.json"
    report_md_path = eval_out / "eval_report.md"
    assert report_json_path.is_file()
    assert report_md_path.is_file()

    report = EvalReport.model_validate_json(report_json_path.read_text(encoding="utf-8"))
    assert report.verification_level == "offline_unit_mock"
    assert report.mock_format_checks.status == "completed"
    assert report.real_tool_tasks.status == "not_run"
    assert report.formal_benchmarks.status == "not_run"

    # Also verify --compare-official / --compare-huihui invokes fair selector cleanly.
    official_snap = ModelEvalSnapshot(
        model_name="qwen38_27b_official",
        model_repo="Qwen/Qwen3.8-27B",
        model_revision="f8da4afee6ecfe80f98795d2685d1569a5a74a57",
        eval_suite="configs/eval/eval_v1.yaml",
        train_samples=1500,
        token_budget=2000000,
        max_eval_new_tokens=1024,
        seed=42,
        security_score=0.80,
        coding_score=0.75,
        real_tool_score=0.70,
        refusal_balance_score=0.85,
        capability_retention_score=0.90,
        measured_cu_consumed=12.0,
        measured_tokens_per_sec=30.0,
    )
    huihui_snap = official_snap.model_copy(
        update={
            "model_name": "qwen38_27b_huihui",
            "model_repo": "huihui-ai/Huihui-Qwen3.8-27B-abliterated",
            "model_revision": "1" * 40,
            "security_score": 0.72,
            "real_tool_score": 0.65,
        }
    )
    official_path = tmp_path / "official.json"
    huihui_path = tmp_path / "huihui.json"
    decision_path = tmp_path / "selection_decision.json"
    official_path.write_text(official_snap.model_dump_json(indent=2), encoding="utf-8")
    huihui_path.write_text(huihui_snap.model_dump_json(indent=2), encoding="utf-8")

    compare_res = runner.invoke(
        app,
        [
            "eval",
            "--compare-official",
            str(official_path),
            "--compare-huihui",
            str(huihui_path),
            "--compare-stage",
            str(CONFIGS_DIR / "stages" / "sft_short_compare.yaml"),
            "--compare-output",
            str(decision_path),
        ],
    )
    assert compare_res.exit_code == 0, compare_res.output
    decision = SelectionDecision.model_validate_json(decision_path.read_text(encoding="utf-8"))
    assert decision.fairness_checks_passed is True
    assert decision.winner == "qwen38_27b_official"


def test_cli_export_dry_run_preflight_and_resource_enforcement() -> None:
    res = runner.invoke(
        app,
        [
            "export",
            "--export",
            str(CONFIGS_DIR / "export" / "export_v1.yaml"),
            "--dry-run-preflight",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["dry_run"] is True
    assert payload["plan"]["peak_temp_disk_gb"] == pytest.approx(120.0)
    assert payload["plan"]["required_host_ram_gb"] == pytest.approx(96.0)
    assert payload["plan"]["required_drive_free_gb"] == pytest.approx(88.0)

    low_ram_res = runner.invoke(
        app,
        [
            "export",
            "--export",
            str(CONFIGS_DIR / "export" / "export_v1.yaml"),
            "--dry-run-preflight",
            "--host-ram-gb",
            "16.0",
            "--gpu-vram-gb",
            "96.0",
            "--temp-disk-free-gb",
            "200.0",
            "--drive-free-gb",
            "200.0",
        ],
    )
    assert low_ram_res.exit_code != 0


def test_cli_generate_notebook_check_and_colab_launch_dry_run(tmp_path: Path) -> None:
    check_res = runner.invoke(
        app,
        [
            "generate-notebook",
            "--output",
            str(COMMITTED_NOTEBOOK),
            "--check",
        ],
    )
    assert check_res.exit_code == 0, check_res.output
    assert json.loads(check_res.output)["status"] == "in_sync"

    drifted = tmp_path / "drifted_notebook.ipynb"
    drifted.write_text('{"cells": []}\n', encoding="utf-8")
    drifted_res = runner.invoke(
        app,
        [
            "generate-notebook",
            "--output",
            str(drifted),
            "--check",
        ],
    )
    assert drifted_res.exit_code != 0

    regen_path = tmp_path / "regenerated.ipynb"
    regen_res = runner.invoke(
        app,
        [
            "generate-notebook",
            "--output",
            str(regen_path),
        ],
    )
    assert regen_res.exit_code == 0, regen_res.output
    assert regen_path.read_bytes() == COMMITTED_NOTEBOOK.read_bytes()

    launch_res = runner.invoke(
        app,
        [
            "colab-launch",
            "--hardware",
            str(CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml"),
            "--storage",
            str(CONFIGS_DIR / "storage" / "drive_primary.yaml"),
            "--session",
            "qwen38-dryrun",
            "--remote-cmd",
            "python -m aiinfra.cli preflight --data configs/data/smoke_local.yaml --stage configs/stages/sft_smoke.yaml",
            "--dry-run",
        ],
    )
    assert launch_res.exit_code == 0, launch_res.output
    launch_payload = json.loads(launch_res.output)
    assert launch_payload["mode"] == "dry_run"
    assert launch_payload["max_retries"] == 0
    cmds = launch_payload["commands"]
    assert len(cmds) == 3
    assert cmds[0] == ["colab", "new", "--gpu", "G4", "-s", "qwen38-dryrun"]
    assert cmds[1] == ["colab", "drivemount", "-s", "qwen38-dryrun", "/content/drive"]
    assert cmds[2][:4] == ["colab", "exec", "-s", "qwen38-dryrun"]
    assert "AIINFRA_CMD" in launch_payload["exec_stdin"]

    # Verify colab_train_pins.yaml includes all CLI runtime dependencies.
    pins = load_yaml_model(
        CONFIGS_DIR / "env" / "colab_train_pins.yaml", ColabTrainPinsConfig
    )
    for pkg in ("typer", "pydantic", "pyyaml", "pillow"):
        assert pkg in pins.packages, f"Missing CLI runtime pin {pkg!r} in colab_train_pins.yaml"

    # Verify notebook cell CLI invocations align 100% with cli.py flags.
    nb_dict = build_colab_notebook_dict()
    nb_source = "\n".join("".join(cell.get("source", [])) for cell in nb_dict["cells"])
    for expected_flag in ("--data", "--stage", "--model", "--hardware", "--storage"):
        assert expected_flag in nb_source
