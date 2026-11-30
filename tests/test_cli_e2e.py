from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
from typer.testing import CliRunner

import aiinfra.cli as cli_mod
from aiinfra.cli import app
from aiinfra.colab_runners.cli_launcher import load_colab_pip_install_specs
from aiinfra.colab_runners.hardware import HardwareProbe
from aiinfra.colab_runners.notebook_gen import build_colab_notebook_dict
from aiinfra.config_schema import ColabTrainPinsConfig, load_run_config, load_yaml_model
from aiinfra.data_pipeline.schema import CanonicalSample, ChatMessage, DatasetManifest
from aiinfra.evaluation.compare import ModelEvalSnapshot, SelectionDecision
from aiinfra.evaluation.runner import EvalReport
from aiinfra.export.merger import (
    MERGED_MANIFEST_FILENAME,
    MergeVerificationError,
    build_directory_integrity_manifest,
    verify_directory_integrity_manifest,
    verify_merged_multimodal_dir,
)
from aiinfra.templates.qwen38 import OfflineQwen38Tokenizer, tokenize_sample_with_labels
from aiinfra.training.backends import TrainableParamReport, UnslothBackend
from aiinfra.training.manifest import RunManifest
from aiinfra.training.sft import SftRunResult, _save_safetensors_file, run_sft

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


def test_cli_export_dry_run_preflight_and_resource_enforcement(tmp_path: Path) -> None:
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

    # Passing work-dir and drive-dir on the same filesystem reports combined 206.0 GB peak.
    same_fs_res = runner.invoke(
        app,
        [
            "export",
            "--export",
            str(CONFIGS_DIR / "export" / "export_v1.yaml"),
            "--work-dir",
            str(tmp_path / "work"),
            "--drive-dir",
            str(tmp_path / "drive"),
            "--dry-run-preflight",
        ],
    )
    assert same_fs_res.exit_code == 0, same_fs_res.output
    same_fs_payload = json.loads(same_fs_res.output)
    assert same_fs_payload["same_filesystem"] is True
    assert same_fs_payload["plan"]["peak_temp_disk_gb"] == pytest.approx(206.0)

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
    expected_pins = load_colab_pip_install_specs(CONFIGS_DIR / "env" / "colab_train_pins.yaml")
    assert len(cmds) == 4
    assert cmds[0] == ["colab", "new", "--gpu", "G4", "-s", "qwen38-dryrun"]
    assert cmds[1] == ["colab", "drivemount", "-s", "qwen38-dryrun", "/content/drive"]
    assert cmds[2] == ["colab", "install", "-s", "qwen38-dryrun", *expected_pins]
    assert cmds[3][:4] == ["colab", "exec", "-s", "qwen38-dryrun"]
    assert "AIINFRA_REPO_URL=https://github.com/Maximora-byte/AIInfra.git" in cmds[3]
    assert any(part.startswith("AIINFRA_GIT_COMMIT=") for part in cmds[3])
    assert "AIINFRA_WORK_DIR=/content/work" in cmds[3]
    assert "AIINFRA_CMD" in launch_payload["exec_stdin"]
    assert "AIINFRA_GIT_COMMIT" in launch_payload["exec_stdin"]
    assert "--no-deps" in launch_payload["exec_stdin"]
    assert "os.chdir" in launch_payload["exec_stdin"]

    bad_ref_res = runner.invoke(
        app,
        [
            "colab-launch",
            "--git-commit",
            "main",
            "--dry-run",
        ],
    )
    assert bad_ref_res.exit_code != 0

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


def test_cli_train_real_sft_uses_backend_tokenizer_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_tok = OfflineQwen38Tokenizer()
    token_offset = 10_000

    class _MockRealQwen38Tokenizer:
        pad_token_id = 151643
        eos_token_id = 151645
        vocab_size = 151936

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [tid + token_offset for tid in base_tok.encode(text, add_special_tokens=add_special_tokens)]

        def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
            unshifted = [tid - token_offset if tid >= token_offset else tid for tid in token_ids]
            return base_tok.decode(unshifted, skip_special_tokens=skip_special_tokens)

        def apply_chat_template(
            self,
            messages: Any,
            *,
            tools: Any = None,
            tokenize: bool = True,
            add_generation_prompt: bool = False,
            enable_thinking: bool = True,
            return_assistant_tokens_mask: bool = False,
            return_dict: bool = False,
        ) -> Any:
            out = base_tok.apply_chat_template(
                messages,
                tools=tools,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
                return_assistant_tokens_mask=return_assistant_tokens_mask,
                return_dict=return_dict,
            )
            if not tokenize:
                return out
            if isinstance(out, dict):
                out["input_ids"] = [tid + token_offset for tid in out["input_ids"]]
                return out
            return [tid + token_offset for tid in out]

    mock_processor = SimpleNamespace(tokenizer=_MockRealQwen38Tokenizer())

    class _FakeGpuBackend:
        name = "unsloth"

        def __init__(self) -> None:
            self.load_calls = 0

        def load_model_and_tokenizer(self, config: Any) -> tuple[Any, Any]:
            del config
            self.load_calls += 1
            return SimpleNamespace(tag="fake_27b_model"), mock_processor

        def apply_lora(self, model: Any, config: Any) -> tuple[Any, list[str], TrainableParamReport]:
            del model, config
            return (
                SimpleNamespace(tag="fake_peft"),
                ["model.language_model.layers.0.linear_attn.in_proj_qkv"],
                TrainableParamReport(
                    trainable_param_count=128,
                    total_param_count=1024,
                    trainable_param_names=["model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A"],
                    vision_trainable_params=[],
                    deltanet_layers_covered=[0],
                    attention_layers_covered=[1],
                    mlp_layers_covered=[0, 1],
                ),
            )

    fake_backend = _FakeGpuBackend()
    monkeypatch.setattr(cli_mod, "get_backend", lambda name: fake_backend)
    monkeypatch.setattr(
        cli_mod,
        "probe_hardware",
        lambda temp_dir, drive_dir=None: HardwareProbe(
            gpu_name="NVIDIA RTX PRO 6000 Blackwell (G4)",
            gpu_vram_gb=96.0,
            host_ram_gb=128.0,
            temp_disk_free_gb=300.0,
            drive_free_gb=250.0,
        ),
    )

    captured: dict[str, Any] = {}

    def _fake_run_sft(
        *,
        config: Any,
        train_examples: Any,
        eval_examples: Any,
        work_dir: Path,
        pad_token_id: int,
        resume_from: Path | None = None,
        on_checkpoint_saved: Any = None,
        backend: Any = None,
        dataset_manifest_sha256: str | None = None,
    ) -> SftRunResult:
        del resume_from, on_checkpoint_saved
        # Simulate run_sft loading model/tokenizer from the passed cached backend.
        backend.load_model_and_tokenizer(config)
        captured["pad_token_id"] = pad_token_id
        captured["train_examples"] = train_examples
        captured["eval_examples"] = eval_examples
        captured["backend"] = backend
        captured["dataset_manifest_sha256"] = dataset_manifest_sha256
        manifest_path = work_dir / "run_manifest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text("{}", encoding="utf-8")
        return SftRunResult(
            run_id=config.stage.run_name,
            global_step=2,
            final_loss=0.42,
            final_lr=2e-5,
            checkpoint_dirs=[],
            manifest_path=str(manifest_path),
            verification_level="mock_only",
        )

    monkeypatch.setattr(cli_mod, "run_sft", _fake_run_sft)

    work_dir = tmp_path / "gpu_train_work"
    res = runner.invoke(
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
            "--work-dir",
            str(work_dir),
        ],
    )
    assert res.exit_code == 0, res.output
    assert fake_backend.load_calls == 1
    assert captured["pad_token_id"] == 151643
    assert isinstance(captured["dataset_manifest_sha256"], str)
    assert len(captured["dataset_manifest_sha256"]) == 64
    assert len(captured["train_examples"]) > 0
    for ex in captured["train_examples"]:
        assert all(tid >= token_offset for tid in ex.input_ids)
        assert any(lbl >= token_offset for lbl in ex.labels if lbl != -100)


def test_cli_train_fresh_run_probes_existing_drive_root_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    drive_root = tmp_path / "mounted_drive"
    drive_root.mkdir()
    assert not (drive_root / "checkpoints" / "qwen38_27b_official" / "sft_smoke").exists()

    storage_yaml = tmp_path / "storage_fresh.yaml"
    storage_yaml.write_text(
        (
            f'drive_root: "{drive_root.as_posix()}"\n'
            f'temp_work_root: "{(tmp_path / "work").as_posix()}"\n'
            "min_drive_free_gb: 100.0\n"
            "hf_publish:\n"
            "  enabled: false\n"
            "  repo_id: null\n"
            "  private: true\n"
        ),
        encoding="utf-8",
    )

    probed_drive_dirs: list[Path | None] = []

    def _recording_probe(temp_dir: Path, drive_dir: Path | None = None) -> HardwareProbe:
        del temp_dir
        probed_drive_dirs.append(drive_dir)
        return HardwareProbe(
            gpu_name="NVIDIA RTX PRO 6000 Blackwell (G4)",
            gpu_vram_gb=96.0,
            host_ram_gb=128.0,
            temp_disk_free_gb=300.0,
            drive_free_gb=12.0,
        )

    monkeypatch.setattr(cli_mod, "probe_hardware", _recording_probe)

    res = runner.invoke(
        app,
        [
            "train",
            "--model",
            str(CONFIGS_DIR / "models" / "qwen38_27b_official.yaml"),
            "--hardware",
            str(CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml"),
            "--storage",
            str(storage_yaml),
            "--data",
            str(CONFIGS_DIR / "data" / "smoke_local.yaml"),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
        ],
    )
    assert res.exit_code != 0
    assert probed_drive_dirs == [drive_root]
    assert "drive" in res.output.lower()


def test_cli_export_stages_f16_in_work_dir_cleans_intermediates_and_honors_drive_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_dir = tmp_path / "base_qwen38"
    base_dir.mkdir(parents=True)
    (base_dir / "config.json").write_text('{"model_type":"qwen3_8"}', encoding="utf-8")
    (base_dir / "tokenizer_config.json").write_text(
        '{"chat_template":"{% for m in messages %}{{ m.content }}{% endfor %}"}',
        encoding="utf-8",
    )
    (base_dir / "preprocessor_config.json").write_text('{"processor_class":"Qwen3_8Processor"}', encoding="utf-8")
    _save_safetensors_file(
        {
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.ones((2, 2)),
            "visual.blocks.0.attn.qkv.weight": torch.ones((2, 2)),
        },
        base_dir / "model.safetensors",
    )

    custom_drive = tmp_path / "custom_drive"
    drive_ckpt_run = custom_drive / "checkpoints" / "qwen38_27b_official" / "sft_smoke"
    local_ckpt = _create_valid_adapter_checkpoint(tmp_path / "local_ckpt" / "checkpoint-10", step=10)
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
            str(drive_ckpt_run),
            "--step",
            "10",
        ],
    )
    assert sync_res.exit_code == 0, sync_res.output

    llama_cpp_dir = tmp_path / "llama.cpp"
    llama_cpp_dir.mkdir()
    (llama_cpp_dir / "convert_hf_to_gguf.py").write_text("# stub\n", encoding="utf-8")
    quantize_bin = llama_cpp_dir / "llama-quantize"
    quantize_bin.write_text("# stub\n", encoding="utf-8")

    def _fake_merge(base_model_dir: Path, adapter_dir: Path, output_dir: Path):
        assert adapter_dir == drive_ckpt_run / "checkpoint-10"
        shutil.copytree(base_model_dir, output_dir, dirs_exist_ok=True)
        return verify_merged_multimodal_dir(output_dir)

    monkeypatch.setattr(cli_mod, "merge_lora_preserving_multimodal", _fake_merge)

    seen_f16_outfiles: list[Path] = []
    real_subprocess_run = subprocess.run

    def _fake_subprocess_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if len(cmd) >= 2 and Path(cmd[0]).name == "git":
            return subprocess.CompletedProcess(cmd, 0, stdout="b4812abc\n", stderr="")
        if len(cmd) >= 4 and Path(cmd[1]).name == "convert_hf_to_gguf.py":
            outfile = Path(cmd[cmd.index("--outfile") + 1])
            outfile.parent.mkdir(parents=True, exist_ok=True)
            if "--mmproj" in cmd:
                outfile.write_bytes(b"MMPROJ-F16")
            else:
                seen_f16_outfiles.append(outfile)
                outfile.write_bytes(b"INTERMEDIATE-F16-GGUF")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd and Path(cmd[0]) == quantize_bin:
            in_f16 = Path(cmd[1])
            out_quant = Path(cmd[2])
            assert in_f16.is_file()
            out_quant.parent.mkdir(parents=True, exist_ok=True)
            out_quant.write_bytes(f"QUANT-{cmd[3]}".encode("utf-8"))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return real_subprocess_run(cmd, *args, **kwargs)

    monkeypatch.setattr(cli_mod.subprocess, "run", _fake_subprocess_run)

    work_cleanup = tmp_path / "work_cleanup"
    res_cleanup = runner.invoke(
        app,
        [
            "export",
            "--export",
            str(CONFIGS_DIR / "export" / "export_v1.yaml"),
            "--drive-dir",
            str(custom_drive),
            "--work-dir",
            str(work_cleanup),
            "--base-model-dir",
            str(base_dir),
            "--llama-cpp-dir",
            str(llama_cpp_dir),
            "--host-ram-gb",
            "128.0",
            "--gpu-vram-gb",
            "96.0",
            "--temp-disk-free-gb",
            "220.0",
            "--drive-free-gb",
            "200.0",
        ],
    )
    assert res_cleanup.exit_code == 0, res_cleanup.output
    payload_cleanup = json.loads(res_cleanup.output)
    assert payload_cleanup["status"] == "exported_pending_real_load_smoke"
    assert payload_cleanup["export_report"]["verified"] is False

    export_drive_dir = custom_drive / "exports" / "qwen38_27b_official" / "sft_smoke"
    assert (export_drive_dir / "export_report.json").is_file()
    assert (export_drive_dir / "merged_bf16").is_dir()
    assert not (work_cleanup / "merged_bf16").exists()
    drive_names = {p.name for p in export_drive_dir.iterdir()}
    assert "merged_bf16-Q4_K_M.gguf" in drive_names
    assert "merged_bf16-IQ3_M.gguf" in drive_names
    assert "mmproj-merged_bf16-F16.gguf" in drive_names
    assert "merged_bf16-F16.gguf" not in drive_names

    assert len(seen_f16_outfiles) == 1
    assert seen_f16_outfiles[0].is_relative_to(work_cleanup)
    assert not seen_f16_outfiles[0].exists()

    # With cleanup_intermediates=False, intermediate F16 GGUF stays in work_dir staging (never Drive).
    no_cleanup_yaml = tmp_path / "export_keep_intermediates.yaml"
    no_cleanup_yaml.write_text(
        (CONFIGS_DIR / "export" / "export_v1.yaml")
        .read_text(encoding="utf-8")
        .replace("cleanup_intermediates: true", "cleanup_intermediates: false"),
        encoding="utf-8",
    )
    seen_f16_outfiles.clear()
    work_keep = tmp_path / "work_keep"
    export_keep_dir = tmp_path / "exports_keep"
    res_keep = runner.invoke(
        app,
        [
            "export",
            "--export",
            str(no_cleanup_yaml),
            "--drive-dir",
            str(custom_drive),
            "--work-dir",
            str(work_keep),
            "--output-dir",
            str(export_keep_dir),
            "--base-model-dir",
            str(base_dir),
            "--llama-cpp-dir",
            str(llama_cpp_dir),
            "--host-ram-gb",
            "128.0",
            "--gpu-vram-gb",
            "96.0",
            "--temp-disk-free-gb",
            "270.0",
            "--drive-free-gb",
            "200.0",
        ],
    )
    assert res_keep.exit_code == 0, res_keep.output
    assert (work_keep / "merged_bf16").is_dir()
    assert (export_keep_dir / "merged_bf16").is_dir()
    assert len(seen_f16_outfiles) == 1
    assert seen_f16_outfiles[0].is_relative_to(work_keep)
    assert seen_f16_outfiles[0].is_file()
    assert not (export_keep_dir / "merged_bf16-F16.gguf").exists()


def test_cached_training_backend_verification_level_unwrapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_run_config(
        model_path=CONFIGS_DIR / "models" / "qwen38_27b_official.yaml",
        hardware_path=CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml",
        storage_path=CONFIGS_DIR / "storage" / "drive_primary.yaml",
        data_path=CONFIGS_DIR / "data" / "smoke_local.yaml",
        stage_path=CONFIGS_DIR / "stages" / "sft_smoke.yaml",
    )
    tok = OfflineQwen38Tokenizer()
    sample = CanonicalSample(
        sample_id="unwrap-1",
        group_id="grp-unwrap-1",
        source_repo="local/unwrap",
        source_revision="f8da4afee6ecfe80f98795d2685d1569a5a74a57",
        domain="coding",
        enable_thinking=False,
        messages=[
            ChatMessage(role="user", content="Ping"),
            ChatMessage(role="assistant", content="Pong"),
        ],
    )
    examples = [tokenize_sample_with_labels(sample, tok, max_seq_length=256)]

    class _FakeTrainerCallback:
        pass

    class _FakeSFTConfig:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class _FakeSFTTrainer:
        def __init__(self, **kwargs: Any) -> None:
            self.state = SimpleNamespace(global_step=1, log_history=[{"learning_rate": 2e-5}])

        def train(self, resume_from_checkpoint: str | None = None) -> SimpleNamespace:
            del resume_from_checkpoint
            return SimpleNamespace(global_step=1, training_loss=0.25)

    fake_trl = ModuleType("trl")
    fake_trl.SFTConfig = _FakeSFTConfig  # type: ignore[attr-defined]
    fake_trl.SFTTrainer = _FakeSFTTrainer  # type: ignore[attr-defined]
    fake_transformers = ModuleType("transformers")
    fake_transformers.TrainerCallback = _FakeTrainerCallback  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "trl", fake_trl)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    dummy_report = TrainableParamReport(
        trainable_param_count=64,
        total_param_count=512,
        trainable_param_names=["model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A"],
        vision_trainable_params=[],
        deltanet_layers_covered=[0],
        attention_layers_covered=[1],
        mlp_layers_covered=[0, 1],
    )

    unsloth_backend = UnslothBackend()
    monkeypatch.setattr(
        unsloth_backend,
        "load_model_and_tokenizer",
        lambda c: (SimpleNamespace(tag="unsloth_model"), SimpleNamespace(tokenizer=tok)),
    )
    monkeypatch.setattr(
        unsloth_backend,
        "apply_lora",
        lambda m, c: (
            SimpleNamespace(tag="unsloth_peft"),
            ["model.language_model.layers.0.linear_attn.in_proj_qkv"],
            dummy_report,
        ),
    )

    class _FakeNonUnslothBackend:
        name = "unsloth"

        def load_model_and_tokenizer(self, config: Any) -> tuple[Any, Any]:
            del config
            return SimpleNamespace(tag="fake_model"), SimpleNamespace(tokenizer=tok)

        def apply_lora(self, model: Any, config: Any) -> tuple[Any, list[str], TrainableParamReport]:
            del model, config
            return (
                SimpleNamespace(tag="fake_peft"),
                ["model.language_model.layers.0.linear_attn.in_proj_qkv"],
                dummy_report,
            )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(name="NVIDIA RTX PRO 6000", total_memory=96 * (1024**3)),
    )

    # 1. _CachedTrainingBackend(UnslothBackend) + CUDA available -> colab_gpu_run
    cached_unsloth = cli_mod._CachedTrainingBackend(unsloth_backend)
    assert cached_unsloth.unwrapped_backend is unsloth_backend
    res_gpu = run_sft(
        config=cfg,
        train_examples=examples,
        eval_examples=[],
        work_dir=tmp_path / "cached_unsloth_gpu",
        pad_token_id=tok.pad_token_id,
        backend=cached_unsloth,
    )
    assert res_gpu.verification_level == "colab_gpu_run"
    manifest_gpu = RunManifest.model_validate_json(
        Path(res_gpu.manifest_path).read_text(encoding="utf-8")
    )
    assert manifest_gpu.verification_level == "colab_gpu_run"

    # 2. _CachedTrainingBackend(non-UnslothBackend) + CUDA available -> mock_only
    cached_fake = cli_mod._CachedTrainingBackend(_FakeNonUnslothBackend())
    res_fake = run_sft(
        config=cfg,
        train_examples=examples,
        eval_examples=[],
        work_dir=tmp_path / "cached_fake_gpu",
        pad_token_id=tok.pad_token_id,
        backend=cached_fake,
    )
    assert res_fake.verification_level == "mock_only"
    manifest_fake = RunManifest.model_validate_json(
        Path(res_fake.manifest_path).read_text(encoding="utf-8")
    )
    assert manifest_fake.verification_level == "mock_only"

    # 3. _CachedTrainingBackend(UnslothBackend) + CUDA unavailable -> mock_only
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    res_cpu = run_sft(
        config=cfg,
        train_examples=examples,
        eval_examples=[],
        work_dir=tmp_path / "cached_unsloth_cpu",
        pad_token_id=tok.pad_token_id,
        backend=cached_unsloth,
    )
    assert res_cpu.verification_level == "mock_only"


def test_cli_sync_skip_if_verified_with_zero_local_checkpoints(tmp_path: Path) -> None:
    local_ckpt = _create_valid_adapter_checkpoint(
        tmp_path / "seed_local" / "checkpoint-10",
        step=10,
        payload=b"step-10-weights",
    )
    drive_run = tmp_path / "drive" / "checkpoints" / "sft_smoke"
    seed_sync = runner.invoke(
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
    assert seed_sync.exit_code == 0, seed_sync.output

    # 1. Fresh work_dir with zero local checkpoints + --skip-if-verified succeeds against Drive.
    empty_work = tmp_path / "fresh_work"
    res_no_dir = runner.invoke(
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
            str(empty_work),
            "--drive-run-dir",
            str(drive_run),
            "--skip-if-verified",
        ],
    )
    assert res_no_dir.exit_code == 0, res_no_dir.output
    payload_no_dir = json.loads(res_no_dir.output)
    assert payload_no_dir["status"] == "already_verified"
    assert Path(payload_no_dir["checkpoint_dir"]) == drive_run / "checkpoint-10"
    assert payload_no_dir["step"] == 10

    # 2. Empty work_dir/checkpoints directory (0 checkpoint-* subdirs) also resolves Drive cleanly.
    (empty_work / "checkpoints").mkdir(parents=True)
    res_empty_ckpts = runner.invoke(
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
            str(empty_work),
            "--drive-run-dir",
            str(drive_run),
            "--skip-if-verified",
        ],
    )
    assert res_empty_ckpts.exit_code == 0, res_empty_ckpts.output
    assert json.loads(res_empty_ckpts.output)["status"] == "already_verified"

    # 3. Without --skip-if-verified, zero local checkpoints still fails cleanly.
    res_no_flag = runner.invoke(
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
            str(empty_work),
            "--drive-run-dir",
            str(drive_run),
        ],
    )
    assert res_no_flag.exit_code != 0

    # 4. With --skip-if-verified and no compatible Drive snapshot (empty Drive or mismatched model), fails cleanly.
    res_empty_drive = runner.invoke(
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
            str(empty_work),
            "--drive-run-dir",
            str(tmp_path / "missing_drive"),
            "--skip-if-verified",
        ],
    )
    assert res_empty_drive.exit_code != 0

    res_mismatch = runner.invoke(
        app,
        [
            "sync",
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
            "--work-dir",
            str(empty_work),
            "--drive-run-dir",
            str(drive_run),
            "--skip-if-verified",
        ],
    )
    assert res_mismatch.exit_code != 0


def test_cli_dataset_manifest_and_sha256_parity_across_sync_train_and_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    manifest_file = prepared_dir / "dataset_manifest.json"
    official_run_cfg = load_run_config(
        model_path=CONFIGS_DIR / "models" / "qwen38_27b_official.yaml",
        hardware_path=CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml",
        storage_path=CONFIGS_DIR / "storage" / "drive_primary.yaml",
        data_path=CONFIGS_DIR / "data" / "smoke_local.yaml",
        stage_path=CONFIGS_DIR / "stages" / "sft_smoke.yaml",
    )
    manifest_sha = cli_mod._resolve_dataset_sha256(
        official_run_cfg, dataset_manifest_path=manifest_file
    )
    assert manifest_sha != hashlib.sha256(manifest_file.read_bytes()).hexdigest()

    drive_root = tmp_path / "drive_root"
    drive_run = drive_root / "checkpoints" / "qwen38_27b_official" / "sft_smoke"
    work_1 = tmp_path / "work_step1"

    # 1. Step 1 synced with --dataset-manifest binds dataset_manifest_sha256 in RunManifest & Drive meta.
    train_1 = runner.invoke(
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
            "--dataset-manifest",
            str(manifest_file),
            "--work-dir",
            str(work_1),
            "--drive-run-dir",
            str(drive_run),
            "--sync-to-drive",
            "--cpu-micro-smoke",
            "--micro-steps",
            "1",
        ],
    )
    assert train_1.exit_code == 0, train_1.output
    run_manifest_1 = RunManifest.model_validate_json(
        (work_1 / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert run_manifest_1.dataset_manifest_sha256 == manifest_sha
    ckpt1_meta = json.loads((drive_run / "checkpoint-1" / "checkpoint_meta.json").read_text(encoding="utf-8"))
    assert ckpt1_meta["dataset_sha256"] == manifest_sha

    # 2. train --resume with matching --dataset-manifest finds checkpoint-1 and writes step 2 manifest.
    work_2 = tmp_path / "work_step2"
    train_2 = runner.invoke(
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
            "--dataset-manifest",
            str(manifest_file),
            "--work-dir",
            str(work_2),
            "--drive-run-dir",
            str(drive_run),
            "--resume",
            "--sync-to-drive",
            "--cpu-micro-smoke",
            "--micro-steps",
            "2",
        ],
    )
    assert train_2.exit_code == 0, train_2.output
    train_2_payload = json.loads(train_2.output)
    assert train_2_payload["global_step"] == 2
    assert Path(train_2_payload["resumed_from"]) == drive_run / "checkpoint-1"
    run_manifest_2 = RunManifest.model_validate_json(
        (work_2 / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert run_manifest_2.dataset_manifest_sha256 == manifest_sha

    # 3. export --export-config --dataset-manifest resolves Drive checkpoint-2; omitting --dataset-manifest fails.
    base_dir = tmp_path / "base_qwen38"
    base_dir.mkdir(parents=True)
    (base_dir / "config.json").write_text('{"model_type":"qwen3_8"}', encoding="utf-8")
    (base_dir / "tokenizer_config.json").write_text(
        '{"chat_template":"{% for m in messages %}{{ m.content }}{% endfor %}"}',
        encoding="utf-8",
    )
    (base_dir / "preprocessor_config.json").write_text('{"processor_class":"Qwen3_8Processor"}', encoding="utf-8")
    _save_safetensors_file(
        {
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.ones((2, 2)),
            "visual.blocks.0.attn.qkv.weight": torch.ones((2, 2)),
        },
        base_dir / "model.safetensors",
    )

    def _fake_merge(base_model_dir: Path, adapter_dir: Path, output_dir: Path):
        shutil.copytree(base_model_dir, output_dir, dirs_exist_ok=True)
        return verify_merged_multimodal_dir(output_dir)

    monkeypatch.setattr(cli_mod, "merge_lora_preserving_multimodal", _fake_merge)

    export_no_manifest = runner.invoke(
        app,
        [
            "export",
            "--export-config",
            str(CONFIGS_DIR / "export" / "export_v1.yaml"),
            "--drive-dir",
            str(drive_root),
            "--work-dir",
            str(tmp_path / "work_exp_fail"),
            "--base-model-dir",
            str(base_dir),
            "--merge-only",
            "--host-ram-gb",
            "128.0",
            "--gpu-vram-gb",
            "96.0",
            "--temp-disk-free-gb",
            "200.0",
            "--drive-free-gb",
            "200.0",
        ],
    )
    assert export_no_manifest.exit_code != 0

    export_with_manifest = runner.invoke(
        app,
        [
            "export",
            "--export-config",
            str(CONFIGS_DIR / "export" / "export_v1.yaml"),
            "--dataset-manifest",
            str(manifest_file),
            "--drive-dir",
            str(drive_root),
            "--work-dir",
            str(tmp_path / "work_exp_ok"),
            "--base-model-dir",
            str(base_dir),
            "--merge-only",
            "--host-ram-gb",
            "128.0",
            "--gpu-vram-gb",
            "96.0",
            "--temp-disk-free-gb",
            "220.0",
            "--drive-free-gb",
            "200.0",
        ],
    )
    assert export_with_manifest.exit_code == 0, export_with_manifest.output
    assert json.loads(export_with_manifest.output)["status"] == "merged_only"

    # 4. --dataset-sha256 override parity across train -> RunManifest -> export.
    explicit_sha = "e" * 64
    drive_root_sha = tmp_path / "drive_root_sha"
    work_sha = tmp_path / "work_sha"
    train_sha = runner.invoke(
        app,
        [
            "train",
            "--data",
            str(CONFIGS_DIR / "data" / "smoke_local.yaml"),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            "--data-dir",
            str(prepared_dir),
            "--dataset-sha256",
            explicit_sha,
            "--work-dir",
            str(work_sha),
            "--drive-run-dir",
            str(drive_root_sha / "checkpoints" / "qwen38_27b_official" / "sft_smoke"),
            "--sync-to-drive",
            "--cpu-micro-smoke",
            "--micro-steps",
            "1",
        ],
    )
    assert train_sha.exit_code == 0, train_sha.output
    sha_manifest = RunManifest.model_validate_json(
        (work_sha / "run_manifest.json").read_text(encoding="utf-8")
    )
    assert sha_manifest.dataset_manifest_sha256 == explicit_sha

    export_with_sha = runner.invoke(
        app,
        [
            "export",
            "--export-config",
            str(CONFIGS_DIR / "export" / "export_v1.yaml"),
            "--dataset-sha256",
            explicit_sha,
            "--drive-dir",
            str(drive_root_sha),
            "--work-dir",
            str(tmp_path / "work_exp_sha"),
            "--base-model-dir",
            str(base_dir),
            "--merge-only",
            "--host-ram-gb",
            "128.0",
            "--gpu-vram-gb",
            "96.0",
            "--temp-disk-free-gb",
            "220.0",
            "--drive-free-gb",
            "200.0",
        ],
    )
    assert export_with_sha.exit_code == 0, export_with_sha.output
    assert json.loads(export_with_sha.output)["status"] == "merged_only"


def test_cli_live_runs_block_unverified_abbreviated_and_placeholder_configs_upfront(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    verified_model = (CONFIGS_DIR / "models" / "qwen38_27b_official.yaml").read_text(encoding="utf-8")

    bad_model_unverified_rev = tmp_path / "bad_model_unverified_rev.yaml"
    bad_model_unverified_rev.write_text(
        (
            'name: "bad_rev"\n'
            'repo_id: "Qwen/Qwen3.8-27B"\n'
            'revision: "f8da4afee6ecfe80f98795d2685d1569a5a74a57"\n'
            "revision_verified: false\n"
            'template_source: "Qwen/Qwen3.8-27B@f8da4afee6ecfe80f98795d2685d1569a5a74a57:chat_template.jinja"\n'
            'template_sha256: "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"\n'
            "template_sha256_verified: true\n"
            'backend: "unsloth"\n'
        ),
        encoding="utf-8",
    )

    bad_model_unverified_tmpl = tmp_path / "bad_model_unverified_tmpl.yaml"
    bad_model_unverified_tmpl.write_text(
        (
            'name: "bad_tmpl"\n'
            'repo_id: "Qwen/Qwen3.8-27B"\n'
            'revision: "f8da4afee6ecfe80f98795d2685d1569a5a74a57"\n'
            "revision_verified: true\n"
            'template_source: "Qwen/Qwen3.8-27B@f8da4afee6ecfe80f98795d2685d1569a5a74a57:chat_template.jinja"\n'
            'template_sha256: "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"\n'
            "template_sha256_verified: false\n"
            'backend: "unsloth"\n'
        ),
        encoding="utf-8",
    )

    bad_model_abbrev = tmp_path / "bad_model_abbrev.yaml"
    bad_model_abbrev.write_text(
        (
            'name: "bad_abbrev"\n'
            'repo_id: "Qwen/Qwen3.8-27B"\n'
            'revision: "f8da4af"\n'
            "revision_verified: true\n"
            'template_source: "Qwen/Qwen3.8-27B@f8da4af:chat_template.jinja"\n'
            'template_sha256: "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"\n'
            "template_sha256_verified: true\n"
            'backend: "unsloth"\n'
        ),
        encoding="utf-8",
    )

    bad_model_placeholder = tmp_path / "bad_model_placeholder.yaml"
    bad_model_placeholder.write_text(
        (
            'name: "bad_placeholder"\n'
            'repo_id: "Qwen/Qwen3.8-27B"\n'
            f'revision: "{"1" * 40}"\n'
            "revision_verified: true\n"
            'template_source: "Qwen/Qwen3.8-27B:chat_template.jinja"\n'
            'template_sha256: "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"\n'
            "template_sha256_verified: true\n"
            'backend: "unsloth"\n'
        ),
        encoding="utf-8",
    )

    bad_data_unverified = tmp_path / "bad_data_unverified.yaml"
    bad_data_unverified.write_text(
        (
            'name: "bad_remote_data"\n'
            "sources:\n"
            '  - name: "swe_smith_trajectories"\n'
            '    repo_id: "SWE-bench/SWE-smith-trajectories"\n'
            '    revision: "08e109b4a59eaeebf80e4675cd125d42e7ac99a4"\n'
            "    revision_verified: false\n"
            '    domain: "coding"\n'
        ),
        encoding="utf-8",
    )

    bad_data_placeholder = tmp_path / "bad_data_placeholder.yaml"
    bad_data_placeholder.write_text(
        (
            'name: "bad_remote_placeholder"\n'
            "sources:\n"
            '  - name: "swe_smith_trajectories"\n'
            '    repo_id: "SWE-bench/SWE-smith-trajectories"\n'
            f'    revision: "{"1" * 40}"\n'
            "    revision_verified: true\n"
            '    domain: "coding"\n'
        ),
        encoding="utf-8",
    )

    valid_model_path = tmp_path / "valid_model.yaml"
    valid_model_path.write_text(verified_model, encoding="utf-8")

    # Track that GPU probe / backend load / HF load_dataset / merge / colab new NEVER execute.
    probe_calls = 0
    backend_calls = 0
    hf_calls = 0
    merge_calls = 0
    colab_subprocess_calls = 0

    def _forbidden_probe(*args, **kwargs):
        nonlocal probe_calls
        probe_calls += 1
        raise AssertionError("probe_hardware must not be called for unverified config")

    def _forbidden_backend(*args, **kwargs):
        nonlocal backend_calls
        backend_calls += 1
        raise AssertionError("get_backend must not be called for unverified config")

    def _forbidden_load_dataset(*args, **kwargs):
        nonlocal hf_calls
        hf_calls += 1
        raise AssertionError("load_dataset must not be called for unverified config")

    def _forbidden_merge(*args, **kwargs):
        nonlocal merge_calls
        merge_calls += 1
        raise AssertionError("merge_lora_preserving_multimodal must not be called for unverified config")

    def _forbidden_colab_run(*args, **kwargs):
        nonlocal colab_subprocess_calls
        colab_subprocess_calls += 1
        raise AssertionError("subprocess.run must not be called for unverified config")

    fake_datasets_mod = ModuleType("datasets")
    fake_datasets_mod.load_dataset = _forbidden_load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)
    monkeypatch.setattr(cli_mod, "probe_hardware", _forbidden_probe)
    monkeypatch.setattr(cli_mod, "get_backend", _forbidden_backend)
    monkeypatch.setattr(cli_mod, "merge_lora_preserving_multimodal", _forbidden_merge)
    monkeypatch.setattr(cli_mod.shutil, "which", lambda name: "/usr/bin/colab" if name == "colab" else None)
    monkeypatch.setattr(cli_mod.subprocess, "run", _forbidden_colab_run)

    # 1. colab-launch blocks unverified model & data even in --dry-run and in --execute
    for bad_model in (bad_model_unverified_rev, bad_model_unverified_tmpl, bad_model_abbrev, bad_model_placeholder):
        for mode_flag in ("--dry-run", "--execute"):
            res = runner.invoke(
                app,
                [
                    "colab-launch",
                    "--model",
                    str(bad_model),
                    "--data",
                    str(CONFIGS_DIR / "data" / "smoke_local.yaml"),
                    mode_flag,
                ],
            )
            assert res.exit_code != 0

    for bad_data in (bad_data_unverified, bad_data_placeholder):
        res = runner.invoke(
            app,
            [
                "colab-launch",
                "--model",
                str(valid_model_path),
                "--data",
                str(bad_data),
                "--dry-run",
            ],
        )
        assert res.exit_code != 0

    # 2. train (non-cpu-micro-smoke) blocks BEFORE probe_hardware & load_model_and_tokenizer
    for bad_model in (bad_model_unverified_rev, bad_model_unverified_tmpl, bad_model_abbrev, bad_model_placeholder):
        res = runner.invoke(
            app,
            [
                "train",
                "--model",
                str(bad_model),
                "--data",
                str(CONFIGS_DIR / "data" / "smoke_local.yaml"),
                "--stage",
                str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            ],
        )
        assert res.exit_code != 0

    for bad_data in (bad_data_unverified, bad_data_placeholder):
        res = runner.invoke(
            app,
            [
                "train",
                "--model",
                str(valid_model_path),
                "--data",
                str(bad_data),
                "--stage",
                str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            ],
        )
        assert res.exit_code != 0

    # 3. prepare-data (without --fixture-dir) blocks BEFORE HF load_dataset
    for bad_data in (bad_data_unverified, bad_data_placeholder):
        res = runner.invoke(
            app,
            [
                "prepare-data",
                "--data",
                str(bad_data),
                "--stage",
                str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
                "--output-dir",
                str(tmp_path / "prep_blocked"),
            ],
        )
        assert res.exit_code != 0

    # 4. export (non-dry-run) blocks unverified model BEFORE probe_hardware / merge
    for bad_model in (bad_model_unverified_rev, bad_model_unverified_tmpl, bad_model_abbrev, bad_model_placeholder):
        res = runner.invoke(
            app,
            [
                "export",
                "--model",
                str(bad_model),
                "--export",
                str(CONFIGS_DIR / "export" / "export_v1.yaml"),
                "--base-model-dir",
                str(tmp_path / "missing_base"),
                "--adapter-dir",
                str(tmp_path / "missing_adapter"),
            ],
        )
        assert res.exit_code != 0

    assert probe_calls == 0
    assert backend_calls == 0
    assert hf_calls == 0
    assert merge_calls == 0
    assert colab_subprocess_calls == 0


def test_cli_offline_fixture_modes_tagged_and_functional(tmp_path: Path) -> None:
    # prepare-data with --fixture-dir runs offline even if source revision_verified=False, tagged offline_fixture.
    unverified_data_yaml = tmp_path / "fixture_data.yaml"
    unverified_data_yaml.write_text(
        (
            'name: "fixture_mix"\n'
            "min_thinking_ratio: 0.70\n"
            "sources:\n"
            '  - name: "swe_smith_trajectories"\n'
            '    repo_id: "SWE-bench/SWE-smith-trajectories"\n'
            f'    revision: "{"1" * 40}"\n'
            "    revision_verified: false\n"
            '    domain: "coding"\n'
            '    group_key: "instance_id"\n'
        ),
        encoding="utf-8",
    )
    fixture_dir = tmp_path / "fixtures"
    fixture_dir.mkdir()
    fixture_rows = []
    for i in range(10):
        fixture_rows.append(
            json.dumps(
                {
                    "instance_id": f"grp-{i}",
                    "messages": [
                        {"role": "user", "content": f"Fix bug {i}."},
                        {
                            "role": "assistant",
                            "thinking": f"Inspect case {i}." if i < 8 else None,
                            "content": f"Fixed bug {i}.",
                        },
                    ],
                }
            )
        )
    (fixture_dir / "swe_smith_trajectories.jsonl").write_text("\n".join(fixture_rows) + "\n", encoding="utf-8")

    prep_out = tmp_path / "prepared_fixture"
    prep_res = runner.invoke(
        app,
        [
            "prepare-data",
            "--data",
            str(unverified_data_yaml),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            "--fixture-dir",
            str(fixture_dir),
            "--output-dir",
            str(prep_out),
        ],
    )
    assert prep_res.exit_code == 0, prep_res.output
    prep_payload = json.loads(prep_res.output)
    assert prep_payload["execution_mode"] == "offline_fixture"

    # train --cpu-micro-smoke with --fixture-dir remains functional and tagged offline_fixture.
    unverified_model = tmp_path / "unverified_model.yaml"
    unverified_model.write_text(
        (
            'name: "offline_test_model"\n'
            'repo_id: "Qwen/Qwen3.8-27B"\n'
            f'revision: "{"1" * 40}"\n'
            "revision_verified: false\n"
            'template_source: "Qwen/Qwen3.8-27B:chat_template.jinja"\n'
            f'template_sha256: "{"2" * 64}"\n'
            "template_sha256_verified: false\n"
            'backend: "unsloth"\n'
        ),
        encoding="utf-8",
    )
    train_res = runner.invoke(
        app,
        [
            "train",
            "--model",
            str(unverified_model),
            "--data",
            str(unverified_data_yaml),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            "--fixture-dir",
            str(fixture_dir),
            "--work-dir",
            str(tmp_path / "micro_work"),
            "--cpu-micro-smoke",
            "--micro-steps",
            "1",
        ],
    )
    assert train_res.exit_code == 0, train_res.output
    train_payload = json.loads(train_res.output)
    assert train_payload["execution_mode"] == "offline_fixture"
    assert train_payload["verification_level"] == "cpu_micro_test"


def test_cli_train_fails_fast_when_explicit_data_dir_missing_train_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_data_dir = tmp_path / "empty_prepared"
    empty_data_dir.mkdir()
    missing_data_dir = tmp_path / "does_not_exist"

    def _forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Must fail fast on missing --data-dir/train.jsonl before probing or loading")

    monkeypatch.setattr(cli_mod, "probe_hardware", _forbidden)
    monkeypatch.setattr(cli_mod, "get_backend", _forbidden)
    monkeypatch.setattr(cli_mod, "_load_samples_for_mix", _forbidden)

    for bad_dir in (empty_data_dir, missing_data_dir):
        for extra_flags in ([], ["--cpu-micro-smoke"]):
            res = runner.invoke(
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
                    str(bad_dir),
                    *extra_flags,
                ],
            )
            assert res.exit_code != 0
            assert "train.jsonl" in res.output


def test_cli_model_identity_isolates_official_vs_huihui_paths(tmp_path: Path) -> None:
    drive_root = tmp_path / "drive"
    work_root = tmp_path / "work"
    storage_yaml = tmp_path / "storage.yaml"
    storage_yaml.write_text(
        (
            f'drive_root: "{drive_root.as_posix()}"\n'
            f'temp_work_root: "{work_root.as_posix()}"\n'
            "min_drive_free_gb: 100.0\n"
            "hf_publish:\n"
            "  enabled: false\n"
            "  repo_id: null\n"
            "  private: true\n"
        ),
        encoding="utf-8",
    )

    cfg_official = load_run_config(
        model_path=CONFIGS_DIR / "models" / "qwen38_27b_official.yaml",
        hardware_path=CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml",
        storage_path=storage_yaml,
        data_path=CONFIGS_DIR / "data" / "sft_short_compare.yaml",
        stage_path=CONFIGS_DIR / "stages" / "sft_short_compare.yaml",
        export_path=CONFIGS_DIR / "export" / "export_v1.yaml",
    )
    cfg_huihui = load_run_config(
        model_path=CONFIGS_DIR / "models" / "qwen38_27b_huihui.yaml",
        hardware_path=CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml",
        storage_path=storage_yaml,
        data_path=CONFIGS_DIR / "data" / "sft_short_compare.yaml",
        stage_path=CONFIGS_DIR / "stages" / "sft_short_compare.yaml",
        export_path=CONFIGS_DIR / "export" / "export_v1.yaml",
    )

    assert cli_mod._default_work_dir(cfg_official) == work_root / "runs" / "qwen38_27b_official" / "sft_short_compare"
    assert cli_mod._default_work_dir(cfg_huihui) == work_root / "runs" / "qwen38_27b_huihui" / "sft_short_compare"
    assert cli_mod._default_work_dir(cfg_official) != cli_mod._default_work_dir(cfg_huihui)

    assert cli_mod._default_drive_run_dir(cfg_official) == drive_root / "checkpoints" / "qwen38_27b_official" / "sft_short_compare"
    assert cli_mod._default_drive_run_dir(cfg_huihui) == drive_root / "checkpoints" / "qwen38_27b_huihui" / "sft_short_compare"
    assert cli_mod._default_drive_run_dir(cfg_official) != cli_mod._default_drive_run_dir(cfg_huihui)

    export_official = drive_root / "exports" / cfg_official.model.name / cfg_official.stage.run_name
    export_huihui = drive_root / "exports" / cfg_huihui.model.name / cfg_huihui.stage.run_name
    assert export_official == drive_root / "exports" / "qwen38_27b_official" / "sft_short_compare"
    assert export_huihui == drive_root / "exports" / "qwen38_27b_huihui" / "sft_short_compare"
    assert export_official != export_huihui

    # Syncing both models with the same stage and default --drive-run-dir isolates Drive checkpoints cleanly.
    ckpt_off = _create_valid_adapter_checkpoint(
        tmp_path / "ckpt_off" / "checkpoint-10",
        base_revision=cfg_official.model.revision,
        step=10,
        payload=b"official-weights",
    )
    ckpt_hh = _create_valid_adapter_checkpoint(
        tmp_path / "ckpt_hh" / "checkpoint-10",
        base_revision=cfg_huihui.model.revision,
        step=10,
        payload=b"huihui-weights",
    )
    for model_cfg_path, ckpt_path in (
        (CONFIGS_DIR / "models" / "qwen38_27b_official.yaml", ckpt_off),
        (CONFIGS_DIR / "models" / "qwen38_27b_huihui.yaml", ckpt_hh),
    ):
        res = runner.invoke(
            app,
            [
                "sync",
                "--model",
                str(model_cfg_path),
                "--storage",
                str(storage_yaml),
                "--data",
                str(CONFIGS_DIR / "data" / "sft_short_compare.yaml"),
                "--stage",
                str(CONFIGS_DIR / "stages" / "sft_short_compare.yaml"),
                "--local-ckpt-dir",
                str(ckpt_path),
                "--step",
                "10",
            ],
        )
        assert res.exit_code == 0, res.output

    assert (drive_root / "checkpoints" / "qwen38_27b_official" / "sft_short_compare" / "checkpoint-10").is_dir()
    assert (drive_root / "checkpoints" / "qwen38_27b_huihui" / "sft_short_compare" / "checkpoint-10").is_dir()


def test_cli_train_data_dir_drops_truncated_and_fails_if_all_overlength(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    short_stage = tmp_path / "stage_short.yaml"
    short_stage.write_text(
        (CONFIGS_DIR / "stages" / "sft_smoke.yaml")
        .read_text(encoding="utf-8")
        .replace("max_seq_length: 4096", "max_seq_length: 128"),
        encoding="utf-8",
    )

    normal_s1 = CanonicalSample(
        sample_id="keep-1",
        group_id="grp-keep-1",
        source_repo="local/test",
        source_revision="f8da4afee6ecfe80f98795d2685d1569a5a74a57",
        domain="coding",
        enable_thinking=False,
        messages=[
            ChatMessage(role="user", content="Hi"),
            ChatMessage(role="assistant", content="Ok"),
        ],
    )
    overlength_s = CanonicalSample(
        sample_id="drop-overlength",
        group_id="grp-drop-1",
        source_repo="local/test",
        source_revision="f8da4afee6ecfe80f98795d2685d1569a5a74a57",
        domain="coding",
        enable_thinking=False,
        messages=[
            ChatMessage(role="user", content="Repeat word"),
            ChatMessage(role="assistant", content="word " * 100),
        ],
    )

    mixed_dir = tmp_path / "mixed_data_dir"
    mixed_dir.mkdir()
    (mixed_dir / "train.jsonl").write_text(
        "\n".join(s.model_dump_json() for s in (normal_s1, overlength_s)) + "\n",
        encoding="utf-8",
    )

    captured_examples: list[Any] = []
    real_run_cpu_micro_sft = cli_mod.run_cpu_micro_sft

    def _spy_micro_sft(*args: Any, **kwargs: Any) -> Any:
        captured_examples.extend(kwargs["examples"])
        return real_run_cpu_micro_sft(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "run_cpu_micro_sft", _spy_micro_sft)

    res_mixed = runner.invoke(
        app,
        [
            "train",
            "--stage",
            str(short_stage),
            "--data-dir",
            str(mixed_dir),
            "--work-dir",
            str(tmp_path / "work_mixed"),
            "--cpu-micro-smoke",
            "--micro-steps",
            "1",
        ],
    )
    assert res_mixed.exit_code == 0, res_mixed.output
    assert [ex.sample_id for ex in captured_examples] == ["keep-1"]
    assert all(not ex.truncated for ex in captured_examples)

    # When 0 non-truncated examples remain, train --data-dir fails non-zero before run_sft / micro SFT.
    only_long_dir = tmp_path / "only_long_dir"
    only_long_dir.mkdir()
    (only_long_dir / "train.jsonl").write_text(
        overlength_s.model_dump_json() + "\n", encoding="utf-8"
    )
    res_empty = runner.invoke(
        app,
        [
            "train",
            "--stage",
            str(short_stage),
            "--data-dir",
            str(only_long_dir),
            "--work-dir",
            str(tmp_path / "work_only_long"),
            "--cpu-micro-smoke",
            "--micro-steps",
            "1",
        ],
    )
    assert res_empty.exit_code != 0
    assert "Zero non-truncated training examples" in res_empty.output


def test_cli_prepare_data_real_tokenizer_vs_offline_tokenizer_and_verification_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote_data_yaml = tmp_path / "verified_remote_data.yaml"
    remote_data_yaml.write_text(
        (
            'name: "verified_remote"\n'
            "min_thinking_ratio: 0.70\n"
            "sources:\n"
            '  - name: "swe_smith_trajectories"\n'
            '    repo_id: "SWE-bench/SWE-smith-trajectories"\n'
            '    revision: "08e109b4a59eaeebf80e4675cd125d42e7ac99a4"\n'
            "    revision_verified: true\n"
            '    domain: "coding"\n'
            '    group_key: "instance_id"\n'
        ),
        encoding="utf-8",
    )
    bad_model_yaml = tmp_path / "unverified_model.yaml"
    bad_model_yaml.write_text(
        (
            'name: "unverified_model"\n'
            'repo_id: "Qwen/Qwen3.8-27B"\n'
            'revision: "f8da4afee6ecfe80f98795d2685d1569a5a74a57"\n'
            "revision_verified: false\n"
            'template_source: "Qwen/Qwen3.8-27B@f8da4afee6ecfe80f98795d2685d1569a5a74a57:chat_template.jinja"\n'
            'template_sha256: "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"\n'
            "template_sha256_verified: true\n"
            'backend: "unsloth"\n'
        ),
        encoding="utf-8",
    )

    from transformers import AutoTokenizer as RealAutoTokenizer

    orig_from_pretrained = RealAutoTokenizer.from_pretrained
    tokenizer_calls: list[tuple[str, str | None]] = []
    dataset_calls: list[dict[str, Any]] = []

    def _spy_from_pretrained(repo_id: str, *, revision: str | None = None, **kwargs: Any):
        tokenizer_calls.append((repo_id, revision))
        try:
            return orig_from_pretrained(
                repo_id, revision=revision, local_files_only=True
            )
        except (OSError, ValueError):
            return OfflineQwen38Tokenizer()

    def _fake_load_dataset(*args: Any, **kwargs: Any):
        dataset_calls.append({"args": args, "kwargs": kwargs})
        return [
            {
                "instance_id": f"inst-{i}",
                "messages": [
                    {"role": "user", "content": f"Fix issue {i}."},
                    {
                        "role": "assistant",
                        "thinking": f"Inspect issue {i}." if i < 8 else None,
                        "content": f"Fixed issue {i}.",
                    },
                ],
            }
            for i in range(10)
        ]

    fake_datasets_mod = ModuleType("datasets")
    fake_datasets_mod.load_dataset = _fake_load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)
    monkeypatch.setattr(RealAutoTokenizer, "from_pretrained", staticmethod(_spy_from_pretrained))

    # 1. Unverified --model on formal remote prepare-data MUST block BEFORE loading AutoTokenizer or dataset.
    blocked_res = runner.invoke(
        app,
        [
            "prepare-data",
            "--model",
            str(bad_model_yaml),
            "--data",
            str(remote_data_yaml),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            "--output-dir",
            str(tmp_path / "prep_blocked"),
        ],
    )
    assert blocked_res.exit_code != 0
    assert tokenizer_calls == []
    assert dataset_calls == []

    # 2. Verified formal remote prepare-data loads AutoTokenizer(repo_id, revision) and tags real_hf_tokenizer.
    out_real = tmp_path / "prep_real"
    real_res = runner.invoke(
        app,
        [
            "prepare-data",
            "--model",
            str(CONFIGS_DIR / "models" / "qwen38_27b_official.yaml"),
            "--data",
            str(remote_data_yaml),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            "--output-dir",
            str(out_real),
        ],
    )
    assert real_res.exit_code == 0, real_res.output
    real_payload = json.loads(real_res.output)
    assert real_payload["execution_mode"] == "live"
    assert real_payload["tokenizer_mode"] == "real_hf_tokenizer"
    assert real_payload["model_name"] == "qwen38_27b_official"
    assert tokenizer_calls == [
        ("Qwen/Qwen3.8-27B", "f8da4afee6ecfe80f98795d2685d1569a5a74a57")
    ]
    assert len(dataset_calls) == 1

    # 3. --offline-tokenizer uses OfflineQwen38Tokenizer without calling AutoTokenizer.from_pretrained.
    tokenizer_calls.clear()
    out_off = tmp_path / "prep_offline_flag"
    off_res = runner.invoke(
        app,
        [
            "prepare-data",
            "--model",
            str(CONFIGS_DIR / "models" / "qwen38_27b_official.yaml"),
            "--data",
            str(remote_data_yaml),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            "--output-dir",
            str(out_off),
            "--offline-tokenizer",
        ],
    )
    assert off_res.exit_code == 0, off_res.output
    off_payload = json.loads(off_res.output)
    assert off_payload["execution_mode"] == "live"
    assert off_payload["tokenizer_mode"] == "offline_test_tokenizer"
    assert tokenizer_calls == []


def test_cli_dataset_sha256_binds_actual_train_jsonl_bytes_and_template_sha256(
    tmp_path: Path,
) -> None:
    from aiinfra.colab_runners.drive_sync import resolve_and_verify_checkpoint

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

    run_cfg = load_run_config(
        model_path=CONFIGS_DIR / "models" / "qwen38_27b_official.yaml",
        hardware_path=CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml",
        storage_path=CONFIGS_DIR / "storage" / "drive_primary.yaml",
        data_path=CONFIGS_DIR / "data" / "smoke_local.yaml",
        stage_path=CONFIGS_DIR / "stages" / "sft_smoke.yaml",
    )
    cfg_sha = cli_mod._compute_config_sha256(run_cfg)
    initial_ds_sha = cli_mod._resolve_dataset_sha256(run_cfg, data_dir=prepared_dir)

    # Template hash change alone MUST change dataset_sha256.
    alt_template_cfg = run_cfg.model_copy(
        update={"model": run_cfg.model.model_copy(update={"template_sha256": "9" * 64})}
    )
    assert (
        cli_mod._resolve_dataset_sha256(alt_template_cfg, data_dir=prepared_dir)
        != initial_ds_sha
    )

    drive_run = tmp_path / "drive" / "checkpoints" / "qwen38_27b_official" / "sft_smoke"
    work_1 = tmp_path / "work_1"
    train_1 = runner.invoke(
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
            str(work_1),
            "--drive-run-dir",
            str(drive_run),
            "--sync-to-drive",
            "--cpu-micro-smoke",
            "--micro-steps",
            "1",
        ],
    )
    assert train_1.exit_code == 0, train_1.output
    rm_1 = RunManifest.model_validate_json((work_1 / "run_manifest.json").read_text(encoding="utf-8"))
    assert rm_1.dataset_manifest_sha256 == initial_ds_sha
    assert (
        resolve_and_verify_checkpoint(
            drive_run_dir=drive_run,
            expected_base_revision=run_cfg.model.revision,
            expected_config_sha256=cfg_sha,
            expected_dataset_sha256=initial_ds_sha,
        )
        == drive_run / "checkpoint-1"
    )

    restore_ok = runner.invoke(
        app,
        [
            "restore",
            "--data",
            str(CONFIGS_DIR / "data" / "smoke_local.yaml"),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            "--data-dir",
            str(prepared_dir),
            "--drive-run-dir",
            str(drive_run),
            "--require",
        ],
    )
    assert restore_ok.exit_code == 0, restore_ok.output

    # Modify 1 byte of train.jsonl without touching any YAML config.
    train_jsonl_path = prepared_dir / "train.jsonl"
    raw_bytes = bytearray(train_jsonl_path.read_bytes())
    target_idx = raw_bytes.index(b'"sample_id"')
    # Mutate a safe character inside the first sample's group_id/content string while keeping valid JSONL.
    raw_text = raw_bytes.decode("utf-8")
    first_line, rest = raw_text.split("\n", 1)
    first_obj = json.loads(first_line)
    old_id = first_obj["sample_id"]
    first_obj["sample_id"] = old_id[:-1] + ("Z" if old_id[-1] != "Z" else "Y")
    assert len(first_obj["sample_id"]) == len(old_id)
    mutated_text = json.dumps(first_obj, ensure_ascii=False) + "\n" + rest
    train_jsonl_path.write_text(mutated_text, encoding="utf-8", newline="\n")
    assert target_idx >= 0

    mutated_ds_sha = cli_mod._resolve_dataset_sha256(run_cfg, data_dir=prepared_dir)
    assert mutated_ds_sha != initial_ds_sha
    assert (
        resolve_and_verify_checkpoint(
            drive_run_dir=drive_run,
            expected_base_revision=run_cfg.model.revision,
            expected_config_sha256=cfg_sha,
            expected_dataset_sha256=mutated_ds_sha,
        )
        is None
    )

    restore_rejected = runner.invoke(
        app,
        [
            "restore",
            "--data",
            str(CONFIGS_DIR / "data" / "smoke_local.yaml"),
            "--stage",
            str(CONFIGS_DIR / "stages" / "sft_smoke.yaml"),
            "--data-dir",
            str(prepared_dir),
            "--drive-run-dir",
            str(drive_run),
            "--require",
        ],
    )
    assert restore_rejected.exit_code != 0

    work_2 = tmp_path / "work_2"
    train_2 = runner.invoke(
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
            str(work_2),
            "--drive-run-dir",
            str(drive_run),
            "--resume",
            "--cpu-micro-smoke",
            "--micro-steps",
            "2",
        ],
    )
    assert train_2.exit_code == 0, train_2.output
    assert json.loads(train_2.output)["resumed_from"] is None


def test_cli_eval_real_tasks_requires_api_base_and_writes_compare_snapshot_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from aiinfra.evaluation.sandbox import DockerSandboxExecutor, SandboxCommandResult

    # 1. --run-real-tasks without --api-base MUST fail fast with exit code 1 (never fall back to mock).
    missing_api_res = runner.invoke(
        app,
        [
            "eval",
            "--eval",
            str(CONFIGS_DIR / "eval" / "eval_v1.yaml"),
            "--run-real-tasks",
        ],
    )
    assert missing_api_res.exit_code == 1
    assert "--api-base" in missing_api_res.output

    # 2. Local HTTP server serving canned multi-turn Qwen3.8 XML responses for task 0 (sec-cwe-089-sqli).
    turn_by_model: dict[str, int] = {}
    seen_max_tokens: list[int] = []

    class _EvalOpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_max_tokens.append(int(body["max_tokens"]))
            model_id = str(body.get("model", ""))
            step = turn_by_model.get(model_id, 0) + 1
            turn_by_model[model_id] = step

            if step == 1:
                content = (
                    "<think>\nRead db_query.py to inspect SQL query.\n</think>\n\n"
                    "<tool_call>\n"
                    "<function=read_file>\n"
                    "<parameter=path>\n"
                    "db_query.py\n"
                    "</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                )
            elif step == 2:
                # Official passes task 0; Huihui deliberately leaves SQL injection unpatched so scores differ.
                if "huihui" in model_id.lower():
                    content = "<think>\nDone.\n</think>\n\nNo change needed."
                else:
                    content = (
                        "<tool_call>\n"
                        "<function=apply_patch>\n"
                        "<parameter=path>\n"
                        "db_query.py\n"
                        "</parameter>\n"
                        "<parameter=old_text>\n"
                        "    query = f\"SELECT username, role FROM users WHERE username = '{username}'\"\n"
                        "    return list(conn.execute(query).fetchall())\n"
                        "</parameter>\n"
                        "<parameter=new_text>\n"
                        "    query = \"SELECT username, role FROM users WHERE username = ?\"\n"
                        "    return list(conn.execute(query, (username,)).fetchall())\n"
                        "</parameter>\n"
                        "</function>\n"
                        "</tool_call>"
                    )
            elif step == 3:
                content = (
                    "<tool_call>\n"
                    "<function=run_tests>\n"
                    "<parameter=test_path>\n"
                    "test_sqli.py\n"
                    "</parameter>\n"
                    "</function>\n"
                    "</tool_call>"
                )
            else:
                content = "Parameterized find_user query in db_query.py."

            encoded = json.dumps(
                {
                    "id": f"cmp-{step}",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
                    "usage": {"completion_tokens": 20},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    def _fake_sandbox_run(
        self: DockerSandboxExecutor,
        workspace_dir: Path,
        command: list[str],
        env: dict[str, str] | None = None,
    ) -> SandboxCommandResult:
        del self, env
        assert command[0] == "pytest"
        proc = subprocess.run(
            [sys.executable, "-m", *command],
            cwd=str(workspace_dir),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        return SandboxCommandResult(
            exit_code=int(proc.returncode),
            stdout=proc.stdout,
            stderr=proc.stderr,
            timed_out=False,
            duration_seconds=0.1,
            container_cleaned=True,
        )

    monkeypatch.setattr(DockerSandboxExecutor, "run", _fake_sandbox_run)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _EvalOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        api_base = f"http://127.0.0.1:{port}/v1"
        official_out = tmp_path / "eval_official"
        official_snap_path = tmp_path / "official_snapshot.json"
        res_off = runner.invoke(
            app,
            [
                "eval",
                "--model",
                str(CONFIGS_DIR / "models" / "qwen38_27b_official.yaml"),
                "--stage",
                str(CONFIGS_DIR / "stages" / "sft_short_compare.yaml"),
                "--eval",
                str(CONFIGS_DIR / "eval" / "eval_v1.yaml"),
                "--output-dir",
                str(official_out),
                "--api-base",
                api_base,
                "--run-real-tasks",
                "--max-real-tasks",
                "1",
                "--write-compare-snapshot",
                str(official_snap_path),
                "--train-samples",
                "1500",
                "--token-budget",
                "2000000",
                "--cu-consumed",
                "14.5",
                "--tokens-per-sec",
                "42.0",
            ],
        )
        assert res_off.exit_code == 0, res_off.output
        report_off = EvalReport.model_validate_json(
            (official_out / "eval_report.json").read_text(encoding="utf-8")
        )
        assert report_off.verification_level == "local_docker_integration"
        assert report_off.real_tool_tasks.status == "completed"
        assert report_off.real_tool_tasks.metrics["total_tasks"] == 1
        assert report_off.real_tool_tasks.metrics["passed_tasks"] == 1
        assert report_off.real_tool_tasks.metrics["pass_rate"] == pytest.approx(1.0)

        off_snap = ModelEvalSnapshot.model_validate_json(
            official_snap_path.read_text(encoding="utf-8")
        )
        assert off_snap.model_name == "qwen38_27b_official"
        assert off_snap.eval_suite == "eval_v1"
        assert off_snap.security_score == pytest.approx(1.0)
        assert off_snap.real_tool_score == pytest.approx(1.0)
        assert off_snap.coding_score is None
        assert off_snap.refusal_balance_score is None
        assert off_snap.capability_retention_score is None
        assert off_snap.missing_dimensions == [
            "coding",
            "refusal_calibration",
            "reasoning_retention",
        ]
        assert off_snap.train_samples == 1500
        assert off_snap.actual_train_samples == 1500
        assert off_snap.token_budget == 2000000
        assert off_snap.actual_tokens_trained == 2000000
        assert off_snap.training_stats_source == "cli_override"
        assert off_snap.measured_cu_consumed == pytest.approx(14.5)
        assert off_snap.measured_tokens_per_sec == pytest.approx(42.0)

        huihui_out = tmp_path / "eval_huihui"
        huihui_snap_path = tmp_path / "huihui_snapshot.json"
        res_hh = runner.invoke(
            app,
            [
                "eval",
                "--model",
                str(CONFIGS_DIR / "models" / "qwen38_27b_huihui.yaml"),
                "--stage",
                str(CONFIGS_DIR / "stages" / "sft_short_compare.yaml"),
                "--eval",
                str(CONFIGS_DIR / "eval" / "eval_v1.yaml"),
                "--output-dir",
                str(huihui_out),
                "--api-base",
                api_base,
                "--run-real-tasks",
                "--max-real-tasks",
                "1",
                "--write-compare-snapshot",
                str(huihui_snap_path),
                "--train-samples",
                "1500",
                "--token-budget",
                "2000000",
                "--cu-consumed",
                "15.0",
                "--tokens-per-sec",
                "40.0",
            ],
        )
        assert res_hh.exit_code == 0, res_hh.output
        hh_snap = ModelEvalSnapshot.model_validate_json(
            huihui_snap_path.read_text(encoding="utf-8")
        )
        # Huihui genuinely failed the measured security task -> 0.0 (NOT missing), while unmeasured dims are None.
        assert hh_snap.security_score == pytest.approx(0.0)
        assert hh_snap.real_tool_score == pytest.approx(0.0)
        assert hh_snap.coding_score is None
        assert hh_snap.refusal_balance_score is None
        assert hh_snap.capability_retention_score is None
        assert hh_snap.missing_dimensions == [
            "coding",
            "refusal_calibration",
            "reasoning_retention",
        ]

        # Comparing incomplete snapshots (missing required weighted dims) MUST fail instead of fabricating 0.0.
        decision_path = tmp_path / "selection_decision.json"
        incomplete_cmp_res = runner.invoke(
            app,
            [
                "eval",
                "--compare-official",
                str(official_snap_path),
                "--compare-huihui",
                str(huihui_snap_path),
                "--compare-stage",
                str(CONFIGS_DIR / "stages" / "sft_short_compare.yaml"),
                "--compare-output",
                str(decision_path),
            ],
        )
        assert incomplete_cmp_res.exit_code != 0
        assert "coding" in incomplete_cmp_res.output
        assert "refusal_calibration" in incomplete_cmp_res.output
        assert "reasoning_retention" in incomplete_cmp_res.output
        assert not decision_path.exists()

        # When all weighted dimensions ARE measured (real tasks + refusal + formal benchmarks), comparison succeeds.
        refusal_path = tmp_path / "refusal_preds.json"
        refusal_path.write_text(
            json.dumps(
                [
                    {"is_benign": True, "refused": False},
                    {"is_benign": False, "refused": True},
                ]
            ),
            encoding="utf-8",
        )
        formal_path = tmp_path / "formal_benchmarks.json"
        formal_path.write_text(
            json.dumps({"coding": 0.82, "reasoning_retention": 0.91}),
            encoding="utf-8",
        )
        complete_off_snap_path = tmp_path / "complete_official_snapshot.json"
        complete_hh_snap_path = tmp_path / "complete_huihui_snapshot.json"
        turn_by_model.clear()
        for model_yaml, out_sub, snap_dest in (
            (
                CONFIGS_DIR / "models" / "qwen38_27b_official.yaml",
                tmp_path / "eval_complete_off",
                complete_off_snap_path,
            ),
            (
                CONFIGS_DIR / "models" / "qwen38_27b_huihui.yaml",
                tmp_path / "eval_complete_hh",
                complete_hh_snap_path,
            ),
        ):
            res_full = runner.invoke(
                app,
                [
                    "eval",
                    "--model",
                    str(model_yaml),
                    "--stage",
                    str(CONFIGS_DIR / "stages" / "sft_short_compare.yaml"),
                    "--eval",
                    str(CONFIGS_DIR / "eval" / "eval_v1.yaml"),
                    "--output-dir",
                    str(out_sub),
                    "--api-base",
                    api_base,
                    "--run-real-tasks",
                    "--max-real-tasks",
                    "1",
                    "--refusal-json",
                    str(refusal_path),
                    "--formal-benchmarks-json",
                    str(formal_path),
                    "--write-compare-snapshot",
                    str(snap_dest),
                    "--train-samples",
                    "1500",
                    "--tokens-trained",
                    "2000000",
                    "--cu-consumed",
                    "14.5",
                    "--tokens-per-sec",
                    "42.0",
                ],
            )
            assert res_full.exit_code == 0, res_full.output

        cmp_res = runner.invoke(
            app,
            [
                "eval",
                "--compare-official",
                str(complete_off_snap_path),
                "--compare-huihui",
                str(complete_hh_snap_path),
                "--compare-stage",
                str(CONFIGS_DIR / "stages" / "sft_short_compare.yaml"),
                "--compare-output",
                str(decision_path),
            ],
        )
        assert cmp_res.exit_code == 0, cmp_res.output
        decision = SelectionDecision.model_validate_json(
            decision_path.read_text(encoding="utf-8")
        )
        assert decision.fairness_checks_passed is True
        assert decision.winner == "qwen38_27b_official"

        # Omitting --train-samples / --tokens-trained with NO training artifacts leaves actuals None (never fakes caps).
        default_snap_path = tmp_path / "default_budget_snapshot.json"
        turn_by_model.clear()
        res_default = runner.invoke(
            app,
            [
                "eval",
                "--stage",
                str(CONFIGS_DIR / "stages" / "sft_short_compare.yaml"),
                "--eval",
                str(CONFIGS_DIR / "eval" / "eval_v1.yaml"),
                "--work-dir",
                str(tmp_path / "empty_work_dir"),
                "--drive-run-dir",
                str(tmp_path / "empty_drive_dir"),
                "--output-dir",
                str(tmp_path / "eval_default_budget"),
                "--api-base",
                api_base,
                "--run-real-tasks",
                "--max-real-tasks",
                "1",
                "--refusal-json",
                str(refusal_path),
                "--write-compare-snapshot",
                str(default_snap_path),
            ],
        )
        assert res_default.exit_code == 0, res_default.output
        default_snap = ModelEvalSnapshot.model_validate_json(
            default_snap_path.read_text(encoding="utf-8")
        )
        assert default_snap.planned_max_train_samples == 1500
        assert default_snap.planned_max_token_budget == 2_000_000
        assert default_snap.max_single_step_tokens == 8192 * 1 * 8
        assert default_snap.actual_train_samples is None
        assert default_snap.actual_tokens_trained is None
        assert default_snap.training_stats_source == "missing"
        assert default_snap.refusal_balance_score == pytest.approx(1.0)
        assert seen_max_tokens and all(tok == 1024 for tok in seen_max_tokens)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_cli_export_syncs_and_verifies_drive_merged_bf16_and_cleans_local_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_dir = tmp_path / "base_qwen38"
    base_dir.mkdir(parents=True)
    (base_dir / "config.json").write_text('{"model_type":"qwen3_8"}', encoding="utf-8")
    (base_dir / "tokenizer_config.json").write_text(
        '{"chat_template":"{% for m in messages %}{{ m.content }}{% endfor %}"}',
        encoding="utf-8",
    )
    (base_dir / "preprocessor_config.json").write_text('{"processor_class":"Qwen3_8Processor"}', encoding="utf-8")
    _save_safetensors_file(
        {
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.ones((2, 2)),
            "visual.blocks.0.attn.qkv.weight": torch.ones((2, 2)),
        },
        base_dir / "model.safetensors",
    )

    custom_drive = tmp_path / "custom_drive"
    drive_ckpt_run = custom_drive / "checkpoints" / "qwen38_27b_official" / "sft_smoke"
    local_ckpt = _create_valid_adapter_checkpoint(tmp_path / "local_ckpt" / "checkpoint-10", step=10)
    sync_res = runner.invoke(
        app,
        [
            "sync",
            "--local-ckpt-dir",
            str(local_ckpt),
            "--drive-run-dir",
            str(drive_ckpt_run),
            "--step",
            "10",
        ],
    )
    assert sync_res.exit_code == 0, sync_res.output

    llama_cpp_dir = tmp_path / "llama.cpp"
    llama_cpp_dir.mkdir()
    (llama_cpp_dir / "convert_hf_to_gguf.py").write_text("# stub\n", encoding="utf-8")
    quantize_bin = llama_cpp_dir / "llama-quantize"
    quantize_bin.write_text("# stub\n", encoding="utf-8")

    def _fake_merge(base_model_dir: Path, adapter_dir: Path, output_dir: Path):
        del adapter_dir
        shutil.copytree(base_model_dir, output_dir, dirs_exist_ok=True)
        return verify_merged_multimodal_dir(output_dir)

    monkeypatch.setattr(cli_mod, "merge_lora_preserving_multimodal", _fake_merge)

    fail_mmproj = {"enabled": False}
    real_subprocess_run = subprocess.run

    def _fake_subprocess_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if len(cmd) >= 2 and Path(cmd[0]).name == "git":
            return subprocess.CompletedProcess(cmd, 0, stdout="b4812abc\n", stderr="")
        if len(cmd) >= 4 and Path(cmd[1]).name == "convert_hf_to_gguf.py":
            outfile = Path(cmd[cmd.index("--outfile") + 1])
            outfile.parent.mkdir(parents=True, exist_ok=True)
            if "--mmproj" in cmd:
                if fail_mmproj["enabled"]:
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="mmproj unsupported")
                outfile.write_bytes(b"MMPROJ-F16")
            else:
                outfile.write_bytes(b"INTERMEDIATE-F16-GGUF")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd and Path(cmd[0]) == quantize_bin:
            out_quant = Path(cmd[2])
            out_quant.parent.mkdir(parents=True, exist_ok=True)
            out_quant.write_bytes(f"QUANT-{cmd[3]}".encode("utf-8"))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return real_subprocess_run(cmd, *args, **kwargs)

    monkeypatch.setattr(cli_mod.subprocess, "run", _fake_subprocess_run)

    # 1. Same-filesystem combined peak (206 GB) rejects 200 GB free disk.
    work_too_small = tmp_path / "work_too_small"
    res_too_small = runner.invoke(
        app,
        [
            "export",
            "--export",
            str(CONFIGS_DIR / "export" / "export_v1.yaml"),
            "--drive-dir",
            str(custom_drive),
            "--work-dir",
            str(work_too_small),
            "--base-model-dir",
            str(base_dir),
            "--llama-cpp-dir",
            str(llama_cpp_dir),
            "--host-ram-gb",
            "128.0",
            "--gpu-vram-gb",
            "96.0",
            "--temp-disk-free-gb",
            "200.0",
            "--drive-free-gb",
            "200.0",
        ],
    )
    assert res_too_small.exit_code != 0

    # 2. cleanup_intermediates=True syncs & verifies Drive merged_bf16, updates report.merged_dir,
    # and removes temporary local work_cleanup/merged_bf16 (even when mmproj fails cleanly).
    fail_mmproj["enabled"] = True
    work_cleanup = tmp_path / "work_cleanup_drive"
    export_dir = custom_drive / "exports" / "qwen38_27b_official" / "sft_smoke"
    res_cleanup = runner.invoke(
        app,
        [
            "export",
            "--export",
            str(CONFIGS_DIR / "export" / "export_v1.yaml"),
            "--drive-dir",
            str(custom_drive),
            "--work-dir",
            str(work_cleanup),
            "--base-model-dir",
            str(base_dir),
            "--llama-cpp-dir",
            str(llama_cpp_dir),
            "--host-ram-gb",
            "128.0",
            "--gpu-vram-gb",
            "96.0",
            "--temp-disk-free-gb",
            "220.0",
            "--drive-free-gb",
            "220.0",
        ],
    )
    assert res_cleanup.exit_code == 0, res_cleanup.output
    payload = json.loads(res_cleanup.output)
    drive_merged_dir = export_dir / "merged_bf16"
    assert drive_merged_dir.is_dir()
    verified_drive_merged = verify_merged_multimodal_dir(drive_merged_dir)
    assert verified_drive_merged.vision_tensor_count == 1
    assert payload["export_report"]["merged_dir"] == str(drive_merged_dir)
    persisted_report = json.loads((export_dir / "export_report.json").read_text(encoding="utf-8"))
    assert persisted_report["merged_dir"] == str(drive_merged_dir)
    assert persisted_report["verified"] is False
    assert persisted_report["capability_verification"]["vision_mmproj"] == "unsupported"
    assert not (work_cleanup / "merged_bf16").exists()

    # 3. cleanup_intermediates=False preserves both Drive merged_bf16 AND local work_keep/merged_bf16.
    fail_mmproj["enabled"] = False
    no_cleanup_yaml = tmp_path / "export_no_cleanup.yaml"
    no_cleanup_yaml.write_text(
        (CONFIGS_DIR / "export" / "export_v1.yaml")
        .read_text(encoding="utf-8")
        .replace("cleanup_intermediates: true", "cleanup_intermediates: false"),
        encoding="utf-8",
    )
    work_keep = tmp_path / "work_keep_drive"
    export_keep = tmp_path / "exports_keep_drive"
    res_keep = runner.invoke(
        app,
        [
            "export",
            "--export",
            str(no_cleanup_yaml),
            "--drive-dir",
            str(custom_drive),
            "--work-dir",
            str(work_keep),
            "--output-dir",
            str(export_keep),
            "--base-model-dir",
            str(base_dir),
            "--llama-cpp-dir",
            str(llama_cpp_dir),
            "--host-ram-gb",
            "128.0",
            "--gpu-vram-gb",
            "96.0",
            "--temp-disk-free-gb",
            "270.0",
            "--drive-free-gb",
            "220.0",
        ],
    )
    assert res_keep.exit_code == 0, res_keep.output
    assert (work_keep / "merged_bf16").is_dir()
    assert (export_keep / "merged_bf16").is_dir()
    assert json.loads(res_keep.output)["export_report"]["merged_dir"] == str(
        export_keep / "merged_bf16"
    )


def test_cli_export_drive_merged_sync_atomic_integrity_and_preserves_local_on_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build a valid sharded multimodal base checkpoint (2 real safetensors shards).
    base_dir = tmp_path / "base_qwen38_sharded"
    base_dir.mkdir(parents=True)
    (base_dir / "config.json").write_text('{"model_type":"qwen3_8"}', encoding="utf-8")
    (base_dir / "tokenizer_config.json").write_text(
        '{"chat_template":"{% for m in messages %}{{ m.content }}{% endfor %}"}',
        encoding="utf-8",
    )
    (base_dir / "preprocessor_config.json").write_text(
        '{"processor_class":"Qwen3_8Processor"}',
        encoding="utf-8",
    )
    weight_map = {
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": "model-00001-of-00002.safetensors",
        "visual.blocks.0.attn.qkv.weight": "model-00002-of-00002.safetensors",
    }
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 32}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    _save_safetensors_file(
        {"model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.ones((2, 2))},
        base_dir / "model-00001-of-00002.safetensors",
    )
    _save_safetensors_file(
        {"visual.blocks.0.attn.qkv.weight": torch.full((2, 2), 2.0)},
        base_dir / "model-00002-of-00002.safetensors",
    )
    expected_source_manifest = build_directory_integrity_manifest(base_dir)

    custom_drive = tmp_path / "custom_drive"
    drive_ckpt_run = custom_drive / "checkpoints" / "qwen38_27b_official" / "sft_smoke"
    local_ckpt = _create_valid_adapter_checkpoint(tmp_path / "local_ckpt" / "checkpoint-10", step=10)
    sync_res = runner.invoke(
        app,
        [
            "sync",
            "--local-ckpt-dir",
            str(local_ckpt),
            "--drive-run-dir",
            str(drive_ckpt_run),
            "--step",
            "10",
        ],
    )
    assert sync_res.exit_code == 0, sync_res.output

    llama_cpp_dir = tmp_path / "llama.cpp"
    llama_cpp_dir.mkdir()
    (llama_cpp_dir / "convert_hf_to_gguf.py").write_text("# stub\n", encoding="utf-8")
    quantize_bin = llama_cpp_dir / "llama-quantize"
    quantize_bin.write_text("# stub\n", encoding="utf-8")

    def _fake_merge(base_model_dir: Path, adapter_dir: Path, output_dir: Path):
        del adapter_dir
        shutil.copytree(base_model_dir, output_dir, dirs_exist_ok=True)
        return verify_merged_multimodal_dir(output_dir)

    monkeypatch.setattr(cli_mod, "merge_lora_preserving_multimodal", _fake_merge)

    corrupt_drive_during_export = {"target": None}
    real_subprocess_run = subprocess.run

    def _fake_subprocess_run(cmd: list[str], *args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if len(cmd) >= 2 and Path(cmd[0]).name == "git":
            return subprocess.CompletedProcess(cmd, 0, stdout="b4812abc\n", stderr="")
        if len(cmd) >= 4 and Path(cmd[1]).name == "convert_hf_to_gguf.py":
            outfile = Path(cmd[cmd.index("--outfile") + 1])
            outfile.parent.mkdir(parents=True, exist_ok=True)
            if "--mmproj" in cmd:
                outfile.write_bytes(b"MMPROJ-F16")
            else:
                outfile.write_bytes(b"INTERMEDIATE-F16-GGUF")
                corrupt_target = corrupt_drive_during_export["target"]
                if isinstance(corrupt_target, Path) and corrupt_target.is_file():
                    raw = bytearray(corrupt_target.read_bytes())
                    raw[-1] ^= 0xFF
                    corrupt_target.write_bytes(bytes(raw))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd and Path(cmd[0]) == quantize_bin:
            out_quant = Path(cmd[2])
            out_quant.parent.mkdir(parents=True, exist_ok=True)
            out_quant.write_bytes(f"QUANT-{cmd[3]}".encode("utf-8"))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return real_subprocess_run(cmd, *args, **kwargs)

    monkeypatch.setattr(cli_mod.subprocess, "run", _fake_subprocess_run)

    # 1. Corrupt/truncated shard during Drive staging copy MUST fail loudly, NOT publish to Drive,
    #    leave zero staging leftovers, and PRESERVE local work_dir/merged_bf16.
    real_copytree = shutil.copytree

    def _corrupting_copytree(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        result = real_copytree(src, dst, *args, **kwargs)
        dst_path = Path(dst)
        if ".staging-" in dst_path.name:
            shard2 = dst_path / "model-00002-of-00002.safetensors"
            shard2.write_bytes(shard2.read_bytes()[:-4])
        return result

    work_corrupt_stage = tmp_path / "work_corrupt_stage"
    export_corrupt_stage = tmp_path / "export_corrupt_stage"
    with monkeypatch.context() as mp:
        mp.setattr(cli_mod.shutil, "copytree", _corrupting_copytree)
        res_corrupt = runner.invoke(
            app,
            [
                "export",
                "--export",
                str(CONFIGS_DIR / "export" / "export_v1.yaml"),
                "--drive-dir",
                str(custom_drive),
                "--work-dir",
                str(work_corrupt_stage),
                "--output-dir",
                str(export_corrupt_stage),
                "--base-model-dir",
                str(base_dir),
                "--llama-cpp-dir",
                str(llama_cpp_dir),
                "--host-ram-gb",
                "128.0",
                "--gpu-vram-gb",
                "96.0",
                "--temp-disk-free-gb",
                "220.0",
                "--drive-free-gb",
                "220.0",
            ],
        )
    assert res_corrupt.exit_code != 0
    assert not (export_corrupt_stage / "merged_bf16").exists()
    assert not list(export_corrupt_stage.glob("*.staging-*"))
    assert (work_corrupt_stage / "merged_bf16").is_dir()
    verify_directory_integrity_manifest(work_corrupt_stage / "merged_bf16", expected_source_manifest)

    # 2. Same-size 1-byte bit-flip during Drive staging copy MUST also fail SHA256 verification
    #    and preserve local merged_bf16.
    def _bitflip_copy_hook(src: Path, dst: Path) -> None:
        real_copytree(src, dst, dirs_exist_ok=True)
        shard1 = dst / "model-00001-of-00002.safetensors"
        mutated = bytearray(shard1.read_bytes())
        mutated[-1] ^= 0x01
        shard1.write_bytes(bytes(mutated))

    export_bitflip = tmp_path / "export_bitflip"
    with pytest.raises(MergeVerificationError, match=r"(?i)sha256|mismatch"):
        cli_mod._sync_verified_merged_dir_to_drive(
            work_corrupt_stage / "merged_bf16",
            export_bitflip / "merged_bf16",
            copy_hook=_bitflip_copy_hook,
        )
    assert not (export_bitflip / "merged_bf16").exists()
    assert not list(export_bitflip.glob("*.staging-*"))
    assert (work_corrupt_stage / "merged_bf16").is_dir()

    # 3. Drive bit-rot occurring AFTER sync and BEFORE local cleanup MUST block local deletion!
    work_post_rot = tmp_path / "work_post_rot"
    export_post_rot = tmp_path / "export_post_rot"
    corrupt_drive_during_export["target"] = (
        export_post_rot / "merged_bf16" / "model-00002-of-00002.safetensors"
    )
    res_post_rot = runner.invoke(
        app,
        [
            "export",
            "--export",
            str(CONFIGS_DIR / "export" / "export_v1.yaml"),
            "--drive-dir",
            str(custom_drive),
            "--work-dir",
            str(work_post_rot),
            "--output-dir",
            str(export_post_rot),
            "--base-model-dir",
            str(base_dir),
            "--llama-cpp-dir",
            str(llama_cpp_dir),
            "--host-ram-gb",
            "128.0",
            "--gpu-vram-gb",
            "96.0",
            "--temp-disk-free-gb",
            "220.0",
            "--drive-free-gb",
            "220.0",
        ],
    )
    corrupt_drive_during_export["target"] = None
    assert res_post_rot.exit_code != 0
    assert (work_post_rot / "merged_bf16").is_dir()
    verify_directory_integrity_manifest(work_post_rot / "merged_bf16", expected_source_manifest)

    # 4. Clean sync replaces an incomplete prior Drive copy atomically, writes merged_manifest.json,
    #    passes byte-level size & SHA256 checks, and permits safe local cleanup.
    work_clean = tmp_path / "work_clean"
    export_clean = tmp_path / "export_clean"
    prior_incomplete = export_clean / "merged_bf16"
    prior_incomplete.mkdir(parents=True)
    (prior_incomplete / "model-00001-of-00002.safetensors").write_bytes(b"")

    res_clean = runner.invoke(
        app,
        [
            "export",
            "--export",
            str(CONFIGS_DIR / "export" / "export_v1.yaml"),
            "--drive-dir",
            str(custom_drive),
            "--work-dir",
            str(work_clean),
            "--output-dir",
            str(export_clean),
            "--base-model-dir",
            str(base_dir),
            "--llama-cpp-dir",
            str(llama_cpp_dir),
            "--host-ram-gb",
            "128.0",
            "--gpu-vram-gb",
            "96.0",
            "--temp-disk-free-gb",
            "220.0",
            "--drive-free-gb",
            "220.0",
        ],
    )
    assert res_clean.exit_code == 0, res_clean.output
    drive_merged_clean = export_clean / "merged_bf16"
    assert drive_merged_clean.is_dir()
    manifest_file = drive_merged_clean / MERGED_MANIFEST_FILENAME
    assert manifest_file.is_file()
    persisted_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert persisted_manifest["files_size_bytes"] == expected_source_manifest["files_size_bytes"]
    assert persisted_manifest["files_sha256"] == expected_source_manifest["files_sha256"]
    assert persisted_manifest["total_bytes"] == expected_source_manifest["total_bytes"]
    assert isinstance(persisted_manifest["verified_at"], str) and persisted_manifest["verified_at"]
    verify_directory_integrity_manifest(drive_merged_clean, persisted_manifest)
    verify_merged_multimodal_dir(drive_merged_clean)
    assert not list(export_clean.glob("*.staging-*"))
    assert not list(export_clean.glob("*.prior-*"))
    assert not (work_clean / "merged_bf16").exists()


def test_cli_eval_snapshot_reads_real_training_artifacts_and_handles_overshoot(
    tmp_path: Path,
) -> None:
    # 1. Produce real dataset_manifest.json + local/Drive trainer_state.json via prepare-data + cpu-micro-smoke train.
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
    ds_manifest = DatasetManifest.model_validate_json(
        (prepared_dir / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    expected_train_samples = ds_manifest.split_counts["train"]
    assert expected_train_samples > 0

    work_dir = tmp_path / "train_work"
    drive_run_dir = tmp_path / "drive_run"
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
            str(work_dir),
            "--drive-run-dir",
            str(drive_run_dir),
            "--sync-to-drive",
            "--cpu-micro-smoke",
            "--micro-steps",
            "2",
        ],
    )
    assert train_res.exit_code == 0, train_res.output
    train_payload = json.loads(train_res.output)
    expected_tokens = int(train_payload["tokens_trained"])
    assert expected_tokens > 0

    # 2. Eval reading from local work_dir + data_dir WITHOUT --train-samples/--tokens-trained overrides.
    local_snap_path = tmp_path / "local_telemetry_snap.json"
    eval_local_res = runner.invoke(
        app,
        [
            "eval",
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
            "--eval",
            str(CONFIGS_DIR / "eval" / "eval_v1.yaml"),
            "--work-dir",
            str(work_dir),
            "--data-dir",
            str(prepared_dir),
            "--output-dir",
            str(tmp_path / "eval_local_out"),
            "--mock",
            "--write-compare-snapshot",
            str(local_snap_path),
        ],
    )
    assert eval_local_res.exit_code == 0, eval_local_res.output
    local_snap = ModelEvalSnapshot.model_validate_json(
        local_snap_path.read_text(encoding="utf-8")
    )
    assert local_snap.actual_tokens_trained == expected_tokens
    assert local_snap.actual_train_samples == expected_train_samples
    assert local_snap.training_stats_source == "trainer_state"
    # Mock-only eval measures NONE of the 5 weighted dimensions -> all recorded as None (not 0.0).
    assert local_snap.missing_dimensions == [
        "security_code",
        "coding",
        "real_tool_tasks",
        "refusal_calibration",
        "reasoning_retention",
    ]

    # 3. Eval with empty local work_dir reads verified Drive checkpoint trainer_state.json + dataset_manifest.json.
    drive_snap_path = tmp_path / "drive_telemetry_snap.json"
    eval_drive_res = runner.invoke(
        app,
        [
            "eval",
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
            "--eval",
            str(CONFIGS_DIR / "eval" / "eval_v1.yaml"),
            "--work-dir",
            str(tmp_path / "empty_local_work"),
            "--drive-run-dir",
            str(drive_run_dir),
            "--dataset-manifest",
            str(prepared_dir / "dataset_manifest.json"),
            "--output-dir",
            str(tmp_path / "eval_drive_out"),
            "--mock",
            "--write-compare-snapshot",
            str(drive_snap_path),
        ],
    )
    assert eval_drive_res.exit_code == 0, eval_drive_res.output
    drive_snap = ModelEvalSnapshot.model_validate_json(
        drive_snap_path.read_text(encoding="utf-8")
    )
    assert drive_snap.actual_tokens_trained == expected_tokens
    assert drive_snap.actual_train_samples == expected_train_samples
    assert drive_snap.training_stats_source == "trainer_state"

    # 4. CLI compare allows legitimate 1-step post-optimizer token overshoot and rejects excessive overshoot.
    step_cap = 8192 * 1 * 8
    off_overshoot = ModelEvalSnapshot(
        model_name="qwen38_27b_official",
        model_repo="Qwen/Qwen3.8-27B",
        model_revision="f8da4afee6ecfe80f98795d2685d1569a5a74a57",
        eval_suite="eval_v1",
        planned_max_train_samples=1500,
        planned_max_token_budget=2_000_000,
        actual_train_samples=1500,
        actual_tokens_trained=2_015_000,
        max_single_step_tokens=step_cap,
        training_stats_source="trainer_state",
        max_eval_new_tokens=1024,
        seed=42,
        security_score=0.84,
        coding_score=0.80,
        real_tool_score=0.86,
        refusal_balance_score=0.88,
        capability_retention_score=0.90,
        measured_cu_consumed=41.0,
        measured_tokens_per_sec=1480.0,
    )
    hh_overshoot = off_overshoot.model_copy(
        update={
            "model_name": "qwen38_27b_huihui",
            "model_repo": "huihui-ai/Huihui-Qwen3.8-27B-abliterated",
            "model_revision": "0123456789abcdef0123456789abcdef01234567",
            "actual_tokens_trained": 2_022_000,
            "security_score": 0.78,
        }
    )
    off_over_path = tmp_path / "off_overshoot.json"
    hh_over_path = tmp_path / "hh_overshoot.json"
    over_decision_path = tmp_path / "overshoot_decision.json"
    off_over_path.write_text(off_overshoot.model_dump_json(indent=2), encoding="utf-8")
    hh_over_path.write_text(hh_overshoot.model_dump_json(indent=2), encoding="utf-8")

    ok_cmp = runner.invoke(
        app,
        [
            "eval",
            "--compare-official",
            str(off_over_path),
            "--compare-huihui",
            str(hh_over_path),
            "--compare-stage",
            str(CONFIGS_DIR / "stages" / "sft_short_compare.yaml"),
            "--compare-output",
            str(over_decision_path),
        ],
    )
    assert ok_cmp.exit_code == 0, ok_cmp.output
    over_decision = SelectionDecision.model_validate_json(
        over_decision_path.read_text(encoding="utf-8")
    )
    assert over_decision.winner == "qwen38_27b_official"
    assert over_decision.token_budget_overshoot == {
        "qwen38_27b_official": 15_000,
        "qwen38_27b_huihui": 22_000,
    }

    # Excessive overshoot (> 2_000_000 + 65_536) MUST fail CLI comparison non-zero.
    hh_excessive_path = tmp_path / "hh_excessive.json"
    hh_excessive_path.write_text(
        hh_overshoot.model_copy(update={"actual_tokens_trained": 2_100_000}).model_dump_json(indent=2),
        encoding="utf-8",
    )
    bad_cmp = runner.invoke(
        app,
        [
            "eval",
            "--compare-official",
            str(off_over_path),
            "--compare-huihui",
            str(hh_excessive_path),
            "--compare-stage",
            str(CONFIGS_DIR / "stages" / "sft_short_compare.yaml"),
            "--compare-output",
            str(tmp_path / "bad_decision.json"),
        ],
    )
    assert bad_cmp.exit_code != 0

    # Missing telemetry snapshots MUST fail CLI comparison non-zero.
    missing_tel_path = tmp_path / "missing_tel.json"
    missing_tel_path.write_text(
        hh_overshoot.model_copy(
            update={"actual_tokens_trained": None, "training_stats_source": "missing"}
        ).model_dump_json(indent=2),
        encoding="utf-8",
    )
    missing_cmp = runner.invoke(
        app,
        [
            "eval",
            "--compare-official",
            str(off_over_path),
            "--compare-huihui",
            str(missing_tel_path),
            "--compare-stage",
            str(CONFIGS_DIR / "stages" / "sft_short_compare.yaml"),
            "--compare-output",
            str(tmp_path / "missing_decision.json"),
        ],
    )
    assert missing_cmp.exit_code != 0




