from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from aiinfra.colab_runners import (
    DEFAULT_MAX_RETRIES,
    FULL_MODEL_FORBIDDEN_PATTERNS,
    REQUIRED_TRAINER_STATE_FILES,
    CheckpointVerificationError,
    GitSyncError,
    HardwareMismatchError,
    HardwareProbe,
    build_colab_cli_commands,
    build_colab_notebook_dict,
    build_remote_exec_stdin,
    generate_colab_notebook,
    load_colab_pip_install_specs,
    probe_hardware,
    resolve_and_verify_checkpoint,
    sync_checkpoint_to_drive,
    sync_git_repo,
    validate_hardware_against_profile,
    verify_adapter_only_checkpoint,
)
from aiinfra.config_schema import HardwareConfig, StorageConfig, load_yaml_model
from aiinfra.training.sft import load_full_checkpoint, save_full_checkpoint

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"
COMMITTED_NOTEBOOK = REPO_ROOT / "notebooks" / "colab_runner.ipynb"

VALID_BASE_REV = "f8da4afee6ecfe80f98795d2685d1569a5a74a57"
VALID_CFG_SHA = "a" * 64
VALID_DS_SHA = "b" * 64


def _create_valid_adapter_checkpoint(ckpt_dir: Path, payload: bytes = b"adapter-v1") -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 32,
                "base_model_name_or_path": "Qwen/Qwen3.8-27B",
                "base_model_revision": VALID_BASE_REV,
            }
        ),
        encoding="utf-8",
    )
    (ckpt_dir / "adapter_model.safetensors").write_bytes(payload)
    (ckpt_dir / "optimizer.pt").write_bytes(b"opt-state:" + payload)
    (ckpt_dir / "scheduler.pt").write_bytes(b"sched-state:" + payload)
    (ckpt_dir / "rng_state.pth").write_bytes(b"rng-state:" + payload)
    (ckpt_dir / "trainer_state.json").write_text(
        json.dumps({"global_step": 100, "base_revision": VALID_BASE_REV}),
        encoding="utf-8",
    )
    return ckpt_dir


def test_hardware_guard_checks_vram_ram_temp_disk_and_actual_drive_free_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    g4_profile = load_yaml_model(
        CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml", HardwareConfig
    )
    storage_cfg = load_yaml_model(
        CONFIGS_DIR / "storage" / "drive_primary.yaml", StorageConfig
    )

    valid_probe = HardwareProbe(
        gpu_name="NVIDIA RTX PRO 6000 Blackwell (G4)",
        gpu_vram_gb=96.0,
        host_ram_gb=96.0,
        temp_disk_free_gb=200.0,
        drive_free_gb=250.0,
    )
    validate_hardware_against_profile(valid_probe, g4_profile, storage_cfg)
    assert g4_profile.precision == "bf16"
    assert g4_profile.min_vram_gb == 90.0

    # 40 GB GPU must fail fast on BF16 profile without silent downgrade,
    # whereas explicitly choosing the 4-bit QLoRA profile passes when RAM/disk satisfy it.
    qlora_profile = load_yaml_model(
        CONFIGS_DIR / "hardware" / "a100_40gb_qlora.yaml", HardwareConfig
    )
    low_vram_probe = valid_probe.model_copy(update={"gpu_vram_gb": 40.0})
    with pytest.raises(HardwareMismatchError, match="VRAM|vram"):
        validate_hardware_against_profile(low_vram_probe, g4_profile, storage_cfg)
    assert g4_profile.precision == "bf16"
    validate_hardware_against_profile(low_vram_probe, qlora_profile, storage_cfg)

    # Low host RAM fails fast.
    low_ram_probe = valid_probe.model_copy(update={"host_ram_gb": 31.5})
    with pytest.raises(HardwareMismatchError, match="RAM|ram"):
        validate_hardware_against_profile(low_ram_probe, g4_profile, storage_cfg)

    # Low temp disk fails fast.
    low_disk_probe = valid_probe.model_copy(update={"temp_disk_free_gb": 50.0})
    with pytest.raises(HardwareMismatchError, match="temp|disk"):
        validate_hardware_against_profile(low_disk_probe, g4_profile, storage_cfg)

    # Low ACTUAL Drive free space fails fast even if account quota is 5 TB.
    low_drive_probe = valid_probe.model_copy(update={"drive_free_gb": 20.0})
    with pytest.raises(HardwareMismatchError, match="Drive|drive"):
        validate_hardware_against_profile(low_drive_probe, g4_profile, storage_cfg)

    # Dynamic probe_hardware checks actual paths (and does not treat unmounted Drive as local disk).
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    drive_dir = tmp_path / "drive"
    drive_dir.mkdir()
    unmounted_drive = tmp_path / "unmounted_drive"

    probe_no_drive = probe_hardware(work_dir, drive_dir=None)
    assert probe_no_drive.drive_free_gb is None
    assert probe_no_drive.host_ram_gb > 0.0
    assert probe_no_drive.temp_disk_free_gb > 0.0

    probe_unmounted = probe_hardware(work_dir, drive_dir=unmounted_drive)
    assert probe_unmounted.drive_free_gb is None

    def _fake_disk_usage(path: Path | str):
        p = Path(path)
        gb = 1024**3
        if p == drive_dir:
            return shutil._ntuple_diskusage(5000 * gb, 4980 * gb, 20 * gb)
        return shutil._ntuple_diskusage(500 * gb, 100 * gb, 400 * gb)

    monkeypatch.setattr(shutil, "disk_usage", _fake_disk_usage)
    probe_with_low_drive = probe_hardware(work_dir, drive_dir=drive_dir)
    assert probe_with_low_drive.temp_disk_free_gb == pytest.approx(400.0)
    assert probe_with_low_drive.drive_free_gb == pytest.approx(20.0)

    # Force simulated G4 VRAM/RAM on probe and verify low Drive free space still triggers failure.
    simulated_g4 = probe_with_low_drive.model_copy(
        update={"gpu_name": "G4", "gpu_vram_gb": 96.0, "host_ram_gb": 128.0}
    )
    with pytest.raises(HardwareMismatchError, match="Drive|drive"):
        validate_hardware_against_profile(simulated_g4, g4_profile, storage_cfg)

    # Mocked CUDA probe checks GPU name and VRAM calculation.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(name="NVIDIA H100 PCIe", total_memory=80 * (1024**3)),
    )
    cuda_probe = probe_hardware(work_dir, drive_dir=drive_dir)
    assert cuda_probe.gpu_name == "NVIDIA H100 PCIe"
    assert cuda_probe.gpu_vram_gb == pytest.approx(80.0)


def test_verify_adapter_only_rejects_sharded_full_base_model_even_with_small_shards(
    tmp_path: Path,
) -> None:
    assert "optimizer.pt" in REQUIRED_TRAINER_STATE_FILES
    assert "model.safetensors.index.json" in FULL_MODEL_FORBIDDEN_PATTERNS

    valid_ckpt = _create_valid_adapter_checkpoint(tmp_path / "valid_ckpt")
    hashes = verify_adapter_only_checkpoint(valid_ckpt)
    assert set(hashes.keys()) == {
        "adapter_config.json",
        "adapter_model.safetensors",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "trainer_state.json",
    }
    assert all(len(digest) == 64 for digest in hashes.values())

    # Tiny 1 KB sharded full base model files MUST still be rejected by file/weight identity.
    sharded_ckpt = _create_valid_adapter_checkpoint(tmp_path / "sharded_full_ckpt")
    (sharded_ckpt / "model.safetensors.index.json").write_bytes(b"{}" * 512)
    (sharded_ckpt / "model-00001-of-00010.safetensors").write_bytes(b"X" * 1024)
    with pytest.raises(CheckpointVerificationError, match="model.safetensors"):
        verify_adapter_only_checkpoint(sharded_ckpt)

    # Single-file or PyTorch bin full model weights (even 16 bytes) MUST also be rejected.
    for forbidden_name in (
        "model.safetensors",
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
        "pytorch_model-00001-of-00008.bin",
    ):
        bad_ckpt = _create_valid_adapter_checkpoint(tmp_path / f"bad_{forbidden_name}")
        (bad_ckpt / forbidden_name).write_bytes(b"tiny-full-weight")
        with pytest.raises(CheckpointVerificationError):
            verify_adapter_only_checkpoint(bad_ckpt)

    # Missing required trainer state file raises CheckpointVerificationError.
    missing_opt = _create_valid_adapter_checkpoint(tmp_path / "missing_opt")
    (missing_opt / "optimizer.pt").unlink()
    with pytest.raises(CheckpointVerificationError, match="optimizer.pt"):
        verify_adapter_only_checkpoint(missing_opt)


def test_drive_sync_corruption_preserves_pointer_and_restore_falls_back_on_bad_pointer_or_missing_file(
    tmp_path: Path,
) -> None:
    drive_run_dir = tmp_path / "drive" / "checkpoints" / "run-001"
    local_100 = _create_valid_adapter_checkpoint(tmp_path / "local" / "checkpoint-100", b"step-100")
    local_200 = _create_valid_adapter_checkpoint(tmp_path / "local" / "checkpoint-200", b"step-200")
    local_300 = _create_valid_adapter_checkpoint(tmp_path / "local" / "checkpoint-300", b"step-300")

    snap_100 = sync_checkpoint_to_drive(
        local_ckpt_dir=local_100,
        drive_run_dir=drive_run_dir,
        base_repo_id="Qwen/Qwen3.8-27B",
        base_revision=VALID_BASE_REV,
        config_sha256=VALID_CFG_SHA,
        dataset_sha256=VALID_DS_SHA,
        step=100,
    )
    snap_200 = sync_checkpoint_to_drive(
        local_ckpt_dir=local_200,
        drive_run_dir=drive_run_dir,
        base_repo_id="Qwen/Qwen3.8-27B",
        base_revision=VALID_BASE_REV,
        config_sha256=VALID_CFG_SHA,
        dataset_sha256=VALID_DS_SHA,
        step=200,
    )
    assert snap_100 == drive_run_dir / "checkpoint-100"
    assert snap_200 == drive_run_dir / "checkpoint-200"
    assert not (drive_run_dir / ".staging-100").exists()
    assert not (drive_run_dir / ".staging-200").exists()

    meta_200 = json.loads((snap_200 / "checkpoint_meta.json").read_text(encoding="utf-8"))
    assert meta_200["weight_identity"] == "lora_adapter_only"
    assert meta_200["base_repo_id"] == "Qwen/Qwen3.8-27B"
    assert meta_200["base_revision"] == VALID_BASE_REV
    assert meta_200["config_sha256"] == VALID_CFG_SHA
    assert meta_200["dataset_sha256"] == VALID_DS_SHA

    pointer_path = drive_run_dir / "latest_verified.json"
    pointer_before = json.loads(pointer_path.read_text(encoding="utf-8"))
    assert pointer_before["step"] == 200
    assert pointer_before["checkpoint_dir"] == "checkpoint-200"

    # Inject corrupted copy during step 300 via copy_hook -> raises, cleans staging, preserves step 200 pointer.
    def _corrupt_copy_hook(src_dir: Path, staging_dir: Path) -> None:
        shutil.copytree(src_dir, staging_dir, dirs_exist_ok=True)
        (staging_dir / "adapter_model.safetensors").write_bytes(b"CORRUPTED-TRANSFER")

    with pytest.raises(CheckpointVerificationError):
        sync_checkpoint_to_drive(
            local_ckpt_dir=local_300,
            drive_run_dir=drive_run_dir,
            base_repo_id="Qwen/Qwen3.8-27B",
            base_revision=VALID_BASE_REV,
            config_sha256=VALID_CFG_SHA,
            dataset_sha256=VALID_DS_SHA,
            step=300,
            copy_hook=_corrupt_copy_hook,
        )
    assert not (drive_run_dir / ".staging-300").exists()
    assert not (drive_run_dir / "checkpoint-300").exists()
    assert json.loads(pointer_path.read_text(encoding="utf-8")) == pointer_before

    # Immutable snapshot check: re-syncing step 200 fails instead of mutating checkpoint-200.
    with pytest.raises(CheckpointVerificationError):
        sync_checkpoint_to_drive(
            local_ckpt_dir=local_200,
            drive_run_dir=drive_run_dir,
            base_repo_id="Qwen/Qwen3.8-27B",
            base_revision=VALID_BASE_REV,
            config_sha256=VALID_CFG_SHA,
            dataset_sha256=VALID_DS_SHA,
            step=200,
        )

    # Corrupt latest_verified.json -> resolve_and_verify_checkpoint scans snapshots and recovers step 200.
    pointer_path.write_text("{corrupt-json", encoding="utf-8")
    recovered = resolve_and_verify_checkpoint(
        drive_run_dir=drive_run_dir,
        expected_base_revision=VALID_BASE_REV,
        expected_config_sha256=VALID_CFG_SHA,
        expected_dataset_sha256=VALID_DS_SHA,
    )
    assert recovered == snap_200

    # Flip a byte in adapter_model.safetensors inside checkpoint-200 -> falls back to checkpoint-100.
    weights_200 = snap_200 / "adapter_model.safetensors"
    raw_200 = bytearray(weights_200.read_bytes())
    raw_200[0] ^= 0xFF
    weights_200.write_bytes(bytes(raw_200))
    recovered_after_bitflip = resolve_and_verify_checkpoint(
        drive_run_dir=drive_run_dir,
        expected_base_revision=VALID_BASE_REV,
        expected_config_sha256=VALID_CFG_SHA,
        expected_dataset_sha256=VALID_DS_SHA,
    )
    assert recovered_after_bitflip == snap_100

    # Also verify deleting optimizer.pt inside a newer snapshot (step 250) falls back to step 100.
    local_250 = _create_valid_adapter_checkpoint(tmp_path / "local" / "checkpoint-250", b"step-250")
    snap_250 = sync_checkpoint_to_drive(
        local_ckpt_dir=local_250,
        drive_run_dir=drive_run_dir,
        base_repo_id="Qwen/Qwen3.8-27B",
        base_revision=VALID_BASE_REV,
        config_sha256=VALID_CFG_SHA,
        dataset_sha256=VALID_DS_SHA,
        step=250,
    )
    (snap_250 / "optimizer.pt").unlink()
    recovered_after_delete = resolve_and_verify_checkpoint(
        drive_run_dir=drive_run_dir,
        expected_base_revision=VALID_BASE_REV,
        expected_config_sha256=VALID_CFG_SHA,
        expected_dataset_sha256=VALID_DS_SHA,
    )
    assert recovered_after_delete == snap_100

    # Mismatched expected_base_revision, config_sha256, or dataset_sha256 -> returns None.
    assert (
        resolve_and_verify_checkpoint(
            drive_run_dir=drive_run_dir,
            expected_base_revision="0" * 40,
            expected_config_sha256=VALID_CFG_SHA,
            expected_dataset_sha256=VALID_DS_SHA,
        )
        is None
    )
    assert (
        resolve_and_verify_checkpoint(
            drive_run_dir=drive_run_dir,
            expected_base_revision=VALID_BASE_REV,
            expected_config_sha256="c" * 64,
            expected_dataset_sha256=VALID_DS_SHA,
        )
        is None
    )
    assert (
        resolve_and_verify_checkpoint(
            drive_run_dir=drive_run_dir,
            expected_base_revision=VALID_BASE_REV,
            expected_config_sha256=VALID_CFG_SHA,
            expected_dataset_sha256="d" * 64,
        )
        is None
    )


def test_git_sync_checks_out_exact_commit_locally(tmp_path: Path) -> None:
    origin_repo = tmp_path / "origin_repo"
    origin_repo.mkdir()
    subprocess.run(["git", "init"], cwd=origin_repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=origin_repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=origin_repo,
        check=True,
        capture_output=True,
    )

    (origin_repo / "app.py").write_text("VERSION = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=origin_repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "commit 1"], cwd=origin_repo, check=True, capture_output=True
    )
    commit1 = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=origin_repo, check=True, capture_output=True, text=True
    ).stdout.strip()

    (origin_repo / "second.py").write_text("SECOND = True\n", encoding="utf-8")
    subprocess.run(["git", "add", "second.py"], cwd=origin_repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "commit 2"], cwd=origin_repo, check=True, capture_output=True
    )
    commit2 = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=origin_repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    assert commit1 != commit2

    # Reject mutable refs like main/HEAD.
    dest_dir = tmp_path / "checkout"
    with pytest.raises(GitSyncError):
        sync_git_repo(str(origin_repo), "main", dest_dir)
    with pytest.raises(GitSyncError):
        sync_git_repo(str(origin_repo), "HEAD", dest_dir)

    # Checkout exact commit1.
    info1 = sync_git_repo(str(origin_repo), commit1, dest_dir)
    assert info1["commit"] == commit1
    assert info1["dest_dir"] == str(dest_dir)
    head1 = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=dest_dir, check=True, capture_output=True, text=True
    ).stdout.strip()
    assert head1 == commit1
    assert (dest_dir / "app.py").is_file()
    assert not (dest_dir / "second.py").exists()

    # Sync existing clean clone to commit2 (also verifies abbreviated immutable SHA works).
    info2 = sync_git_repo(str(origin_repo), commit2[:12], dest_dir)
    assert info2["commit"] == commit2
    head2 = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=dest_dir, check=True, capture_output=True, text=True
    ).stdout.strip()
    assert head2 == commit2
    assert (dest_dir / "second.py").is_file()

    # Dirty working tree must raise GitSyncError rather than silently discarding changes.
    (dest_dir / "app.py").write_text("DIRTY\n", encoding="utf-8")
    with pytest.raises(GitSyncError, match="dirty|clean"):
        sync_git_repo(str(origin_repo), commit1, dest_dir)


def test_cli_launcher_uses_official_drivemount_and_single_shot_new() -> None:
    assert DEFAULT_MAX_RETRIES == 0

    cmds = build_colab_cli_commands(
        gpu="G4",
        session="qwen38-smoke",
        drive_mount_path="/content/drive",
        remote_python_cmd="python -m aiinfra.cli train --stage configs/stages/sft_smoke.yaml",
    )
    assert len(cmds) == 3
    assert cmds[0] == ["colab", "new", "--gpu", "G4", "-s", "qwen38-smoke"]
    assert cmds[1] == ["colab", "drivemount", "-s", "qwen38-smoke", "/content/drive"]
    assert cmds[2][:4] == ["colab", "exec", "-s", "qwen38-smoke"]
    assert any("aiinfra.cli" in part for part in cmds[2])

    # HardwareConfig gpu_type variants like A100-80GB normalize cleanly for colab-cli + support high_mem.
    a100_cmds = build_colab_cli_commands(
        gpu="A100-80GB",
        session="qwen38-a100",
        drive_mount_path="/content/drive",
        remote_python_cmd="notebooks/colab_runner.ipynb",
        colab_bin="C:/Users/MatchAll/.local/bin/colab.exe",
        high_mem=True,
    )
    assert a100_cmds[0] == [
        "C:/Users/MatchAll/.local/bin/colab.exe",
        "new",
        "--gpu",
        "A100",
        "-s",
        "qwen38-a100",
        "--high-mem",
    ]
    assert "-f" in a100_cmds[2]
    assert "notebooks/colab_runner.ipynb" in a100_cmds[2]

    # Reject aggressive retry loops and unsupported GPU profiles.
    with pytest.raises(ValueError, match="retry"):
        build_colab_cli_commands(
            gpu="G4",
            session="qwen38-smoke",
            drive_mount_path="/content/drive",
            remote_python_cmd="python -m aiinfra.cli preflight",
            max_retries=3,
        )
    with pytest.raises(ValueError, match="GPU"):
        build_colab_cli_commands(
            gpu="RTX5070Ti",
            session="bad",
            drive_mount_path="/content/drive",
            remote_python_cmd="python -m aiinfra.cli preflight",
        )


def test_generated_notebook_matches_committed_notebook_and_calls_aiinfra_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert COMMITTED_NOTEBOOK.is_file(), f"Missing committed notebook: {COMMITTED_NOTEBOOK}"
    generated_path = generate_colab_notebook(tmp_path / "colab_runner.ipynb")
    assert generated_path.is_file()

    assert generated_path.read_bytes() == COMMITTED_NOTEBOOK.read_bytes()

    nb_dict = build_colab_notebook_dict()
    assert json.loads(COMMITTED_NOTEBOOK.read_text(encoding="utf-8")) == nb_dict
    assert nb_dict["nbformat"] == 4

    all_source = "\n".join(
        "".join(cell.get("source", [])) for cell in nb_dict["cells"]
    )
    # Must mount Drive, sync immutable Git commit, check hardware, and call python -m aiinfra.cli.
    assert "google.colab" in all_source
    assert "drive.mount" in all_source
    assert "/content/drive" in all_source
    assert "GIT_COMMIT" in all_source
    assert "git" in all_source
    assert "probe_hardware" in all_source or "preflight" in all_source
    assert "python -m aiinfra.cli" in all_source

    # BF16 vs QLoRA differs ONLY via YAML config path.
    assert "configs/hardware/g4_96gb_bf16.yaml" in all_source
    assert "configs/hardware/a100_40gb_qlora.yaml" in all_source

    # Zero duplicated training loop code in thin notebook.
    for forbidden_training_code in (
        "SFTTrainer(",
        "FastModel.get_peft_model",
        "torch.optim.AdamW",
        "loss.backward()",
        "optimizer.step()",
    ):
        assert forbidden_training_code not in all_source

    # Verify Cell 1 export parameters and Cell 5 dispatch logic (export dry-run, real export, preflight, unknown ACTION).
    cell1_src = "".join(nb_dict["cells"][1]["source"])
    for expected_param in ("EXPORT_CONFIG", "BASE_MODEL_DIR", "LLAMA_CPP_DIR", "EXPORT_DRY_RUN"):
        assert expected_param in cell1_src

    cell5_src = "".join(nb_dict["cells"][5]["source"])
    assert "elif ACTION == \"preflight\":" in cell5_src
    assert 'raise ValueError(f"Unsupported ACTION: {ACTION}")' in cell5_src

    def _run_cell5(overrides: dict[str, object]) -> list[list[str]]:
        recorded: list[list[str]] = []

        def _fake_subprocess_run(cmd: list[str], *, check: bool = False) -> SimpleNamespace:
            assert check is True
            recorded.append(list(cmd))
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(subprocess, "run", _fake_subprocess_run)
        ns: dict[str, object] = {
            "MODEL_CONFIG": "configs/models/qwen38_27b_official.yaml",
            "HARDWARE_CONFIG": "configs/hardware/g4_96gb_bf16.yaml",
            "STORAGE_CONFIG": "configs/storage/drive_primary.yaml",
            "DATA_CONFIG": "configs/data/sft_short_compare.yaml",
            "STAGE_CONFIG": "configs/stages/sft_smoke.yaml",
            "WORK_DIR": "/content/work",
            "DRIVE_ROOT": "/content/drive/MyDrive/AIInfra",
            "EXPORT_CONFIG": "configs/export/export_v1.yaml",
            "BASE_MODEL_DIR": "",
            "LLAMA_CPP_DIR": "",
            "EXPORT_DRY_RUN": True,
            "ACTION": "preflight",
        }
        ns.update(overrides)
        exec(compile(cell5_src, "cell5", "exec"), ns)
        return recorded

    # Execute dry-run export (EXPORT_DRY_RUN=True)
    dry_cmds = _run_cell5({"ACTION": "export", "EXPORT_DRY_RUN": True, "BASE_MODEL_DIR": "/tmp/base"})
    assert len(dry_cmds) == 2
    assert dry_cmds[0][3] == "restore"
    assert dry_cmds[1][:4] == [sys.executable, "-m", "aiinfra.cli", "export"]
    assert "--export-config" in dry_cmds[1]
    assert "--work-dir" not in dry_cmds[1]
    assert "--drive-dir" in dry_cmds[1]
    assert "--dry-run-preflight" in dry_cmds[1]
    assert "--base-model-dir" not in dry_cmds[1]

    # Empty BASE_MODEL_DIR forces --dry-run-preflight even if EXPORT_DRY_RUN=False
    empty_base_cmds = _run_cell5({"ACTION": "export", "EXPORT_DRY_RUN": False, "BASE_MODEL_DIR": ""})
    assert "--dry-run-preflight" in empty_base_cmds[1]
    assert "--base-model-dir" not in empty_base_cmds[1]
    assert "--work-dir" not in empty_base_cmds[1]

    # Non-dry-run export with BASE_MODEL_DIR + LLAMA_CPP_DIR
    real_export_cmds = _run_cell5(
        {
            "ACTION": "export",
            "EXPORT_DRY_RUN": False,
            "BASE_MODEL_DIR": "/content/base_27b",
            "LLAMA_CPP_DIR": "/content/llama.cpp",
        }
    )
    assert "--dry-run-preflight" not in real_export_cmds[1]
    assert "--work-dir" not in real_export_cmds[1]
    assert "--base-model-dir" in real_export_cmds[1]
    assert "/content/base_27b" in real_export_cmds[1]
    assert "--llama-cpp-dir" in real_export_cmds[1]
    assert "/content/llama.cpp" in real_export_cmds[1]

    # Preflight skips restore and runs no extra CLI commands
    preflight_cmds = _run_cell5({"ACTION": "preflight"})
    assert preflight_cmds == []

    # Unknown ACTION raises ValueError before calling restore
    with pytest.raises(ValueError, match="Unsupported ACTION: invalid_action"):
        _run_cell5({"ACTION": "invalid_action"})


def test_colab_notebook_cell5_wires_drive_data_dir_across_commands_and_omits_export_workdir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nb_dict = build_colab_notebook_dict()
    cell5_src = "".join(nb_dict["cells"][5]["source"])
    drive_root = tmp_path / "drive_root"
    expected_data_dir = (
        drive_root / "datasets" / "qwen38_27b_official" / "sft_short_compare" / "sft_smoke"
    )

    def _run_cell5_with_drive(action: str, *, extra: dict[str, object] | None = None) -> list[list[str]]:
        recorded: list[list[str]] = []

        def _fake_subprocess_run(cmd: list[str], *, check: bool = False) -> SimpleNamespace:
            assert check is True
            recorded.append(list(cmd))
            if len(cmd) >= 4 and cmd[3] == "prepare-data":
                out_dir = Path(cmd[cmd.index("--output-dir") + 1])
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "train.jsonl").write_text('{"sample_id":"s1"}\n', encoding="utf-8")
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(subprocess, "run", _fake_subprocess_run)
        ns: dict[str, object] = {
            "MODEL_CONFIG": "configs/models/qwen38_27b_official.yaml",
            "HARDWARE_CONFIG": "configs/hardware/g4_96gb_bf16.yaml",
            "STORAGE_CONFIG": "configs/storage/drive_primary.yaml",
            "DATA_CONFIG": "configs/data/sft_short_compare.yaml",
            "STAGE_CONFIG": "configs/stages/sft_smoke.yaml",
            "WORK_DIR": "/content/work",
            "DRIVE_ROOT": str(drive_root),
            "EXPORT_CONFIG": "configs/export/export_v1.yaml",
            "BASE_MODEL_DIR": "/content/base_27b",
            "LLAMA_CPP_DIR": "/content/llama.cpp",
            "EXPORT_DRY_RUN": False,
            "ACTION": action,
        }
        if extra:
            ns.update(extra)
        exec(compile(cell5_src, "cell5", "exec"), ns)
        return recorded

    def _data_dir_arg(cmd: list[str]) -> str:
        assert "--data-dir" in cmd, f"Missing --data-dir in {cmd}"
        return cmd[cmd.index("--data-dir") + 1]

    # 1. Fresh train prepares data into drive_data_dir and passes --data-dir to restore, train, and sync.
    assert not (expected_data_dir / "train.jsonl").exists()
    fresh_cmds = _run_cell5_with_drive("train")
    assert [c[3] for c in fresh_cmds] == ["prepare-data", "restore", "train", "sync"]
    assert fresh_cmds[0][fresh_cmds[0].index("--output-dir") + 1] == str(expected_data_dir)
    for cmd in fresh_cmds[1:]:
        assert _data_dir_arg(cmd) == str(expected_data_dir)

    # 2. Resumed train reuses existing drive_data_dir/train.jsonl without re-running prepare-data.
    assert (expected_data_dir / "train.jsonl").is_file()
    resumed_cmds = _run_cell5_with_drive("train")
    assert [c[3] for c in resumed_cmds] == ["restore", "train", "sync"]
    for cmd in resumed_cmds:
        assert _data_dir_arg(cmd) == str(expected_data_dir)

    # 3. Export passes --data-dir to restore & export, never runs prepare-data, and never overrides --work-dir.
    export_cmds = _run_cell5_with_drive("export")
    assert [c[3] for c in export_cmds] == ["restore", "export"]
    for cmd in export_cmds:
        assert _data_dir_arg(cmd) == str(expected_data_dir)
    assert "--work-dir" not in export_cmds[1]
    assert export_cmds[1][export_cmds[1].index("--drive-dir") + 1] == str(drive_root)


def test_real_sft_checkpoint_roundtrip_via_drive_sync_and_stale_pointer_recovery(
    tmp_path: Path,
) -> None:
    model = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(4))
    opt = torch.optim.AdamW([model.weight], lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    loss = (model(torch.ones(2, 4)) ** 2).sum()
    loss.backward()
    opt.step()
    sched.step()

    local_ckpt = save_full_checkpoint(
        checkpoint_dir=tmp_path / "local_work" / "checkpoint-10",
        adapter_state={"weight": model.weight.detach().clone()},
        adapter_config={"r": 8},
        optimizer=opt,
        scheduler=sched,
        trainer_state={"global_step": 10},
        base_repo_id="Qwen/Qwen3.8-27B",
        base_revision=VALID_BASE_REV,
    )
    drive_run = tmp_path / "drive" / "run-real"
    snap_10 = sync_checkpoint_to_drive(
        local_ckpt_dir=local_ckpt,
        drive_run_dir=drive_run,
        base_repo_id="Qwen/Qwen3.8-27B",
        base_revision=VALID_BASE_REV,
        config_sha256=VALID_CFG_SHA,
        dataset_sha256=VALID_DS_SHA,
        step=10,
    )

    # Simulate a second valid snapshot whose pointer update hadn't landed before preemption.
    local_20 = save_full_checkpoint(
        checkpoint_dir=tmp_path / "local_work" / "checkpoint-20",
        adapter_state={"weight": model.weight.detach().clone() * 2.0},
        adapter_config={"r": 8},
        optimizer=opt,
        scheduler=sched,
        trainer_state={"global_step": 20},
        base_repo_id="Qwen/Qwen3.8-27B",
        base_revision=VALID_BASE_REV,
    )
    stale_pointer = (drive_run / "latest_verified.json").read_text(encoding="utf-8")
    snap_20 = sync_checkpoint_to_drive(
        local_ckpt_dir=local_20,
        drive_run_dir=drive_run,
        base_repo_id="Qwen/Qwen3.8-27B",
        base_revision=VALID_BASE_REV,
        config_sha256=VALID_CFG_SHA,
        dataset_sha256=VALID_DS_SHA,
        step=20,
    )
    (drive_run / "latest_verified.json").write_text(stale_pointer, encoding="utf-8")

    resolved = resolve_and_verify_checkpoint(
        drive_run_dir=drive_run,
        expected_base_revision=VALID_BASE_REV,
        expected_config_sha256=VALID_CFG_SHA,
        expected_dataset_sha256=VALID_DS_SHA,
    )
    assert resolved == snap_20
    assert resolved != snap_10

    restored_model = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        restored_model.weight.zero_()
    restored_opt = torch.optim.AdamW([restored_model.weight], lr=1e-3)
    restored_sched = torch.optim.lr_scheduler.CosineAnnealingLR(restored_opt, T_max=10)
    state = load_full_checkpoint(resolved, restored_model, restored_opt, restored_sched)
    assert state["global_step"] == 20
    assert torch.allclose(restored_model.weight, model.weight * 2.0)


def test_cpu_torch_strictly_isolated_to_dev_and_colab_paths_consume_cuda_pins_verbatim(
    tmp_path: Path,
) -> None:
    pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    # 1. pyproject.toml marks pytorch-cpu explicit=true, scopes torch CPU index strictly to extra="dev",
    # and declares dev/train conflict.
    uv_indexes = pyproject_data["tool"]["uv"]["index"]
    cpu_indexes = [idx for idx in uv_indexes if idx.get("name") == "pytorch-cpu"]
    assert len(cpu_indexes) == 1
    assert cpu_indexes[0]["url"] == "https://download.pytorch.org/whl/cpu"
    assert cpu_indexes[0]["explicit"] is True

    torch_sources = pyproject_data["tool"]["uv"]["sources"]["torch"]
    assert torch_sources == [{"index": "pytorch-cpu", "extra": "dev"}]

    conflicts = pyproject_data["tool"]["uv"]["conflicts"]
    assert [{"extra": "dev"}, {"extra": "train"}] in conflicts

    # 2. Neither notebook_gen.py, colab_runner.ipynb, cli_launcher.py, nor colab_train_pins.yaml
    # contains pytorch-cpu, download.pytorch.org/whl/cpu, or --extra dev.
    colab_files = [
        REPO_ROOT / "src" / "aiinfra" / "colab_runners" / "notebook_gen.py",
        COMMITTED_NOTEBOOK,
        REPO_ROOT / "src" / "aiinfra" / "colab_runners" / "cli_launcher.py",
        CONFIGS_DIR / "env" / "colab_train_pins.yaml",
    ]
    forbidden_substrings = (
        "pytorch" "-cpu",
        "download.pytorch.org/" "whl/cpu",
        "--extra" " dev",
        "--extra=" "dev",
    )
    for path in colab_files:
        text = path.read_text(encoding="utf-8").lower()
        for forbidden in forbidden_substrings:
            assert forbidden not in text, f"{path} must not reference {forbidden!r}"

    # 3. Both notebook_gen.py and colab-launch / build_colab_cli_commands consume colab_train_pins.yaml verbatim.
    pins_path = CONFIGS_DIR / "env" / "colab_train_pins.yaml"
    expected_specs = load_colab_pip_install_specs(pins_path)
    assert len(expected_specs) == 12
    assert "torch==2.14.1" in expected_specs
    assert "unsloth==2026.11.12" in expected_specs

    cmds_with_pins = build_colab_cli_commands(
        gpu="G4",
        session="qwen38-pins",
        drive_mount_path="/content/drive",
        remote_python_cmd="python -m aiinfra.cli train",
        pins_path=pins_path,
    )
    assert len(cmds_with_pins) == 4
    assert cmds_with_pins[2] == ["colab", "install", "-s", "qwen38-pins", *expected_specs]
    assert cmds_with_pins[3][:4] == ["colab", "exec", "-s", "qwen38-pins"]

    nb_dict = build_colab_notebook_dict()
    cell3_src = "".join(nb_dict["cells"][3]["source"])
    assert "colab_train_pins.yaml" in cell3_src
    assert 'pinned_specs = [f"{pkg}{spec}" for pkg, spec in pins["packages"].items()]' in cell3_src
    assert '"--no-deps", "-e", str(repo_dir)' in cell3_src

    # Verify load_colab_pip_install_specs rejects CPU torch specs if injected into a pins YAML.
    bad_pins = tmp_path / "bad_pins.yaml"
    bad_pins.write_text(
        'python_version: "3.12"\npackages:\n  torch: "==2.15.0+cpu"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="CPU"):
        load_colab_pip_install_specs(bad_pins)


def test_drive_corrupt_snapshot_quarantined_and_republished_while_healthy_stays_immutable(
    tmp_path: Path,
) -> None:
    drive_run_dir = tmp_path / "drive" / "checkpoints" / "qwen38_27b_official" / "sft_short_compare"
    local_2 = _create_valid_adapter_checkpoint(tmp_path / "local" / "checkpoint-2", b"step-2-weights")
    local_4_bad = _create_valid_adapter_checkpoint(tmp_path / "local" / "checkpoint-4-old", b"step-4-v1")
    local_4_new = _create_valid_adapter_checkpoint(tmp_path / "local" / "checkpoint-4-new", b"step-4-v2")

    snap_2 = sync_checkpoint_to_drive(
        local_ckpt_dir=local_2,
        drive_run_dir=drive_run_dir,
        base_repo_id="Qwen/Qwen3.8-27B",
        base_revision=VALID_BASE_REV,
        config_sha256=VALID_CFG_SHA,
        dataset_sha256=VALID_DS_SHA,
        step=2,
    )
    snap_4 = sync_checkpoint_to_drive(
        local_ckpt_dir=local_4_bad,
        drive_run_dir=drive_run_dir,
        base_repo_id="Qwen/Qwen3.8-27B",
        base_revision=VALID_BASE_REV,
        config_sha256=VALID_CFG_SHA,
        dataset_sha256=VALID_DS_SHA,
        step=4,
    )

    # Corrupt checkpoint-4 on Drive (flip bytes in adapter_model.safetensors).
    (snap_4 / "adapter_model.safetensors").write_bytes(b"CORRUPTED-DRIVE-BYTES")

    # 1. resolve_and_verify_checkpoint falls back to healthy checkpoint-2.
    fallback = resolve_and_verify_checkpoint(
        drive_run_dir=drive_run_dir,
        expected_base_revision=VALID_BASE_REV,
        expected_config_sha256=VALID_CFG_SHA,
        expected_dataset_sha256=VALID_DS_SHA,
    )
    assert fallback == snap_2

    # 2. Republishing new checkpoint-4 succeeds and quarantines corrupt checkpoint-4 as corrupt-checkpoint-4-*.
    republished_4 = sync_checkpoint_to_drive(
        local_ckpt_dir=local_4_new,
        drive_run_dir=drive_run_dir,
        base_repo_id="Qwen/Qwen3.8-27B",
        base_revision=VALID_BASE_REV,
        config_sha256=VALID_CFG_SHA,
        dataset_sha256=VALID_DS_SHA,
        step=4,
    )
    assert republished_4 == drive_run_dir / "checkpoint-4"
    assert (republished_4 / "adapter_model.safetensors").read_bytes() == b"step-4-v2"

    quarantined = [
        p
        for p in drive_run_dir.iterdir()
        if p.is_dir() and p.name.startswith("corrupt-checkpoint-4-")
    ]
    assert len(quarantined) == 1
    assert (quarantined[0] / "adapter_model.safetensors").read_bytes() == b"CORRUPTED-DRIVE-BYTES"

    # 3. resolve_and_verify_checkpoint resolves new healthy checkpoint-4 and ignores corrupt-checkpoint-*.
    resolved_after = resolve_and_verify_checkpoint(
        drive_run_dir=drive_run_dir,
        expected_base_revision=VALID_BASE_REV,
        expected_config_sha256=VALID_CFG_SHA,
        expected_dataset_sha256=VALID_DS_SHA,
    )
    assert resolved_after == republished_4

    # 4. Re-syncing healthy immutable checkpoint-4 STILL raises CheckpointVerificationError.
    with pytest.raises(CheckpointVerificationError, match="Refusing to overwrite immutable Drive snapshot"):
        sync_checkpoint_to_drive(
            local_ckpt_dir=local_4_new,
            drive_run_dir=drive_run_dir,
            base_repo_id="Qwen/Qwen3.8-27B",
            base_revision=VALID_BASE_REV,
            config_sha256=VALID_CFG_SHA,
            dataset_sha256=VALID_DS_SHA,
            step=4,
        )


def test_cli_launcher_repo_bootstrap_clones_checks_out_and_installs_editable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    origin_repo = tmp_path / "origin_repo"
    origin_repo.mkdir()
    subprocess.run(["git", "init"], cwd=origin_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=origin_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=origin_repo, check=True, capture_output=True)
    (origin_repo / "marker.txt").write_text("rev1\n", encoding="utf-8")
    subprocess.run(["git", "add", "marker.txt"], cwd=origin_repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "rev1"], cwd=origin_repo, check=True, capture_output=True)
    commit1 = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=origin_repo, check=True, capture_output=True, text=True
    ).stdout.strip()

    (origin_repo / "marker.txt").write_text("rev2\n", encoding="utf-8")
    subprocess.run(["git", "add", "marker.txt"], cwd=origin_repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "rev2"], cwd=origin_repo, check=True, capture_output=True)
    commit2 = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=origin_repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    assert commit1 != commit2

    # Reject mutable refs and half-specified repo/commit pairs.
    with pytest.raises(ValueError, match="immutable"):
        build_colab_cli_commands(
            gpu="G4",
            session="bad-ref",
            drive_mount_path="/content/drive",
            remote_python_cmd="python -m aiinfra.cli preflight",
            repo_url=str(origin_repo),
            git_commit="main",
        )
    with pytest.raises(ValueError, match="immutable"):
        build_remote_exec_stdin(
            "python -m aiinfra.cli preflight",
            repo_url=str(origin_repo),
            git_commit="HEAD",
        )
    with pytest.raises(ValueError, match="together"):
        build_colab_cli_commands(
            gpu="G4",
            session="missing-commit",
            drive_mount_path="/content/drive",
            remote_python_cmd="python -m aiinfra.cli preflight",
            repo_url=str(origin_repo),
            git_commit=None,
        )

    work_dir = tmp_path / "colab_work"
    cmds = build_colab_cli_commands(
        gpu="G4",
        session="boot-sess",
        drive_mount_path="/content/drive",
        remote_python_cmd="python -m aiinfra.cli preflight",
        repo_url=str(origin_repo),
        git_commit=commit1,
        work_dir=str(work_dir),
    )
    exec_cmd = cmds[-1]
    assert f"AIINFRA_REPO_URL={origin_repo}" in exec_cmd
    assert f"AIINFRA_GIT_COMMIT={commit1}" in exec_cmd
    assert f"AIINFRA_WORK_DIR={work_dir}" in exec_cmd

    stdin_script = build_remote_exec_stdin(
        "python -c \"import pathlib; print('CWD_MARKER=' + pathlib.Path('marker.txt').read_text().strip())\"",
        repo_url=str(origin_repo),
        git_commit=commit1,
        work_dir=str(work_dir),
    )
    compile(stdin_script, "<remote_exec>", "exec")
    assert "http.https://github.com/.extraheader" in stdin_script
    assert "--no-deps" in stdin_script
    assert "os.chdir" in stdin_script

    # Execute generated bootstrap script in-process against real local git repo, intercepting only `pip install`.
    recorded_pip: list[list[str]] = []
    recorded_final: list[tuple[list[str], Path]] = []
    real_run = subprocess.run

    def _intercept_pip(cmd: list[str], *args, **kwargs):
        if len(cmd) >= 4 and cmd[1:4] == ["-m", "pip", "install"]:
            recorded_pip.append(list(cmd))
            return SimpleNamespace(returncode=0)
        if cmd and cmd[0] == "python":
            recorded_final.append((list(cmd), Path.cwd()))
            return SimpleNamespace(returncode=0)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setenv("AIINFRA_REPO_URL", str(origin_repo))
    monkeypatch.setenv("AIINFRA_GIT_COMMIT", commit1)
    monkeypatch.setenv("AIINFRA_WORK_DIR", str(work_dir))
    monkeypatch.setenv("AIINFRA_CMD", "python -m aiinfra.cli preflight")
    monkeypatch.setenv("GITHUB_TOKEN", "secret_test_token_never_persisted")
    monkeypatch.setattr(subprocess, "run", _intercept_pip)

    saved_cwd = Path.cwd()
    try:
        exec(compile(stdin_script, "<remote_exec>", "exec"), {})
    finally:
        monkeypatch.undo()
        import os

        os.chdir(saved_cwd)

    cloned_repo = work_dir / "AIInfra"
    assert (cloned_repo / ".git").is_dir()
    assert (cloned_repo / "marker.txt").read_text(encoding="utf-8") == "rev1\n"
    head_out = subprocess.run(
        ["git", "-C", str(cloned_repo), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert head_out == commit1
    git_config_text = (cloned_repo / ".git" / "config").read_text(encoding="utf-8")
    assert "secret_test_token_never_persisted" not in git_config_text
    assert recorded_pip == [[sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", str(cloned_repo)]]
    assert recorded_final == [(["python", "-m", "aiinfra.cli", "preflight"], cloned_repo)]
