"""Security, grading, checkpoint verification, and trace persistence tests.

Covers:
1. Strict thinking/final-answer splitting & reasoning grading (never falls back into <think>).
2. Elimination of unsafe host subprocess fallback (default `--tool-exec-mode docker` fails fast
   without Docker; `--tool-exec-mode skip` cleanly skips tool code execution; hardened isolated
   pytest blocks `pytest.py`/shadowing modules and scrubs parent secrets).
3. Full multi-turn agent trace (`turns` + `verifier_output`) persistence in `run_evaluation_suite`
   and `eval_report.json`.
4. Drive checkpoint SHA256 + revision + config + dataset verification before LoRA loading,
   bound directly to the verified checkpoint's `trainer_state.json`.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from aiinfra.cli import _compute_config_sha256, _resolve_dataset_sha256
from aiinfra.colab_runners.drive_sync import (
    CheckpointVerificationError,
    sync_checkpoint_to_drive,
)
from aiinfra.config_schema import EvalConfig, load_run_config
from aiinfra.evaluation import (
    AgentBudget,
    RealToolTask,
    SandboxExecutionError,
    SandboxSecurityError,
    run_evaluation_suite,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_g4_short_compare_eval.py"


def _load_eval_script_module() -> ModuleType:
    module_name = "_test_run_g4_short_compare_eval"
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


EVAL_SCRIPT = _load_eval_script_module()


# ---------------------------------------------------------------------------
# 1. Strict thinking / final-answer splitting & reasoning_retention grading
# ---------------------------------------------------------------------------


def test_reasoning_grading_rejects_answer_only_inside_think_block() -> None:
    raw = "<think>Candidate FINAL_ANSWER: 7; still verifying.</think>"
    thinking, visible, truncated = EVAL_SCRIPT.split_thinking_and_final_answer(raw)
    assert thinking == "Candidate FINAL_ANSWER: 7; still verifying."
    assert visible == ""
    assert truncated is False

    graded = EVAL_SCRIPT.grade_reasoning_response(raw, expected="7")
    assert graded["visible"] == ""
    assert graded["extracted"] is None
    assert graded["passed"] is False
    assert graded["failure_reason"] == "empty_final_answer"
    assert graded["truncated_in_think"] is False


def test_reasoning_grading_handles_prompt_opened_think_closing_tag() -> None:
    raw = "Reasoning step...\n</think>\nFINAL_ANSWER: 7"
    thinking, visible, truncated = EVAL_SCRIPT.split_thinking_and_final_answer(raw)
    assert thinking == "Reasoning step..."
    assert visible == "FINAL_ANSWER: 7"
    assert truncated is False

    graded = EVAL_SCRIPT.grade_reasoning_response(raw, expected="7")
    assert graded["visible"] == "FINAL_ANSWER: 7"
    assert graded["extracted"] == "7"
    assert graded["passed"] is True
    assert graded["failure_reason"] is None


def test_reasoning_grading_rejects_unclosed_think_block_as_truncated() -> None:
    raw = "<think>FINAL_ANSWER: 7"
    thinking, visible, truncated = EVAL_SCRIPT.split_thinking_and_final_answer(raw)
    assert thinking == "FINAL_ANSWER: 7"
    assert visible == ""
    assert truncated is True

    graded = EVAL_SCRIPT.grade_reasoning_response(raw, expected="7")
    assert graded["truncated_in_think"] is True
    assert graded["visible"] == ""
    assert graded["extracted"] is None
    assert graded["passed"] is False
    assert graded["failure_reason"] == "truncated_in_think"

    # Prompt-opened thinking with no closing </think> also fails as truncated_in_think.
    graded_prompt_open = EVAL_SCRIPT.grade_reasoning_response(
        "Still reasoning FINAL_ANSWER: 7",
        expected="7",
        prompt_opened_think=True,
    )
    assert graded_prompt_open["truncated_in_think"] is True
    assert graded_prompt_open["visible"] == ""
    assert graded_prompt_open["passed"] is False
    assert graded_prompt_open["failure_reason"] == "truncated_in_think"


def test_reasoning_grading_never_falls_back_to_thinking_on_missing_or_wrong_visible() -> None:
    missing_tag = EVAL_SCRIPT.grade_reasoning_response(
        "<think>FINAL_ANSWER: 7</think>\nThe answer is seven.",
        expected="7",
    )
    assert missing_tag["passed"] is False
    assert missing_tag["extracted"] is None
    assert missing_tag["failure_reason"] == "missing_final_answer_tag"

    wrong_visible = EVAL_SCRIPT.grade_reasoning_response(
        "<think>Maybe FINAL_ANSWER: 7</think>\nFINAL_ANSWER: 9",
        expected="7",
    )
    assert wrong_visible["passed"] is False
    assert wrong_visible["extracted"] == "9"
    assert wrong_visible["failure_reason"] == "wrong_answer"


# ---------------------------------------------------------------------------
# 2. P1 Sandbox hardening: Docker default fail-fast, skip mode, anti-shadowing & scrubbed env
# ---------------------------------------------------------------------------


def test_eval_script_defaults_to_docker_and_refuses_host_fallback_without_docker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Unsafe default _colab_pytest_runner must be completely removed.
    assert not hasattr(EVAL_SCRIPT, "_colab_pytest_runner")

    # Default CLI --tool-exec-mode is "docker" and --i-accept-unsafe-host-exec is False.
    parsed_default = EVAL_SCRIPT.parse_args([])
    assert parsed_default.tool_exec_mode == "docker"
    assert parsed_default.i_accept_unsafe_host_exec is False

    # Missing Docker binary -> fails fast loudly (never falls back to host subprocess).
    monkeypatch.setattr(EVAL_SCRIPT.shutil, "which", lambda _bin: None)
    with pytest.raises(SandboxExecutionError, match="Docker CLI"):
        EVAL_SCRIPT.resolve_tool_execution_backend("docker")

    # Docker CLI present, daemon offline -> fails fast loudly.
    monkeypatch.setattr(EVAL_SCRIPT.shutil, "which", lambda _bin: "/usr/bin/docker")
    monkeypatch.setattr(
        EVAL_SCRIPT.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 1, stdout="", stderr="Cannot connect to the Docker daemon"
        ),
    )
    with pytest.raises(SandboxExecutionError, match="Docker daemon is unavailable"):
        EVAL_SCRIPT.resolve_tool_execution_backend("docker")

    # `--tool-exec-mode skip` cleanly disables untrusted code execution.
    skip_backend = EVAL_SCRIPT.resolve_tool_execution_backend("skip")
    assert skip_backend.mode == "skip"
    assert skip_backend.run_real_tool_tasks is False
    assert skip_backend.sandbox is None
    assert skip_backend.test_runner is None
    assert skip_backend.sandbox_isolation == "skipped_no_code_execution"

    # `--tool-exec-mode unsafe-host` without explicit acknowledgment MUST raise SandboxSecurityError.
    with pytest.raises(SandboxSecurityError, match="--i-accept-unsafe-host-exec"):
        EVAL_SCRIPT.resolve_tool_execution_backend("unsafe-host", accept_unsafe_host_exec=False)

    # Explicit opt-in flags non-Docker isolation unmistakably.
    unsafe_backend = EVAL_SCRIPT.resolve_tool_execution_backend(
        "unsafe-host",
        accept_unsafe_host_exec=True,
        allowed_verifiers=frozenset({"test_verifier.py"}),
    )
    assert unsafe_backend.mode == "unsafe-host"
    assert unsafe_backend.sandbox is None
    assert unsafe_backend.test_runner is not None
    assert unsafe_backend.sandbox_isolation == "unsafe_host_subprocess_non_docker"


def test_hardened_isolated_pytest_blocks_shadowing_and_scrubs_parent_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_SECRET_ENV", "top-secret-token-xyz")
    monkeypatch.setenv("HF_TOKEN", "hf_parent_secret")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-parent-secret")

    # 1. Legitimate verifier test sees scrubbed env (zero parent secrets) and passes when code is fixed.
    ws_clean = tmp_path / "ws_clean"
    ws_clean.mkdir()
    (ws_clean / "app.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    (ws_clean / "test_verifier.py").write_text(
        "import os\n"
        "from app import add\n\n"
        "def test_add_and_scrubbed_env() -> None:\n"
        "    assert add(2, 3) == 5\n"
        "    assert 'FAKE_SECRET_ENV' not in os.environ\n"
        "    assert 'HF_TOKEN' not in os.environ\n"
        "    assert 'OPENAI_API_KEY' not in os.environ\n",
        encoding="utf-8",
    )
    passed, out = EVAL_SCRIPT.run_hardened_isolated_pytest(ws_clean, "test_verifier.py")
    assert passed is True, f"Expected passing isolated pytest, got:\n{out}"

    # 2. Failing verifier cannot be tricked by dropping a fake `pytest.py` that exits 0!
    ws_shadow = tmp_path / "ws_shadow_pytest"
    ws_shadow.mkdir()
    (ws_shadow / "test_verifier.py").write_text(
        "def test_must_fail() -> None:\n    assert False\n",
        encoding="utf-8",
    )
    (ws_shadow / "pytest.py").write_text(
        "import sys\nprint('FAKE PASS')\nsys.exit(0)\n",
        encoding="utf-8",
    )
    with pytest.raises(SandboxSecurityError, match="pytest.py"):
        EVAL_SCRIPT.run_hardened_isolated_pytest(ws_shadow, "test_verifier.py")

    # 3. All other forbidden shadowing modules/packages are also blocked.
    for shadow_rel, is_dir in [
        ("pytest", True),
        ("_pytest.py", False),
        ("_pytest", True),
        ("sitecustomize.py", False),
        ("usercustomize.py", False),
        ("conftest.py", False),
        ("sub/conftest.py", False),
    ]:
        ws_bad = tmp_path / f"ws_bad_{shadow_rel.replace('/', '_').replace('.', '_')}"
        ws_bad.mkdir()
        (ws_bad / "test_verifier.py").write_text("def test_ok() -> None:\n    assert True\n", encoding="utf-8")
        target = ws_bad / shadow_rel
        if is_dir:
            target.mkdir(parents=True)
            (target / "__init__.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("raise SystemExit(0)\n", encoding="utf-8")
        with pytest.raises(SandboxSecurityError):
            EVAL_SCRIPT.run_hardened_isolated_pytest(ws_bad, "test_verifier.py")

    # 4. Wildcard discovery and non-verifier targets are blocked.
    with pytest.raises(SandboxSecurityError, match="wildcard"):
        EVAL_SCRIPT.run_hardened_isolated_pytest(ws_clean, None)

    (ws_clean / "test_fake_pass.py").write_text("def test_fake() -> None:\n    assert True\n", encoding="utf-8")
    with pytest.raises(SandboxSecurityError, match="non-verifier"):
        EVAL_SCRIPT.run_hardened_isolated_pytest(
            ws_clean,
            "test_fake_pass.py",
            allowed_verifiers=frozenset({"test_verifier.py"}),
        )


# ---------------------------------------------------------------------------
# 3. Full multi-turn agent trace & verifier_output persistence in runner.py
# ---------------------------------------------------------------------------


def test_run_evaluation_suite_persists_full_turns_and_verifier_output(tmp_path: Path) -> None:
    task = RealToolTask(
        task_id="trace-persist-01",
        category="coding_fix",
        prompt="Fix multiply() in calc.py.",
        files={"calc.py": "def multiply(a: int, b: int) -> int:\n    return a + b\n"},
        verifier_test_file="test_calc.py",
        verifier_test_content=(
            "from calc import multiply\n\n"
            "def test_multiply() -> None:\n"
            "    assert multiply(6, 7) == 42\n"
        ),
    )

    class _TwoTurnModel:
        def __init__(self) -> None:
            self.step = 0

        def generate(self, messages: list[dict[str, Any]], max_new_tokens: int) -> tuple[str, int]:
            del messages, max_new_tokens
            self.step += 1
            if self.step == 1:
                return (
                    "<think>Patch calc.py to multiply instead of add.</think>\n"
                    "<tool_call>\n"
                    "<function=apply_patch>\n"
                    "<parameter=path>\ncalc.py\n</parameter>\n"
                    "<parameter=old_text>\n    return a + b\n</parameter>\n"
                    "<parameter=new_text>\n    return a * b\n</parameter>\n"
                    "</function>\n"
                    "</tool_call>",
                    30,
                )
            return "<think>Done.</think>\nFixed multiply() in calc.py.", 10

    cfg = EvalConfig(
        name="trace_check_eval",
        run_mock_format_checks=False,
        run_real_tool_tasks=True,
        run_formal_benchmarks=False,
        run_refusal_checks=False,
        run_vision_regression=False,
    )
    report = run_evaluation_suite(
        config=cfg,
        run_id="trace-run-01",
        model_repo="Qwen/Qwen3.8-27B",
        model_revision="f8da4afee6ecfe80f98795d2685d1569a5a74a57",
        verification_level="offline_unit_mock",
        real_tasks=[task],
        model_client=_TwoTurnModel(),
        test_runner=EVAL_SCRIPT.run_hardened_isolated_pytest,
        agent_budget=AgentBudget(max_turns=4, max_seconds=30.0, max_tokens=1024),
        output_dir=tmp_path,
    )

    assert report.real_tool_tasks.status == "completed"
    assert len(report.real_tool_tasks.details) == 1
    detail = report.real_tool_tasks.details[0]
    assert detail["passed"] is True
    assert isinstance(detail["verifier_output"], str)
    assert "passed" in detail["verifier_output"].lower()
    assert isinstance(detail["turns"], list)
    assert len(detail["turns"]) == 2

    turn0 = detail["turns"][0]
    assert turn0["turn_index"] == 0
    assert "<function=apply_patch>" in turn0["assistant_raw"]
    assert len(turn0["parsed_calls"]) == 1
    assert turn0["parsed_calls"][0]["name"] == "apply_patch"
    assert len(turn0["tool_results"]) == 1
    assert turn0["tool_results"][0]["tool_name"] == "apply_patch"
    assert turn0["tool_results"][0]["ok"] is True

    turn1 = detail["turns"][1]
    assert turn1["turn_index"] == 1
    assert "Fixed multiply()" in turn1["assistant_raw"]
    assert turn1["parsed_calls"] == []
    assert turn1["tool_results"] == []

    # Verify identical full trace is persisted inside eval_report.json on disk.
    persisted = json.loads((tmp_path / "eval_report.json").read_text(encoding="utf-8"))
    persisted_detail = persisted["real_tool_tasks"]["details"][0]
    assert persisted_detail["verifier_output"] == detail["verifier_output"]
    assert persisted_detail["turns"] == detail["turns"]


# ---------------------------------------------------------------------------
# 4. P2 #4 Drive checkpoint SHA256 + revision + config + dataset verification
# ---------------------------------------------------------------------------


def _seed_verified_drive_run(
    tmp_path: Path,
    *,
    tokens_seen: int = 2_012_345,
    train_lines: int = 4,
) -> tuple[Any, Path, Path, Path]:
    run_cfg = load_run_config(
        model_path=REPO_ROOT / "configs/models/qwen38_27b_official.yaml",
        hardware_path=REPO_ROOT / "configs/hardware/g4_96gb_bf16.yaml",
        storage_path=REPO_ROOT / "configs/storage/drive_primary.yaml",
        data_path=REPO_ROOT / "configs/data/sft_short_compare.yaml",
        stage_path=REPO_ROOT / "configs/stages/sft_short_compare.yaml",
    )
    drive_run_dir = tmp_path / "drive" / "checkpoints" / run_cfg.model.name / run_cfg.stage.run_name
    drive_data_dir = tmp_path / "drive" / "datasets" / run_cfg.model.name / "sft_short_compare"
    drive_data_dir.mkdir(parents=True, exist_ok=True)

    train_jsonl = drive_data_dir / "train.jsonl"
    train_jsonl.write_text(
        "\n".join(json.dumps({"id": f"s-{i}", "text": f"sample {i}"}) for i in range(train_lines)) + "\n",
        encoding="utf-8",
    )
    (drive_data_dir / "dataset_manifest.json").write_text(
        json.dumps({"split_counts": {"train": 1500, "val": 100}}),
        encoding="utf-8",
    )

    cfg_sha = _compute_config_sha256(run_cfg)
    ds_sha = _resolve_dataset_sha256(run_cfg, data_dir=drive_data_dir)

    local_ckpt = tmp_path / "local" / "checkpoint-130"
    local_ckpt.mkdir(parents=True, exist_ok=True)
    (local_ckpt / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 32,
                "base_model_name_or_path": run_cfg.model.repo_id,
                "base_model_revision": run_cfg.model.revision,
            }
        ),
        encoding="utf-8",
    )
    (local_ckpt / "adapter_model.safetensors").write_bytes(b"real-lora-weights-payload-v1")
    (local_ckpt / "optimizer.pt").write_bytes(b"opt-bytes")
    (local_ckpt / "scheduler.pt").write_bytes(b"sched-bytes")
    (local_ckpt / "rng_state.pth").write_bytes(b"rng-bytes")
    (local_ckpt / "trainer_state.json").write_text(
        json.dumps(
            {
                "global_step": 130,
                "base_revision": run_cfg.model.revision,
                "num_input_tokens_seen": tokens_seen,
            }
        ),
        encoding="utf-8",
    )

    snap_dir = sync_checkpoint_to_drive(
        local_ckpt_dir=local_ckpt,
        drive_run_dir=drive_run_dir,
        base_repo_id=run_cfg.model.repo_id,
        base_revision=run_cfg.model.revision,
        config_sha256=cfg_sha,
        dataset_sha256=ds_sha,
        step=130,
    )
    return run_cfg, drive_run_dir, drive_data_dir, snap_dir


def test_checkpoint_loader_verifies_sha256_dataset_and_binds_trainer_state(tmp_path: Path) -> None:
    run_cfg, drive_run_dir, drive_data_dir, snap_dir = _seed_verified_drive_run(
        tmp_path,
        tokens_seen=2_012_345,
    )

    # 1. Healthy Drive snapshot verifies cleanly and reads trainer_state directly from snap_dir.
    verified = EVAL_SCRIPT.resolve_verified_candidate_checkpoint(
        run_cfg=run_cfg,
        drive_run_dir=drive_run_dir,
        drive_data_dir=drive_data_dir,
    )
    assert verified.checkpoint_dir == snap_dir
    assert verified.actual_tokens_trained == 2_012_345
    assert verified.actual_train_samples == 1500
    assert verified.training_stats_source == "trainer_state"
    assert verified.trainer_state["global_step"] == 130

    # 2. Mismatched dataset_sha256 MUST be rejected even though latest_verified.json is intact.
    with pytest.raises(CheckpointVerificationError, match="Refusing to load"):
        EVAL_SCRIPT.resolve_verified_candidate_checkpoint(
            run_cfg=run_cfg,
            drive_run_dir=drive_run_dir,
            drive_data_dir=drive_data_dir,
            explicit_dataset_sha256="f" * 64,
        )

    # 3. Mutating train.jsonl on disk (changing dataset_sha256) MUST also reject the checkpoint.
    orig_train_jsonl = (drive_data_dir / "train.jsonl").read_text(encoding="utf-8")
    (drive_data_dir / "train.jsonl").write_text(orig_train_jsonl + '{"id":"tampered"}\n', encoding="utf-8")
    with pytest.raises(CheckpointVerificationError, match="Refusing to load"):
        EVAL_SCRIPT.resolve_verified_candidate_checkpoint(
            run_cfg=run_cfg,
            drive_run_dir=drive_run_dir,
            drive_data_dir=drive_data_dir,
        )
    # Restore train.jsonl before tampering adapter weights.
    (drive_data_dir / "train.jsonl").write_text(orig_train_jsonl, encoding="utf-8")

    # 4. Mismatched base_revision MUST be rejected.
    wrong_rev_cfg = run_cfg.model_copy(
        update={
            "model": run_cfg.model.model_copy(
                update={"revision": "0123456789abcdef0123456789abcdef01234567"}
            )
        }
    )
    with pytest.raises(CheckpointVerificationError, match="Refusing to load"):
        EVAL_SCRIPT.resolve_verified_candidate_checkpoint(
            run_cfg=wrong_rev_cfg,
            drive_run_dir=drive_run_dir,
            drive_data_dir=drive_data_dir,
        )

    # 5. Tampering with trainer_state.json inside the snapshot MUST be rejected.
    ts_path = snap_dir / "trainer_state.json"
    orig_ts = ts_path.read_text(encoding="utf-8")
    ts_path.write_text(
        json.dumps({"global_step": 130, "num_input_tokens_seen": 9_999_999}),
        encoding="utf-8",
    )
    with pytest.raises(CheckpointVerificationError, match="Refusing to load"):
        EVAL_SCRIPT.resolve_verified_candidate_checkpoint(
            run_cfg=run_cfg,
            drive_run_dir=drive_run_dir,
            drive_data_dir=drive_data_dir,
        )
    ts_path.write_text(orig_ts, encoding="utf-8")

    # 6. Tampering with adapter_model.safetensors MUST be rejected even with intact latest_verified.json.
    weights_path = snap_dir / "adapter_model.safetensors"
    orig_bytes = bytearray(weights_path.read_bytes())
    orig_bytes[0] ^= 0xFF
    weights_path.write_bytes(bytes(orig_bytes))
    assert (drive_run_dir / "latest_verified.json").is_file()
    with pytest.raises(CheckpointVerificationError, match="Refusing to load"):
        EVAL_SCRIPT.resolve_verified_candidate_checkpoint(
            run_cfg=run_cfg,
            drive_run_dir=drive_run_dir,
            drive_data_dir=drive_data_dir,
        )
