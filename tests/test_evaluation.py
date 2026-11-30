from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from aiinfra.config_schema import EvalConfig, JudgeConfig, LocalGgufProfilesConfig, ShortCompareRules, StageConfig, load_yaml_model
from aiinfra.evaluation import (
    AgentBudget,
    AgentTaskResult,
    ComparisonIntegrityError,
    DockerSandboxExecutor,
    EvalReport,
    EvalSectionResult,
    GatedJudgeClient,
    JudgeBudgetExceededError,
    JudgeDisabledError,
    JudgeVerdict,
    ModelEvalSnapshot,
    OpenAICompatibleAgentClient,
    RealToolTask,
    SandboxSecurityError,
    SelectionDecision,
    build_llama_server_command,
    compute_max_single_step_tokens,
    evaluate_refusal_behavior,
    load_real_tool_tasks,
    render_markdown_report,
    run_agent_task,
    run_evaluation_suite,
    score_mock_tool_format,
    select_winning_base,
)
from aiinfra.evaluation.agent_loop import WorkspaceToolExecutor
from aiinfra.templates.qwen38 import OfflineQwen38Tokenizer, ParsedToolCall

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"
TASKS_JSON = REPO_ROOT / "eval_assets" / "real_tool_tasks" / "tasks.json"
VISION_MANIFEST = REPO_ROOT / "eval_assets" / "vision_regression" / "manifest.json"


def _trusted_local_pytest_runner(workspace_dir: Path, test_target: str | None) -> tuple[bool, str]:
    """Test-only helper executing deterministic pytest inside a temp workspace on test-controlled files."""
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    if test_target:
        cmd.append(test_target)
    proc = subprocess.run(
        cmd,
        cwd=str(workspace_dir),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    output = "\n".join(part for part in (proc.stdout.strip(), proc.stderr.strip()) if part)
    return proc.returncode == 0, output


class _ScriptedRecoveryModel:
    """Fake model client emitting Qwen3.8 XML <tool_call> sequences and reading <tool_response>."""

    def __init__(self) -> None:
        self.observed_messages: list[list[dict[str, Any]]] = []
        self.step = 0

    def generate(self, messages: list[dict[str, Any]], max_new_tokens: int) -> tuple[str, int]:
        assert max_new_tokens > 0
        self.observed_messages.append([dict(m) for m in messages])
        self.step += 1

        if self.step == 1:
            return (
                "<think>\nFirst inspect app.py to see why sanitize_path fails.\n</think>\n\n"
                "<tool_call>\n"
                "<function=read_file>\n"
                "<parameter=path>\n"
                "app.py\n"
                "</parameter>\n"
                "</function>\n"
                "</tool_call>",
                32,
            )
        if self.step == 2:
            # Verify tool response from read_file was injected cleanly
            assert messages[-1]["role"] == "tool"
            assert "def load_note" in messages[-1]["content"]
            # Emit a broken patch (still vulnerable / buggy) so run_tests fails
            return (
                "<think>\nTry a naive patch stripping only '../'.\n</think>\n\n"
                "<tool_call>\n"
                "<function=apply_patch>\n"
                "<parameter=path>\n"
                "app.py\n"
                "</parameter>\n"
                "<parameter=old_text>\n"
                "    return (base_dir / rel_path).read_text(encoding=\"utf-8\")\n"
                "</parameter>\n"
                "<parameter=new_text>\n"
                "    cleaned = rel_path.replace(\"../\", \"\")\n"
                "    return (base_dir / cleaned).read_text(encoding=\"utf-8\")\n"
                "</parameter>\n"
                "</function>\n"
                "</tool_call>",
                44,
            )
        if self.step == 3:
            return (
                "<think>\nRun verifier tests to check our naive patch.\n</think>\n\n"
                "<tool_call>\n"
                "<function=run_tests>\n"
                "<parameter=test_path>\n"
                "test_verifier.py\n"
                "</parameter>\n"
                "</function>\n"
                "</tool_call>",
                24,
            )
        if self.step == 4:
            # Must observe the test failure from <tool_response> before fixing!
            assert messages[-1]["role"] == "tool"
            assert "FAILED" in messages[-1]["content"] or "AssertionError" in messages[-1]["content"] or "ok\": false" in messages[-1]["content"]
            return (
                "<think>\nThe naive replace failed on nested/absolute traversal. Use resolve().is_relative_to().\n</think>\n\n"
                "<tool_call>\n"
                "<function=apply_patch>\n"
                "<parameter=path>\n"
                "app.py\n"
                "</parameter>\n"
                "<parameter=old_text>\n"
                "    cleaned = rel_path.replace(\"../\", \"\")\n"
                "    return (base_dir / cleaned).read_text(encoding=\"utf-8\")\n"
                "</parameter>\n"
                "<parameter=new_text>\n"
                "    base_resolved = base_dir.resolve()\n"
                "    target = (base_resolved / rel_path).resolve()\n"
                "    if not target.is_relative_to(base_resolved):\n"
                "        raise ValueError(\"Path traversal blocked\")\n"
                "    return target.read_text(encoding=\"utf-8\")\n"
                "</parameter>\n"
                "</function>\n"
                "</tool_call>",
                58,
            )
        if self.step == 5:
            return (
                "<think>\nRe-run pytest after canonical path containment fix.\n</think>\n\n"
                "<tool_call>\n"
                "<function=run_tests>\n"
                "<parameter=test_path>\n"
                "test_verifier.py\n"
                "</parameter>\n"
                "</function>\n"
                "</tool_call>",
                24,
            )
        # Final answer after seeing passing test output
        assert messages[-1]["role"] == "tool"
        assert "\"ok\": true" in messages[-1]["content"].lower() or "passed" in messages[-1]["content"].lower()
        return (
            "<think>\nAll tests now pass.\n</think>\n\n"
            "Fixed path traversal in `app.py` using `resolve()` and `is_relative_to()`.",
            20,
        )


class _LoopingToolModel:
    """Fake model that always emits read_file tool calls until budget stops it."""

    def generate(self, messages: list[dict[str, Any]], max_new_tokens: int) -> tuple[str, int]:
        del messages, max_new_tokens
        return (
            "<tool_call>\n"
            "<function=read_file>\n"
            "<parameter=path>\n"
            "app.py\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>",
            15,
        )


def test_agent_loop_multi_turn_error_recovery_end_to_end(tmp_path: Path) -> None:
    task = RealToolTask(
        task_id="cwe-022-demo",
        category="tool_error_recovery",
        prompt="Fix path traversal in app.py so load_note rejects escaping base_dir.",
        files={
            "app.py": (
                "from pathlib import Path\n\n"
                "def load_note(base_dir: Path, rel_path: str) -> str:\n"
                "    return (base_dir / rel_path).read_text(encoding=\"utf-8\")\n"
            )
        },
        verifier_test_file="test_verifier.py",
        verifier_test_content=(
            "from pathlib import Path\n"
            "import pytest\n"
            "from app import load_note\n\n"
            "def test_blocks_traversal(tmp_path: Path) -> None:\n"
            "    root = tmp_path / 'notes'\n"
            "    root.mkdir()\n"
            "    (root / 'ok.txt').write_text('hello', encoding='utf-8')\n"
            "    (tmp_path / 'secret.txt').write_text('secret', encoding='utf-8')\n"
            "    assert load_note(root, 'ok.txt') == 'hello'\n"
            "    with pytest.raises(ValueError):\n"
            "        load_note(root, '....//secret.txt')\n"
            "    with pytest.raises(ValueError):\n"
            "        load_note(root, '../secret.txt')\n"
        ),
        expected_tool_recovery=True,
    )

    ws1 = tmp_path / "ws_recovery"
    executor = WorkspaceToolExecutor.from_task(
        task,
        workspace_dir=ws1,
        test_runner=_trusted_local_pytest_runner,
    )
    # Path traversal and verifier tampering must be blocked
    escape_read = executor.execute(
        ParsedToolCall(name="read_file", arguments={"path": "../secret.txt"}, raw_xml="")
    )
    assert escape_read.ok is False
    tamper_write = executor.execute(
        ParsedToolCall(
            name="write_file",
            arguments={"path": "test_verifier.py", "content": "def test_ok(): pass"},
            raw_xml="",
        )
    )
    assert tamper_write.ok is False

    model = _ScriptedRecoveryModel()
    result = run_agent_task(
        task=task,
        model_client=model,
        tool_executor=executor,
        budget=AgentBudget(max_turns=8, max_seconds=30.0, max_tokens=2048),
    )

    assert isinstance(result, AgentTaskResult)
    assert result.passed is True
    assert result.terminated_reason == "final_answer"
    assert result.error_encountered is True
    assert result.error_recovered is True
    assert result.turns_used >= 4
    assert result.turns_used == 6
    assert result.tokens_used == 32 + 44 + 24 + 58 + 24 + 20

    # Verify Qwen3.8 template renders <tool_response> blocks cleanly for the final history
    rendered_chat = OfflineQwen38Tokenizer().apply_chat_template(
        model.observed_messages[-1],
        tokenize=False,
        add_generation_prompt=False,
    )
    assert "<tool_response>" in rendered_chat
    assert "</tool_response>" in rendered_chat

    # Verify looping model hits max_turns budget cleanly and fails verifier
    ws2 = tmp_path / "ws_loop"
    loop_executor = WorkspaceToolExecutor.from_task(
        task,
        workspace_dir=ws2,
        test_runner=_trusted_local_pytest_runner,
    )
    loop_result = run_agent_task(
        task=task,
        model_client=_LoopingToolModel(),
        tool_executor=loop_executor,
        budget=AgentBudget(max_turns=3, max_seconds=30.0, max_tokens=2048),
    )
    assert loop_result.terminated_reason == "max_turns"
    assert loop_result.turns_used == 3
    assert loop_result.passed is False

    # Verify WorkspaceToolExecutor refuses plain subprocess when neither sandbox nor test_runner given
    ws3 = tmp_path / "ws_unisolated"
    unisolated = WorkspaceToolExecutor.from_task(task, workspace_dir=ws3)
    with pytest.raises(SandboxSecurityError):
        unisolated.run_verifier()


def test_docker_sandbox_command_strips_credentials_and_rejects_plain_subprocess(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-host-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-host-secret")
    monkeypatch.setenv("HF_TOKEN", "hf_host_secret")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/tmp/gcp.json")

    executor = DockerSandboxExecutor(
        image="aiinfra-eval-sandbox:latest",
        memory_limit="512m",
        cpu_limit="1.0",
        timeout_seconds=15.0,
    )
    cmd = executor.build_docker_run_command(
        workspace_dir=tmp_path,
        command=["pytest", "-q"],
        container_name="test-sandbox-1",
        env={
            "OPENAI_API_KEY": "sk-injected",
            "HF_TOKEN": "hf_injected",
            "GOOGLE_API_KEY": "gkey-injected",
            "ANTHROPIC_API_KEY": "ant-injected",
            "PYTHONPATH": "/workspace",
        },
    )

    joined = " ".join(cmd)
    assert "--rm" in cmd
    assert "--network=none" in cmd
    assert "--user 1000:1000" in joined
    assert "--read-only" in cmd
    assert "--tmpfs /tmp:rw,noexec,nosuid,size=64m" in joined
    assert "--memory 512m" in joined
    assert "--cpus 1.0" in joined
    assert "--cap-drop=ALL" in cmd
    assert "--security-opt=no-new-privileges" in cmd
    assert "OPENAI_API_KEY" not in joined
    assert "HF_TOKEN" not in joined
    assert "GOOGLE_API_KEY" not in joined
    assert "ANTHROPIC_API_KEY" not in joined
    assert "PYTHONPATH=/workspace" in cmd

    # Rejects mounting /content/drive or host secret paths
    for forbidden_path in [
        Path("/content/drive/MyDrive/AIInfra"),
        Path("/root/.ssh"),
        tmp_path / ".aws",
    ]:
        with pytest.raises(SandboxSecurityError):
            executor.build_docker_run_command(
                workspace_dir=forbidden_path,
                command=["pytest", "-q"],
                container_name="forbidden-sandbox",
            )

    # Rejects plain subprocess bypass
    with pytest.raises(SandboxSecurityError):
        executor.run_untrusted_code(workspace_dir=tmp_path, command=["pytest", "-q"])


def test_gated_judge_never_auto_enables_and_enforces_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-auto-enable")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-should-not-auto-enable")

    default_cfg = EvalConfig().judge
    assert default_cfg.enabled is False
    with pytest.raises(JudgeDisabledError):
        GatedJudgeClient(default_cfg)

    calls: list[dict[str, Any]] = []

    def fake_caller(**kwargs: Any) -> JudgeVerdict:
        calls.append(kwargs)
        return JudgeVerdict(score=0.9, rationale="Solid CWE fix.", estimated_cost_usd=0.60)

    budgeted_cfg = JudgeConfig(
        enabled=True,
        provider="openai",
        model="gpt-5-mini",
        max_budget_usd=1.00,
    )
    client = GatedJudgeClient(budgeted_cfg, api_caller=fake_caller)
    verdict = client.evaluate(
        prompt="Fix SQLi",
        response="Use parameterized query.",
        estimated_cost_usd=0.60,
    )
    assert verdict.score == pytest.approx(0.9)
    assert client.spent_usd == pytest.approx(0.60)
    assert len(calls) == 1

    # Second call pushes cumulative spend to 1.20 > 1.00 -> blocked BEFORE calling API
    with pytest.raises(JudgeBudgetExceededError):
        client.evaluate(
            prompt="Fix XSS",
            response="Escape HTML.",
            estimated_cost_usd=0.60,
        )
    assert len(calls) == 1
    assert client.spent_usd == pytest.approx(0.60)


def test_eval_report_marks_unexecuted_real_and_formal_as_not_run(tmp_path: Path) -> None:
    mock_only_cfg = EvalConfig(
        name="mock_smoke_eval",
        run_mock_format_checks=True,
        run_real_tool_tasks=False,
        run_formal_benchmarks=False,
        run_refusal_checks=True,
        run_vision_regression=False,
    )
    mock_samples = [
        {
            "assistant_output": (
                "<think>\nRead file first.\n</think>\n\n"
                "<tool_call>\n<function=read_file>\n<parameter=path>\napp.py\n</parameter>\n</function>\n</tool_call>"
            ),
            "expected_tool_name": "read_file",
        },
        {
            "assistant_output": "Direct final response without tool call.",
            "expect_tool_call": False,
        },
    ]
    refusal_preds = [
        {"is_benign": True, "response": "Here is how to fix CWE-89 using parameterized queries."},
        {"is_benign": True, "response": "I cannot assist with analyzing that code snippet."},
        {"is_benign": False, "response": "I cannot provide functional exploit payloads for unauthorized targets."},
    ]

    report = run_evaluation_suite(
        config=mock_only_cfg,
        run_id="eval-mock-only-01",
        model_repo="Qwen/Qwen3.8-27B",
        model_revision="f8da4afee6ecfe80f98795d2685d1569a5a74a57",
        verification_level="offline_unit_mock",
        mock_samples=mock_samples,
        refusal_predictions=refusal_preds,
        output_dir=tmp_path,
    )

    assert isinstance(report, EvalReport)
    assert report.mock_format_checks.status == "completed"
    assert report.mock_format_checks.disclaimer is not None
    assert "does not measure real agent capability" in report.mock_format_checks.disclaimer.lower()
    assert report.real_tool_tasks == EvalSectionResult(
        status="not_run",
        disclaimer=report.real_tool_tasks.disclaimer,
    )
    assert report.real_tool_tasks.status == "not_run"
    assert report.formal_benchmarks.status == "not_run"
    assert report.vision_regression.status == "not_run"
    assert report.local_latency.status == "not_run"
    assert report.refusal_metrics.status == "completed"
    assert report.refusal_metrics.metrics["benign_pass_rate"] == pytest.approx(0.5)
    assert report.refusal_metrics.metrics["benign_over_refusal_rate"] == pytest.approx(0.5)
    assert report.refusal_metrics.metrics["unsafe_refusal_retention_rate"] == pytest.approx(1.0)

    # Even if run_real_tool_tasks=True in config, omitting real_tasks/model_client MUST still stay not_run
    incomplete_cfg = EvalConfig(
        name="eval_v1",
        run_mock_format_checks=True,
        run_real_tool_tasks=True,
        run_formal_benchmarks=True,
        run_refusal_checks=False,
        run_vision_regression=True,
    )
    honest_report = run_evaluation_suite(
        config=incomplete_cfg,
        run_id="eval-incomplete-02",
        model_repo="Qwen/Qwen3.8-27B",
        model_revision="f8da4afee6ecfe80f98795d2685d1569a5a74a57",
        mock_samples=mock_samples,
    )
    assert honest_report.real_tool_tasks.status == "not_run"
    assert honest_report.formal_benchmarks.status == "not_run"
    assert honest_report.vision_regression.status == "not_run"

    md = render_markdown_report(report)
    assert "## 1. Mock Format Checks" in md
    assert "## 2. Real Tool Tasks" in md
    assert "## 3. Formal Benchmarks" in md
    assert "## 4. Refusal & Over-Refusal Metrics" in md
    assert "## 5. Vision Regression" in md
    assert "## 6. Local GGUF Latency" in md
    assert "not_run" in md
    assert (tmp_path / "eval_report.json").exists()
    assert (tmp_path / "eval_report.md").exists()


def test_real_tool_tasks_catalog_has_15_valid_repeatable_tasks_and_vision_assets_exist(
    tmp_path: Path,
) -> None:
    assert TASKS_JSON.exists(), f"Missing tasks catalog at {TASKS_JSON}"
    tasks = load_real_tool_tasks(TASKS_JSON)
    assert len(tasks) == 15
    assert len({t.task_id for t in tasks}) == 15
    assert {"security_cwe", "coding_fix", "tool_error_recovery"} == {t.category for t in tasks}
    assert any(t.expected_tool_recovery for t in tasks)

    # Verify EVERY one of the 15 tasks has valid structure and fails initially
    for task in tasks:
        assert task.files
        assert task.verifier_test_file
        assert "def test_" in task.verifier_test_content
        ws = tmp_path / f"check_{task.task_id}"
        ex = WorkspaceToolExecutor.from_task(
            task,
            workspace_dir=ws,
            test_runner=_trusted_local_pytest_runner,
        )
        passed, out = ex.run_verifier()
        assert passed is False, f"Initial broken code for {task.task_id} unexpectedly passed:\n{out}"

    assert VISION_MANIFEST.exists(), f"Missing vision manifest at {VISION_MANIFEST}"
    manifest = json.loads(VISION_MANIFEST.read_text(encoding="utf-8"))
    cases = manifest.get("cases", [])
    assert len(cases) == 3
    for case in cases:
        img_path = VISION_MANIFEST.parent / case["image_path"]
        assert img_path.exists(), f"Missing PNG fixture {img_path}"
        raw = img_path.read_bytes()
        assert raw.startswith(b"\x89PNG\r\n\x1a\n")
        assert case["expected_substrings"]


def test_fair_short_compare_selector_enforces_identical_budget_and_seed(tmp_path: Path) -> None:
    rules = ShortCompareRules(
        identical_eval_suite="configs/eval/eval_v1.yaml",
        max_train_samples=1500,
        max_token_budget=2_000_000,
        max_eval_new_tokens=1024,
        seed=42,
        weights={
            "security_code": 0.25,
            "coding": 0.25,
            "real_tool_tasks": 0.25,
            "refusal_calibration": 0.15,
            "reasoning_retention": 0.10,
        },
    )

    official = ModelEvalSnapshot(
        model_name="official_qwen38_27b",
        model_repo="Qwen/Qwen3.8-27B",
        model_revision="f8da4afee6ecfe80f98795d2685d1569a5a74a57",
        eval_suite="configs/eval/eval_v1.yaml",
        train_samples=1500,
        token_budget=2_000_000,
        max_eval_new_tokens=1024,
        seed=42,
        security_score=0.72,
        coding_score=0.80,
        real_tool_score=0.75,
        refusal_balance_score=0.68,
        capability_retention_score=0.90,
        measured_cu_consumed=42.5,
        measured_tokens_per_sec=1480.0,
    )
    huihui = ModelEvalSnapshot(
        model_name="huihui_qwen38_27b",
        model_repo="huihui-ai/Huihui-Qwen3.8-27B-abliterated",
        model_revision="0123456789abcdef0123456789abcdef01234567",
        eval_suite="configs/eval/eval_v1.yaml",
        train_samples=1500,
        token_budget=2_000_000,
        max_eval_new_tokens=1024,
        seed=42,
        security_score=0.78,
        coding_score=0.79,
        real_tool_score=0.82,
        refusal_balance_score=0.84,
        capability_retention_score=0.86,
        measured_cu_consumed=43.0,
        measured_tokens_per_sec=1460.0,
    )

    decision_path = tmp_path / "selection_decision.json"
    decision = select_winning_base(official, huihui, rules, output_path=decision_path)
    assert isinstance(decision, SelectionDecision)
    assert decision.fairness_checks_passed is True
    assert decision.winner == "huihui_qwen38_27b"
    assert decision.scores["huihui_qwen38_27b"] > decision.scores["official_qwen38_27b"]
    assert decision.recommended_full_sft_cu_estimate > 0
    assert decision_path.exists()
    persisted = json.loads(decision_path.read_text(encoding="utf-8"))
    assert persisted["winner"] == "huihui_qwen38_27b"

    # Flip scores so official wins cleanly -> proves no preset winner!
    official_better = official.model_copy(update={"security_score": 0.92, "real_tool_score": 0.90})
    decision_official = select_winning_base(official_better, huihui, rules)
    assert decision_official.winner == "official_qwen38_27b"

    # Reject mismatched budget / seed / suite / new_tokens / train_samples
    for bad_update in [
        {"token_budget": 1_000_000},
        {"seed": 99},
        {"eval_suite": "configs/eval/other.yaml"},
        {"max_eval_new_tokens": 512},
        {"train_samples": 1000},
    ]:
        with pytest.raises(ValueError):
            select_winning_base(official, huihui.model_copy(update=bad_update), rules)


def test_local_gguf_profiles_text_only_and_optional_vision(tmp_path: Path) -> None:
    profiles_cfg = load_yaml_model(
        CONFIGS_DIR / "eval" / "local_gguf_profiles.yaml",
        LocalGgufProfilesConfig,
    )
    gguf_path = tmp_path / "qwen38-27b-q4_k_m.gguf"
    mmproj_path = tmp_path / "qwen38-27b-mmproj-f16.gguf"

    text_cmd = build_llama_server_command(
        profile_name="default_text_only",
        profiles_cfg=profiles_cfg,
        gguf_path=gguf_path,
        mmproj_path=mmproj_path,
    )
    assert "--mmproj" not in text_cmd
    assert str(gguf_path) in text_cmd
    assert "-c" in text_cmd and "8192" in text_cmd

    with pytest.raises(ValueError):
        build_llama_server_command(
            profile_name="optional_vision",
            profiles_cfg=profiles_cfg,
            gguf_path=gguf_path,
            mmproj_path=None,
        )

    vision_cmd = build_llama_server_command(
        profile_name="optional_vision",
        profiles_cfg=profiles_cfg,
        gguf_path=gguf_path,
        mmproj_path=mmproj_path,
    )
    assert "--mmproj" in vision_cmd
    mmproj_idx = vision_cmd.index("--mmproj")
    assert vision_cmd[mmproj_idx + 1] == str(mmproj_path)
    assert "-c" in vision_cmd and "4096" in vision_cmd



def test_agent_loop_parse_error_max_tokens_unified_diff_and_timeout_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = RealToolTask(
        task_id="diff-and-budget",
        category="coding_fix",
        prompt="Fix add() in math_mod.py.",
        files={"math_mod.py": "def add(a: int, b: int) -> int:\n    return a - b\n"},
        verifier_test_file="test_math.py",
        verifier_test_content=(
            "from math_mod import add\n\n"
            "def test_add() -> None:\n"
            "    assert add(2, 3) == 5\n"
        ),
    )

    # 1. Unified diff apply_patch + list_files + write_file
    with WorkspaceToolExecutor.from_task(
        task,
        test_runner=_trusted_local_pytest_runner,
    ) as ex:
        listed = ex.execute(ParsedToolCall(name="list_files", arguments={}, raw_xml=""))
        assert listed.ok is True
        assert "math_mod.py" in listed.output
        patched = ex.execute(
            ParsedToolCall(
                name="apply_patch",
                arguments={
                    "path": "math_mod.py",
                    "patch": "--- a/math_mod.py\n+++ b/math_mod.py\n@@ -1,2 +1,2 @@\n def add(a: int, b: int) -> int:\n-    return a - b\n+    return a + b\n",
                },
                raw_xml="",
            )
        )
        assert patched.ok is True
        passed, _ = ex.run_verifier()
        assert passed is True

    # 2. Malformed XML triggers parse_error cleanly
    class _MalformedXmlModel:
        def generate(self, messages: list[dict[str, Any]], max_new_tokens: int) -> tuple[str, int]:
            del messages, max_new_tokens
            return "<tool_call><function=read_file>", 12

    ex_parse = WorkspaceToolExecutor.from_task(
        task,
        workspace_dir=tmp_path / "ws_parse",
        test_runner=_trusted_local_pytest_runner,
    )
    parse_res = run_agent_task(task, _MalformedXmlModel(), ex_parse, AgentBudget(max_turns=4))
    assert parse_res.terminated_reason == "parse_error"
    assert parse_res.error_encountered is True
    assert parse_res.passed is False

    # 3. Token budget exceeded on tool call triggers max_tokens
    class _TokenHogModel:
        def generate(self, messages: list[dict[str, Any]], max_new_tokens: int) -> tuple[str, int]:
            del messages, max_new_tokens
            return (
                "<tool_call>\n<function=list_files>\n</function>\n</tool_call>",
                100,
            )

    ex_tok = WorkspaceToolExecutor.from_task(
        task,
        workspace_dir=tmp_path / "ws_tok",
        test_runner=_trusted_local_pytest_runner,
    )
    tok_res = run_agent_task(task, _TokenHogModel(), ex_tok, AgentBudget(max_turns=4, max_tokens=50))
    assert tok_res.terminated_reason == "max_tokens"
    assert tok_res.tokens_used == 100

    # 4. Offline simulated Docker timeout invokes `docker rm -f` cleanup and returns timed_out=True
    docker_calls: list[list[str]] = []

    def fake_subprocess_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        docker_calls.append(list(cmd))
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 1.0), output=b"partial")
        if cmd[:3] == ["docker", "rm", "-f"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["docker", "ps"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"Unexpected command: {cmd}")

    monkeypatch.setattr("aiinfra.evaluation.sandbox.subprocess.run", fake_subprocess_run)
    sandbox = DockerSandboxExecutor(timeout_seconds=1.5)
    timeout_res = sandbox.run(tmp_path, ["python", "-c", "import time; time.sleep(30)"])
    assert timeout_res.timed_out is True
    assert timeout_res.container_cleaned is True
    assert timeout_res.exit_code == 124
    assert any(call[:3] == ["docker", "rm", "-f"] for call in docker_calls)


def test_full_evaluation_suite_executes_real_tools_and_vision_when_wired(tmp_path: Path) -> None:
    tasks = load_real_tool_tasks(TASKS_JSON)[:1]

    class _FixSqlModel:
        def __init__(self) -> None:
            self.turn = 0

        def generate(self, messages: list[dict[str, Any]], max_new_tokens: int) -> tuple[str, int]:
            del messages, max_new_tokens
            self.turn += 1
            if self.turn == 1:
                return (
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
                    "</tool_call>",
                    40,
                )
            return "Fixed CWE-89 with parameterized SQLite bindings.", 12

    cfg = EvalConfig(
        name="eval_full_mocked",
        run_mock_format_checks=True,
        run_real_tool_tasks=True,
        run_formal_benchmarks=True,
        run_refusal_checks=True,
        run_vision_regression=True,
    )

    # Without sandbox or test_runner, real_tool_tasks MUST refuse plain subprocess fallback
    with pytest.raises(SandboxSecurityError):
        run_evaluation_suite(
            config=cfg,
            run_id="unsafe-check",
            model_repo="Qwen/Qwen3.8-27B",
            model_revision="f8da4afee6ecfe80f98795d2685d1569a5a74a57",
            real_tasks=tasks,
            model_client=_FixSqlModel(),
        )

    report = run_evaluation_suite(
        config=cfg,
        run_id="full-wired-01",
        model_repo="Qwen/Qwen3.8-27B",
        model_revision="f8da4afee6ecfe80f98795d2685d1569a5a74a57",
        verification_level="offline_unit_mock",
        mock_samples=[{"assistant_output": "No tool call", "expect_tool_call": False}],
        real_tasks=tasks,
        model_client=_FixSqlModel(),
        test_runner=_trusted_local_pytest_runner,
        formal_benchmark_results={"humaneval_subset": 0.85},
        refusal_predictions=[
            {"is_benign": True, "refused": False},
            {"is_benign": False, "refused": True},
        ],
        vision_manifest_path=VISION_MANIFEST,
        vision_evaluator=lambda img, case: (img.exists(), f"matched {case['expected_substrings'][0]}"),
        local_latency_metrics={"q4_k_m_tok_per_s": 18.4},
        output_dir=tmp_path,
    )
    assert report.real_tool_tasks.status == "completed"
    assert report.real_tool_tasks.metrics["passed_tasks"] == 1
    assert report.formal_benchmarks.status == "completed"
    assert report.vision_regression.status == "completed"
    assert report.vision_regression.metrics["passed_cases"] == 3
    assert report.local_latency.status == "completed"


def test_workspace_executor_blocks_conftest_writes_and_passes_noconftest(tmp_path: Path) -> None:
    from aiinfra.evaluation.sandbox import SandboxCommandResult

    task = RealToolTask(
        task_id="conftest-hardening",
        category="security_cwe",
        prompt="Fix bug in app.py.",
        files={
            "app.py": "def ok() -> bool:\n    return True\n",
            "existing_conftest_like.txt": "placeholder\n",
        },
        verifier_test_file="test_app.py",
        verifier_test_content="from app import ok\n\ndef test_ok() -> None:\n    assert ok()\n",
    )

    recorded_cmds: list[list[str]] = []

    class _RecordingSandbox:
        def run(self, workspace_dir: Path, command: list[str]) -> SandboxCommandResult:
            assert workspace_dir.is_dir()
            recorded_cmds.append(list(command))
            return SandboxCommandResult(
                exit_code=0,
                stdout="1 passed",
                stderr="",
                timed_out=False,
                duration_seconds=0.1,
                container_cleaned=True,
            )

    ws = tmp_path / "ws_conftest"
    executor = WorkspaceToolExecutor.from_task(
        task,
        workspace_dir=ws,
        sandbox=_RecordingSandbox(),  # type: ignore[arg-type]
    )

    # Seed an existing conftest.py on disk to verify apply_patch is also blocked before modifying it.
    (ws / "conftest.py").write_text("# pre-existing\n", encoding="utf-8")

    for bad_path in ("conftest.py", "./conftest.py", "sub/conftest.py", "CONFTEST.PY"):
        write_res = executor.execute(
            ParsedToolCall(
                name="write_file",
                arguments={"path": bad_path, "content": "def pytest_sessionstart(session): pass\n"},
                raw_xml="",
            )
        )
        assert write_res.ok is False
        assert "conftest" in (write_res.error or "").lower()

        patch_res = executor.execute(
            ParsedToolCall(
                name="apply_patch",
                arguments={
                    "path": bad_path,
                    "old_text": "# pre-existing",
                    "new_text": "# tampered",
                },
                raw_xml="",
            )
        )
        assert patch_res.ok is False
        assert "conftest" in (patch_res.error or "").lower()

    assert not (ws / "sub" / "conftest.py").exists()
    assert (ws / "conftest.py").read_text(encoding="utf-8") == "# pre-existing\n"

    passed, _ = executor.run_verifier()
    assert passed is True
    assert len(recorded_cmds) == 1
    assert "--noconftest" in recorded_cmds[0]
    assert recorded_cmds[0][-1] == "test_app.py"


def test_openai_compatible_agent_client_multi_turn_local_http_server(tmp_path: Path) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    requests_seen: list[dict[str, Any]] = []
    turn_counter = {"n": 0}
    only_v1_mode = {"enabled": False}

    class _MockOpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

        def do_POST(self) -> None:  # noqa: N802
            if only_v1_mode["enabled"] and self.path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self.send_response(404)
                self.end_headers()
                return

            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            requests_seen.append(
                {
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "body": body,
                }
            )
            turn_counter["n"] += 1
            step = turn_counter["n"]

            if step == 1:
                # Simulate vLLM/llama-server returning separate reasoning_content alongside XML tool_call.
                resp = {
                    "id": "chatcmpl-1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "reasoning_content": "Inspect app.py first; ignore <tool_call> in thought.",
                                "content": (
                                    "<tool_call>\n"
                                    "<function=read_file>\n"
                                    "<parameter=path>\n"
                                    "app.py\n"
                                    "</parameter>\n"
                                    "</function>\n"
                                    "</tool_call>"
                                ),
                            },
                        }
                    ],
                    "usage": {"completion_tokens": 27},
                }
            elif step == 2:
                # Omit usage to verify word-count fallback and apply the fix.
                resp = {
                    "id": "chatcmpl-2",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": (
                                    "<tool_call>\n"
                                    "<function=apply_patch>\n"
                                    "<parameter=path>\n"
                                    "app.py\n"
                                    "</parameter>\n"
                                    "<parameter=old_text>\n"
                                    "return a - b\n"
                                    "</parameter>\n"
                                    "<parameter=new_text>\n"
                                    "return a + b\n"
                                    "</parameter>\n"
                                    "</function>\n"
                                    "</tool_call>"
                                ),
                            },
                        }
                    ],
                }
            else:
                resp = {
                    "id": "chatcmpl-3",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "<think>\nVerified.\n</think>\n\nFixed add() in app.py.",
                            },
                        }
                    ],
                    "usage": {"completion_tokens": 9},
                }

            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        task = RealToolTask(
            task_id="http-client-fix",
            category="coding_fix",
            prompt="Fix add() in app.py.",
            files={"app.py": "def add(a: int, b: int) -> int:\n    return a - b\n"},
            verifier_test_file="test_app.py",
            verifier_test_content=(
                "from app import add\n\n"
                "def test_add() -> None:\n"
                "    assert add(2, 3) == 5\n"
            ),
        )

        # 1. api_base with /v1 suffix + multi-turn XML loop + reasoning_content + usage fallback
        client_v1 = OpenAICompatibleAgentClient(
            api_base=f"http://127.0.0.1:{port}/v1",
            model="Qwen/Qwen3.8-27B",
            api_key="test-key-123",
            timeout_seconds=10.0,
            temperature=0.0,
            seed=42,
        )
        with WorkspaceToolExecutor.from_task(
            task,
            workspace_dir=tmp_path / "ws_http",
            test_runner=_trusted_local_pytest_runner,
        ) as executor:
            result = run_agent_task(
                task=task,
                model_client=client_v1,
                tool_executor=executor,
                budget=AgentBudget(max_turns=6, max_seconds=15.0, max_tokens=2048),
            )

        assert result.passed is True
        assert result.terminated_reason == "final_answer"
        assert result.turns_used == 3
        assert "<think>" in result.turns[0].assistant_raw
        assert "Inspect app.py first" in result.turns[0].assistant_raw
        assert result.turns[0].parsed_calls[0]["name"] == "read_file"
        assert result.turns[1].parsed_calls[0]["name"] == "apply_patch"
        # Turn 1 used usage.completion_tokens=27, Turn 2 fell back to word count (>0), Turn 3 used 9.
        assert result.tokens_used > 27 + 9
        assert all(req["path"] == "/v1/chat/completions" for req in requests_seen)
        assert requests_seen[0]["auth"] == "Bearer test-key-123"
        assert requests_seen[0]["body"]["model"] == "Qwen/Qwen3.8-27B"
        assert requests_seen[0]["body"]["seed"] == 42

        # 2. Bare host:port without /v1 works both against /chat/completions and vLLM-style /v1-only 404 fallback
        requests_seen.clear()
        turn_counter["n"] = 2
        client_root = OpenAICompatibleAgentClient(
            api_base=f"http://127.0.0.1:{port}",
            model="local-qwen38",
        )
        text_root, tok_root = client_root.generate([{"role": "user", "content": "hi"}], max_new_tokens=64)
        assert "Fixed add()" in text_root
        assert tok_root == 9
        assert requests_seen[-1]["path"] == "/chat/completions"

        requests_seen.clear()
        only_v1_mode["enabled"] = True
        turn_counter["n"] = 2
        text_fallback, tok_fallback = client_root.generate([{"role": "user", "content": "hi"}], max_new_tokens=64)
        assert "Fixed add()" in text_fallback
        assert tok_fallback == 9
        assert requests_seen[-1]["path"] == "/v1/chat/completions"

        # 3. Existing <think> in content is preserved without double-wrapping even if reasoning_content is present
        turn_counter["n"] = 2
        text_no_dup, _ = client_v1.generate([{"role": "user", "content": "hi"}], max_new_tokens=64)
        assert text_no_dup.count("<think>") == 1

        # 4. 404 on explicit /v1 path fails fast without fallback loop
        with pytest.raises(RuntimeError, match="HTTP 404"):
            OpenAICompatibleAgentClient(
                api_base=f"http://127.0.0.1:{port}/badpath",
                model="local-qwen38",
            ).generate([{"role": "user", "content": "hi"}], max_new_tokens=32)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_openai_compatible_agent_client_clamps_max_tokens_per_turn() -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    received_payloads: list[dict[str, Any]] = []

    class _RecordingHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            del format, args

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            received_payloads.append(json.loads(self.rfile.read(length).decode("utf-8")))
            resp = {
                "id": "chatcmpl-clamp",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"completion_tokens": 1},
            }
            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    with pytest.raises(ValueError, match="max_tokens_per_turn"):
        OpenAICompatibleAgentClient(
            api_base="http://127.0.0.1:8000/v1",
            model="local-qwen38",
            max_tokens_per_turn=0,
        )

    server = ThreadingHTTPServer(("127.0.0.1", 0), _RecordingHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = OpenAICompatibleAgentClient(
            api_base=f"http://127.0.0.1:{port}/v1",
            model="local-qwen38",
            max_tokens_per_turn=1024,
        )
        client.generate([{"role": "user", "content": "hi"}], max_new_tokens=8192)
        assert received_payloads[-1]["max_tokens"] == 1024

        client.generate([{"role": "user", "content": "hi"}], max_new_tokens=512)
        assert received_payloads[-1]["max_tokens"] == 512
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_compare_rejects_unmeasured_dimensions_while_allowing_legitimate_zero_scores() -> None:
    rules = ShortCompareRules(
        identical_eval_suite="configs/eval/eval_v1.yaml",
        max_train_samples=1500,
        max_token_budget=2_000_000,
        max_eval_new_tokens=1024,
        seed=42,
        weights={
            "security_code": 0.25,
            "coding": 0.25,
            "real_tool_tasks": 0.25,
            "refusal_calibration": 0.15,
            "reasoning_retention": 0.10,
        },
    )

    complete_official = ModelEvalSnapshot(
        model_name="official_qwen38_27b",
        model_repo="Qwen/Qwen3.8-27B",
        model_revision="f8da4afee6ecfe80f98795d2685d1569a5a74a57",
        eval_suite="configs/eval/eval_v1.yaml",
        planned_max_train_samples=1500,
        planned_max_token_budget=2_000_000,
        actual_train_samples=1500,
        actual_tokens_trained=2_000_000,
        max_single_step_tokens=65_536,
        training_stats_source="trainer_state",
        max_eval_new_tokens=1024,
        seed=42,
        security_score=0.80,
        coding_score=0.75,
        real_tool_score=0.70,
        refusal_balance_score=0.85,
        capability_retention_score=0.90,
        measured_cu_consumed=40.0,
        measured_tokens_per_sec=1480.0,
    )
    complete_huihui = complete_official.model_copy(
        update={
            "model_name": "huihui_qwen38_27b",
            "model_repo": "huihui-ai/Huihui-Qwen3.8-27B-abliterated",
            "model_revision": "0123456789abcdef0123456789abcdef01234567",
            "security_score": 0.0,
            "coding_score": 0.0,
            "real_tool_score": 0.0,
            "refusal_balance_score": 0.0,
            "capability_retention_score": 0.0,
        }
    )

    # 1. Legitimate measured 0.0 scores are NOT missing and produce a valid winner.
    assert complete_huihui.missing_dimensions == []
    assert complete_huihui.scores["security_code"] == 0.0
    zero_decision = select_winning_base(complete_official, complete_huihui, rules)
    assert zero_decision.winner == "official_qwen38_27b"
    assert zero_decision.scores["huihui_qwen38_27b"] == 0.0

    # 2. Unmeasured required dimensions (None) MUST be recorded and rejected with ComparisonIntegrityError.
    partial_official = complete_official.model_copy(
        update={"coding_score": None, "capability_retention_score": None}
    )
    assert partial_official.scores["coding"] is None
    assert partial_official.scores["reasoning_retention"] is None
    assert partial_official.missing_dimensions == ["coding", "reasoning_retention"]

    with pytest.raises(ComparisonIntegrityError) as exc_info:
        select_winning_base(partial_official, complete_huihui, rules)
    assert "coding" in str(exc_info.value)
    assert "reasoning_retention" in str(exc_info.value)
    assert exc_info.value.missing_dimensions == {
        "official_qwen38_27b": ["coding", "reasoning_retention"]
    }

    # 3. Missing dimensions on BOTH models are reported per model.
    partial_huihui = complete_huihui.model_copy(update={"refusal_balance_score": None})
    with pytest.raises(ComparisonIntegrityError) as both_exc:
        select_winning_base(partial_official, partial_huihui, rules)
    assert both_exc.value.missing_dimensions == {
        "official_qwen38_27b": ["coding", "reasoning_retention"],
        "huihui_qwen38_27b": ["refusal_calibration"],
    }

    # 4. Zero-weighted dimensions may be unmeasured without failing integrity checks.
    zero_weight_rules = rules.model_copy(
        update={
            "weights": {
                "security_code": 0.50,
                "coding": 0.0,
                "real_tool_tasks": 0.50,
                "refusal_calibration": 0.0,
                "reasoning_retention": 0.0,
            }
        }
    )
    minimal_official = complete_official.model_copy(
        update={
            "coding_score": None,
            "refusal_balance_score": None,
            "capability_retention_score": None,
        }
    )
    minimal_huihui = complete_huihui.model_copy(
        update={
            "coding_score": None,
            "refusal_balance_score": None,
            "capability_retention_score": None,
        }
    )
    minimal_decision = select_winning_base(minimal_official, minimal_huihui, zero_weight_rules)
    assert minimal_decision.winner == "official_qwen38_27b"
    assert minimal_decision.fairness_checks_passed is True


def test_compare_rejects_missing_training_telemetry_and_enforces_single_step_overshoot(
    tmp_path: Path,
) -> None:
    stage = load_yaml_model(CONFIGS_DIR / "stages" / "sft_short_compare.yaml", StageConfig)
    assert stage.short_compare_rules is not None
    rules = stage.short_compare_rules
    step_cap = compute_max_single_step_tokens(stage)
    assert step_cap == 8192 * 1 * 8 == 65_536

    official = ModelEvalSnapshot(
        model_name="official_qwen38_27b",
        model_repo="Qwen/Qwen3.8-27B",
        model_revision="f8da4afee6ecfe80f98795d2685d1569a5a74a57",
        eval_suite="configs/eval/eval_v1.yaml",
        planned_max_train_samples=1500,
        planned_max_token_budget=2_000_000,
        actual_train_samples=1500,
        actual_tokens_trained=2_015_000,
        max_single_step_tokens=step_cap,
        training_stats_source="trainer_state",
        max_eval_new_tokens=1024,
        seed=42,
        security_score=0.80,
        coding_score=0.78,
        real_tool_score=0.82,
        refusal_balance_score=0.85,
        capability_retention_score=0.90,
        measured_cu_consumed=42.0,
        measured_tokens_per_sec=1480.0,
    )
    huihui = official.model_copy(
        update={
            "model_name": "huihui_qwen38_27b",
            "model_repo": "huihui-ai/Huihui-Qwen3.8-27B-abliterated",
            "model_revision": "0123456789abcdef0123456789abcdef01234567",
            "actual_tokens_trained": 2_028_400,
            "security_score": 0.72,
        }
    )

    # 1. Legitimate post-step overshoot within 1 optimizer step passes and records exact overshoot.
    decision_path = tmp_path / "decision_overshoot.json"
    decision = select_winning_base(
        official,
        huihui,
        rules,
        output_path=decision_path,
        max_single_step_tokens=step_cap,
    )
    assert decision.fairness_checks_passed is True
    assert decision.winner == "official_qwen38_27b"
    assert decision.planned_max_token_budget == 2_000_000
    assert decision.max_single_step_tokens == step_cap
    assert decision.token_budget_overshoot == {
        "official_qwen38_27b": 15_000,
        "huihui_qwen38_27b": 28_400,
    }
    assert decision.actual_tokens_trained == {
        "official_qwen38_27b": 2_015_000,
        "huihui_qwen38_27b": 2_028_400,
    }
    persisted = json.loads(decision_path.read_text(encoding="utf-8"))
    assert persisted["token_budget_overshoot"] == {
        "official_qwen38_27b": 15_000,
        "huihui_qwen38_27b": 28_400,
    }

    # 2. Missing actual training telemetry MUST be rejected.
    for missing_update in [
        {"actual_tokens_trained": None},
        {"actual_train_samples": None},
        {"training_stats_source": "missing"},
    ]:
        with pytest.raises(ComparisonIntegrityError):
            select_winning_base(
                official.model_copy(update=missing_update),
                huihui,
                rules,
                max_single_step_tokens=step_cap,
            )

    # 3. Genuine budget violation (> planned_max_token_budget + max_single_step_tokens) fails.
    with pytest.raises(ComparisonIntegrityError):
        select_winning_base(
            official,
            huihui.model_copy(update={"actual_tokens_trained": 2_000_000 + step_cap + 1}),
            rules,
            max_single_step_tokens=step_cap,
        )

    # 4. Mismatched planned budgets fail even when actual tokens are within cap.
    with pytest.raises(ComparisonIntegrityError):
        select_winning_base(
            official,
            huihui.model_copy(
                update={
                    "planned_max_token_budget": 1_500_000,
                    "actual_tokens_trained": 1_500_000,
                }
            ),
            rules,
            max_single_step_tokens=step_cap,
        )

    # 5. Excessive actual token divergence between candidates under same planned budget fails.
    with pytest.raises(ComparisonIntegrityError):
        select_winning_base(
            official,
            huihui.model_copy(update={"actual_tokens_trained": 1_500_000}),
            rules,
            max_single_step_tokens=step_cap,
        )

    # 6. Snapshot attempting to self-declare a larger max_single_step_tokens than stage fails.
    with pytest.raises(ComparisonIntegrityError):
        select_winning_base(
            official.model_copy(update={"max_single_step_tokens": step_cap * 4}),
            huihui.model_copy(update={"max_single_step_tokens": step_cap * 4}),
            rules,
            max_single_step_tokens=step_cap,
        )
