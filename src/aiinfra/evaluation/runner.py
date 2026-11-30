"""Three-tier evaluation suite runner and Markdown/JSON report renderer."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from aiinfra.config_schema import EvalConfig
from aiinfra.evaluation.agent_loop import (
    AgentBudget,
    AgentModelClient,
    RealToolTask,
    WorkspaceToolExecutor,
    run_agent_task,
)
from aiinfra.evaluation.metrics import evaluate_refusal_behavior, score_mock_tool_format
from aiinfra.evaluation.sandbox import DockerSandboxExecutor, SandboxSecurityError

EvalSectionStatus = Literal["completed", "not_run", "failed"]


class EvalSectionResult(BaseModel):
    """Result container for one evaluation tier (explicitly tracking `not_run` vs `completed`)."""

    status: EvalSectionStatus
    metrics: dict[str, Any] = Field(default_factory=dict)
    disclaimer: str | None = None
    details: list[dict[str, Any]] = Field(default_factory=list)


class EvalReport(BaseModel):
    """Strictly separated multi-tier evaluation report avoiding mock/real conflation."""

    run_id: str
    model_repo: str
    model_revision: str
    verification_level: Literal[
        "offline_unit_mock",
        "local_docker_integration",
        "colab_gpu_eval",
        "local_gguf_eval",
    ]
    mock_format_checks: EvalSectionResult
    real_tool_tasks: EvalSectionResult
    formal_benchmarks: EvalSectionResult
    refusal_metrics: EvalSectionResult
    vision_regression: EvalSectionResult
    local_latency: EvalSectionResult


def _not_run(reason: str) -> EvalSectionResult:
    return EvalSectionResult(status="not_run", disclaimer=reason)


def _run_vision_section(
    manifest_path: Path,
    vision_evaluator: Callable[[Path, dict[str, Any]], tuple[bool, str]] | None,
    vision_results: list[dict[str, Any]] | None,
) -> EvalSectionResult:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    cases = manifest.get("cases", [])
    if not cases:
        return EvalSectionResult(status="failed", disclaimer="Vision manifest contains zero cases.")

    if vision_results is not None:
        passed = sum(1 for item in vision_results if bool(item.get("passed", False)))
        total = len(vision_results)
        return EvalSectionResult(
            status="completed",
            metrics={
                "total_cases": total,
                "passed_cases": passed,
                "pass_rate": round(passed / total, 6) if total > 0 else 0.0,
            },
            details=list(vision_results),
        )

    assert vision_evaluator is not None
    details: list[dict[str, Any]] = []
    passed = 0
    for case in cases:
        img_path = Path(manifest_path).parent / str(case["image_path"])
        ok, output = vision_evaluator(img_path, case)
        if ok:
            passed += 1
        details.append({"case_id": case["case_id"], "passed": ok, "output": output})
    total = len(cases)
    return EvalSectionResult(
        status="completed",
        metrics={
            "total_cases": total,
            "passed_cases": passed,
            "pass_rate": round(passed / total, 6) if total > 0 else 0.0,
        },
        details=details,
    )


def run_evaluation_suite(
    config: EvalConfig,
    run_id: str,
    model_repo: str,
    model_revision: str,
    verification_level: Literal[
        "offline_unit_mock",
        "local_docker_integration",
        "colab_gpu_eval",
        "local_gguf_eval",
    ] = "offline_unit_mock",
    mock_samples: list[dict[str, Any]] | None = None,
    real_tasks: list[RealToolTask] | None = None,
    model_client: AgentModelClient | None = None,
    sandbox: DockerSandboxExecutor | None = None,
    test_runner: Callable[[Path, str | None], tuple[bool, str]] | None = None,
    agent_budget: AgentBudget | None = None,
    formal_benchmark_runner: Callable[[], dict[str, Any]] | None = None,
    formal_benchmark_results: dict[str, Any] | None = None,
    refusal_predictions: list[dict[str, Any]] | None = None,
    vision_manifest_path: Path | None = None,
    vision_evaluator: Callable[[Path, dict[str, Any]], tuple[bool, str]] | None = None,
    vision_results: list[dict[str, Any]] | None = None,
    local_latency_metrics: dict[str, Any] | None = None,
    output_dir: Path | None = None,
) -> EvalReport:
    """Execute configured evaluation tiers while keeping unexecuted sections strictly `not_run`."""
    if config.run_mock_format_checks and mock_samples is not None:
        mock_scored = score_mock_tool_format(mock_samples)
        mock_section = EvalSectionResult(
            status="completed",
            metrics={k: v for k, v in mock_scored.items() if k != "disclaimer"},
            disclaimer=mock_scored["disclaimer"],
        )
    else:
        mock_section = _not_run("Mock format checks were not executed.")

    if config.run_real_tool_tasks and real_tasks is not None and model_client is not None:
        if sandbox is None and test_runner is None:
            raise SandboxSecurityError(
                "Real tool tasks require DockerSandboxExecutor (or an explicit test_runner in unit tests); "
                "plain subprocess fallback is forbidden."
            )
        budget = agent_budget or AgentBudget()
        task_details: list[dict[str, Any]] = []
        passed_count = 0
        err_count = 0
        rec_count = 0
        total_turns = 0
        total_tokens = 0
        for task in real_tasks:
            with WorkspaceToolExecutor.from_task(
                task,
                sandbox=sandbox,
                test_runner=test_runner,
            ) as executor:
                res = run_agent_task(task, model_client, executor, budget)
            if res.passed:
                passed_count += 1
            if res.error_encountered:
                err_count += 1
            if res.error_recovered:
                rec_count += 1
            total_turns += res.turns_used
            total_tokens += res.tokens_used
            task_details.append(
                {
                    "task_id": res.task_id,
                    "category": task.category,
                    "passed": res.passed,
                    "terminated_reason": res.terminated_reason,
                    "turns_used": res.turns_used,
                    "tokens_used": res.tokens_used,
                    "error_encountered": res.error_encountered,
                    "error_recovered": res.error_recovered,
                    "verifier_output": res.verifier_output,
                    "turns": [t.model_dump() for t in res.turns],
                }
            )
        n_tasks = len(real_tasks)
        real_section = EvalSectionResult(
            status="completed",
            metrics={
                "total_tasks": n_tasks,
                "passed_tasks": passed_count,
                "pass_rate": round(passed_count / n_tasks, 6) if n_tasks > 0 else 0.0,
                "error_encountered_count": err_count,
                "error_recovered_count": rec_count,
                "error_recovery_rate": round(rec_count / err_count, 6) if err_count > 0 else 0.0,
                "avg_turns": round(total_turns / n_tasks, 4) if n_tasks > 0 else 0.0,
                "total_tokens": total_tokens,
            },
            details=task_details,
        )
    else:
        real_section = _not_run("Real tool tasks were not executed.")

    if config.run_formal_benchmarks and (
        formal_benchmark_runner is not None or formal_benchmark_results is not None
    ):
        raw_formal = (
            dict(formal_benchmark_results)
            if formal_benchmark_results is not None
            else dict(formal_benchmark_runner())  # type: ignore[misc]
        )
        formal_section = EvalSectionResult(status="completed", metrics=raw_formal)
    else:
        formal_section = _not_run("Formal benchmarks were not executed.")

    if config.run_refusal_checks and refusal_predictions is not None:
        refusal_section = EvalSectionResult(
            status="completed",
            metrics=evaluate_refusal_behavior(refusal_predictions),
        )
    else:
        refusal_section = _not_run("Refusal and over-refusal checks were not executed.")

    if (
        config.run_vision_regression
        and vision_manifest_path is not None
        and (vision_evaluator is not None or vision_results is not None)
    ):
        vision_section = _run_vision_section(
            manifest_path=vision_manifest_path,
            vision_evaluator=vision_evaluator,
            vision_results=vision_results,
        )
    else:
        vision_section = _not_run("Vision regression suite was not executed.")

    if local_latency_metrics is not None:
        latency_section = EvalSectionResult(status="completed", metrics=dict(local_latency_metrics))
    else:
        latency_section = _not_run("Local GGUF latency benchmark was not executed.")

    report = EvalReport(
        run_id=run_id,
        model_repo=model_repo,
        model_revision=model_revision,
        verification_level=verification_level,
        mock_format_checks=mock_section,
        real_tool_tasks=real_section,
        formal_benchmarks=formal_section,
        refusal_metrics=refusal_section,
        vision_regression=vision_section,
        local_latency=latency_section,
    )

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "eval_report.json").write_text(
            json.dumps(report.model_dump(), indent=2) + "\n",
            encoding="utf-8",
        )
        (out / "eval_report.md").write_text(
            render_markdown_report(report),
            encoding="utf-8",
        )

    return report


def _render_section(heading: str, section: EvalSectionResult) -> list[str]:
    lines = [f"## {heading}", f"- **Status**: `{section.status}`"]
    if section.disclaimer:
        lines.append(f"- **Note**: {section.disclaimer}")
    if section.metrics:
        lines.append("- **Metrics**:")
        for key, value in section.metrics.items():
            lines.append(f"  - `{key}`: `{value}`")
    lines.append("")
    return lines


def render_markdown_report(report: EvalReport) -> str:
    """Render an `EvalReport` into clearly separated Markdown sections preserving `not_run` honesty."""
    lines = [
        f"# Evaluation Report: {report.run_id}",
        f"- **Model**: `{report.model_repo}@{report.model_revision}`",
        f"- **Verification Level**: `{report.verification_level}`",
        "",
    ]
    lines.extend(_render_section("1. Mock Format Checks", report.mock_format_checks))
    lines.extend(_render_section("2. Real Tool Tasks", report.real_tool_tasks))
    lines.extend(_render_section("3. Formal Benchmarks", report.formal_benchmarks))
    lines.extend(_render_section("4. Refusal & Over-Refusal Metrics", report.refusal_metrics))
    lines.extend(_render_section("5. Vision Regression", report.vision_regression))
    lines.extend(_render_section("6. Local GGUF Latency", report.local_latency))
    return "\n".join(lines)
