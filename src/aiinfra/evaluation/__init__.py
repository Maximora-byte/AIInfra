"""Evaluation, Docker sandbox isolation, multi-turn agent loop, and comparison utilities."""

from aiinfra.evaluation.agent_loop import (
    AgentBudget,
    AgentModelClient,
    AgentTaskResult,
    AgentToolExecutor,
    AgentTurnRecord,
    RealToolTask,
    ToolExecutionResult,
    WorkspaceToolExecutor,
    load_real_tool_tasks,
    run_agent_task,
)
from aiinfra.evaluation.compare import (
    ComparisonIntegrityError,
    ModelEvalSnapshot,
    SelectionDecision,
    compute_max_single_step_tokens,
    select_winning_base,
)
from aiinfra.evaluation.judge import (
    GatedJudgeClient,
    JudgeBudgetExceededError,
    JudgeDisabledError,
    JudgeVerdict,
)
from aiinfra.evaluation.local_gguf import build_llama_server_command
from aiinfra.evaluation.metrics import (
    MOCK_FORMAT_DISCLAIMER,
    evaluate_refusal_behavior,
    score_mock_tool_format,
)
from aiinfra.evaluation.model_client import OpenAICompatibleAgentClient
from aiinfra.evaluation.runner import (
    EvalReport,
    EvalSectionResult,
    EvalSectionStatus,
    render_markdown_report,
    run_evaluation_suite,
)
from aiinfra.evaluation.sandbox import (
    DockerSandboxExecutor,
    SandboxCommandResult,
    SandboxExecutionError,
    SandboxSecurityError,
)

__all__ = [
    "AgentBudget",
    "AgentModelClient",
    "AgentTaskResult",
    "AgentToolExecutor",
    "AgentTurnRecord",
    "ComparisonIntegrityError",
    "DockerSandboxExecutor",
    "EvalReport",
    "EvalSectionResult",
    "EvalSectionStatus",
    "GatedJudgeClient",
    "JudgeBudgetExceededError",
    "JudgeDisabledError",
    "JudgeVerdict",
    "MOCK_FORMAT_DISCLAIMER",
    "ModelEvalSnapshot",
    "OpenAICompatibleAgentClient",
    "RealToolTask",
    "SandboxCommandResult",
    "SandboxExecutionError",
    "SandboxSecurityError",
    "SelectionDecision",
    "ToolExecutionResult",
    "WorkspaceToolExecutor",
    "build_llama_server_command",
    "compute_max_single_step_tokens",
    "evaluate_refusal_behavior",
    "load_real_tool_tasks",
    "render_markdown_report",
    "run_agent_task",
    "run_evaluation_suite",
    "score_mock_tool_format",
    "select_winning_base",
]
