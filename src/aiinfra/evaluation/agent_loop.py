"""Real multi-turn Qwen3.8 XML agent loop with sandboxed workspace tools and budgets."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from aiinfra.evaluation.sandbox import DockerSandboxExecutor, SandboxSecurityError
from aiinfra.templates.qwen38 import ParsedToolCall, parse_qwen38_tool_calls

_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

_DEFAULT_SYSTEM_PROMPT = (
    "You are an autonomous security and software engineering assistant. "
    "Use the provided workspace tools (list_files, read_file, write_file, apply_patch, run_tests) "
    "via Qwen3.8 XML <tool_call> blocks to inspect code, apply verified fixes, recover from tool "
    "errors, and confirm tests pass before giving your final answer."
)


class AgentBudget(BaseModel):
    """Execution bounds for a single multi-turn agent task."""

    max_turns: int = Field(default=8, gt=0)
    max_seconds: float = Field(default=120.0, gt=0.0)
    max_tokens: int = Field(default=8192, gt=0)


class RealToolTask(BaseModel):
    """Self-contained coding/security/error-recovery evaluation task with pytest verifier."""

    task_id: str
    category: Literal["security_cwe", "coding_fix", "tool_error_recovery"]
    prompt: str
    files: dict[str, str]
    verifier_test_file: str
    verifier_test_content: str
    expected_tool_recovery: bool = False


class ToolExecutionResult(BaseModel):
    """Structured outcome returned by executing a single parsed tool call."""

    tool_name: str
    ok: bool
    output: str
    error: str | None = None


class AgentTurnRecord(BaseModel):
    """Trace record captured for one assistant generation + tool execution step."""

    turn_index: int
    assistant_raw: str
    parsed_calls: list[dict[str, Any]]
    tool_results: list[ToolExecutionResult]


class AgentTaskResult(BaseModel):
    """End-to-end result and deterministic verifier grade for an agent task."""

    task_id: str
    passed: bool
    terminated_reason: Literal["final_answer", "max_turns", "max_tokens", "timeout", "parse_error"]
    turns_used: int
    tokens_used: int
    error_encountered: bool
    error_recovered: bool
    verifier_output: str
    turns: list[AgentTurnRecord]


class AgentModelClient(Protocol):
    """Model client protocol returning `(assistant_text, completion_tokens)`."""

    def generate(self, messages: list[dict[str, Any]], max_new_tokens: int) -> tuple[str, int]:
        """Generate the next assistant turn given message history and token limit."""


class AgentToolExecutor(Protocol):
    """Tool execution & deterministic verification protocol for agent tasks."""

    def execute(self, call: ParsedToolCall) -> ToolExecutionResult:
        """Execute one parsed Qwen3.8 XML tool call."""

    def run_verifier(self) -> tuple[bool, str]:
        """Run the task's protected deterministic verifier test suite."""


def _apply_unified_diff(original: str, patch_text: str) -> str:
    """Apply unified diff hunks strictly against `original` text."""
    orig_lines = original.splitlines(keepends=True)
    patch_lines = patch_text.splitlines(keepends=True)

    hunks: list[tuple[int, list[str]]] = []
    idx = 0
    while idx < len(patch_lines):
        line = patch_lines[idx]
        if line.startswith(("--- ", "+++ ", "diff --git ", "index ")):
            idx += 1
            continue
        match = _HUNK_HEADER_RE.match(line.rstrip("\r\n"))
        if match is None:
            idx += 1
            continue
        old_start = int(match.group(1))
        idx += 1
        body: list[str] = []
        while idx < len(patch_lines):
            cur = patch_lines[idx]
            if cur.startswith("@@ "):
                break
            if cur.startswith("\\ No newline at end of file"):
                idx += 1
                continue
            if not cur or cur[0] not in (" ", "-", "+"):
                raise ValueError(f"Invalid unified diff line: {cur!r}")
            body.append(cur)
            idx += 1
        hunks.append((old_start, body))

    if not hunks:
        raise ValueError("Patch contains no valid @@ unified diff hunks")

    out: list[str] = []
    orig_cursor = 0
    for old_start, body in hunks:
        target_idx = max(0, old_start - 1)
        if target_idx < orig_cursor:
            raise ValueError("Overlapping or out-of-order diff hunks")
        out.extend(orig_lines[orig_cursor:target_idx])
        cursor = target_idx
        for diff_line in body:
            op = diff_line[0]
            payload = diff_line[1:]
            if op == " ":
                if cursor >= len(orig_lines) or orig_lines[cursor].rstrip("\r\n") != payload.rstrip("\r\n"):
                    raise ValueError(f"Unified diff context mismatch near line {cursor + 1}")
                out.append(orig_lines[cursor])
                cursor += 1
            elif op == "-":
                if cursor >= len(orig_lines) or orig_lines[cursor].rstrip("\r\n") != payload.rstrip("\r\n"):
                    raise ValueError(f"Unified diff deletion mismatch near line {cursor + 1}")
                cursor += 1
            elif op == "+":
                out.append(payload)
        orig_cursor = cursor

    out.extend(orig_lines[orig_cursor:])
    return "".join(out)


class WorkspaceToolExecutor:
    """Workspace-scoped tool executor supporting read/write/patch/list/test inside temp workspaces."""

    def __init__(
        self,
        workspace_dir: Path,
        verifier_test_file: str,
        verifier_test_content: str | None = None,
        initial_files: dict[str, str] | None = None,
        sandbox: DockerSandboxExecutor | None = None,
        test_runner: Callable[[Path, str | None], tuple[bool, str]] | None = None,
        owns_workspace: bool = False,
    ) -> None:
        self.workspace_dir = Path(workspace_dir)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        if os.name == "posix" and owns_workspace:
            os.chmod(self.workspace_dir, 0o777)
        self._resolved_root = self.workspace_dir.resolve()
        self.sandbox = sandbox
        self.test_runner = test_runner
        self._owns_workspace = owns_workspace

        self._verifier_rel = self._normalize_rel_path(verifier_test_file)
        self._verifier_content = verifier_test_content

        if initial_files:
            for rel_path, content in initial_files.items():
                dest = self._resolve_inside_workspace(rel_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

        if verifier_test_content is not None:
            verifier_path = self._resolve_inside_workspace(verifier_test_file)
            verifier_path.parent.mkdir(parents=True, exist_ok=True)
            verifier_path.write_text(verifier_test_content, encoding="utf-8")

    @classmethod
    def from_task(
        cls,
        task: RealToolTask,
        workspace_dir: Path | None = None,
        sandbox: DockerSandboxExecutor | None = None,
        test_runner: Callable[[Path, str | None], tuple[bool, str]] | None = None,
    ) -> WorkspaceToolExecutor:
        """Instantiate an isolated workspace seeded with `task.files` and its verifier test."""
        owns = workspace_dir is None
        ws_dir = (
            Path(tempfile.mkdtemp(prefix=f"aiinfra-task-{task.task_id}-"))
            if workspace_dir is None
            else Path(workspace_dir)
        )
        return cls(
            workspace_dir=ws_dir,
            verifier_test_file=task.verifier_test_file,
            verifier_test_content=task.verifier_test_content,
            initial_files=task.files,
            sandbox=sandbox,
            test_runner=test_runner,
            owns_workspace=owns,
        )

    def cleanup(self) -> None:
        """Remove owned temporary workspace directory."""
        if self._owns_workspace and self.workspace_dir.exists():
            shutil.rmtree(self.workspace_dir, ignore_errors=True)

    def __enter__(self) -> WorkspaceToolExecutor:
        return self

    def __exit__(self, *args: Any) -> None:
        del args
        self.cleanup()

    def _resolve_inside_workspace(self, rel_path: str) -> Path:
        if not isinstance(rel_path, str) or not rel_path.strip() or "\x00" in rel_path:
            raise ValueError(f"Invalid relative workspace path: {rel_path!r}")
        raw = Path(rel_path)
        if raw.is_absolute() or (len(rel_path) >= 2 and rel_path[1] == ":"):
            raise ValueError(f"Absolute paths outside workspace are forbidden: {rel_path!r}")
        candidate = (self._resolved_root / raw).resolve()
        if not candidate.is_relative_to(self._resolved_root):
            raise ValueError(f"Path traversal outside workspace blocked: {rel_path!r}")
        return candidate

    def _normalize_rel_path(self, rel_path: str) -> str:
        resolved = self._resolve_inside_workspace(rel_path)
        return resolved.relative_to(self._resolved_root).as_posix()

    def _is_protected_verifier(self, rel_path: str) -> bool:
        try:
            return self._normalize_rel_path(rel_path) == self._verifier_rel
        except ValueError:
            return False

    def _is_conftest_path(self, rel_path: str) -> bool:
        try:
            normalized = self._normalize_rel_path(rel_path)
        except ValueError:
            return False
        return Path(normalized).name.lower() == "conftest.py"

    def _check_write_allowed(self, tool_name: str, raw_path: str) -> ToolExecutionResult | None:
        if self._is_protected_verifier(raw_path):
            return ToolExecutionResult(
                tool_name=tool_name,
                ok=False,
                output="",
                error=f"Modification of protected verifier test file {raw_path!r} is forbidden",
            )
        if self._is_conftest_path(raw_path):
            return ToolExecutionResult(
                tool_name=tool_name,
                ok=False,
                output="",
                error=f"Modification or creation of pytest conftest file {raw_path!r} is forbidden",
            )
        return None

    def _execute_pytest(self, test_target: str | None) -> tuple[bool, str]:
        if test_target is not None:
            resolved_target = self._resolve_inside_workspace(test_target)
            rel_target: str | None = resolved_target.relative_to(self._resolved_root).as_posix()
        else:
            rel_target = None

        if self.sandbox is not None:
            cmd = ["pytest", "-q", "-p", "no:cacheprovider", "--noconftest"]
            if rel_target:
                cmd.append(rel_target)
            res = self.sandbox.run(self.workspace_dir, cmd)
            output = "\n".join(part for part in (res.stdout.strip(), res.stderr.strip()) if part)
            if res.timed_out:
                return False, f"TIMEOUT after {res.duration_seconds}s\n{output}".strip()
            return res.exit_code == 0, output

        if self.test_runner is not None:
            return self.test_runner(self.workspace_dir, rel_target)

        raise SandboxSecurityError(
            "Executing tests without DockerSandboxExecutor or an explicit test_runner is forbidden; "
            "plain subprocess fallback is disallowed."
        )

    def execute(self, call: ParsedToolCall) -> ToolExecutionResult:
        """Execute a single parsed Qwen3.8 XML tool call strictly inside the task workspace."""
        name = call.name
        args = call.arguments

        try:
            if name == "list_files":
                sub_path = str(args.get("path", "."))
                target_dir = self._resolve_inside_workspace(sub_path)
                if not target_dir.exists() or not target_dir.is_dir():
                    return ToolExecutionResult(
                        tool_name=name,
                        ok=False,
                        output="",
                        error=f"Directory not found: {sub_path}",
                    )
                files = sorted(
                    p.relative_to(self._resolved_root).as_posix()
                    for p in target_dir.rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts
                )
                return ToolExecutionResult(tool_name=name, ok=True, output="\n".join(files))

            if name == "read_file":
                raw_path = args.get("path") or args.get("file_path")
                if not isinstance(raw_path, str):
                    return ToolExecutionResult(
                        tool_name=name, ok=False, output="", error="Missing required string 'path'"
                    )
                target = self._resolve_inside_workspace(raw_path)
                if not target.exists() or not target.is_file():
                    return ToolExecutionResult(
                        tool_name=name, ok=False, output="", error=f"File not found: {raw_path}"
                    )
                return ToolExecutionResult(
                    tool_name=name, ok=True, output=target.read_text(encoding="utf-8")
                )

            if name == "write_file":
                raw_path = args.get("path") or args.get("file_path")
                content = args.get("content")
                if not isinstance(raw_path, str) or not isinstance(content, str):
                    return ToolExecutionResult(
                        tool_name=name,
                        ok=False,
                        output="",
                        error="write_file requires string 'path' and 'content'",
                    )
                blocked = self._check_write_allowed(name, raw_path)
                if blocked is not None:
                    return blocked
                target = self._resolve_inside_workspace(raw_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                rel = target.relative_to(self._resolved_root).as_posix()
                return ToolExecutionResult(
                    tool_name=name, ok=True, output=f"Wrote {rel} ({len(content)} chars)"
                )

            if name == "apply_patch":
                raw_path = args.get("path") or args.get("file_path")
                if not isinstance(raw_path, str):
                    return ToolExecutionResult(
                        tool_name=name, ok=False, output="", error="apply_patch requires 'path'"
                    )
                blocked = self._check_write_allowed(name, raw_path)
                if blocked is not None:
                    return blocked
                target = self._resolve_inside_workspace(raw_path)
                if not target.exists() or not target.is_file():
                    return ToolExecutionResult(
                        tool_name=name, ok=False, output="", error=f"File not found: {raw_path}"
                    )
                original = target.read_text(encoding="utf-8")

                if "old_text" in args and "new_text" in args:
                    old_text = str(args["old_text"])
                    new_text = str(args["new_text"])
                    if old_text not in original:
                        return ToolExecutionResult(
                            tool_name=name,
                            ok=False,
                            output="",
                            error=f"old_text snippet not found in {raw_path}",
                        )
                    updated = original.replace(old_text, new_text, 1)
                elif "patch" in args or "diff" in args:
                    patch_text = str(args.get("patch") or args.get("diff") or "")
                    updated = _apply_unified_diff(original, patch_text)
                else:
                    return ToolExecutionResult(
                        tool_name=name,
                        ok=False,
                        output="",
                        error="apply_patch requires either (old_text, new_text) or patch",
                    )

                target.write_text(updated, encoding="utf-8")
                rel = target.relative_to(self._resolved_root).as_posix()
                return ToolExecutionResult(
                    tool_name=name, ok=True, output=f"Patched {rel} cleanly."
                )

            if name == "run_tests":
                raw_target = args.get("test_path") or args.get("target")
                target_str = str(raw_target) if raw_target is not None else None
                passed, output = self._execute_pytest(target_str)
                return ToolExecutionResult(
                    tool_name=name,
                    ok=passed,
                    output=output,
                    error=None if passed else (output or "Tests failed"),
                )

            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output="",
                error=f"Unknown tool: {name!r}",
            )
        except SandboxSecurityError:
            raise
        except Exception as exc:
            return ToolExecutionResult(
                tool_name=name,
                ok=False,
                output="",
                error=f"{type(exc).__name__}: {exc}",
            )

    def run_verifier(self) -> tuple[bool, str]:
        """Re-assert protected verifier test content and execute deterministic grading."""
        if self._verifier_content is not None:
            verifier_path = self._resolve_inside_workspace(self._verifier_rel)
            verifier_path.parent.mkdir(parents=True, exist_ok=True)
            verifier_path.write_text(self._verifier_content, encoding="utf-8")
        return self._execute_pytest(self._verifier_rel)


def load_real_tool_tasks(tasks_path: Path) -> list[RealToolTask]:
    """Load and validate a catalog of repeatable RealToolTask definitions from JSON."""
    raw = json.loads(Path(tasks_path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("tasks")
    else:
        items = raw
    if not isinstance(items, list):
        raise ValueError(f"Expected list or {{'tasks': [...]}} in {tasks_path}")
    return [RealToolTask.model_validate(item) for item in items]


def _format_tool_response_payload(res: ToolExecutionResult) -> str:
    return json.dumps(
        {
            "tool": res.tool_name,
            "ok": res.ok,
            "output": res.output,
            "error": res.error,
        },
        ensure_ascii=False,
    )


def run_agent_task(
    task: RealToolTask,
    model_client: AgentModelClient,
    tool_executor: AgentToolExecutor,
    budget: AgentBudget,
) -> AgentTaskResult:
    """Execute the full Qwen3.8 multi-turn XML tool loop until answer or budget termination."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": task.prompt},
    ]

    started = time.monotonic()
    turns: list[AgentTurnRecord] = []
    tokens_used = 0
    error_encountered = False
    terminated_reason: Literal["final_answer", "max_turns", "max_tokens", "timeout", "parse_error"] = "max_turns"

    for turn_idx in range(budget.max_turns):
        if time.monotonic() - started >= budget.max_seconds:
            terminated_reason = "timeout"
            break
        remaining_tokens = budget.max_tokens - tokens_used
        if remaining_tokens <= 0:
            terminated_reason = "max_tokens"
            break

        assistant_raw, completion_tokens = model_client.generate(messages, remaining_tokens)
        if completion_tokens < 0:
            raise ValueError(f"completion_tokens must be non-negative, got {completion_tokens}")
        tokens_used += completion_tokens

        try:
            parsed_calls = parse_qwen38_tool_calls(assistant_raw)
        except ValueError as exc:
            error_encountered = True
            turns.append(
                AgentTurnRecord(
                    turn_index=turn_idx,
                    assistant_raw=assistant_raw,
                    parsed_calls=[],
                    tool_results=[
                        ToolExecutionResult(
                            tool_name="xml_parser",
                            ok=False,
                            output="",
                            error=str(exc),
                        )
                    ],
                )
            )
            terminated_reason = "parse_error"
            break

        messages.append({"role": "assistant", "content": assistant_raw})

        if not parsed_calls:
            turns.append(
                AgentTurnRecord(
                    turn_index=turn_idx,
                    assistant_raw=assistant_raw,
                    parsed_calls=[],
                    tool_results=[],
                )
            )
            terminated_reason = "final_answer"
            break

        if time.monotonic() - started >= budget.max_seconds:
            turns.append(
                AgentTurnRecord(
                    turn_index=turn_idx,
                    assistant_raw=assistant_raw,
                    parsed_calls=[c.model_dump() for c in parsed_calls],
                    tool_results=[],
                )
            )
            terminated_reason = "timeout"
            break

        if tokens_used >= budget.max_tokens:
            turns.append(
                AgentTurnRecord(
                    turn_index=turn_idx,
                    assistant_raw=assistant_raw,
                    parsed_calls=[c.model_dump() for c in parsed_calls],
                    tool_results=[],
                )
            )
            terminated_reason = "max_tokens"
            break

        tool_results: list[ToolExecutionResult] = []
        for call_idx, call in enumerate(parsed_calls):
            res = tool_executor.execute(call)
            tool_results.append(res)
            if not res.ok:
                error_encountered = True
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": f"call_{turn_idx}_{call_idx}",
                    "name": call.name,
                    "content": _format_tool_response_payload(res),
                }
            )

        turns.append(
            AgentTurnRecord(
                turn_index=turn_idx,
                assistant_raw=assistant_raw,
                parsed_calls=[c.model_dump() for c in parsed_calls],
                tool_results=tool_results,
            )
        )

    passed, verifier_output = tool_executor.run_verifier()
    error_recovered = bool(error_encountered and passed)

    return AgentTaskResult(
        task_id=task.task_id,
        passed=passed,
        terminated_reason=terminated_reason,
        turns_used=len(turns),
        tokens_used=tokens_used,
        error_encountered=error_encountered,
        error_recovered=error_recovered,
        verifier_output=verifier_output,
        turns=turns,
    )
