"""Post-export real-load-only smoke checks for text+<think>, XML <tool_call>, and vision."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from aiinfra.templates.qwen38 import parse_qwen38_tool_calls

CapabilityStatus = Literal[
    "verified_real_load",
    "mock_only",
    "unverified",
    "unsupported",
    "failed",
]

_THINK_CONTENT_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

_TEXT_SMOKE_PROMPT = (
    "Reason step by step inside <think>...</think> tags and then answer: what is 2 + 2?"
)
_TOOL_SMOKE_PROMPT = (
    "Invoke the read_file tool to inspect README.md using Qwen3.8 XML "
    "<tool_call><function=read_file><parameter=path>README.md</parameter></function></tool_call> format."
)


class SmokeCheckResult(BaseModel):
    """Structured smoke verification output distinguishing real artifact loads from mocks."""

    is_real_artifact_load: bool
    capability_verification: dict[str, CapabilityStatus]
    text_passed: bool
    tool_call_passed: bool
    vision_passed: bool | None
    details: dict[str, Any] = Field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _status_for_outcome(passed: bool | None, *, is_real_artifact_load: bool) -> CapabilityStatus:
    if passed is None:
        return "unverified"
    if not passed:
        return "failed"
    return "verified_real_load" if is_real_artifact_load else "mock_only"


def _check_text_and_think(text_runner: Callable[[str], str]) -> tuple[bool, dict[str, Any]]:
    try:
        output = text_runner(_TEXT_SMOKE_PROMPT)
    except Exception as exc:
        return False, {"error": str(exc)}

    if not isinstance(output, str) or not output.strip():
        return False, {"error": "Empty text output"}

    match = _THINK_CONTENT_RE.search(output)
    has_non_empty_think = match is not None and bool(match.group(1).strip())
    outside_think = _THINK_CONTENT_RE.sub("", output).strip()
    passed = has_non_empty_think and bool(outside_think)
    return passed, {
        "has_think_block": has_non_empty_think,
        "has_non_empty_answer": bool(outside_think),
        "output_preview": output[:200],
    }


def _check_xml_tool_call(text_runner: Callable[[str], str]) -> tuple[bool, dict[str, Any]]:
    try:
        output = text_runner(_TOOL_SMOKE_PROMPT)
    except Exception as exc:
        return False, {"error": str(exc)}

    if not isinstance(output, str) or not output.strip():
        return False, {"error": "Empty tool call output"}

    try:
        parsed_calls = parse_qwen38_tool_calls(output)
    except ValueError as exc:
        return False, {"error": f"XML tool_call parse failed: {exc}", "output_preview": output[:200]}

    if not parsed_calls:
        return False, {"error": "Zero <tool_call> blocks parsed", "output_preview": output[:200]}

    return True, {
        "parsed_tool_names": [call.name for call in parsed_calls],
        "parsed_count": len(parsed_calls),
    }


def _check_vision_regression(
    vision_runner: Callable[[Path, str], str],
    vision_manifest: Path,
) -> tuple[bool, dict[str, Any]]:
    manifest_path = Path(vision_manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = manifest.get("cases", [])
    if not isinstance(cases, list) or not cases:
        return False, {"error": f"Vision manifest contains no cases: {manifest_path}", "cases": []}

    case_results: list[dict[str, Any]] = []
    passed_count = 0
    for case in cases:
        case_id = str(case.get("case_id", ""))
        image_path = manifest_path.parent / str(case["image_path"])
        if not image_path.is_file():
            case_results.append({"case_id": case_id, "passed": False, "error": f"Missing image: {image_path}"})
            continue

        expected_sha = case.get("sha256")
        if isinstance(expected_sha, str) and expected_sha.strip():
            actual_sha = _sha256_file(image_path)
            if actual_sha != expected_sha:
                case_results.append(
                    {
                        "case_id": case_id,
                        "passed": False,
                        "error": f"Image SHA256 mismatch for {image_path.name}: {actual_sha} != {expected_sha}",
                    }
                )
                continue

        prompt = str(case["prompt"])
        expected_substrings = [str(item) for item in case.get("expected_substrings", [])]
        try:
            output = vision_runner(image_path, prompt)
        except Exception as exc:
            case_results.append({"case_id": case_id, "passed": False, "error": str(exc)})
            continue

        if not isinstance(output, str):
            case_results.append(
                {
                    "case_id": case_id,
                    "passed": False,
                    "error": f"Vision runner returned non-str output: {type(output).__name__}",
                }
            )
            continue

        missing = [sub for sub in expected_substrings if sub not in output]
        ok = bool(expected_substrings) and not missing
        if ok:
            passed_count += 1
        case_results.append(
            {
                "case_id": case_id,
                "passed": ok,
                "missing_substrings": missing,
            }
        )

    all_passed = passed_count == len(cases)
    return all_passed, {
        "vision_cases_total": len(cases),
        "vision_cases_passed": passed_count,
        "cases": case_results,
    }


def run_post_export_smoke(
    text_runner: Callable[[str], str],
    vision_runner: Callable[[Path, str], str] | None,
    vision_manifest: Path,
    is_real_artifact_load: bool,
) -> SmokeCheckResult:
    """Run post-export text+<think>, XML <tool_call>, and vision checks without conflating mocks."""
    text_passed, text_details = _check_text_and_think(text_runner)
    tool_call_passed, tool_details = _check_xml_tool_call(text_runner)

    vision_passed: bool | None = None
    vision_details: dict[str, Any] = {"vision_cases_total": 0, "vision_cases_passed": 0, "cases": []}
    if vision_runner is not None:
        vision_passed, vision_details = _check_vision_regression(vision_runner, vision_manifest)

    capability_verification: dict[str, CapabilityStatus] = {
        "text_chat": _status_for_outcome(text_passed, is_real_artifact_load=is_real_artifact_load),
        "tool_calls": _status_for_outcome(tool_call_passed, is_real_artifact_load=is_real_artifact_load),
        "vision_mmproj": _status_for_outcome(vision_passed, is_real_artifact_load=is_real_artifact_load),
    }

    details: dict[str, Any] = {
        "text": text_details,
        "tool_calls": tool_details,
        "vision": vision_details,
        "vision_cases_total": vision_details.get("vision_cases_total", 0),
        "vision_cases_passed": vision_details.get("vision_cases_passed", 0),
    }

    return SmokeCheckResult(
        is_real_artifact_load=is_real_artifact_load,
        capability_verification=capability_verification,
        text_passed=text_passed,
        tool_call_passed=tool_call_passed,
        vision_passed=vision_passed,
        details=details,
    )
