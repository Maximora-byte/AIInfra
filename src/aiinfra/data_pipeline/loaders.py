"""Dataset adapters (local JSONL fixtures and lazy HF loaders) and smoke fixtures."""

from __future__ import annotations

import ast
import inspect
import json
import re
from pathlib import Path
from typing import Any

from aiinfra.config_schema import DataSourceSpec, assert_source_verified_for_live_download
from aiinfra.data_pipeline.schema import CanonicalSample, ChatMessage, ToolCall

_THINK_BLOCK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL)
_THOUGHT_BLOCK_RE = re.compile(
    r"<\|begin_of_thought\|>\s*(.*?)\s*<\|end_of_thought\|>", re.DOTALL
)
_PRIMUS_REASONING_BLOCK_RE = re.compile(
    r"<\|reserved_special_token_0\|>\s*(.*?)\s*<\|reserved_special_token_1\|>",
    re.DOTALL,
)
_SOLUTION_WRAPPER_TAG_RE = re.compile(
    r"<\|begin_of_solution\|>|<\|end_of_solution\|>"
)
_REASONING_BLOCK_PATTERNS: tuple[re.Pattern[str], ...] = (
    _THINK_BLOCK_RE,
    _THOUGHT_BLOCK_RE,
    _PRIMUS_REASONING_BLOCK_RE,
)

_ROLE_ALIASES: dict[str, str] = {
    "system": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "model": "assistant",
    "bot": "assistant",
    "tool": "tool",
    "tool_response": "tool",
    "observation": "tool",
    "function": "tool",
}

_FAMILY_DEFAULT_MAPPINGS: dict[str, dict[str, str]] = {
    "primus_instruct": {"prompt": "instruction", "response": "output"},
    "primus_reasoning": {
        "messages": "messages",
        "prompt": "prompt",
        "response": "response",
        "thinking": "reasoning",
    },
    "cwe_bench": {
        "prompt": "instruction",
        "response": "patch_analysis",
        "thinking": "thinking",
    },
    "opencodereasoning_2": {
        "prompt": "input",
        "response": "output",
        "thinking": "reasoning_content",
    },
    "swe_smith": {"messages": "messages"},
    "toucan_1_5m": {"messages": "messages", "tools": "tools"},
    "openthoughts_114k": {"messages": "conversations"},
    "generic": {},
}

_FALLBACK_GROUP_KEYS = (
    "group_id",
    "prompt_id",
    "uuid",
    "cve_or_repo_id",
    "repo",
    "conversation_group",
    "problem_id",
    "cve_id",
    "cwe_id",
    "instance_id",
)

_FALLBACK_PROMPT_KEYS = (
    "prompt",
    "instruction",
    "question",
    "problem_statement",
    "input",
)

_FALLBACK_RESPONSE_KEYS = (
    "response",
    "patch_analysis",
    "output",
    "solution",
    "r1_generation",
    "deepseek_solution",
    "answer",
    "patch",
)

_FALLBACK_THINKING_KEYS = (
    "thinking",
    "reasoning_content",
    "reasoning",
    "thought",
    "cot",
)


def _detect_dataset_family(source: DataSourceSpec) -> str:
    """Identify dataset normalizer family from repo_id or configured source name."""
    identifier = f"{source.repo_id} {source.name}".lower()
    if "primus-instruct" in identifier or "primus_instruct" in identifier:
        return "primus_instruct"
    if "primus-reasoning" in identifier or "primus_reasoning" in identifier:
        return "primus_reasoning"
    if "cwe-bench" in identifier or "cwe_bench" in identifier or "cwe" in identifier:
        return "cwe_bench"
    if "opencodereasoning" in identifier:
        return "opencodereasoning_2"
    if "swe-smith" in identifier or "swe_smith" in identifier:
        return "swe_smith"
    if "toucan" in identifier:
        return "toucan_1_5m"
    if "openthoughts" in identifier:
        return "openthoughts_114k"
    return "generic"


def _coerce_message_content(raw_content: Any) -> str:
    """Normalize plain strings or OpenAI content-block lists into a text string."""
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        if not raw_content:
            return ""
        has_text_block = any(
            isinstance(block, str)
            or (
                isinstance(block, dict)
                and (
                    "text" in block
                    or block.get("type") in {"text", "input_text", "output_text"}
                )
            )
            for block in raw_content
        )
        if not has_text_block:
            return json.dumps(raw_content, ensure_ascii=False)
        parts: list[str] = []
        for block in raw_content:
            if isinstance(block, str):
                if block:
                    parts.append(block)
            elif isinstance(block, dict):
                text_val = block.get("text")
                if text_val is None and block.get("type") in {"text", "input_text", "output_text"}:
                    text_val = block.get("content")
                if text_val is not None:
                    text_str = str(text_val)
                    if text_str:
                        parts.append(text_str)
        return "\n".join(parts)
    if isinstance(raw_content, dict):
        if raw_content.get("text") is not None:
            return str(raw_content["text"])
        return json.dumps(raw_content, ensure_ascii=False)
    return str(raw_content)


def _extract_thinking_and_content(
    raw_content: Any, raw_thinking: Any = None
) -> tuple[str, str | None]:
    """Split explicit thinking or inline reasoning blocks across upstream tag formats."""
    content = _coerce_message_content(raw_content)
    thinking: str | None = None
    if raw_thinking is not None:
        stripped_thinking = _coerce_message_content(raw_thinking).strip()
        if stripped_thinking:
            thinking = stripped_thinking

    if thinking is None:
        earliest_match: re.Match[str] | None = None
        matched_pattern: re.Pattern[str] | None = None
        for pattern in _REASONING_BLOCK_PATTERNS:
            match = pattern.search(content)
            if match is not None and (
                earliest_match is None or match.start() < earliest_match.start()
            ):
                earliest_match = match
                matched_pattern = pattern
        if earliest_match is not None and matched_pattern is not None:
            extracted = earliest_match.group(1).strip()
            thinking = extracted or None
            content = matched_pattern.sub("", content, count=1).strip()

    if "<|begin_of_solution|>" in content or "<|end_of_solution|>" in content:
        content = _SOLUTION_WRAPPER_TAG_RE.sub("", content).strip()

    return content, thinking


def _extract_id_list(raw_ids: Any) -> list[str]:
    """Extract a list of non-empty IDs from a string, JSON array, or sequence."""
    if not raw_ids:
        return []
    if isinstance(raw_ids, str):
        stripped = raw_ids.strip()
        if not stripped:
            return []
        if stripped.startswith("["):
            try:
                raw_ids = json.loads(stripped)
            except json.JSONDecodeError:
                return [stripped]
        else:
            return [stripped]
    if isinstance(raw_ids, (list, tuple)):
        ids: list[str] = []
        for item in raw_ids:
            if item is not None:
                item_str = str(item).strip()
                if item_str:
                    ids.append(item_str)
        return ids
    return []


def _extract_raw_thinking(raw_msg: dict[str, Any]) -> Any:
    """Return the first non-empty thinking field from a raw message dict."""
    for key in ("thinking", "reasoning_content", "reasoning", "thought"):
        val = raw_msg.get(key)
        if val is not None and _coerce_message_content(val).strip():
            return val
    return None


_MAX_STRUCTURED_UNWRAP_DEPTH = 5


def _try_parse_json_or_literal(raw_text: str) -> tuple[bool, Any]:
    """Parse JSON first, falling back to Python literal syntax via `ast.literal_eval`."""
    try:
        return True, json.loads(raw_text)
    except json.JSONDecodeError:
        try:
            return True, ast.literal_eval(raw_text)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return False, None


def _strip_tool_call_wrapper(text: str) -> str:
    """Strip a single outer `<tool_call>...</tool_call>` wrapper if present."""
    if (
        text.startswith("<tool_call>")
        and text.endswith("</tool_call>")
        and text.count("<tool_call>") == 1
    ):
        return text[len("<tool_call>") : -len("</tool_call>")].strip()
    return text


def _unwrap_structured_payload(
    raw_value: Any, *, strip_tool_call_tags: bool = False
) -> tuple[bool, Any]:
    """Parse JSON or Python-literal strings, unwrapping nested string encodings."""
    if not isinstance(raw_value, str):
        return True, raw_value

    current: Any = raw_value
    parsed_any = False
    for _ in range(_MAX_STRUCTURED_UNWRAP_DEPTH):
        if not isinstance(current, str):
            break
        text = current.strip()
        if strip_tool_call_tags:
            text = _strip_tool_call_wrapper(text)
        if not text:
            return (True, {}) if not parsed_any else (True, current)
        ok, parsed = _try_parse_json_or_literal(text)
        if not ok:
            return (False, raw_value) if not parsed_any else (True, current)
        parsed_any = True
        current = parsed
    return True, current


def _parse_tool_call_lines(text: str) -> list[dict[str, Any]]:
    """Parse newline-delimited JSON or Python-literal tool-call dicts/lists."""
    line_items: list[dict[str, Any]] = []
    for line in _strip_tool_call_wrapper(text.strip()).splitlines():
        line_str = line.strip()
        if not line_str:
            continue
        line_ok, parsed_line = _unwrap_structured_payload(
            line_str, strip_tool_call_tags=True
        )
        if not line_ok:
            return []
        if isinstance(parsed_line, dict):
            line_items.append(parsed_line)
        elif isinstance(parsed_line, list) and all(
            isinstance(entry, dict) for entry in parsed_line
        ):
            line_items.extend(parsed_line)
        else:
            return []
    return line_items


def _sanitize_tool_arguments(raw_dict: dict[Any, Any]) -> dict[str, Any]:
    """Drop blank argument keys (`k.strip() == ''`) and normalize key whitespace."""
    sanitized: dict[str, Any] = {}
    for key, value in raw_dict.items():
        if key is None:
            continue
        key_str = key.strip() if isinstance(key, str) else str(key).strip()
        if not key_str:
            continue
        sanitized[key_str] = value
    return sanitized


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    """Parse tool call arguments from dict or JSON/Python-literal string into a clean dict."""
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return _sanitize_tool_arguments(raw_args)
    if isinstance(raw_args, str):
        if not raw_args.strip():
            return {}
        ok, parsed = _unwrap_structured_payload(raw_args)
        if not ok:
            return {"raw": raw_args}
        if isinstance(parsed, dict):
            return _sanitize_tool_arguments(parsed)
        return {"value": parsed}
    return {"value": raw_args}


def _normalize_tool_calls(
    raw_calls: Any, msg_index: int, fallback_ids: Any = None
) -> list[ToolCall]:
    """Normalize flat or OpenAI-nested tool call payloads into canonical ToolCalls."""
    if not raw_calls:
        return []
    if isinstance(raw_calls, str):
        ok, parsed_calls = _unwrap_structured_payload(raw_calls, strip_tool_call_tags=True)
        if not ok:
            return []
        raw_calls = parsed_calls
    if isinstance(raw_calls, dict):
        raw_calls = [raw_calls]
    if not isinstance(raw_calls, list):
        return []

    fallback_id_list = _extract_id_list(fallback_ids)
    normalized: list[ToolCall] = []
    for tc_idx, raw_tc in enumerate(raw_calls):
        if isinstance(raw_tc, str):
            ok, parsed_tc = _unwrap_structured_payload(raw_tc, strip_tool_call_tags=True)
            if not ok:
                continue
            raw_tc = parsed_tc
        if not isinstance(raw_tc, dict):
            continue
        fn_block = raw_tc.get("function")
        if isinstance(fn_block, str):
            ok, parsed_fn = _unwrap_structured_payload(fn_block)
            if ok and isinstance(parsed_fn, dict):
                fn_block = parsed_fn
        if isinstance(fn_block, dict):
            name = str(fn_block.get("name", "")).strip()
            arguments = _parse_tool_arguments(fn_block.get("arguments"))
        else:
            name = str(raw_tc.get("name", "")).strip()
            arguments = _parse_tool_arguments(raw_tc.get("arguments"))
        if not name:
            continue
        raw_id = (
            raw_tc.get("id")
            or raw_tc.get("tool_call_id")
            or raw_tc.get("call_id")
            or (fallback_id_list[tc_idx] if tc_idx < len(fallback_id_list) else None)
        )
        call_id = str(raw_id).strip() if raw_id is not None else ""
        if not call_id:
            call_id = f"call_{msg_index}_{tc_idx}"
        normalized.append(
            ToolCall(
                id=call_id,
                name=name,
                arguments=_sanitize_tool_arguments(arguments),
            )
        )
    return normalized


def _resolve_tool_call_id(
    raw_msg: dict[str, Any],
    active_tool_call_ids: list[str] | None = None,
    matched_tool_call_ids: set[str] | None = None,
) -> str | None:
    """Resolve `tool_call_id` from singular fields or plural `tool_call_ids`."""
    raw_call_id = raw_msg.get("tool_call_id") or raw_msg.get("call_id")
    if raw_call_id is not None:
        cleaned = str(raw_call_id).strip()
        if cleaned:
            return cleaned

    candidate_ids = _extract_id_list(raw_msg.get("tool_call_ids"))
    if not candidate_ids:
        return None
    if active_tool_call_ids:
        matched = matched_tool_call_ids or set()
        for cid in candidate_ids:
            if cid in active_tool_call_ids and cid not in matched:
                return cid
    return candidate_ids[0]


def _normalize_message_dict(
    raw_msg: dict[str, Any],
    msg_index: int,
    *,
    active_tool_call_ids: list[str] | None = None,
    matched_tool_call_ids: set[str] | None = None,
) -> ChatMessage:
    """Normalize a single ShareGPT, OpenAI, or canonical message dict."""
    raw_role = str(raw_msg.get("role") or raw_msg.get("from") or "user").strip().lower()
    role = _ROLE_ALIASES.get(raw_role)
    if role is None:
        raise ValueError(f"Unsupported chat message role: {raw_role!r}")

    raw_content = (
        raw_msg["content"] if "content" in raw_msg else raw_msg.get("value", "")
    )
    raw_thinking = _extract_raw_thinking(raw_msg)

    if role == "assistant":
        if "thinking" in raw_msg:
            content = _coerce_message_content(raw_content)
            raw_explicit_thinking = raw_msg["thinking"]
            thinking_str = (
                _coerce_message_content(raw_explicit_thinking).strip()
                if raw_explicit_thinking is not None
                else ""
            )
            thinking = thinking_str or None
        else:
            content, thinking = _extract_thinking_and_content(raw_content, raw_thinking)
        tool_calls = _normalize_tool_calls(
            raw_msg.get("tool_calls"),
            msg_index,
            fallback_ids=raw_msg.get("tool_call_ids"),
        )
    else:
        content = _coerce_message_content(raw_content)
        thinking = None
        tool_calls = []

    tool_call_id = _resolve_tool_call_id(
        raw_msg,
        active_tool_call_ids=active_tool_call_ids,
        matched_tool_call_ids=matched_tool_call_ids,
    )

    raw_name = raw_msg.get("name") or raw_msg.get("tool_name")
    name_str = str(raw_name).strip() if raw_name is not None else ""
    name = name_str or None

    return ChatMessage(
        role=role,  # type: ignore[arg-type]
        content=content,
        thinking=thinking,
        tool_calls=tool_calls,
        tool_call_id=tool_call_id,
        name=name,
    )


def _parse_tool_call_turn(
    raw_msg: dict[str, Any], msg_index: int
) -> tuple[list[ToolCall], str | None]:
    """Parse a Toucan SFT `role: "tool_call"` turn into canonical ToolCalls and optional thinking."""
    raw_thinking = _extract_raw_thinking(raw_msg)
    thinking = (
        _coerce_message_content(raw_thinking).strip() or None
        if raw_thinking is not None
        else None
    )
    fallback_ids = raw_msg.get("tool_call_ids")

    if raw_msg.get("tool_calls"):
        calls = _normalize_tool_calls(
            raw_msg.get("tool_calls"), msg_index, fallback_ids=fallback_ids
        )
        if calls:
            return calls, thinking

    if isinstance(raw_msg.get("function_call"), (dict, str)):
        calls = _normalize_tool_calls(
            raw_msg["function_call"], msg_index, fallback_ids=fallback_ids
        )
        if calls:
            return calls, thinking

    raw_content = (
        raw_msg["content"] if "content" in raw_msg else raw_msg.get("value", "")
    )
    payload: Any = raw_content
    if isinstance(raw_content, list) and all(
        isinstance(item, dict) and ("name" in item or "function" in item)
        for item in raw_content
    ):
        calls = _normalize_tool_calls(raw_content, msg_index, fallback_ids=fallback_ids)
        if calls:
            return calls, thinking
    elif isinstance(raw_content, list):
        payload = _coerce_message_content(raw_content)

    if isinstance(payload, str) and payload.strip():
        ok, parsed_payload = _unwrap_structured_payload(
            payload, strip_tool_call_tags=True
        )
        if ok:
            payload = parsed_payload
        else:
            line_items = _parse_tool_call_lines(payload)
            if line_items:
                payload = line_items

    calls: list[ToolCall] = []
    if isinstance(payload, list):
        calls = _normalize_tool_calls(payload, msg_index, fallback_ids=fallback_ids)
    elif isinstance(payload, dict):
        if "tool_calls" in payload:
            calls = _normalize_tool_calls(
                payload["tool_calls"], msg_index, fallback_ids=fallback_ids
            )
        else:
            call_dict = dict(payload)
            if not (
                call_dict.get("id")
                or call_dict.get("tool_call_id")
                or call_dict.get("call_id")
            ):
                msg_call_id = (
                    raw_msg.get("id")
                    or raw_msg.get("tool_call_id")
                    or raw_msg.get("call_id")
                )
                if msg_call_id is not None and str(msg_call_id).strip():
                    call_dict["id"] = str(msg_call_id).strip()
            calls = _normalize_tool_calls(
                [call_dict], msg_index, fallback_ids=fallback_ids
            )

    if not calls and raw_msg.get("name"):
        calls = _normalize_tool_calls([raw_msg], msg_index, fallback_ids=fallback_ids)

    if not calls:
        raise ValueError(
            f"Unable to parse tool_calls from role='tool_call' message at index {msg_index}"
        )
    return calls, thinking


def _normalize_message_sequence(raw_messages: list[Any]) -> list[ChatMessage]:
    """Normalize a raw conversation sequence, handling `tool_call` turns and `tool_call_ids`."""
    messages: list[ChatMessage] = []
    active_tool_call_ids: list[str] = []
    matched_tool_call_ids: set[str] = set()
    last_assistant_accepts_tool_call = False

    for idx, item in enumerate(raw_messages):
        if not isinstance(item, dict):
            continue
        raw_role = str(item.get("role") or item.get("from") or "user").strip().lower()

        if raw_role == "tool_call":
            parsed_calls, tc_thinking = _parse_tool_call_turn(item, idx)
            if (
                messages
                and messages[-1].role == "assistant"
                and (not messages[-1].tool_calls or last_assistant_accepts_tool_call)
            ):
                messages[-1].tool_calls.extend(parsed_calls)
                if tc_thinking and not messages[-1].thinking:
                    messages[-1].thinking = tc_thinking
            else:
                messages.append(
                    ChatMessage(
                        role="assistant",
                        content="",
                        thinking=tc_thinking,
                        tool_calls=parsed_calls,
                    )
                )
            active_tool_call_ids = [tc.id for tc in messages[-1].tool_calls]
            matched_tool_call_ids = set()
            last_assistant_accepts_tool_call = True
            continue

        msg = _normalize_message_dict(
            item,
            idx,
            active_tool_call_ids=active_tool_call_ids,
            matched_tool_call_ids=matched_tool_call_ids,
        )
        messages.append(msg)
        if msg.role == "assistant":
            active_tool_call_ids = [tc.id for tc in msg.tool_calls]
            matched_tool_call_ids = set()
            last_assistant_accepts_tool_call = not msg.tool_calls
        elif msg.role == "tool":
            if msg.tool_call_id is not None:
                matched_tool_call_ids.add(msg.tool_call_id)
            last_assistant_accepts_tool_call = False
        else:
            active_tool_call_ids = []
            matched_tool_call_ids = set()
            last_assistant_accepts_tool_call = False

    return messages


def _first_present(row: dict[str, Any], keys: tuple[str, ...]) -> tuple[str | None, Any]:
    """Return the first non-empty key/value pair found in `row`."""
    for key in keys:
        if key in row and row[key] is not None:
            val = row[key]
            if isinstance(val, str) and not val.strip():
                continue
            return key, val
    return None, None


def _normalize_tools(
    row: dict[str, Any], mapping: dict[str, str]
) -> list[dict[str, Any]]:
    """Extract tool schema definitions from a row as a list of dicts."""
    tools_key = mapping.get("tools", "tools")
    raw_tools = row.get(tools_key)
    if raw_tools is None and tools_key != "tools":
        raw_tools = row.get("tools")
    if not raw_tools:
        return []
    if isinstance(raw_tools, str):
        stripped = raw_tools.strip()
        if not stripped:
            return []
        try:
            raw_tools = json.loads(stripped)
        except json.JSONDecodeError:
            return []
    if not isinstance(raw_tools, list):
        return []
    return [dict(item) for item in raw_tools if isinstance(item, dict)]


def _normalize_messages(
    row: dict[str, Any], mapping: dict[str, str]
) -> list[ChatMessage]:
    """Convert raw conversation or prompt/response fields into canonical ChatMessages."""
    system_key = mapping.get("system")
    system_text: str | None = None
    for candidate in ([system_key] if system_key else []) + ["system", "system_prompt"]:
        if candidate and candidate in row and isinstance(row[candidate], str):
            stripped = row[candidate].strip()
            if stripped:
                system_text = stripped
                break

    msg_candidates: list[str] = []
    if "messages" in mapping:
        msg_candidates.append(mapping["messages"])
    msg_candidates.extend(["messages", "conversations"])

    raw_messages: Any = None
    for candidate in msg_candidates:
        if candidate in row and row[candidate] is not None:
            candidate_val = row[candidate]
            if isinstance(candidate_val, str) and candidate_val.strip().startswith("["):
                try:
                    candidate_val = json.loads(candidate_val)
                except json.JSONDecodeError:
                    candidate_val = None
            if isinstance(candidate_val, list) and candidate_val:
                raw_messages = candidate_val
                break

    if raw_messages is not None:
        messages = _normalize_message_sequence(raw_messages)
        if system_text and (not messages or messages[0].role != "system"):
            messages.insert(0, ChatMessage(role="system", content=system_text))
        if messages:
            return messages

    prompt_keys = (
        (mapping["prompt"],) if "prompt" in mapping else ()
    ) + _FALLBACK_PROMPT_KEYS
    used_prompt_key, prompt_val = _first_present(row, prompt_keys)

    response_keys = (
        (mapping["response"],) if "response" in mapping else ()
    ) + _FALLBACK_RESPONSE_KEYS
    _, response_val = _first_present(row, response_keys)

    thinking_keys = (
        (mapping["thinking"],) if "thinking" in mapping else ()
    ) + _FALLBACK_THINKING_KEYS
    _, thinking_val = _first_present(row, thinking_keys)

    if prompt_val is None or response_val is None:
        raise ValueError(
            f"Cannot normalize record into messages; available keys={sorted(row.keys())}"
        )

    prompt_text = str(prompt_val)
    if (
        used_prompt_key != "input"
        and "input" in row
        and isinstance(row["input"], str)
        and row["input"].strip()
    ):
        prompt_text = f"{prompt_text}\n\n{row['input'].strip()}"

    resp_content, resp_thinking = _extract_thinking_and_content(
        response_val, thinking_val
    )
    messages = []
    if system_text:
        messages.append(ChatMessage(role="system", content=system_text))
    messages.append(ChatMessage(role="user", content=prompt_text))
    messages.append(
        ChatMessage(role="assistant", content=resp_content, thinking=resp_thinking)
    )
    return messages


def _normalize_raw_record(
    row: dict[str, Any], source: DataSourceSpec, index: int
) -> CanonicalSample:
    """Normalize one raw dict (canonical or HF-shaped) into a CanonicalSample."""
    family = _detect_dataset_family(source)
    merged_mapping = {**_FAMILY_DEFAULT_MAPPINGS[family], **source.field_mapping}

    sample_id = str(
        row.get("sample_id")
        or row.get("id")
        or row.get("instance_id")
        or row.get("uuid")
        or f"{source.name}-{index}"
    ).strip()
    if not sample_id:
        sample_id = f"{source.name}-{index}"

    group_id: str | None = None
    for key in (source.group_key, *_FALLBACK_GROUP_KEYS):
        if key in row and row[key] is not None:
            candidate = str(row[key]).strip()
            if candidate:
                group_id = candidate
                break
    if group_id is None:
        group_id = f"{source.name}:{sample_id}"

    messages = _normalize_messages(row, merged_mapping)
    tools = _normalize_tools(row, merged_mapping)

    if "enable_thinking" in row and isinstance(row["enable_thinking"], bool):
        enable_thinking = row["enable_thinking"]
    else:
        enable_thinking = any(
            msg.role == "assistant" and bool(msg.thinking and msg.thinking.strip())
            for msg in messages
        )

    source_repo = str(row.get("source_repo") or source.repo_id).strip()
    source_revision = str(row.get("source_revision") or source.revision).strip()
    domain = row.get("domain") or source.domain

    return CanonicalSample(
        sample_id=sample_id,
        group_id=group_id,
        source_repo=source_repo,
        source_revision=source_revision,
        domain=domain,  # type: ignore[arg-type]
        enable_thinking=enable_thinking,
        tools=tools,
        messages=messages,
    )


def _supports_kwarg(fn: Any, kwarg: str) -> bool:
    """Return True if `fn` accepts `kwarg` explicitly or via `**kwargs`."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kwarg in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )


def _fetch_hf_rows(source: DataSourceSpec) -> list[dict[str, Any]]:
    """Lazily import `datasets` and fetch rows pinned to `source.revision`."""
    assert_source_verified_for_live_download(source)
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - optional train extra
        raise RuntimeError(
            "Hugging Face `datasets` package is required when fixture_dir is None; "
            "install the `train` extra or pass fixture_dir for offline execution."
        ) from exc

    load_kwargs: dict[str, Any] = {
        "split": source.split,
        "revision": source.revision,
    }
    if source.config_name is not None:
        load_kwargs["name"] = source.config_name

    if source.max_samples is not None and _supports_kwarg(load_dataset, "streaming"):
        try:
            dataset = load_dataset(source.repo_id, **load_kwargs, streaming=True)
        except TypeError as exc:
            if "streaming" not in str(exc):
                raise
            dataset = load_dataset(source.repo_id, **load_kwargs)
    else:
        dataset = load_dataset(source.repo_id, **load_kwargs)

    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(dataset):
        if source.max_samples is not None and idx >= source.max_samples:
            break
        rows.append(dict(row))
    return rows


def load_source_samples(
    source: DataSourceSpec, fixture_dir: Path | None = None
) -> list[CanonicalSample]:
    """Load and normalize samples from a local JSONL fixture or pinned HF dataset."""
    if fixture_dir is not None:
        fixture_path = Path(fixture_dir) / f"{source.name}.jsonl"
        if not fixture_path.exists():
            raise FileNotFoundError(f"Fixture file not found: {fixture_path}")
        samples: list[CanonicalSample] = []
        with fixture_path.open("r", encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                if not line.strip():
                    continue
                if source.max_samples is not None and len(samples) >= source.max_samples:
                    break
                raw_row = json.loads(line)
                if not isinstance(raw_row, dict):
                    raise ValueError(
                        f"Expected JSON object in {fixture_path} line {idx + 1}"
                    )
                samples.append(_normalize_raw_record(raw_row, source=source, index=idx))
        return samples

    if source.repo_id.startswith("local/"):
        smoke_samples = [
            s for s in generate_local_smoke_samples() if s.source_repo == source.repo_id
        ]
        if source.max_samples is not None:
            return smoke_samples[: source.max_samples]
        return smoke_samples

    assert_source_verified_for_live_download(source)
    hf_rows = _fetch_hf_rows(source)
    return [
        _normalize_raw_record(row, source=source, index=idx)
        for idx, row in enumerate(hf_rows)
    ]


def generate_local_smoke_samples() -> list[CanonicalSample]:
    """Generate a deterministic 20-sample local fixture covering all 4 domains.

    Matches `configs/data/smoke_local.yaml` sources, includes >= 75% thinking
    samples (16/20 = 80%) plus non-thinking samples (4/20 = 20%), multi-turn
    XML-ready ToolCalls under both thinking modes, and 20 distinct group_ids.
    """
    read_file_tool = {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range from a source file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "line_range": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["path"],
            },
        },
    }
    run_tests_tool = {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Execute pytest on a target test file.",
            "parameters": {
                "type": "object",
                "properties": {"target": {"type": "string"}},
                "required": ["target"],
            },
        },
    }

    samples: list[CanonicalSample] = []

    sec_cases = [
        (
            "CWE-120",
            "Audit `strcpy(dst, src)` in `parse_header` where `dst` is a 64-byte stack buffer.",
            "Unbounded strcpy risks stack buffer overflow when src exceeds 63 bytes; replace with bounded copy and explicit length check.",
            "Use `snprintf(dst, sizeof(dst), \"%s\", src)` and verify the input length does not exceed `sizeof(dst) - 1`.",
            True,
        ),
        (
            "CWE-89",
            "Review `SELECT * FROM users WHERE name = '${username}'` in the Flask route.",
            "Direct string interpolation enables SQL injection; switch to parameterized placeholders.",
            "Replace interpolation with parameterized query execution: `cursor.execute(\"SELECT * FROM users WHERE name = %s\", (username,))`.",
            True,
        ),
        (
            "CWE-22",
            "Inspect `open(os.path.join(UPLOAD_DIR, filename))` for an authenticated file download endpoint.",
            "os.path.join discards UPLOAD_DIR if filename starts with `/` or traverses via `..`; canonicalize and verify prefix containment.",
            "Resolve `target = (Path(UPLOAD_DIR) / filename).resolve()` and enforce `target.is_relative_to(Path(UPLOAD_DIR).resolve())`.",
            True,
        ),
        (
            "CWE-78",
            "Check `subprocess.run(f\"tar -tzf {archive_path}\", shell=True)` in the backup verifier.",
            "shell=True interprets metacharacters inside archive_path; pass an argument list with shell=False instead.",
            "Use `subprocess.run([\"tar\", \"-tzf\", archive_path], shell=False, check=True)` to prevent shell injection.",
            True,
        ),
        (
            "CWE-416",
            "Give a concise mitigation for use-after-free on `ctx->buf` in a C parser cleanup path.",
            None,
            "Set `ctx->buf = NULL` immediately after `free(ctx->buf)` and guard subsequent accesses against NULL.",
            False,
        ),
    ]
    for idx, (cwe, prompt, thought, answer, enable_thinking) in enumerate(sec_cases):
        samples.append(
            CanonicalSample(
                sample_id=f"smoke-sec-{idx}",
                group_id=f"smoke-group-sec-{idx}-{cwe.lower()}",
                source_repo="local/smoke-security-code",
                source_revision="aaaaaaa111111111111111111111111111111111",
                domain="security_code",
                enable_thinking=enable_thinking,
                messages=[
                    ChatMessage(
                        role="system",
                        content="You are an authorized security code auditor.",
                    ),
                    ChatMessage(role="user", content=prompt),
                    ChatMessage(role="assistant", content=answer, thinking=thought),
                ],
            )
        )

    coding_cases = [
        (
            "Implement binary search returning the leftmost insertion index in Python.",
            "Maintain half-open bounds [lo, hi) so mid biases left without infinite loops.",
            "```python\ndef lower_bound(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo\n```",
            True,
        ),
        (
            "Fix an off-by-one bug when slicing trailing chunks of size `chunk_size`.",
            "Using range(0, len(items), chunk_size) covers final partial slices without dropping remainder elements.",
            "Iterate with `for start in range(0, len(items), chunk_size): yield items[start : start + chunk_size]`.",
            True,
        ),
        (
            "Explain why `dict.setdefault(key, [])` mutates shared defaults only if the default object is reused.",
            "Each call evaluates arguments eagerly, so passing an existing list variable shares references across keys.",
            "`setdefault` evaluates the default expression before checking key membership; create a fresh list inline or use `collections.defaultdict(list)`.",
            True,
        ),
        (
            "Write a deterministic topological sort using Kahn's algorithm with a min-heap for tie-breaking.",
            "Initialize in-degrees, push zero-indegree nodes into heapq, and pop smallest id first for deterministic order.",
            "Use `heapq` over zero-indegree vertices, decrement neighbor in-degrees as each node is popped, and verify output length matches vertex count.",
            True,
        ),
        (
            "State the time complexity of building a binary heap from an unsorted array of n elements.",
            None,
            "Building a binary heap bottom-up via Floyd's heapify algorithm runs in O(n) time.",
            False,
        ),
    ]
    for idx, (prompt, thought, answer, enable_thinking) in enumerate(coding_cases):
        samples.append(
            CanonicalSample(
                sample_id=f"smoke-code-{idx}",
                group_id=f"smoke-group-code-{idx}",
                source_repo="local/smoke-coding",
                source_revision="bbbbbbb222222222222222222222222222222222",
                domain="coding",
                enable_thinking=enable_thinking,
                messages=[
                    ChatMessage(role="system", content="You are a concise software engineer."),
                    ChatMessage(role="user", content=prompt),
                    ChatMessage(role="assistant", content=answer, thinking=thought),
                ],
            )
        )

    agent_cases: list[tuple[str, str | None, str, dict[str, Any], str, str, str | None, str, bool]] = [
        (
            "Inspect lines 1-20 of src/parser.py to find why empty tokens fail.",
            "First read src/parser.py around lines 1-20 before proposing a fix.",
            "read_file",
            {"path": "src/parser.py", "line_range": [1, 20]},
            "def tokenize(s: str) -> list[str]:\n    return s.split(' ')\n",
            "split(' ') preserves empty strings on consecutive spaces; s.split() handles arbitrary whitespace.",
            "Line 2 uses `s.split(' ')`, which emits empty tokens on repeated spaces. Replace it with `s.split()`.",
            True,
            read_file_tool,
        ),
        (
            "Run pytest on tests/test_auth.py to verify the login regression.",
            "Execute tests/test_auth.py using run_tests.",
            "run_tests",
            {"target": "tests/test_auth.py"},
            "FAILED tests/test_auth.py::test_expired_token - AssertionError: expected 401, got 200",
            "The expired token check returns 200 instead of 401; check expiration timestamp comparison.",
            "`tests/test_auth.py::test_expired_token` failed because an expired token returned HTTP 200 instead of 401.",
            True,
            run_tests_tool,
        ),
        (
            "Check lines 40-65 of src/config.py for missing timeout defaults.",
            "Read lines 40-65 of src/config.py.",
            "read_file",
            {"path": "src/config.py", "line_range": [40, 65]},
            "TIMEOUT_SECONDS = None  # TODO: set default\n",
            "TIMEOUT_SECONDS is None, leaving network requests unbounded.",
            "`src/config.py` sets `TIMEOUT_SECONDS = None`; update it to a positive bounded float such as `30.0`.",
            True,
            read_file_tool,
        ),
        (
            "Read lines 10-30 of src/worker.py to verify retry backoff.",
            "Inspect src/worker.py lines 10-30.",
            "read_file",
            {"path": "src/worker.py", "line_range": [10, 30]},
            "for attempt in range(3):\n    delay = 2 ** attempt\n",
            "Exponential backoff 2 ** attempt waits 1s, 2s, 4s across 3 attempts.",
            "`src/worker.py` retries 3 times with exponential backoff `2 ** attempt` seconds.",
            True,
            read_file_tool,
        ),
        (
            "Run pytest on tests/test_health.py and report the result.",
            None,
            "run_tests",
            {"target": "tests/test_health.py"},
            "1 passed in 0.04s",
            None,
            "`tests/test_health.py` passed (1 passed in 0.04s).",
            False,
            run_tests_tool,
        ),
    ]
    for idx, (
        prompt,
        thought_1,
        tool_name,
        tool_args,
        tool_output,
        thought_2,
        final_answer,
        enable_thinking,
        tool_schema,
    ) in enumerate(agent_cases):
        call_id = f"smoke_call_{idx}"
        samples.append(
            CanonicalSample(
                sample_id=f"smoke-agent-{idx}",
                group_id=f"smoke-group-agent-{idx}",
                source_repo="local/smoke-agent-tool",
                source_revision="ccccccc333333333333333333333333333333333",
                domain="agent_tool",
                enable_thinking=enable_thinking,
                tools=[tool_schema],
                messages=[
                    ChatMessage(
                        role="system",
                        content="You are an engineering assistant with repository tools.",
                    ),
                    ChatMessage(role="user", content=prompt),
                    ChatMessage(
                        role="assistant",
                        content="",
                        thinking=thought_1,
                        tool_calls=[
                            ToolCall(id=call_id, name=tool_name, arguments=tool_args)
                        ],
                    ),
                    ChatMessage(
                        role="tool",
                        tool_call_id=call_id,
                        name=tool_name,
                        content=tool_output,
                    ),
                    ChatMessage(
                        role="assistant",
                        content=final_answer,
                        thinking=thought_2,
                    ),
                ],
            )
        )

    reasoning_cases = [
        (
            "A lock requires 3 distinct digits from {1, 2, 3, 4} in strictly increasing order. How many codes exist?",
            "Choosing any 3 distinct elements from 4 yields exactly one strictly increasing sequence, so count is C(4, 3) = 4.",
            "There are C(4, 3) = 4 valid codes: 123, 124, 134, and 234.",
            True,
        ),
        (
            "Prove that the sum of two odd integers is always even.",
            "Let a = 2m + 1 and b = 2n + 1. Then a + b = 2(m + n + 1), which is divisible by 2.",
            "Write the odd integers as 2m + 1 and 2n + 1; their sum is 2(m + n + 1), which is even.",
            True,
        ),
        (
            "If all A are B and no B are C, can any A be C?",
            "Assume x is in A; then x is in B. Since B and C are disjoint, x cannot be in C.",
            "No. Since every A belongs to B and no B belongs to C, no A can belong to C.",
            True,
        ),
        (
            "Find the remainder when 7^4 is divided by 10.",
            "7^2 = 49 ≡ -1 (mod 10), so 7^4 = (7^2)^2 ≡ (-1)^2 = 1 (mod 10).",
            "The remainder is 1.",
            True,
        ),
        (
            "What is the greatest common divisor of 84 and 30?",
            None,
            "By Euclid's algorithm, gcd(84, 30) = gcd(30, 24) = gcd(24, 6) = 6.",
            False,
        ),
    ]
    for idx, (prompt, thought, answer, enable_thinking) in enumerate(reasoning_cases):
        samples.append(
            CanonicalSample(
                sample_id=f"smoke-reason-{idx}",
                group_id=f"smoke-group-reason-{idx}",
                source_repo="local/smoke-reasoning-anchor",
                source_revision="ddddddd444444444444444444444444444444444",
                domain="reasoning_anchor",
                enable_thinking=enable_thinking,
                messages=[
                    ChatMessage(role="system", content="Solve mathematical problems carefully."),
                    ChatMessage(role="user", content=prompt),
                    ChatMessage(role="assistant", content=answer, thinking=thought),
                ],
            )
        )

    return samples
