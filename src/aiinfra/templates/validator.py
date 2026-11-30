"""Six-check template and loss-mask validator for Qwen3.8 SFT samples."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel

from aiinfra.data_pipeline.schema import CanonicalSample, ToolCall
from aiinfra.templates.qwen38 import (
    ParsedToolCall,
    TokenizedExample,
    canonical_to_qwen38_messages,
    extract_text_tokenizer,
    format_qwen38_tool_call,
    parse_qwen38_tool_calls,
    render_qwen38_text,
    tokenize_sample_with_labels,
)

_EMPTY_THINK_STUB_RE = re.compile(r"<think>\s*</think>")


class TemplateValidationResult(BaseModel):
    """Structured validation outcome for a single CanonicalSample."""

    sample_id: str
    valid: bool
    errors: list[str]
    supervised_token_count: int
    total_token_count: int
    parsed_tool_calls_count: int


def _safe_decode(tokenizer: Any, token_ids: list[int]) -> str:
    if not token_ids:
        return ""
    decode_fn = getattr(tokenizer, "decode", None)
    if not callable(decode_fn):
        return ""
    try:
        return str(decode_fn(token_ids, skip_special_tokens=False))
    except TypeError:
        return str(decode_fn(token_ids))


def _split_label_runs(
    input_ids: list[int], labels: list[int]
) -> tuple[list[list[int]], list[list[int]]]:
    """Partition token IDs into contiguous masked (label == -100) and supervised runs."""
    masked_runs: list[list[int]] = []
    supervised_runs: list[list[int]] = []
    current_masked: list[int] = []
    current_supervised: list[int] = []

    for tid, lbl in zip(input_ids, labels):
        if lbl == -100:
            if current_supervised:
                supervised_runs.append(current_supervised)
                current_supervised = []
            current_masked.append(tid)
        else:
            if current_masked:
                masked_runs.append(current_masked)
                current_masked = []
            current_supervised.append(tid)

    if current_masked:
        masked_runs.append(current_masked)
    if current_supervised:
        supervised_runs.append(current_supervised)

    return masked_runs, supervised_runs


def _check_tool_calls_serializable(sample: CanonicalSample) -> list[str]:
    """Check 1: All tool_calls live on assistant turns and serialize cleanly to Qwen3.8 XML."""
    errors: list[str] = []
    for idx, msg in enumerate(sample.messages):
        if msg.tool_calls and msg.role != "assistant":
            errors.append(
                f"Message at index {idx} has role={msg.role!r} with non-empty tool_calls"
            )
            continue
        for tc in msg.tool_calls:
            if not isinstance(tc.name, str) or not tc.name.strip():
                errors.append(f"Assistant message at index {idx} has empty ToolCall.name")
                continue
            if not isinstance(tc.arguments, dict):
                errors.append(
                    f"ToolCall {tc.name!r} at index {idx} has non-dict arguments"
                )
                continue
            try:
                format_qwen38_tool_call(tc)
            except (ValueError, TypeError) as exc:
                errors.append(
                    f"ToolCall {tc.name!r} at index {idx} failed Qwen3.8 XML serialization: {exc}"
                )
    return errors


def _check_tool_message_pairing(sample: CanonicalSample) -> list[str]:
    """Check 2: Every tool message pairs with a preceding assistant turn containing tool_calls."""
    errors: list[str] = []
    active_calls: list[ToolCall] = []
    matched_ids: set[str] = set()
    unkeyed_count = 0

    for idx, msg in enumerate(sample.messages):
        if msg.role == "assistant":
            active_calls = list(msg.tool_calls)
            matched_ids = set()
            unkeyed_count = 0
        elif msg.role == "tool":
            if not active_calls:
                errors.append(
                    f"Orphan tool message at index {idx}: no preceding assistant message with tool_calls"
                )
                continue

            if msg.tool_call_id is not None:
                matching = [tc for tc in active_calls if tc.id == msg.tool_call_id]
                if not matching:
                    errors.append(
                        f"Tool message at index {idx} has tool_call_id={msg.tool_call_id!r} "
                        f"not present in preceding assistant tool_calls "
                        f"{[tc.id for tc in active_calls]}"
                    )
                elif msg.tool_call_id in matched_ids:
                    errors.append(
                        f"Duplicate tool response at index {idx} for tool_call_id={msg.tool_call_id!r}"
                    )
                else:
                    matched_ids.add(msg.tool_call_id)
                    if msg.name is not None and matching[0].name != msg.name:
                        errors.append(
                            f"Tool message at index {idx} name={msg.name!r} mismatches "
                            f"ToolCall name={matching[0].name!r}"
                        )
            else:
                unkeyed_count += 1
                if len(matched_ids) + unkeyed_count > len(active_calls):
                    errors.append(
                        f"Tool message at index {idx} exceeds preceding assistant tool_calls count"
                    )
                elif msg.name is not None and msg.name not in {tc.name for tc in active_calls}:
                    errors.append(
                        f"Tool message at index {idx} name={msg.name!r} does not match "
                        f"preceding assistant tool_calls"
                    )
        else:
            active_calls = []
            matched_ids = set()
            unkeyed_count = 0

    return errors


def _check_loss_masks(
    sample: CanonicalSample,
    tokenized: TokenizedExample,
    tokenizer: Any,
    assistant_spans: list[tuple[int, int]],
    rendered_text: str,
) -> list[str]:
    """Check 5: system/user/tool tokens are masked -100; assistant/<think>/<tool_call> are supervised."""
    errors: list[str] = []
    if not (
        len(tokenized.input_ids) == len(tokenized.attention_mask) == len(tokenized.labels)
    ):
        errors.append(
            "Tokenized lengths mismatch: "
            f"input_ids={len(tokenized.input_ids)}, "
            f"attention_mask={len(tokenized.attention_mask)}, "
            f"labels={len(tokenized.labels)}"
        )
        return errors

    for pos, (tid, lbl) in enumerate(zip(tokenized.input_ids, tokenized.labels)):
        if lbl != -100 and lbl != tid:
            errors.append(
                f"Supervised label at token position {pos} ({lbl}) does not match input_id ({tid})"
            )
            break

    masked_runs, supervised_runs = _split_label_runs(
        tokenized.input_ids, tokenized.labels
    )
    decoded_masked_runs = [_safe_decode(tokenizer, run) for run in masked_runs]
    decoded_supervised_runs = [_safe_decode(tokenizer, run) for run in supervised_runs]

    all_masked_text = "".join(decoded_masked_runs)
    all_supervised_text = "".join(decoded_supervised_runs)

    for forbidden_marker in (
        "<|im_start|>system",
        "<|im_start|>user",
        "<|im_start|>assistant",
        "<tool_response>",
        "</tool_response>",
    ):
        if forbidden_marker in all_supervised_text:
            errors.append(
                f"Loss mask leak: non-supervised marker {forbidden_marker!r} found in non--100 labels"
            )

    if tokenized.truncated:
        return errors

    for idx, msg in enumerate(sample.messages):
        if msg.role in ("system", "user", "tool") and msg.content:
            expected_fragment = msg.content.strip()
            if expected_fragment and expected_fragment not in all_masked_text:
                errors.append(
                    f"Loss mask error: {msg.role} message at index {idx} missing from -100 masked tokens"
                )

    assistant_msgs = [msg for msg in sample.messages if msg.role == "assistant"]
    if len(decoded_supervised_runs) != len(assistant_msgs):
        errors.append(
            f"Loss mask boundary mismatch: expected {len(assistant_msgs)} supervised assistant turns, "
            f"got {len(decoded_supervised_runs)} contiguous supervised spans"
        )
        return errors

    expected_span_texts = [rendered_text[s:e] for s, e in assistant_spans]
    for turn_idx, (msg, sup_text, expected_span) in enumerate(
        zip(assistant_msgs, decoded_supervised_runs, expected_span_texts)
    ):
        if sup_text.rstrip("\n") != expected_span.rstrip("\n"):
            errors.append(
                f"Supervised token span mismatch on assistant turn {turn_idx}: "
                f"decoded labels do not match expected Qwen3.8 assistant generation span"
            )
        if sample.enable_thinking and msg.thinking is not None and msg.thinking.strip():
            if "<think>" not in sup_text or "</think>" not in sup_text:
                errors.append(
                    f"Assistant turn {turn_idx} missing <think>...</think> in supervised labels"
                )
        if not sample.enable_thinking and ("<think>" in sup_text or "</think>" in sup_text):
            stripped_sup = _EMPTY_THINK_STUB_RE.sub("", sup_text)
            stripped_expected = _EMPTY_THINK_STUB_RE.sub("", expected_span)
            expected_allows_empty_stub = (
                "<think>" in expected_span
                and "<think>" not in stripped_expected
                and "</think>" not in stripped_expected
            )
            if (
                not expected_allows_empty_stub
                or "<think>" in stripped_sup
                or "</think>" in stripped_sup
            ):
                errors.append(
                    f"Assistant turn {turn_idx} injected unexpected <think> tags when enable_thinking=False"
                )
        if msg.tool_calls and ("<tool_call>" not in sup_text or "</tool_call>" not in sup_text):
            errors.append(
                f"Assistant turn {turn_idx} missing <tool_call>...</tool_call> in supervised labels"
            )
        if "<|im_end|>" not in sup_text:
            errors.append(
                f"Assistant turn {turn_idx} missing <|im_end|> EOS token in supervised labels"
            )

    return errors


def _tool_arg_value_equivalent(expected: Any, parsed: Any) -> bool:
    """Compare expected vs XML-parsed argument values, accepting Qwen3.8 scalar string coercion."""
    if isinstance(expected, bool) or isinstance(parsed, bool):
        if isinstance(expected, bool) and isinstance(parsed, bool):
            return parsed is expected
        if isinstance(expected, str) and isinstance(parsed, bool):
            return expected.strip() == json.dumps(parsed)
        return False

    if parsed == expected:
        return True

    if isinstance(expected, str) and isinstance(parsed, (int, float)):
        return expected.strip() == json.dumps(parsed)

    return False


def _tool_args_equivalent(expected: dict[str, Any], parsed: dict[str, Any]) -> bool:
    """Compare expected vs XML-parsed tool argument dictionaries key-by-key."""
    if expected.keys() != parsed.keys():
        return False
    return all(
        _tool_arg_value_equivalent(expected[key], parsed[key]) for key in expected
    )


def _check_xml_roundtrip(
    sample: CanonicalSample,
    rendered_text: str,
    assistant_spans: list[tuple[int, int]],
) -> tuple[list[str], int]:
    """Check 6: Rendered <tool_call> XML round-trips through parse_qwen38_tool_calls."""
    expected_calls = [
        tc
        for msg in sample.messages
        if msg.role == "assistant"
        for tc in msg.tool_calls
    ]
    parsed_calls: list[ParsedToolCall] = []
    errors: list[str] = []

    for start, end in assistant_spans:
        span_text = rendered_text[start:end]
        try:
            parsed_calls.extend(parse_qwen38_tool_calls(span_text))
        except ValueError as exc:
            errors.append(f"Rendered assistant span failed XML tool-call parsing: {exc}")

    if not errors:
        if len(parsed_calls) != len(expected_calls):
            errors.append(
                f"Tool call count mismatch on XML round-trip: expected {len(expected_calls)}, "
                f"parsed {len(parsed_calls)}"
            )
        else:
            for idx, (expected, parsed) in enumerate(zip(expected_calls, parsed_calls)):
                if parsed.name != expected.name or not _tool_args_equivalent(
                    expected.arguments, parsed.arguments
                ):
                    errors.append(
                        f"Tool call {idx} round-trip mismatch: expected "
                        f"({expected.name!r}, {expected.arguments!r}), got "
                        f"({parsed.name!r}, {parsed.arguments!r})"
                    )

    return errors, len(parsed_calls)


def _has_explicit_hf_chat_template(tokenizer: Any) -> bool:
    chat_template = getattr(tokenizer, "chat_template", None)
    return isinstance(chat_template, (str, Mapping)) and bool(chat_template)


def _extract_chatml_assistant_char_spans(rendered_text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    pos = 0
    start_marker = "<|im_start|>"
    end_marker = "<|im_end|>"
    while pos < len(rendered_text):
        start_idx = rendered_text.find(start_marker, pos)
        if start_idx == -1:
            break
        role_start = start_idx + len(start_marker)
        nl_idx = rendered_text.find("\n", role_start)
        if nl_idx == -1:
            break
        role = rendered_text[role_start:nl_idx]
        body_start = nl_idx + 1
        end_idx = rendered_text.find(end_marker, body_start)
        if end_idx == -1:
            break
        span_end = end_idx + len(end_marker)
        if span_end < len(rendered_text) and rendered_text[span_end] == "\n":
            span_end += 1
        if role == "assistant":
            spans.append((body_start, span_end))
        pos = span_end
    return spans


def validate_sample_template(
    sample: CanonicalSample, processor_or_tokenizer: Any, max_seq_length: int
) -> TemplateValidationResult:
    """Enforce all 6 Qwen3.8 template, pairing, truncation, mask, and XML round-trip checks."""
    if max_seq_length <= 0:
        raise ValueError(f"max_seq_length must be > 0, got {max_seq_length}")

    errors: list[str] = []
    errors.extend(_check_tool_calls_serializable(sample))
    errors.extend(_check_tool_message_pairing(sample))

    try:
        tokenizer = extract_text_tokenizer(processor_or_tokenizer)
    except (ValueError, TypeError) as exc:
        errors.append(f"Failed unwrapping tokenizer for sample {sample.sample_id!r}: {exc}")
        return TemplateValidationResult(
            sample_id=sample.sample_id,
            valid=False,
            errors=errors,
            supervised_token_count=0,
            total_token_count=0,
            parsed_tool_calls_count=0,
        )

    use_tokenizer_template = (
        _has_explicit_hf_chat_template(tokenizer)
        and callable(getattr(tokenizer, "apply_chat_template", None))
    )
    try:
        if use_tokenizer_template:
            qwen_messages = canonical_to_qwen38_messages(sample)
            rendered_text = tokenizer.apply_chat_template(
                qwen_messages,
                tools=sample.tools or None,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=sample.enable_thinking,
            )
            if not isinstance(rendered_text, str):
                raise TypeError(
                    f"apply_chat_template(tokenize=False) must return str, got {type(rendered_text).__name__}"
                )
            assistant_spans = _extract_chatml_assistant_char_spans(rendered_text)
        else:
            rendered_text, assistant_spans = render_qwen38_text(sample)
    except Exception as exc:
        errors.append(f"Failed rendering sample {sample.sample_id!r} to Qwen3.8 text: {exc}")
        return TemplateValidationResult(
            sample_id=sample.sample_id,
            valid=False,
            errors=errors,
            supervised_token_count=0,
            total_token_count=0,
            parsed_tool_calls_count=0,
        )

    roundtrip_errors, parsed_tool_calls_count = _check_xml_roundtrip(
        sample, rendered_text, assistant_spans
    )
    errors.extend(roundtrip_errors)

    try:
        tokenized = tokenize_sample_with_labels(sample, tokenizer, max_seq_length)
    except (ValueError, TypeError) as exc:
        errors.append(f"Failed tokenizing sample {sample.sample_id!r}: {exc}")
        return TemplateValidationResult(
            sample_id=sample.sample_id,
            valid=False,
            errors=errors,
            supervised_token_count=0,
            total_token_count=0,
            parsed_tool_calls_count=parsed_tool_calls_count,
        )

    if tokenized.truncated:
        errors.append(
            f"Sample {sample.sample_id!r} exceeds max_seq_length={max_seq_length} and was truncated"
        )

    if tokenized.supervised_token_count <= 0 or all(
        lbl == -100 for lbl in tokenized.labels
    ):
        errors.append(
            f"Sample {sample.sample_id!r} has supervised_token_count=0 (all labels are -100)"
        )
    else:
        errors.extend(
            _check_loss_masks(
                sample=sample,
                tokenized=tokenized,
                tokenizer=tokenizer,
                assistant_spans=assistant_spans,
                rendered_text=rendered_text,
            )
        )

    return TemplateValidationResult(
        sample_id=sample.sample_id,
        valid=(len(errors) == 0),
        errors=errors,
        supervised_token_count=tokenized.supervised_token_count,
        total_token_count=tokenized.total_token_count,
        parsed_tool_calls_count=parsed_tool_calls_count,
    )
