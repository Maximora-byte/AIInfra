"""Qwen3.8 official XML tool-calling template mapping, renderer, and offline tokenizer."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from aiinfra.data_pipeline.schema import CanonicalSample, ToolCall

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_NON_ASSISTANT_CHATML_RE = re.compile(
    r"<\|im_start\|>(?:system|user)\n.*?<\|im_end\|>\n?",
    re.DOTALL,
)

_CONTROL_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
)

_XML_STRUCTURAL_TOKENS: tuple[str, ...] = (
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<function=",
    "</function>",
    "<parameter=",
    "</parameter>",
    "<tools>",
    "</tools>",
)

_SPECIAL_TOKENS: tuple[str, ...] = _CONTROL_SPECIAL_TOKENS + _XML_STRUCTURAL_TOKENS

# Static ASCII pieces (must NEVER contain '\n', '<', or '>' so span boundaries stay exact).
_STATIC_PIECES: tuple[str, ...] = (
    "You have access to the following functions:",
    "If you choose to call a function ONLY reply in the following format with NO suffix:",
    "- Function calls MUST follow the specified format:",
    "- Required parameters MUST be specified",
    "\"type\": \"function\"",
    "\"description\": ",
    "\"parameters\": ",
    "\"properties\": ",
    "\"required\": ",
    "\"string\"",
    "\"object\"",
    "\"array\"",
    "\"integer\"",
    "# Tools",
    "Reminder:",
    "assistant",
    "system",
    "user",
    "    ",
    "   ",
    "  ",
    " the",
    " and",
    " for",
    " with",
    " that",
    " this",
    " from",
    " not",
    " in",
    " to",
    " of",
    " is",
    " are",
    " on",
    " as",
    " by",
    " or",
    "def ",
    "return ",
)

_CONTROL_TOKENS_END = 256 + len(_CONTROL_SPECIAL_TOKENS)
_PIECE_TOKENS_START = 256 + len(_SPECIAL_TOKENS)


def _build_token_tables() -> tuple[dict[str, int], dict[int, str], re.Pattern[str]]:
    token_to_id: dict[str, int] = {}
    id_to_token: dict[int, str] = {}

    for idx, tok in enumerate(_SPECIAL_TOKENS):
        tid = 256 + idx
        token_to_id[tok] = tid
        id_to_token[tid] = tok

    for idx, piece in enumerate(_STATIC_PIECES):
        tid = _PIECE_TOKENS_START + idx
        token_to_id[piece] = tid
        id_to_token[tid] = piece

    ordered_tokens = sorted(token_to_id.keys(), key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(tok) for tok in ordered_tokens))
    return token_to_id, id_to_token, pattern


_TOKEN_TO_ID, _ID_TO_TOKEN, _LEXER_RE = _build_token_tables()


class ParsedToolCall(BaseModel):
    """Structured tool call parsed from Qwen3.8 official XML wire output."""

    name: str
    arguments: dict[str, Any]
    raw_xml: str


class TokenizedExample(BaseModel):
    """Pre-tokenized training example handed verbatim to PreTokenizedSFTCollator."""

    sample_id: str
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    supervised_token_count: int
    total_token_count: int
    truncated: bool


def extract_text_tokenizer(processor_or_tokenizer: Any) -> Any:
    """Unwrap `.tokenizer` from multimodal AutoProcessor-like objects."""
    if processor_or_tokenizer is None:
        raise ValueError("processor_or_tokenizer must not be None")

    current = processor_or_tokenizer
    for _ in range(4):
        if not _has_explicit_tokenizer_attr(current):
            break
        inner = getattr(current, "tokenizer", None)
        if inner is None or inner is current:
            break
        current = inner
    return current


def _has_explicit_tokenizer_attr(obj: Any) -> bool:
    """Detect genuine `.tokenizer` attributes without triggering auto-Mock attributes."""
    obj_dict = getattr(obj, "__dict__", None)
    if isinstance(obj_dict, dict) and "tokenizer" in obj_dict:
        return True
    for cls in type(obj).__mro__:
        if cls.__module__.startswith("unittest.mock"):
            continue
        if "tokenizer" in cls.__dict__:
            return True
    spec_class = getattr(obj, "_spec_class", None)
    if spec_class is not None and hasattr(spec_class, "tokenizer"):
        return True
    return False


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"Non-JSON constant {constant!r}")


def _serialize_parameter_value(value: Any) -> str:
    """Serialize a tool argument value matching Qwen3.8 official XML wire rules."""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"Non-finite float is not JSON-serializable: {value!r}")
        return json.dumps(value, allow_nan=False)
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    raise ValueError(
        f"Unsupported tool argument type {type(value).__name__!r} for XML serialization"
    )


def _decode_parameter_value(raw_value: str) -> Any:
    """Decode JSON container/number/bool/null parameter values while keeping strings verbatim."""
    candidate = raw_value.strip()
    if not candidate:
        return raw_value
    if raw_value != candidate and not candidate.startswith(("{", "[")):
        return raw_value
    if candidate.startswith('"'):
        return raw_value
    try:
        return json.loads(candidate, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError):
        return raw_value


def _strip_single_edge_newlines(raw_value: str) -> str:
    """Strip the single newline inserted immediately after <parameter=...> and before </parameter>."""
    if raw_value.startswith("\r\n"):
        raw_value = raw_value[2:]
    elif raw_value.startswith("\n"):
        raw_value = raw_value[1:]

    if raw_value.endswith("\r\n"):
        raw_value = raw_value[:-2]
    elif raw_value.endswith("\n"):
        raw_value = raw_value[:-1]
    return raw_value


def format_qwen38_tool_call(call: ToolCall) -> str:
    """Format a canonical ToolCall into Qwen3.8 official XML wire format."""
    if not isinstance(call.name, str) or not call.name.strip():
        raise ValueError("ToolCall.name must be a non-empty string")
    if any(ch.isspace() or ch in "<>" for ch in call.name):
        raise ValueError(f"Invalid characters in ToolCall.name: {call.name!r}")
    if not isinstance(call.arguments, dict):
        raise ValueError("ToolCall.arguments must be a dict")

    lines: list[str] = ["<tool_call>", f"<function={call.name}>"]
    for key, value in call.arguments.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"Tool parameter name must be a non-empty string, got {key!r}")
        if any(ch.isspace() or ch in "<>" for ch in key):
            raise ValueError(f"Invalid characters in tool parameter name: {key!r}")
        serialized = _serialize_parameter_value(value)
        lines.append(f"<parameter={key}>")
        lines.append(serialized)
        lines.append("</parameter>")
    lines.append("</function>")
    lines.append("</tool_call>")
    return "\n".join(lines)


def _parse_single_tool_call_body(inner: str, raw_xml: str) -> ParsedToolCall:
    stripped = inner.strip()
    if not stripped.startswith("<function="):
        raise ValueError(f"Malformed <tool_call>: expected <function=NAME>, got {stripped!r}")

    gt_idx = stripped.find(">", len("<function="))
    if gt_idx == -1:
        raise ValueError("Malformed <tool_call>: unclosed <function=...> opening tag")

    fn_name = stripped[len("<function=") : gt_idx].strip()
    if not fn_name or any(ch.isspace() or ch in "<>" for ch in fn_name):
        raise ValueError(f"Malformed <tool_call>: invalid function name {fn_name!r}")

    if not stripped.endswith("</function>"):
        raise ValueError(f"Malformed <tool_call>: missing </function> for {fn_name!r}")

    fn_close_idx = len(stripped) - len("</function>")
    fn_body = stripped[gt_idx + 1 : fn_close_idx]

    arguments: dict[str, Any] = {}
    pos = 0
    while pos < len(fn_body):
        p_open = fn_body.find("<parameter=", pos)
        p_stray = fn_body.find("</parameter>", pos)
        if p_stray != -1 and (p_open == -1 or p_stray < p_open):
            raise ValueError(f"Malformed <tool_call>: stray </parameter> in {fn_name!r}")

        if p_open == -1:
            trailing = fn_body[pos:].strip()
            if trailing:
                raise ValueError(
                    f"Malformed <tool_call>: unexpected content inside <function={fn_name}>: {trailing!r}"
                )
            break

        leading = fn_body[pos:p_open].strip()
        if leading:
            raise ValueError(
                f"Malformed <tool_call>: unexpected content before <parameter=> in {fn_name!r}: {leading!r}"
            )

        p_gt = fn_body.find(">", p_open + len("<parameter="))
        if p_gt == -1:
            raise ValueError(f"Malformed <tool_call>: unclosed <parameter=...> tag in {fn_name!r}")

        param_name = fn_body[p_open + len("<parameter=") : p_gt].strip()
        if not param_name or any(ch.isspace() or ch in "<>" for ch in param_name):
            raise ValueError(
                f"Malformed <tool_call>: invalid parameter name {param_name!r} in {fn_name!r}"
            )
        if param_name in arguments:
            raise ValueError(
                f"Malformed <tool_call>: duplicate parameter {param_name!r} in {fn_name!r}"
            )

        p_close = fn_body.find("</parameter>", p_gt + 1)
        if p_close == -1:
            raise ValueError(
                f"Malformed <tool_call>: missing </parameter> for {param_name!r} in {fn_name!r}"
            )

        raw_slice = fn_body[p_gt + 1 : p_close]
        if "<parameter=" in raw_slice:
            raise ValueError(
                f"Malformed <tool_call>: nested or unclosed <parameter=> before </parameter> for {param_name!r}"
            )

        val_text = _strip_single_edge_newlines(raw_slice)
        arguments[param_name] = _decode_parameter_value(val_text)
        pos = p_close + len("</parameter>")

    return ParsedToolCall(name=fn_name, arguments=arguments, raw_xml=raw_xml)


def parse_qwen38_tool_calls(text: str) -> list[ParsedToolCall]:
    """Parse all Qwen3.8 XML <tool_call> blocks outside system/user turns and <think> blocks."""
    without_non_assistant = _NON_ASSISTANT_CHATML_RE.sub("", text)
    cleaned = _THINK_BLOCK_RE.sub("", without_non_assistant)
    parsed: list[ParsedToolCall] = []
    pos = 0

    while pos < len(cleaned):
        open_idx = cleaned.find("<tool_call>", pos)
        close_idx = cleaned.find("</tool_call>", pos)
        if close_idx != -1 and (open_idx == -1 or close_idx < open_idx):
            raise ValueError("Malformed <tool_call>: stray </tool_call> without <tool_call>")
        if open_idx == -1:
            break

        content_start = open_idx + len("<tool_call>")
        end_idx = cleaned.find("</tool_call>", content_start)
        if end_idx == -1:
            raise ValueError("Malformed <tool_call>: unclosed <tool_call> block")

        nested_idx = cleaned.find("<tool_call>", content_start, end_idx)
        if nested_idx != -1:
            raise ValueError("Malformed <tool_call>: nested <tool_call> is not allowed")

        raw_xml = cleaned[open_idx : end_idx + len("</tool_call>")]
        inner = cleaned[content_start:end_idx]
        parsed.append(_parse_single_tool_call_body(inner, raw_xml))
        pos = end_idx + len("</tool_call>")

    return parsed


def canonical_to_qwen38_messages(sample: CanonicalSample) -> list[dict[str, Any]]:
    """Map CanonicalSample messages to Qwen3.8 template dict format (`thinking` -> `reasoning_content`)."""
    mapped: list[dict[str, Any]] = []
    for msg in sample.messages:
        if msg.role == "assistant":
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": msg.content,
            }
            if sample.enable_thinking and msg.thinking is not None and msg.thinking.strip():
                entry["reasoning_content"] = msg.thinking
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": dict(tc.arguments),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            mapped.append(entry)
        elif msg.role == "tool":
            entry = {
                "role": "tool",
                "content": msg.content,
            }
            if msg.tool_call_id is not None:
                entry["tool_call_id"] = msg.tool_call_id
            if msg.name is not None:
                entry["name"] = msg.name
            mapped.append(entry)
        else:
            mapped.append({"role": msg.role, "content": msg.content})
    return mapped


def _format_tools_declaration(tools: Sequence[Mapping[str, Any]]) -> str:
    tools_lines = "\n".join(json.dumps(dict(tool), ensure_ascii=False) for tool in tools)
    return (
        "# Tools\n\n"
        "You have access to the following functions:\n\n"
        "<tools>\n"
        f"{tools_lines}\n"
        "</tools>\n\n"
        "If you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n"
        "<function=example_name>\n"
        "<parameter=example_param_1>\n"
        "value_1\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n\n"
        "Reminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language before the function call, but NOT after\n"
        "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls"
    )


def _coerce_tool_call(raw_call: Mapping[str, Any], index: int) -> ToolCall:
    fn_block = raw_call.get("function")
    if isinstance(fn_block, Mapping):
        name = str(fn_block.get("name", ""))
        raw_args = fn_block.get("arguments", {})
    else:
        name = str(raw_call.get("name", ""))
        raw_args = raw_call.get("arguments", {})

    if isinstance(raw_args, str):
        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
        if not isinstance(parsed_args, dict):
            raise ValueError("Serialized tool_call arguments must decode to a JSON object")
        arguments = parsed_args
    elif isinstance(raw_args, Mapping):
        arguments = dict(raw_args)
    else:
        raise ValueError(f"Tool arguments must be a mapping, got {type(raw_args).__name__}")

    call_id = str(raw_call.get("id") or f"call_{index}")
    return ToolCall(id=call_id, name=name, arguments=arguments)


def _render_qwen38_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    enable_thinking: bool = True,
    add_generation_prompt: bool = False,
) -> tuple[str, list[tuple[int, int]]]:
    """Deterministic Qwen3.8 ChatML + XML renderer returning text and supervised assistant spans."""
    parts: list[str] = []
    char_len = 0
    assistant_spans: list[tuple[int, int]] = []

    def append_text(chunk: str) -> None:
        nonlocal char_len
        if chunk:
            parts.append(chunk)
            char_len += len(chunk)

    start_idx = 0
    has_tools = bool(tools)
    if messages and messages[0].get("role") == "system":
        sys_content = str(messages[0].get("content", ""))
        if has_tools:
            tools_block = _format_tools_declaration(tools or ())
            header_body = f"{sys_content}\n\n{tools_block}" if sys_content else tools_block
        else:
            header_body = sys_content
        append_text(f"<|im_start|>system\n{header_body}<|im_end|>\n")
        start_idx = 1
    elif has_tools:
        tools_block = _format_tools_declaration(tools or ())
        append_text(f"<|im_start|>system\n{tools_block}<|im_end|>\n")

    for idx in range(start_idx, len(messages)):
        msg = messages[idx]
        role = str(msg.get("role", ""))
        content = "" if msg.get("content") is None else str(msg.get("content"))

        if role in ("system", "user"):
            append_text(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        elif role == "tool":
            prev_role = str(messages[idx - 1].get("role", "")) if idx > 0 else ""
            next_role = str(messages[idx + 1].get("role", "")) if idx + 1 < len(messages) else ""
            if idx == start_idx or prev_role != "tool":
                append_text("<|im_start|>user")
            append_text(f"\n<tool_response>\n{content}\n</tool_response>")
            if idx + 1 == len(messages) or next_role != "tool":
                append_text("<|im_end|>\n")
        elif role == "assistant":
            append_text("<|im_start|>assistant\n")
            span_start = char_len

            raw_reasoning = msg.get("reasoning_content")
            if raw_reasoning is None:
                raw_reasoning = msg.get("thinking")
            reasoning_text = (
                str(raw_reasoning).strip("\n")
                if raw_reasoning is not None and str(raw_reasoning).strip()
                else ""
            )

            raw_calls = msg.get("tool_calls") or []
            if enable_thinking and reasoning_text:
                if content or raw_calls:
                    append_text(f"<think>\n{reasoning_text}\n</think>\n\n")
                else:
                    append_text(f"<think>\n{reasoning_text}\n</think>")

            if content:
                append_text(content)

            if raw_calls:
                for tc_idx, raw_tc in enumerate(raw_calls):
                    if (tc_idx == 0 and content) or tc_idx > 0:
                        append_text("\n")
                    tc = (
                        raw_tc
                        if isinstance(raw_tc, ToolCall)
                        else _coerce_tool_call(raw_tc, tc_idx)
                    )
                    append_text(format_qwen38_tool_call(tc))

            append_text("<|im_end|>\n")
            span_end = char_len
            assistant_spans.append((span_start, span_end))
        else:
            raise ValueError(f"Unsupported chat message role for Qwen3.8 template: {role!r}")

    if add_generation_prompt:
        append_text("<|im_start|>assistant\n")
        if enable_thinking:
            append_text("<think>\n")

    return "".join(parts), assistant_spans


def render_qwen38_text(sample: CanonicalSample) -> tuple[str, list[tuple[int, int]]]:
    """Render a CanonicalSample to Qwen3.8 ChatML + XML format and assistant char spans."""
    messages = canonical_to_qwen38_messages(sample)
    return _render_qwen38_messages(
        messages,
        tools=sample.tools,
        enable_thinking=sample.enable_thinking,
        add_generation_prompt=False,
    )


def _char_spans_to_token_mask(
    offsets: Sequence[tuple[int, int]], char_spans: Sequence[tuple[int, int]]
) -> list[int]:
    mask: list[int] = []
    for tok_start, tok_end in offsets:
        if tok_end <= tok_start:
            mask.append(0)
            continue
        is_supervised = any(
            tok_start >= span_start and tok_end <= span_end
            for span_start, span_end in char_spans
        )
        mask.append(1 if is_supervised else 0)
    return mask


class OfflineQwen38Tokenizer:
    """Deterministic zero-network Qwen3.8 tokenizer matching official XML & mask spans."""

    def __init__(self) -> None:
        self.pad_token: str = "<|endoftext|>"
        self.eos_token: str = "<|im_end|>"
        self.pad_token_id: int = _TOKEN_TO_ID["<|endoftext|>"]
        self.eos_token_id: int = _TOKEN_TO_ID["<|im_end|>"]
        self.vocab_size: int = _PIECE_TOKENS_START + len(_STATIC_PIECES)

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Encode `text` deterministically while returning exact char offset spans."""
        input_ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        pos = 0

        for match in _LEXER_RE.finditer(text):
            m_start, m_end = match.span()
            if m_start > pos:
                self._encode_raw_bytes_span(text, pos, m_start, input_ids, offsets)
            piece = match.group(0)
            input_ids.append(_TOKEN_TO_ID[piece])
            offsets.append((m_start, m_end))
            pos = m_end

        if pos < len(text):
            self._encode_raw_bytes_span(text, pos, len(text), input_ids, offsets)

        return input_ids, offsets

    @staticmethod
    def _encode_raw_bytes_span(
        text: str,
        start: int,
        end: int,
        input_ids: list[int],
        offsets: list[tuple[int, int]],
    ) -> None:
        for char_idx in range(start, end):
            for byte_val in text[char_idx].encode("utf-8"):
                input_ids.append(byte_val)
                offsets.append((char_idx, char_idx + 1))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Encode `text` into deterministic token IDs."""
        del add_special_tokens
        ids, _ = self.encode_with_offsets(text)
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        """Losslessly decode token IDs back into UTF-8 text."""
        chunks: list[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                chunks.append(bytes(byte_buf).decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in token_ids:
            if 0 <= tid < 256:
                byte_buf.append(tid)
                continue
            flush_bytes()
            token_str = _ID_TO_TOKEN.get(tid)
            if token_str is None:
                continue
            if skip_special_tokens and 256 <= tid < _CONTROL_TOKENS_END:
                continue
            chunks.append(token_str)

        flush_bytes()
        return "".join(chunks)

    def __len__(self) -> int:
        return self.vocab_size

    def convert_tokens_to_ids(
        self, tokens: str | Sequence[str]
    ) -> int | list[int | None] | None:
        """Convert token string(s) to deterministic OfflineQwen38Tokenizer IDs."""
        if isinstance(tokens, str):
            return _TOKEN_TO_ID.get(tokens)
        return [_TOKEN_TO_ID.get(tok) for tok in tokens]

    def batch_decode(
        self, sequences: Sequence[Sequence[int]], skip_special_tokens: bool = False
    ) -> list[str]:
        """Decode a batch of token ID sequences."""
        return [
            self.decode(seq, skip_special_tokens=skip_special_tokens)
            for seq in sequences
        ]

    def __call__(
        self,
        text: str,
        *,
        return_offsets_mapping: bool = False,
        add_special_tokens: bool = False,
    ) -> dict[str, Any]:
        del add_special_tokens
        ids, offsets = self.encode_with_offsets(text)
        result: dict[str, Any] = {
            "input_ids": ids,
            "attention_mask": [1] * len(ids),
        }
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
        return_assistant_tokens_mask: bool = False,
        return_dict: bool = False,
    ) -> str | list[int] | dict[str, Any]:
        """Render and optionally tokenize messages with HF-compatible assistant mask output."""
        rendered, spans = _render_qwen38_messages(
            messages,
            tools=tools,
            enable_thinking=enable_thinking,
            add_generation_prompt=add_generation_prompt,
        )
        if not tokenize:
            return rendered

        ids, offsets = self.encode_with_offsets(rendered)
        if return_dict:
            payload: dict[str, Any] = {
                "input_ids": ids,
                "attention_mask": [1] * len(ids),
            }
            if return_assistant_tokens_mask:
                payload["assistant_masks"] = _char_spans_to_token_mask(offsets, spans)
            return payload
        return ids


class OfflineQwen38Processor:
    """Offline multimodal-style processor wrapping OfflineQwen38Tokenizer via `.tokenizer`."""

    def __init__(self, tokenizer: OfflineQwen38Tokenizer | None = None) -> None:
        self.tokenizer = tokenizer or OfflineQwen38Tokenizer()
        self.image_processor = None

    @property
    def pad_token_id(self) -> int:
        return self.tokenizer.pad_token_id

    @property
    def eos_token_id(self) -> int:
        return self.tokenizer.eos_token_id

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def batch_decode(
        self, sequences: Sequence[Sequence[int]], skip_special_tokens: bool = False
    ) -> list[str]:
        return self.tokenizer.batch_decode(
            sequences, skip_special_tokens=skip_special_tokens
        )


def _unwrap_sequence(seq: Any) -> list[int]:
    if hasattr(seq, "tolist"):
        seq = seq.tolist()
    if isinstance(seq, list) and seq and isinstance(seq[0], list):
        seq = seq[0]
    return [int(x) for x in seq]


def _template_supports_generation_mask(tokenizer: Any) -> bool:
    """Return True unless tokenizer carries an explicit chat_template lacking `{% generation %}`."""
    chat_template = getattr(tokenizer, "chat_template", None)
    if isinstance(chat_template, str):
        return "{% generation %}" in chat_template
    if isinstance(chat_template, Mapping):
        return any(
            isinstance(tmpl, str) and "{% generation %}" in tmpl
            for tmpl in chat_template.values()
        )
    return True


def _safe_decode_token(tokenizer: Any, token_id: int) -> str | None:
    decode_fn = getattr(tokenizer, "decode", None)
    if not callable(decode_fn):
        return None
    try:
        decoded = decode_fn([token_id], skip_special_tokens=False)
    except TypeError:
        try:
            decoded = decode_fn([token_id])
        except Exception:
            return None
    except Exception:
        return None
    return decoded if isinstance(decoded, str) else None


def _encode_text_ids(tokenizer: Any, text: str) -> list[int] | None:
    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        try:
            return _encode_plain(encode_fn, text)
        except Exception:
            return None
    if callable(tokenizer):
        try:
            out = tokenizer(text, add_special_tokens=False)
            if isinstance(out, Mapping) and "input_ids" in out:
                return _unwrap_sequence(out["input_ids"])
        except Exception:
            return None
    return None


def _resolve_chatml_special_token_id(tokenizer: Any, token: str) -> int | None:
    """Resolve exact ChatML special token ID (`<|im_start|>`, `<|im_end|>`) if exposed."""
    unk_id = getattr(tokenizer, "unk_token_id", None)
    convert_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert_fn):
        try:
            tid = convert_fn(token)
        except Exception:
            tid = None
        if (
            isinstance(tid, int)
            and not isinstance(tid, bool)
            and tid >= 0
            and tid != unk_id
        ):
            decoded = _safe_decode_token(tokenizer, tid)
            if decoded is None or decoded == token:
                return tid

    encoded = _encode_text_ids(tokenizer, token)
    if encoded is not None and len(encoded) == 1:
        tid = encoded[0]
        if tid >= 0 and tid != unk_id:
            decoded = _safe_decode_token(tokenizer, tid)
            if decoded == token:
                return tid
    return None


def _compute_chatml_assistant_mask(
    input_ids: Sequence[int], tokenizer: Any
) -> list[int] | None:
    """Compute assistant-only supervision mask via exact ChatML special-token boundaries."""
    im_start_id = _resolve_chatml_special_token_id(tokenizer, "<|im_start|>")
    im_end_id = _resolve_chatml_special_token_id(tokenizer, "<|im_end|>")
    if im_start_id is None or im_end_id is None:
        return None

    full_header = _encode_text_ids(tokenizer, "<|im_start|>assistant\n")
    if full_header and full_header[0] == im_start_id and len(full_header) >= 2:
        header_ids = full_header
    else:
        role_nl = _encode_text_ids(tokenizer, "assistant\n")
        if not role_nl:
            return None
        header_ids = [im_start_id, *role_nl]

    newline_ids = _encode_text_ids(tokenizer, "\n") or []
    ids = [int(x) for x in input_ids]
    mask = [0] * len(ids)
    header_len = len(header_ids)
    nl_len = len(newline_ids)
    n = len(ids)
    pos = 0

    while pos < n:
        if ids[pos] != im_start_id:
            pos += 1
            continue

        if ids[pos : pos + header_len] == header_ids:
            body_start = pos + header_len
            try:
                end_pos = ids.index(im_end_id, body_start)
            except ValueError:
                for k in range(body_start, n):
                    if ids[k] == im_start_id:
                        pos = k
                        break
                    mask[k] = 1
                else:
                    pos = n
                continue

            sup_end = end_pos + 1
            if nl_len > 0 and ids[sup_end : sup_end + nl_len] == newline_ids:
                sup_end += nl_len
            for k in range(body_start, sup_end):
                mask[k] = 1
            pos = sup_end
        else:
            try:
                end_pos = ids.index(im_end_id, pos + 1)
            except ValueError:
                pos += 1
                continue
            pos = end_pos + 1
            if nl_len > 0 and ids[pos : pos + nl_len] == newline_ids:
                pos += nl_len

    return mask


def _tokenize_with_apply_chat_template(
    sample: CanonicalSample, tokenizer: Any
) -> tuple[list[int], list[int], list[int]] | None:
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply_fn):
        return None

    qwen_messages = canonical_to_qwen38_messages(sample)
    use_template_mask = _template_supports_generation_mask(tokenizer)
    kwargs: dict[str, Any] = {
        "tools": sample.tools or None,
        "tokenize": True,
        "add_generation_prompt": False,
        "enable_thinking": sample.enable_thinking,
        "return_dict": True,
    }
    if use_template_mask:
        kwargs["return_assistant_tokens_mask"] = True

    try:
        templated = apply_fn(qwen_messages, **kwargs)
    except TypeError:
        if use_template_mask:
            kwargs.pop("return_assistant_tokens_mask", None)
            try:
                templated = apply_fn(qwen_messages, **kwargs)
            except TypeError:
                return None
        else:
            return None

    if not isinstance(templated, Mapping) or "input_ids" not in templated:
        return None

    input_ids = _unwrap_sequence(templated["input_ids"])
    attention_raw = templated.get("attention_mask")
    attention_mask = (
        _unwrap_sequence(attention_raw) if attention_raw is not None else [1] * len(input_ids)
    )

    has_assistant_turn = any(msg.role == "assistant" for msg in sample.messages)
    assistant_mask: list[int] | None = None

    if use_template_mask:
        mask_raw = templated.get("assistant_masks")
        if mask_raw is None:
            mask_raw = templated.get("assistant_tokens_mask")
        if mask_raw is not None:
            candidate_mask = _unwrap_sequence(mask_raw)
            if len(candidate_mask) != len(input_ids):
                raise ValueError(
                    "Tokenizer apply_chat_template returned mismatched lengths: "
                    f"input_ids={len(input_ids)}, attention_mask={len(attention_mask)}, "
                    f"assistant_masks={len(candidate_mask)}"
                )
            if not has_assistant_turn or any(m == 1 for m in candidate_mask):
                assistant_mask = candidate_mask

    if assistant_mask is None:
        computed_mask = _compute_chatml_assistant_mask(input_ids, tokenizer)
        if computed_mask is None:
            return None
        if has_assistant_turn and not any(m == 1 for m in computed_mask):
            return None
        assistant_mask = computed_mask

    if not (len(input_ids) == len(attention_mask) == len(assistant_mask)):
        raise ValueError(
            "Tokenizer apply_chat_template returned mismatched lengths: "
            f"input_ids={len(input_ids)}, attention_mask={len(attention_mask)}, "
            f"assistant_masks={len(assistant_mask)}"
        )
    labels = [
        tid if mask == 1 else -100 for tid, mask in zip(input_ids, assistant_mask)
    ]
    return input_ids, attention_mask, labels


def _tokenize_with_offsets_fallback(
    sample: CanonicalSample, tokenizer: Any
) -> tuple[list[int], list[int], list[int]]:
    rendered, spans = render_qwen38_text(sample)

    if hasattr(tokenizer, "encode_with_offsets") and callable(tokenizer.encode_with_offsets):
        input_ids, offsets = tokenizer.encode_with_offsets(rendered)
        attention_mask = [1] * len(input_ids)
        assistant_mask = _char_spans_to_token_mask(offsets, spans)
        labels = [
            tid if mask == 1 else -100 for tid, mask in zip(input_ids, assistant_mask)
        ]
        return input_ids, attention_mask, labels

    if callable(tokenizer):
        try:
            encoded = tokenizer(
                rendered,
                return_offsets_mapping=True,
                add_special_tokens=False,
            )
            if isinstance(encoded, Mapping) and "offset_mapping" in encoded:
                input_ids = _unwrap_sequence(encoded["input_ids"])
                offsets = [(int(s), int(e)) for s, e in encoded["offset_mapping"]]
                attention_mask = (
                    _unwrap_sequence(encoded["attention_mask"])
                    if "attention_mask" in encoded
                    else [1] * len(input_ids)
                )
                assistant_mask = _char_spans_to_token_mask(offsets, spans)
                labels = [
                    tid if mask == 1 else -100
                    for tid, mask in zip(input_ids, assistant_mask)
                ]
                return input_ids, attention_mask, labels
        except TypeError:
            pass

    encode_fn = getattr(tokenizer, "encode", None)
    if not callable(encode_fn):
        raise TypeError(
            f"Tokenizer {type(tokenizer).__name__} must expose apply_chat_template, "
            "encode_with_offsets, __call__(return_offsets_mapping=True), or encode"
        )

    input_ids: list[int] = []
    labels: list[int] = []
    cursor = 0
    for span_start, span_end in spans:
        if span_start > cursor:
            prefix_ids = _encode_plain(encode_fn, rendered[cursor:span_start])
            input_ids.extend(prefix_ids)
            labels.extend([-100] * len(prefix_ids))
        sup_ids = _encode_plain(encode_fn, rendered[span_start:span_end])
        input_ids.extend(sup_ids)
        labels.extend(sup_ids)
        cursor = span_end
    if cursor < len(rendered):
        suffix_ids = _encode_plain(encode_fn, rendered[cursor:])
        input_ids.extend(suffix_ids)
        labels.extend([-100] * len(suffix_ids))

    attention_mask = [1] * len(input_ids)
    return input_ids, attention_mask, labels


def _encode_plain(encode_fn: Any, text: str) -> list[int]:
    if not text:
        return []
    try:
        return [int(x) for x in encode_fn(text, add_special_tokens=False)]
    except TypeError:
        return [int(x) for x in encode_fn(text)]


def tokenize_sample_with_labels(
    sample: CanonicalSample, processor_or_tokenizer: Any, max_seq_length: int
) -> TokenizedExample:
    """Tokenize a CanonicalSample with Qwen3.8 assistant-only loss labels."""
    if max_seq_length <= 0:
        raise ValueError(f"max_seq_length must be > 0, got {max_seq_length}")

    tokenizer = extract_text_tokenizer(processor_or_tokenizer)
    tokenized = _tokenize_with_apply_chat_template(sample, tokenizer)
    if tokenized is None:
        tokenized = _tokenize_with_offsets_fallback(sample, tokenizer)

    full_input_ids, full_attention_mask, full_labels = tokenized
    truncated = len(full_input_ids) > max_seq_length

    if truncated:
        input_ids = full_input_ids[:max_seq_length]
        attention_mask = full_attention_mask[:max_seq_length]
        labels = full_labels[:max_seq_length]
    else:
        input_ids = full_input_ids
        attention_mask = full_attention_mask
        labels = full_labels

    supervised_token_count = sum(1 for lbl in labels if lbl != -100)
    return TokenizedExample(
        sample_id=sample.sample_id,
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        supervised_token_count=supervised_token_count,
        total_token_count=len(input_ids),
        truncated=truncated,
    )
