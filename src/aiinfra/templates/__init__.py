"""Qwen3.8 official XML template mapping, mask validation, and pre-tokenized collator."""

from aiinfra.templates.collator import PreTokenizedSFTCollator
from aiinfra.templates.qwen38 import (
    OfflineQwen38Processor,
    OfflineQwen38Tokenizer,
    ParsedToolCall,
    TokenizedExample,
    canonical_to_qwen38_messages,
    extract_text_tokenizer,
    format_qwen38_tool_call,
    parse_qwen38_tool_calls,
    render_qwen38_text,
    tokenize_sample_with_labels,
)
from aiinfra.templates.validator import (
    TemplateValidationResult,
    validate_sample_template,
)

__all__ = [
    "OfflineQwen38Processor",
    "OfflineQwen38Tokenizer",
    "ParsedToolCall",
    "PreTokenizedSFTCollator",
    "TemplateValidationResult",
    "TokenizedExample",
    "canonical_to_qwen38_messages",
    "extract_text_tokenizer",
    "format_qwen38_tool_call",
    "parse_qwen38_tool_calls",
    "render_qwen38_text",
    "tokenize_sample_with_labels",
    "validate_sample_template",
]
