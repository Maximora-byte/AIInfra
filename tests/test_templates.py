from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from aiinfra.data_pipeline import CanonicalSample, ChatMessage, ToolCall, generate_local_smoke_samples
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
    _check_xml_roundtrip,
    _tool_arg_value_equivalent,
    validate_sample_template,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "qwen38_template_golden.json"


def _make_sample(
    *,
    sample_id: str = "tpl-sample-1",
    enable_thinking: bool = True,
    messages: list[ChatMessage],
    tools: list[dict] | None = None,
) -> CanonicalSample:
    return CanonicalSample(
        sample_id=sample_id,
        group_id=f"grp-{sample_id}",
        source_repo="local/test-templates",
        source_revision="f8da4afee6ecfe80f98795d2685d1569a5a74a57",
        domain="agent_tool",
        enable_thinking=enable_thinking,
        tools=tools or [],
        messages=messages,
    )


def test_canonical_to_qwen38_maps_thinking_to_reasoning_content() -> None:
    sample = _make_sample(
        enable_thinking=True,
        messages=[
            ChatMessage(role="system", content="You are an auditor."),
            ChatMessage(role="user", content="Inspect login()."),
            ChatMessage(
                role="assistant",
                content="",
                thinking="First read src/login.py before diagnosing.",
                tool_calls=[
                    ToolCall(
                        id="call_read_1",
                        name="read_file",
                        arguments={"path": "src/login.py", "line_range": [1, 25]},
                    )
                ],
            ),
            ChatMessage(
                role="tool",
                tool_call_id="call_read_1",
                name="read_file",
                content="def login(): pass",
            ),
            ChatMessage(
                role="assistant",
                content="Found empty login stub.",
                thinking="login() performs no credential checks.",
            ),
        ],
    )

    mapped = canonical_to_qwen38_messages(sample)
    assert len(mapped) == 5
    assert mapped[0] == {"role": "system", "content": "You are an auditor."}
    assert mapped[1] == {"role": "user", "content": "Inspect login()."}

    asst_1 = mapped[2]
    assert asst_1["role"] == "assistant"
    assert asst_1["reasoning_content"] == "First read src/login.py before diagnosing."
    assert "thinking" not in asst_1
    assert asst_1["tool_calls"] == [
        {
            "id": "call_read_1",
            "type": "function",
            "function": {
                "name": "read_file",
                "arguments": {"path": "src/login.py", "line_range": [1, 25]},
            },
        }
    ]

    assert mapped[3] == {
        "role": "tool",
        "tool_call_id": "call_read_1",
        "name": "read_file",
        "content": "def login(): pass",
    }
    assert mapped[4]["reasoning_content"] == "login() performs no credential checks."
    assert "thinking" not in mapped[4]


def test_qwen38_xml_tool_call_format_and_parse_roundtrip_multi_param_and_multiline() -> None:
    single_call = ToolCall(
        id="tc_single",
        name="run_tests",
        arguments={"target": "tests/test_auth.py"},
    )
    single_xml = format_qwen38_tool_call(single_call)
    assert single_xml == (
        "<tool_call>\n"
        "<function=run_tests>\n"
        "<parameter=target>\n"
        "tests/test_auth.py\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    assert parse_qwen38_tool_calls(single_xml) == [
        ParsedToolCall(
            name="run_tests",
            arguments={"target": "tests/test_auth.py"},
            raw_xml=single_xml,
        )
    ]

    patch_text = (
        "--- a/src/auth.py\n"
        "+++ b/src/auth.py\n"
        "@@ -1,3 +1,5 @@\n"
        " def verify(tok):\n"
        "-    return True\n"
        "+    if tok is None:\n"
        "+        return False\n"
        "+    return True\n"
    )
    multi_call = ToolCall(
        id="tc_multi",
        name="apply_patch",
        arguments={
            "path": "src/auth.py",
            "line_range": [1, 50],
            "options": {"create_backup": True, "tags": ["cwe-287", "auth"]},
            "patch": patch_text,
            "dry_run": False,
            "max_retries": 3,
        },
    )
    multi_xml = format_qwen38_tool_call(multi_call)
    assert "<parameter=line_range>\n[1, 50]\n</parameter>" in multi_xml
    assert "<parameter=patch>\n--- a/src/auth.py" in multi_xml

    combined_text = (
        "<think>\nLet's patch carefully; do not treat <tool_call> prose inside think.\n</think>\n\n"
        f"{single_xml}\n{multi_xml}"
    )
    parsed = parse_qwen38_tool_calls(combined_text)
    assert len(parsed) == 2
    assert parsed[0].name == "run_tests"
    assert parsed[0].arguments == {"target": "tests/test_auth.py"}
    assert parsed[1].name == "apply_patch"
    assert parsed[1].arguments == multi_call.arguments
    assert parsed[1].arguments["patch"] == patch_text
    assert parsed[1].arguments["options"] == {"create_backup": True, "tags": ["cwe-287", "auth"]}
    assert parsed[1].arguments["dry_run"] is False
    assert parsed[1].arguments["max_retries"] == 3

    for bad_xml in [
        "<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>",
        "</tool_call>",
        "<tool_call>\n{\"name\": \"read_file\", \"arguments\": {}}\n</tool_call>",
        "<tool_call>\n<function=>\n</function>\n</tool_call>",
        "<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</function>\n</tool_call>",
        "<tool_call>\n<function=read_file>\njunk\n</function>\n</tool_call>",
        "<tool_call>\n<function=read_file>\n<parameter=x>\n1\n</parameter>\n<parameter=x>\n2\n</parameter>\n</function>\n</tool_call>",
    ]:
        with pytest.raises(ValueError):
            parse_qwen38_tool_calls(bad_xml)


def test_frozen_official_template_fixtures_parse_and_validate() -> None:
    assert GOLDEN_FIXTURE_PATH.exists(), f"Missing golden fixture {GOLDEN_FIXTURE_PATH}"
    fixture = json.loads(GOLDEN_FIXTURE_PATH.read_text(encoding="utf-8"))
    assert fixture["model_repo"] == "Qwen/Qwen3.8-27B"
    assert fixture["model_revision"] == "f8da4afee6ecfe80f98795d2685d1569a5a74a57"
    assert len(fixture["cases"]) >= 5

    processor = OfflineQwen38Processor()
    for case in fixture["cases"]:
        sample = CanonicalSample.model_validate(case["canonical_sample"])
        qwen_msgs = canonical_to_qwen38_messages(sample)
        assert qwen_msgs == case["expected_qwen38_messages"], case["case_id"]

        rendered, spans = render_qwen38_text(sample)
        assert rendered == case["expected_rendered_text"], case["case_id"]
        assert [rendered[s:e] for s, e in spans] == case["expected_assistant_substrings"], case[
            "case_id"
        ]

        assistant_only = "".join(rendered[s:e] for s, e in spans)
        assert [
            {"name": c.name, "arguments": c.arguments}
            for c in parse_qwen38_tool_calls(assistant_only)
        ] == case["expected_parsed_tool_calls"], case["case_id"]

        parsed_calls = parse_qwen38_tool_calls(rendered)
        assert [
            {"name": c.name, "arguments": c.arguments} for c in parsed_calls
        ] == case["expected_parsed_tool_calls"], case["case_id"]

        result = validate_sample_template(sample, processor, max_seq_length=4096)
        assert isinstance(result, TemplateValidationResult)
        assert result.valid is True, f"{case['case_id']} errors={result.errors}"
        assert result.errors == []
        assert result.parsed_tool_calls_count == len(case["expected_parsed_tool_calls"])
        assert result.supervised_token_count > 0


def test_extract_text_tokenizer_unwraps_multimodal_processor() -> None:
    base_tok = OfflineQwen38Tokenizer()
    assert extract_text_tokenizer(base_tok) is base_tok

    processor = OfflineQwen38Processor(tokenizer=base_tok)
    assert extract_text_tokenizer(processor) is base_tok

    fake_hf_processor = SimpleNamespace(tokenizer=base_tok, image_processor=object())
    assert extract_text_tokenizer(fake_hf_processor) is base_tok

    mock_tok = MagicMock()
    mock_tok.encode.return_value = [1, 2, 3]
    assert extract_text_tokenizer(mock_tok) is mock_tok

    mock_proc = MagicMock()
    mock_proc.tokenizer = base_tok
    assert extract_text_tokenizer(mock_proc) is base_tok

    with pytest.raises(ValueError):
        extract_text_tokenizer(None)


def test_hybrid_thinking_and_non_thinking_labels_mask_system_user_tool() -> None:
    processor = OfflineQwen38Processor()
    tok = extract_text_tokenizer(processor)

    thinking_sample = _make_sample(
        sample_id="hybrid-think-1",
        enable_thinking=True,
        messages=[
            ChatMessage(role="system", content="SYSTEM_MARKER_ONLY"),
            ChatMessage(role="user", content="USER_MARKER_ONLY"),
            ChatMessage(
                role="assistant",
                content="",
                thinking="THINK_MARKER_SUPERVISED",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="read_file",
                        arguments={"path": "TOOLCALL_ARG_SUPERVISED.py"},
                    )
                ],
            ),
            ChatMessage(
                role="tool",
                tool_call_id="c1",
                name="read_file",
                content="TOOL_RESPONSE_MARKER_ONLY",
            ),
            ChatMessage(
                role="assistant",
                content="FINAL_ANSWER_SUPERVISED",
                thinking="FINAL_THINK_SUPERVISED",
            ),
        ],
    )

    ex_think = tokenize_sample_with_labels(thinking_sample, processor, max_seq_length=2048)
    assert ex_think.truncated is False
    assert ex_think.total_token_count == len(ex_think.input_ids)
    assert ex_think.supervised_token_count == sum(1 for lbl in ex_think.labels if lbl != -100)
    assert ex_think.supervised_token_count > 0
    assert ex_think.labels[-2] == tok.eos_token_id or tok.eos_token_id in ex_think.labels

    masked_text = tok.decode(
        [tid for tid, lbl in zip(ex_think.input_ids, ex_think.labels) if lbl == -100]
    )
    supervised_text = tok.decode(
        [tid for tid, lbl in zip(ex_think.input_ids, ex_think.labels) if lbl != -100]
    )

    for marker in (
        "SYSTEM_MARKER_ONLY",
        "USER_MARKER_ONLY",
        "TOOL_RESPONSE_MARKER_ONLY",
        "<|im_start|>assistant\n",
    ):
        assert marker in masked_text
        assert marker not in supervised_text

    for sup_marker in (
        "<think>",
        "THINK_MARKER_SUPERVISED",
        "</think>",
        "<tool_call>",
        "<function=read_file>",
        "TOOLCALL_ARG_SUPERVISED.py",
        "</tool_call>",
        "FINAL_THINK_SUPERVISED",
        "FINAL_ANSWER_SUPERVISED",
        "<|im_end|>",
    ):
        assert sup_marker in supervised_text

    non_thinking_sample = _make_sample(
        sample_id="hybrid-nothink-1",
        enable_thinking=False,
        messages=[
            ChatMessage(role="system", content="SYSTEM_NOTHINK_ONLY"),
            ChatMessage(role="user", content="USER_NOTHINK_ONLY"),
            ChatMessage(
                role="assistant",
                content="",
                thinking=None,
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="run_tests",
                        arguments={"target": "tests/test_smoke.py"},
                    )
                ],
            ),
            ChatMessage(
                role="tool",
                tool_call_id="c2",
                name="run_tests",
                content="TOOL_NOTHINK_ONLY",
            ),
            ChatMessage(
                role="assistant",
                content="DIRECT_NOTHINK_ANSWER",
                thinking=None,
            ),
        ],
    )

    ex_nothink = tokenize_sample_with_labels(non_thinking_sample, processor, max_seq_length=2048)
    assert ex_nothink.truncated is False
    assert ex_nothink.supervised_token_count > 0
    nothink_supervised = tok.decode(
        [tid for tid, lbl in zip(ex_nothink.input_ids, ex_nothink.labels) if lbl != -100]
    )
    nothink_masked = tok.decode(
        [tid for tid, lbl in zip(ex_nothink.input_ids, ex_nothink.labels) if lbl == -100]
    )

    assert "<think>" not in nothink_supervised
    assert "</think>" not in nothink_supervised
    assert "<tool_call>" in nothink_supervised
    assert "DIRECT_NOTHINK_ANSWER" in nothink_supervised
    assert "SYSTEM_NOTHINK_ONLY" in nothink_masked
    assert "USER_NOTHINK_ONLY" in nothink_masked
    assert "TOOL_NOTHINK_ONLY" in nothink_masked
    assert "TOOL_NOTHINK_ONLY" not in nothink_supervised

    assert validate_sample_template(thinking_sample, processor, max_seq_length=2048).valid is True
    assert validate_sample_template(non_thinking_sample, processor, max_seq_length=2048).valid is True

    # skip_special_tokens=True strips ChatML markers while keeping XML tool calls intact
    decoded_no_chatml = processor.decode(ex_think.input_ids, skip_special_tokens=True)
    assert "<|im_start|>" not in decoded_no_chatml
    assert "<|im_end|>" not in decoded_no_chatml
    assert "<think>" in decoded_no_chatml
    assert "<tool_call>" in decoded_no_chatml
    assert len(parse_qwen38_tool_calls(decoded_no_chatml)) == 1

    # Lossless UTF-8 round-trip for non-ASCII characters (math symbols, CJK)
    unicode_text = "7^2 ≡ 49 (mod 10) — 中文验证"
    assert tok.decode(tok.encode(unicode_text)) == unicode_text
    assert len(tok) == tok.vocab_size


def test_smoke_dataset_samples_validate_cleanly() -> None:
    processor = OfflineQwen38Processor()
    samples = generate_local_smoke_samples()
    for sample in samples:
        res = validate_sample_template(sample, processor, max_seq_length=4096)
        assert res.valid is True, f"{sample.sample_id} failed: {res.errors}"


def test_rejects_all_minus_100_labels_orphan_tool_and_overlength_truncation() -> None:
    processor = OfflineQwen38Processor()

    # 1. All -100 labels (no assistant turn)
    no_assistant = _make_sample(
        sample_id="bad-no-assistant",
        enable_thinking=False,
        messages=[
            ChatMessage(role="system", content="System only."),
            ChatMessage(role="user", content="No assistant turn follows."),
        ],
    )
    res_no_asst = validate_sample_template(no_assistant, processor, max_seq_length=1024)
    assert res_no_asst.valid is False
    assert res_no_asst.supervised_token_count == 0
    assert any("supervised_token_count" in err or "-100" in err for err in res_no_asst.errors)

    # 2. Orphan tool message (preceding assistant has no tool_calls / mismatched id)
    orphan_tool = _make_sample(
        sample_id="bad-orphan-tool",
        enable_thinking=True,
        messages=[
            ChatMessage(role="user", content="Run check."),
            ChatMessage(role="assistant", content="No tool call here.", thinking="Think."),
            ChatMessage(
                role="tool",
                tool_call_id="missing_call_id",
                name="run_tests",
                content="output",
            ),
            ChatMessage(role="assistant", content="Done.", thinking="Done."),
        ],
    )
    res_orphan = validate_sample_template(orphan_tool, processor, max_seq_length=2048)
    assert res_orphan.valid is False
    assert any("orphan" in err.lower() or "tool" in err.lower() for err in res_orphan.errors)

    # 2b. Mismatched tool_call_id
    mismatched_tool = _make_sample(
        sample_id="bad-mismatch-tool-id",
        enable_thinking=False,
        messages=[
            ChatMessage(role="user", content="Run check."),
            ChatMessage(
                role="assistant",
                content="",
                tool_calls=[ToolCall(id="real_id", name="run_tests", arguments={"target": "t.py"})],
            ),
            ChatMessage(
                role="tool",
                tool_call_id="wrong_id",
                name="run_tests",
                content="ok",
            ),
            ChatMessage(role="assistant", content="Done."),
        ],
    )
    res_mismatch = validate_sample_template(mismatched_tool, processor, max_seq_length=2048)
    assert res_mismatch.valid is False
    assert any("wrong_id" in err or "tool_call_id" in err for err in res_mismatch.errors)

    # 3. Over-length truncation
    long_sample = _make_sample(
        sample_id="bad-overlength",
        enable_thinking=True,
        messages=[
            ChatMessage(role="user", content="Summarize the following data."),
            ChatMessage(
                role="assistant",
                content="word " * 200 + "FINAL_END",
                thinking="Analyze many tokens.",
            ),
        ],
    )
    res_trunc = validate_sample_template(long_sample, processor, max_seq_length=64)
    assert res_trunc.valid is False
    assert any("truncat" in err.lower() or "max_seq_length" in err for err in res_trunc.errors)

    # 4. Buggy tokenizer that leaks user tokens into supervised labels
    class LeakyUserTokenizer(OfflineQwen38Tokenizer):
        def apply_chat_template(
            self,
            messages,
            *,
            tools=None,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=True,
            return_assistant_tokens_mask=False,
            return_dict=False,
        ):
            out = super().apply_chat_template(
                messages,
                tools=tools,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
                return_assistant_tokens_mask=return_assistant_tokens_mask,
                return_dict=return_dict,
            )
            if isinstance(out, dict) and "assistant_masks" in out:
                # Corrupt mask by unmasking every token (leaking user/system prompt into loss!)
                out["assistant_masks"] = [1] * len(out["input_ids"])
            return out

    valid_sample = _make_sample(
        sample_id="mask-leak-target",
        enable_thinking=False,
        messages=[
            ChatMessage(role="user", content="Secret user prompt"),
            ChatMessage(role="assistant", content="Assistant reply"),
        ],
    )
    res_leaky = validate_sample_template(valid_sample, LeakyUserTokenizer(), max_seq_length=1024)
    assert res_leaky.valid is False
    assert any("mask" in err.lower() or "-100" in err for err in res_leaky.errors)

    # 5. Buggy tokenizer that masks <think> tokens as -100 while leaving answer unmasked
    class MaskedThinkTokenizer(OfflineQwen38Tokenizer):
        def apply_chat_template(
            self,
            messages,
            *,
            tools=None,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=True,
            return_assistant_tokens_mask=False,
            return_dict=False,
        ):
            out = super().apply_chat_template(
                messages,
                tools=tools,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
                return_assistant_tokens_mask=return_assistant_tokens_mask,
                return_dict=return_dict,
            )
            if isinstance(out, dict) and "assistant_masks" in out:
                think_end_id = self.encode("</think>")[0]
                if think_end_id in out["input_ids"]:
                    cutoff = out["input_ids"].index(think_end_id) + 1
                    out["assistant_masks"] = [
                        0 if i < cutoff else m for i, m in enumerate(out["assistant_masks"])
                    ]
            return out

    think_sample = _make_sample(
        sample_id="mask-think-target",
        enable_thinking=True,
        messages=[
            ChatMessage(role="user", content="Solve 1 + 1."),
            ChatMessage(role="assistant", content="2", thinking="Add 1 and 1."),
        ],
    )
    res_masked_think = validate_sample_template(
        think_sample, MaskedThinkTokenizer(), max_seq_length=1024
    )
    assert res_masked_think.valid is False
    assert any("<think>" in err or "mismatch" in err.lower() for err in res_masked_think.errors)

    # 6. Non-JSON-serializable tool argument rejected
    bad_tool_sample = _make_sample(
        sample_id="bad-tool-arg",
        enable_thinking=False,
        messages=[
            ChatMessage(role="user", content="Call tool."),
            ChatMessage(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(id="c_bad", name="run_tests", arguments={"fn": object()})
                ],
            ),
        ],
    )
    res_bad_tool = validate_sample_template(bad_tool_sample, processor, max_seq_length=1024)
    assert res_bad_tool.valid is False
    assert any("serializ" in err.lower() or "unsupported" in err.lower() for err in res_bad_tool.errors)


def test_hf_apply_chat_template_compatible_path() -> None:
    base_tok = OfflineQwen38Tokenizer()

    class MockHFTokenizer:
        pad_token_id = base_tok.pad_token_id
        eos_token_id = base_tok.eos_token_id

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return base_tok.encode(text, add_special_tokens=add_special_tokens)

        def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
            return base_tok.decode(token_ids, skip_special_tokens=skip_special_tokens)

        def apply_chat_template(
            self,
            messages,
            *,
            tools=None,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=True,
            return_assistant_tokens_mask=False,
            return_dict=False,
        ):
            return base_tok.apply_chat_template(
                messages,
                tools=tools,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
                return_assistant_tokens_mask=return_assistant_tokens_mask,
                return_dict=return_dict,
            )

    sample = _make_sample(
        sample_id="hf-compat-1",
        enable_thinking=True,
        messages=[
            ChatMessage(role="user", content="Ping"),
            ChatMessage(role="assistant", content="Pong", thinking="Check ping."),
        ],
    )
    hf_proc = SimpleNamespace(tokenizer=MockHFTokenizer(), image_processor=object())
    ex = tokenize_sample_with_labels(sample, hf_proc, max_seq_length=1024)
    assert ex.truncated is False
    assert ex.supervised_token_count > 0
    assert validate_sample_template(sample, hf_proc, max_seq_length=1024).valid is True


def test_pretokenized_collator_preserves_labels_and_never_retruncates() -> None:
    processor = OfflineQwen38Processor()
    tok = extract_text_tokenizer(processor)

    short_sample = _make_sample(
        sample_id="collate-short",
        enable_thinking=False,
        messages=[
            ChatMessage(role="user", content="Hi"),
            ChatMessage(role="assistant", content="Hello."),
        ],
    )
    long_sample = _make_sample(
        sample_id="collate-long",
        enable_thinking=True,
        messages=[
            ChatMessage(role="user", content="Explain why parameterized SQL prevents injection."),
            ChatMessage(
                role="assistant",
                content="Bound parameters separate query structure from untrusted data values.",
                thinking="Database drivers bind parameter values outside SQL syntax parsing.",
            ),
        ],
    )

    ex_short = tokenize_sample_with_labels(short_sample, processor, max_seq_length=2048)
    ex_long = tokenize_sample_with_labels(long_sample, processor, max_seq_length=2048)
    assert len(ex_short.input_ids) < len(ex_long.input_ids)

    collator = PreTokenizedSFTCollator(pad_token_id=tok.pad_token_id)
    batch = collator([ex_short, ex_long])

    assert set(batch.keys()) == {"input_ids", "attention_mask", "labels"}
    for tensor in batch.values():
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.long

    expected_max_len = len(ex_long.input_ids)
    assert batch["input_ids"].shape == (2, expected_max_len)
    assert batch["attention_mask"].shape == (2, expected_max_len)
    assert batch["labels"].shape == (2, expected_max_len)

    short_len = len(ex_short.input_ids)
    assert batch["input_ids"][0, :short_len].tolist() == ex_short.input_ids
    assert batch["input_ids"][0, short_len:].tolist() == [tok.pad_token_id] * (
        expected_max_len - short_len
    )
    assert batch["attention_mask"][0, :short_len].tolist() == ex_short.attention_mask
    assert batch["attention_mask"][0, short_len:].tolist() == [0] * (
        expected_max_len - short_len
    )
    assert batch["labels"][0, :short_len].tolist() == ex_short.labels
    assert batch["labels"][0, short_len:].tolist() == [-100] * (expected_max_len - short_len)

    assert batch["input_ids"][1].tolist() == ex_long.input_ids
    assert batch["attention_mask"][1].tolist() == ex_long.attention_mask
    assert batch["labels"][1].tolist() == ex_long.labels

    # Intact EOS token (<|im_end|>) preserved in labels on both rows
    assert tok.eos_token_id in batch["labels"][0].tolist()
    assert tok.eos_token_id in batch["labels"][1].tolist()

    # Also supports dict[str, list[int]] inputs and never re-truncates
    dict_batch = collator(
        [
            {
                "input_ids": ex_short.input_ids,
                "attention_mask": ex_short.attention_mask,
                "labels": ex_short.labels,
            }
        ]
    )
    assert dict_batch["labels"][0].tolist() == ex_short.labels

    # Rejects all -100 row
    bad_all_masked = TokenizedExample(
        sample_id="all-masked",
        input_ids=[1, 2, 3],
        attention_mask=[1, 1, 1],
        labels=[-100, -100, -100],
        supervised_token_count=0,
        total_token_count=3,
        truncated=False,
    )
    with pytest.raises(ValueError, match="-100"):
        collator([bad_all_masked])

    # Rejects mismatched lengths
    bad_mismatched = TokenizedExample(
        sample_id="mismatched",
        input_ids=[1, 2, 3],
        attention_mask=[1, 1],
        labels=[-100, 2, 3],
        supervised_token_count=2,
        total_token_count=3,
        truncated=False,
    )
    with pytest.raises(ValueError, match="length"):
        collator([bad_mismatched])


def test_tool_arg_value_equivalent_and_xml_scalar_string_roundtrip() -> None:
    # Accepts Qwen3.8 unquoted scalar string coercion
    assert _tool_arg_value_equivalent("2024", 2024) is True
    assert _tool_arg_value_equivalent("true", True) is True
    assert _tool_arg_value_equivalent("false", False) is True
    assert _tool_arg_value_equivalent("0.75", 0.75) is True
    assert _tool_arg_value_equivalent(2024, 2024) is True
    assert _tool_arg_value_equivalent(True, True) is True
    assert _tool_arg_value_equivalent("smile", "smile") is True
    assert _tool_arg_value_equivalent([1, 2], [1, 2]) is True
    assert _tool_arg_value_equivalent({"a": "2024"}, {"a": "2024"}) is True

    # Rejects real mismatches, bool/int confusion, and string-vs-container mismatches
    assert _tool_arg_value_equivalent("2024", 2025) is False
    assert _tool_arg_value_equivalent("foo", "bar") is False
    assert _tool_arg_value_equivalent("true", False) is False
    assert _tool_arg_value_equivalent("1", True) is False
    assert _tool_arg_value_equivalent(True, 1) is False
    assert _tool_arg_value_equivalent(1, True) is False
    assert _tool_arg_value_equivalent("[1, 2]", [1, 2]) is False
    assert _tool_arg_value_equivalent('{"a": 1}', {"a": 1}) is False
    assert _tool_arg_value_equivalent({"a": 1}, {"a": 2}) is False

    # End-to-end sample validation succeeds when XML decodes stringified scalars
    processor = OfflineQwen38Processor()
    sample = _make_sample(
        sample_id="xml-scalar-coercion",
        enable_thinking=False,
        messages=[
            ChatMessage(role="user", content="Fetch 2024 F1 calendar."),
            ChatMessage(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(
                        id="c_f1",
                        name="fetch_f1_calendar",
                        arguments={
                            "year": "2024",
                            "phone_number": "9851123456",
                            "include_sprint": "true",
                            "ratio": "0.5",
                        },
                    )
                ],
            ),
            ChatMessage(
                role="tool",
                tool_call_id="c_f1",
                name="fetch_f1_calendar",
                content='{"races": 24}',
            ),
            ChatMessage(role="assistant", content="There are 24 races in 2024."),
        ],
    )
    result = validate_sample_template(sample, processor, max_seq_length=2048)
    assert result.valid is True, result.errors
    assert result.parsed_tool_calls_count == 1

    # Mutating the rendered XML parameter value (2024 -> 2025) must still fail round-trip check
    rendered, spans = render_qwen38_text(sample)
    corrupted_rendered = rendered.replace("<parameter=year>\n2024\n</parameter>", "<parameter=year>\n2025\n</parameter>", 1)
    roundtrip_errors, parsed_count = _check_xml_roundtrip(sample, corrupted_rendered, spans)
    assert parsed_count == 1
    assert any("round-trip mismatch" in err for err in roundtrip_errors)


def test_mock_all_zero_assistant_masks_recovered_via_chatml_token_ids_and_offset_fallback() -> None:
    base_tok = OfflineQwen38Tokenizer()
    sample = _make_sample(
        sample_id="zero-mask-recovery",
        enable_thinking=True,
        messages=[
            ChatMessage(role="system", content="SYS_SECRET"),
            ChatMessage(role="user", content="USER_SECRET"),
            ChatMessage(
                role="assistant",
                content="FINAL_ANS",
                thinking="STEP_REASONING",
            ),
        ],
    )

    class _ZeroMaskChatMLTokenizer:
        pad_token_id = base_tok.pad_token_id
        eos_token_id = base_tok.eos_token_id
        chat_template = "{% for m in messages %}{{ m.content }}{% endfor %}"

        def __init__(self) -> None:
            self.saw_return_assistant_mask_true = False

        def convert_tokens_to_ids(self, tok_str: str):
            return base_tok.convert_tokens_to_ids(tok_str)

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return base_tok.encode(text, add_special_tokens=add_special_tokens)

        def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
            return base_tok.decode(token_ids, skip_special_tokens=skip_special_tokens)

        def apply_chat_template(
            self,
            messages,
            *,
            tools=None,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=True,
            return_assistant_tokens_mask=False,
            return_dict=False,
        ):
            if return_assistant_tokens_mask:
                self.saw_return_assistant_mask_true = True
            out = base_tok.apply_chat_template(
                messages,
                tools=tools,
                tokenize=tokenize,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
                return_assistant_tokens_mask=return_assistant_tokens_mask,
                return_dict=return_dict,
            )
            if isinstance(out, dict):
                out["assistant_masks"] = [0] * len(out["input_ids"])
            return out

    # Case A: explicit .chat_template without {% generation %} skips return_assistant_tokens_mask=True
    tok_with_tmpl = _ZeroMaskChatMLTokenizer()
    ex_a = tokenize_sample_with_labels(sample, tok_with_tmpl, max_seq_length=1024)
    assert tok_with_tmpl.saw_return_assistant_mask_true is False
    assert ex_a.supervised_token_count > 0
    sup_a = tok_with_tmpl.decode([t for t, l in zip(ex_a.input_ids, ex_a.labels) if l != -100])
    masked_a = tok_with_tmpl.decode([t for t, l in zip(ex_a.input_ids, ex_a.labels) if l == -100])
    assert "SYS_SECRET" in masked_a and "SYS_SECRET" not in sup_a
    assert "USER_SECRET" in masked_a and "USER_SECRET" not in sup_a
    assert "<|im_start|>assistant\n" not in sup_a
    assert "STEP_REASONING" in sup_a and "FINAL_ANS" in sup_a and "<|im_end|>" in sup_a

    # Case B: mock without .chat_template returning all-zero assistant_masks MUST never emit all -100
    tok_no_tmpl = _ZeroMaskChatMLTokenizer()
    tok_no_tmpl.chat_template = None  # type: ignore[assignment]
    ex_b = tokenize_sample_with_labels(sample, tok_no_tmpl, max_seq_length=1024)
    assert tok_no_tmpl.saw_return_assistant_mask_true is True
    assert ex_b.supervised_token_count == ex_a.supervised_token_count
    assert ex_b.labels == ex_a.labels

    # Case C: tokenizer lacking ChatML special token IDs falls back to _tokenize_with_offsets_fallback
    class _NoSpecialTokenTokenizer:
        pad_token_id = 0
        eos_token_id = 1

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            return [ord(ch) + 10 for ch in text]

        def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
            del skip_special_tokens
            return "".join(chr(tid - 10) for tid in token_ids)

        def apply_chat_template(
            self,
            messages,
            *,
            tools=None,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=True,
            return_assistant_tokens_mask=False,
            return_dict=False,
        ):
            rendered = base_tok.apply_chat_template(
                messages,
                tools=tools,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
            if not tokenize:
                return rendered
            ids = self.encode(rendered)
            out = {"input_ids": ids, "attention_mask": [1] * len(ids)}
            if return_assistant_tokens_mask:
                out["assistant_masks"] = [0] * len(ids)
            return out if return_dict else ids

    tok_char = _NoSpecialTokenTokenizer()
    ex_c = tokenize_sample_with_labels(sample, tok_char, max_seq_length=4096)
    assert ex_c.supervised_token_count > 0
    sup_c = tok_char.decode([t for t, l in zip(ex_c.input_ids, ex_c.labels) if l != -100])
    assert "STEP_REASONING" in sup_c and "FINAL_ANS" in sup_c
    assert "SYS_SECRET" not in sup_c and "USER_SECRET" not in sup_c


def test_real_cached_qwen38_tokenizer_masking_and_validation() -> None:
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(
            "Qwen/Qwen3.8-27B",
            revision="f8da4afee6ecfe80f98795d2685d1569a5a74a57",
            local_files_only=True,
        )
    except (OSError, ValueError) as exc:
        pytest.skip(f"Cached Qwen/Qwen3.8-27B tokenizer not present locally: {exc}")

    assert "{% generation %}" not in (tok.chat_template or "")
    assert tok.pad_token_id == 248044
    assert tok.eos_token_id == 248046

    plain_nothink = _make_sample(
        sample_id="real-qwen38-nothink",
        enable_thinking=False,
        messages=[
            ChatMessage(role="system", content="SYSTEM_PLAIN_ONLY"),
            ChatMessage(role="user", content="USER_PLAIN_ONLY"),
            ChatMessage(role="assistant", content="ANSWER_PLAIN_42"),
        ],
    )
    reasoning_think = _make_sample(
        sample_id="real-qwen38-think",
        enable_thinking=True,
        messages=[
            ChatMessage(role="system", content="SYSTEM_THINK_ONLY"),
            ChatMessage(role="user", content="USER_THINK_ONLY"),
            ChatMessage(
                role="assistant",
                content="ANSWER_THINK_99",
                thinking="REASONING_STEP_INSIDE_THINK",
            ),
        ],
    )
    multiturn_tool = _make_sample(
        sample_id="real-qwen38-multiturn-tool",
        enable_thinking=True,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a workspace file.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            }
        ],
        messages=[
            ChatMessage(role="system", content="SYSTEM_TOOL_AUDITOR"),
            ChatMessage(role="user", content="USER_INSPECT_AUTH"),
            ChatMessage(
                role="assistant",
                content="",
                thinking="TOOL_CALL_REASONING",
                tool_calls=[
                    ToolCall(
                        id="call_read_1",
                        name="read_file",
                        arguments={"path": "src/auth_module.py"},
                    )
                ],
            ),
            ChatMessage(
                role="tool",
                tool_call_id="call_read_1",
                name="read_file",
                content="TOOL_OUTPUT_TOKEN_CHECK",
            ),
            ChatMessage(
                role="assistant",
                content="FINAL_AUDIT_ANSWER",
                thinking="FINAL_AUDIT_REASONING",
            ),
        ],
    )

    for sample in (plain_nothink, reasoning_think, multiturn_tool):
        val_res = validate_sample_template(sample, tok, max_seq_length=4096)
        assert val_res.valid is True, f"{sample.sample_id} errors={val_res.errors}"
        assert val_res.errors == []

        ex = tokenize_sample_with_labels(sample, tok, max_seq_length=4096)
        assert ex.truncated is False
        assert ex.supervised_token_count > 0

        official_text = tok.apply_chat_template(
            canonical_to_qwen38_messages(sample),
            tools=sample.tools or None,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=sample.enable_thinking,
        )
        assert tok.decode(ex.input_ids, skip_special_tokens=False) == official_text

        masked_text = tok.decode(
            [tid for tid, lbl in zip(ex.input_ids, ex.labels) if lbl == -100],
            skip_special_tokens=False,
        )
        supervised_text = tok.decode(
            [tid for tid, lbl in zip(ex.input_ids, ex.labels) if lbl != -100],
            skip_special_tokens=False,
        )

        assert "<|im_start|>assistant\n" not in supervised_text
        assert tok.eos_token_id in ex.labels
        for msg in sample.messages:
            if msg.role in ("system", "user", "tool") and msg.content:
                assert msg.content in masked_text
                assert msg.content not in supervised_text
            if msg.role == "tool":
                assert "<tool_response>" in masked_text
                assert "<tool_response>" not in supervised_text
            if msg.role == "assistant":
                if msg.content:
                    assert msg.content in supervised_text
                if sample.enable_thinking and msg.thinking:
                    assert "<think>" in supervised_text
                    assert msg.thinking in supervised_text
                    assert "</think>" in supervised_text
                if msg.tool_calls:
                    assert "<tool_call>" in supervised_text
                    assert "</tool_call>" in supervised_text
