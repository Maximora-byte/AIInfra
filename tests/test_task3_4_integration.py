from __future__ import annotations

import hashlib
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from aiinfra.config_schema import RunConfig, load_run_config
from aiinfra.data_pipeline import (
    CanonicalSample,
    DatasetManifest,
    build_datasets,
    check_split_leakage,
    generate_local_smoke_samples,
)
from aiinfra.templates import (
    OfflineQwen38Processor,
    OfflineQwen38Tokenizer,
    PreTokenizedSFTCollator,
    TemplateValidationResult,
    TokenizedExample,
    extract_text_tokenizer,
    parse_qwen38_tool_calls,
    render_qwen38_text,
    tokenize_sample_with_labels,
    validate_sample_template,
)
from aiinfra.training import (
    ATTENTION_PROJECTION_NAMES,
    DELTANET_PROJECTION_NAMES,
    EMBED_HEAD_SKIP_SUBSTRINGS,
    MLP_PROJECTION_NAMES,
    REQUIRED_CHECKPOINT_FILES,
    VISION_FORBIDDEN_SUBSTRINGS,
    LoRACoverageError,
    RunManifest,
    SftRunResult,
    TrainableParamReport,
    UnslothBackend,
    build_language_lora_target_regex,
    discover_language_lora_targets,
    run_cpu_micro_sft,
    verify_trainable_parameters,
)
from aiinfra.training.backends import extract_deltanet_layer_indices
from aiinfra.training.sft import load_full_checkpoint

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"


class _LoRALinearAdapter(nn.Module):
    """Frozen nn.Linear wrapped with trainable rank-r LoRA weights."""

    def __init__(self, base: nn.Linear, rank: int, alpha: int) -> None:
        super().__init__()
        self.base = base
        for param in self.base.parameters():
            param.requires_grad_(False)
        self.scaling = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(torch.randn(rank, base.in_features) * 0.02)
        self.lora_B = nn.Parameter(torch.randn(base.out_features, rank) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = ((x @ self.lora_A.t()) @ self.lora_B.t()) * self.scaling
        return out + delta


class _HybridQwen38MiniModel(nn.Module):
    """Miniature hybrid Qwen3.8-shaped model: frozen Vision + alternating DeltaNet/Attn + MLP."""

    def __init__(self, vocab_size: int, hidden_size: int = 16) -> None:
        super().__init__()
        # Vision tower including leaf-name collision (`out_proj`) and merger projector.
        self.visual = nn.Module()
        self.visual.blocks = nn.ModuleList([nn.Module()])
        self.visual.blocks[0].attn = nn.Module()
        self.visual.blocks[0].attn.qkv = nn.Linear(hidden_size, hidden_size, bias=False)
        self.visual.blocks[0].attn.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.visual.merger = nn.Module()
        self.visual.merger.proj = nn.Linear(hidden_size, hidden_size, bias=False)

        # Language subtree mirroring Qwen3.8 `model.language_model.layers.*`.
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab_size, hidden_size)

        layers: list[nn.Module] = []
        for layer_idx in range(4):
            layer = nn.Module()
            if layer_idx % 2 == 0:
                layer.linear_attn = nn.Module()
                for proj_name in DELTANET_PROJECTION_NAMES:
                    setattr(
                        layer.linear_attn,
                        proj_name,
                        nn.Linear(hidden_size, hidden_size, bias=False),
                    )
                layer.linear_attn.conv1d = nn.Conv1d(hidden_size, hidden_size, kernel_size=1)
            else:
                layer.self_attn = nn.Module()
                for proj_name in ATTENTION_PROJECTION_NAMES:
                    setattr(
                        layer.self_attn,
                        proj_name,
                        nn.Linear(hidden_size, hidden_size, bias=False),
                    )
            layer.mlp = nn.Module()
            for proj_name in MLP_PROJECTION_NAMES:
                setattr(layer.mlp, proj_name, nn.Linear(hidden_size, hidden_size, bias=False))
            layers.append(layer)

        self.model.language_model.layers = nn.ModuleList(layers)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.dropout = nn.Dropout(p=0.1)

        # Start with 100% frozen parameters before regex-targeted LoRA attachment.
        for param in self.parameters():
            param.requires_grad_(False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        mask_f = (
            attention_mask.unsqueeze(-1).to(dtype=self.lm_head.weight.dtype)
            if attention_mask is not None
            else None
        )
        h = self.model.language_model.embed_tokens(input_ids)
        if mask_f is not None:
            h = h * mask_f
        h = self.dropout(h)

        for layer in self.model.language_model.layers:
            if hasattr(layer, "linear_attn"):
                dn = (
                    layer.linear_attn.in_proj_qkv(h)
                    + layer.linear_attn.in_proj_z(h)
                    + layer.linear_attn.in_proj_a(h)
                    + layer.linear_attn.in_proj_b(h)
                    + layer.linear_attn.ba_proj(h)
                )
                dn = layer.linear_attn.conv1d(dn.transpose(1, 2)).transpose(1, 2)
                h = h + torch.tanh(layer.linear_attn.out_proj(dn))
            else:
                attn = (
                    layer.self_attn.q_proj(h)
                    + layer.self_attn.k_proj(h)
                    + layer.self_attn.v_proj(h)
                )
                h = h + layer.self_attn.o_proj(torch.tanh(attn))

            h = h + layer.mlp.down_proj(F.silu(layer.mlp.gate_proj(h)) * layer.mlp.up_proj(h))
            if mask_f is not None:
                h = h * mask_f

        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return SimpleNamespace(loss=loss, logits=logits)


def _enable_lora_adapters_from_regex(
    model: nn.Module,
    target_regex: str,
    *,
    rank: int,
    alpha: int,
) -> list[str]:
    """Attach trainable LoRA adapters ONLY to modules matching `target_regex`."""
    pattern = re.compile(target_regex)
    named = list(model.named_modules())
    adapted_paths: list[str] = []

    for module_path, module in named:
        if not module_path:
            continue
        if pattern.fullmatch(module_path) is None:
            continue
        if not isinstance(module, nn.Linear):
            raise TypeError(
                f"Target regex matched non-Linear module {module_path!r} ({type(module).__name__})"
            )
        parent_path, _, child_name = module_path.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        setattr(parent, child_name, _LoRALinearAdapter(module, rank=rank, alpha=alpha))
        adapted_paths.append(module_path)

    return sorted(adapted_paths)


def _build_initialized_hybrid_lora_model(
    *,
    vocab_size: int,
    run_config: RunConfig,
    seed: int = 1234,
) -> tuple[_HybridQwen38MiniModel, list[str], str, TrainableParamReport]:
    """Build hybrid model, run Task 4 discovery + regex + adapter attachment + param checks."""
    torch.manual_seed(seed)
    model = _HybridQwen38MiniModel(vocab_size=vocab_size, hidden_size=16)
    discovered = discover_language_lora_targets(model)
    target_regex = build_language_lora_target_regex(discovered)
    adapted_paths = _enable_lora_adapters_from_regex(
        model,
        target_regex,
        rank=run_config.stage.lora_r,
        alpha=run_config.stage.lora_alpha,
    )
    assert adapted_paths == discovered

    deltanet_indices = extract_deltanet_layer_indices(discovered)
    report = verify_trainable_parameters(
        model, required_deltanet_layers=len(deltanet_indices)
    )
    return model, discovered, target_regex, report


def _assert_collated_batch_contracts(
    batch: dict[str, torch.Tensor],
    samples: list[CanonicalSample],
    tokenized_examples: list[TokenizedExample],
    tokenizer: OfflineQwen38Tokenizer,
) -> None:
    """Inspect actual PyTorch tensor batch for exact assistant/XML supervision & masking."""
    assert set(batch.keys()) == {"input_ids", "attention_mask", "labels"}
    for tensor in batch.values():
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.long

    expected_max_len = max(len(ex.input_ids) for ex in tokenized_examples)
    batch_size = len(tokenized_examples)
    assert batch["input_ids"].shape == (batch_size, expected_max_len)
    assert batch["attention_mask"].shape == (batch_size, expected_max_len)
    assert batch["labels"].shape == (batch_size, expected_max_len)

    for row_idx, (sample, ex) in enumerate(zip(samples, tokenized_examples)):
        input_row = batch["input_ids"][row_idx].tolist()
        mask_row = batch["attention_mask"][row_idx].tolist()
        label_row = batch["labels"][row_idx].tolist()
        seq_len = len(ex.input_ids)
        pad_len = expected_max_len - seq_len

        # No row is all -100, and unpadded labels match pre-tokenized example verbatim.
        assert any(lbl != -100 for lbl in label_row), f"{sample.sample_id} has all -100 labels"
        assert input_row[:seq_len] == ex.input_ids
        assert mask_row[:seq_len] == ex.attention_mask
        assert label_row[:seq_len] == ex.labels

        # Right-padding tokens are masked with -100 and attention_mask == 0.
        if pad_len > 0:
            assert input_row[seq_len:] == [tokenizer.pad_token_id] * pad_len
            assert mask_row[seq_len:] == [0] * pad_len
            assert label_row[seq_len:] == [-100] * pad_len

        # Every supervised label equals its corresponding input_id.
        for pos, (tid, lbl) in enumerate(zip(input_row, label_row)):
            if lbl != -100:
                assert lbl == tid, f"{sample.sample_id} label mismatch at pos {pos}"

        # Final EOS <|im_end|> token is retained intact in both input_ids and supervised labels.
        assert tokenizer.eos_token_id in input_row[:seq_len]
        assert input_row[seq_len - 2] == tokenizer.eos_token_id
        assert label_row[seq_len - 2] == tokenizer.eos_token_id

        # Decode supervised (labels != -100) vs masked (labels == -100) spans from actual batch tensors.
        supervised_ids = [tid for tid, lbl in zip(input_row, label_row) if lbl != -100]
        masked_ids = [tid for tid, lbl in zip(input_row, label_row) if lbl == -100]
        supervised_text = tokenizer.decode(supervised_ids, skip_special_tokens=False)
        masked_text = tokenizer.decode(masked_ids, skip_special_tokens=False)

        # System, user, and <tool_response> tokens MUST be masked (-100) and never supervised.
        for forbidden_sup in (
            "<|im_start|>system",
            "<|im_start|>user",
            "<|im_start|>assistant",
            "<tool_response>",
            "</tool_response>",
        ):
            assert forbidden_sup not in supervised_text

        for msg in sample.messages:
            if msg.role in ("system", "user", "tool") and msg.content:
                assert msg.content in masked_text
                assert msg.content not in supervised_text
            if msg.role == "tool":
                assert "<tool_response>" in masked_text
                assert "</tool_response>" in masked_text

        # Assistant thinking, final answer, and XML tool calls MUST be supervised (!= -100).
        assistant_msgs = [m for m in sample.messages if m.role == "assistant"]
        assert assistant_msgs
        for msg in assistant_msgs:
            if msg.content:
                assert msg.content in supervised_text
            if sample.enable_thinking and msg.thinking:
                assert "<think>" in supervised_text
                assert msg.thinking in supervised_text
                assert "</think>" in supervised_text
            if not sample.enable_thinking:
                assert "<think>" not in supervised_text
                assert "</think>" not in supervised_text
            for tc in msg.tool_calls:
                assert "<tool_call>" in supervised_text
                assert f"<function={tc.name}>" in supervised_text
                for param_key in tc.arguments:
                    assert f"<parameter={param_key}>" in supervised_text
                assert "</tool_call>" in supervised_text

        # Round-trip XML tool_calls directly from decoded supervised labels.
        expected_calls = [tc for m in assistant_msgs for tc in m.tool_calls]
        if expected_calls:
            parsed_calls = parse_qwen38_tool_calls(supervised_text)
            assert [(c.name, c.arguments) for c in parsed_calls] == [
                (tc.name, tc.arguments) for tc in expected_calls
            ]


def _restore_perturbed_probe_from_checkpoint(
    ckpt_dir: Path,
    *,
    vocab_size: int,
    run_config: RunConfig,
    fill_value: float,
    total_steps: int,
) -> tuple[_HybridQwen38MiniModel, dict[str, object]]:
    """Create a perturbed hybrid LoRA model and restore it from `ckpt_dir`."""
    probe, _, _, _ = _build_initialized_hybrid_lora_model(
        vocab_size=vocab_size,
        run_config=run_config,
        seed=1234,
    )
    with torch.no_grad():
        for param in probe.parameters():
            if param.requires_grad:
                param.fill_(fill_value)
    optimizer = torch.optim.AdamW(
        [p for p in probe.parameters() if p.requires_grad],
        lr=run_config.stage.learning_rate,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    state = load_full_checkpoint(ckpt_dir, probe, optimizer, scheduler)
    return probe, state


def test_task1_to_task4_end_to_end_integration_gate(tmp_path: Path) -> None:
    # ------------------------------------------------------------------
    # 1. Load shipped configs (Task 1) -> Generate -> Build -> Reload (Task 2)
    #    -> Unwrap processor + Validate + Tokenize (Task 3)
    # ------------------------------------------------------------------
    run_cfg = load_run_config(
        model_path=CONFIGS_DIR / "models" / "qwen38_27b_official.yaml",
        hardware_path=CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml",
        storage_path=CONFIGS_DIR / "storage" / "drive_primary.yaml",
        data_path=CONFIGS_DIR / "data" / "smoke_local.yaml",
        stage_path=CONFIGS_DIR / "stages" / "sft_smoke.yaml",
    )
    assert isinstance(run_cfg, RunConfig)
    assert run_cfg.stage.max_seq_length == 4096
    assert run_cfg.stage.save_only_model is False

    processor = OfflineQwen38Processor()
    tokenizer = extract_text_tokenizer(processor)
    assert isinstance(tokenizer, OfflineQwen38Tokenizer)
    assert tokenizer is processor.tokenizer

    raw_samples = generate_local_smoke_samples()
    data_out_dir = tmp_path / "data_splits"
    manifest = build_datasets(
        samples=raw_samples,
        config=run_cfg.data,
        token_counter=lambda sample: len(tokenizer.encode(render_qwen38_text(sample)[0])),
        max_seq_length=run_cfg.stage.max_seq_length,
        output_dir=data_out_dir,
    )
    assert isinstance(manifest, DatasetManifest)
    assert manifest.leakage_violations == 0
    assert manifest.thinking_ratio >= run_cfg.data.min_thinking_ratio

    # Reload persisted splits and verify SHA256 + zero split leakage.
    reloaded_splits: dict[str, list[CanonicalSample]] = {}
    for split_name in ("train", "val", "test"):
        split_path = data_out_dir / f"{split_name}.jsonl"
        assert split_path.is_file()
        assert hashlib.sha256(split_path.read_bytes()).hexdigest() == manifest.split_sha256[split_name]
        reloaded_splits[split_name] = [
            CanonicalSample.model_validate_json(line)
            for line in split_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    assert (
        check_split_leakage(
            reloaded_splits["train"], reloaded_splits["val"], reloaded_splits["test"]
        )
        == []
    )

    train_samples = reloaded_splits["train"]
    assert len(train_samples) > 0
    assert any(s.enable_thinking is True for s in train_samples)
    assert any(s.enable_thinking is False for s in train_samples)
    assert any(
        any(m.tool_calls for m in s.messages) and any(m.role == "tool" for m in s.messages)
        for s in train_samples
    )

    # Validate every reloaded sample across train/val/test splits through Task 3's
    # multimodal processor unwrap + 6-check validator + tokenizer.
    for split_name in ("val", "test"):
        for sample in reloaded_splits[split_name]:
            split_val = validate_sample_template(sample, processor, run_cfg.stage.max_seq_length)
            assert split_val.valid is True, (
                f"{split_name}/{sample.sample_id} failed validation: {split_val.errors}"
            )

    tokenized_examples: list[TokenizedExample] = []
    for sample in train_samples:
        val_res = validate_sample_template(sample, processor, run_cfg.stage.max_seq_length)
        assert isinstance(val_res, TemplateValidationResult)
        assert val_res.valid is True, f"{sample.sample_id} failed validation: {val_res.errors}"
        assert val_res.errors == []

        tok_ex = tokenize_sample_with_labels(sample, processor, run_cfg.stage.max_seq_length)
        assert isinstance(tok_ex, TokenizedExample)
        assert tok_ex.truncated is False
        assert tok_ex.supervised_token_count > 0
        assert any(lbl != -100 for lbl in tok_ex.labels)
        tokenized_examples.append(tok_ex)

    # ------------------------------------------------------------------
    # 2. Actual Final Collated Batch Verification (Task 3 PreTokenizedSFTCollator)
    # ------------------------------------------------------------------
    collator = PreTokenizedSFTCollator(pad_token_id=tokenizer.pad_token_id)

    # Build a mixed variable-length batch combining multi-turn XML tool_calls (thinking=True),
    # non-thinking (thinking=False), and single-turn thinking (thinking=True) samples.
    tool_idx = next(
        i
        for i, s in enumerate(train_samples)
        if s.enable_thinking and any(m.tool_calls for m in s.messages)
    )
    nothink_idx = next(i for i, s in enumerate(train_samples) if not s.enable_thinking)
    think_idx = next(
        i
        for i, s in enumerate(train_samples)
        if s.enable_thinking and not any(m.tool_calls for m in s.messages)
    )
    mixed_indices = [nothink_idx, think_idx, tool_idx]
    mixed_samples = [train_samples[i] for i in mixed_indices]
    mixed_examples = [tokenized_examples[i] for i in mixed_indices]
    assert len({len(ex.input_ids) for ex in mixed_examples}) > 1

    mixed_batch = collator(mixed_examples)
    assert any(len(ex.input_ids) < mixed_batch["input_ids"].shape[1] for ex in mixed_examples)
    _assert_collated_batch_contracts(mixed_batch, mixed_samples, mixed_examples, tokenizer)

    # Also collate every reloaded training sample in mini-batches of 4 and verify every row.
    for start in range(0, len(tokenized_examples), 4):
        sub_samples = train_samples[start : start + 4]
        sub_examples = tokenized_examples[start : start + 4]
        sub_batch = collator(sub_examples)
        _assert_collated_batch_contracts(sub_batch, sub_samples, sub_examples, tokenizer)

    # ------------------------------------------------------------------
    # 3. Real Language-Only LoRA & DeltaNet Verification (Task 4)
    # ------------------------------------------------------------------
    micro_cfg = run_cfg.model_copy(
        update={
            "stage": run_cfg.stage.model_copy(
                update={
                    "per_device_train_batch_size": 2,
                    "gradient_accumulation_steps": 2,
                    "learning_rate": 5e-4,
                    "max_steps": 4,
                    "save_steps": 1,
                }
            )
        }
    )

    model_a, discovered, target_regex, report_a = _build_initialized_hybrid_lora_model(
        vocab_size=processor.vocab_size,
        run_config=micro_cfg,
        seed=1234,
    )

    expected_targets = sorted(
        [
            *(f"model.language_model.layers.0.linear_attn.{n}" for n in DELTANET_PROJECTION_NAMES),
            *(f"model.language_model.layers.0.mlp.{n}" for n in MLP_PROJECTION_NAMES),
            *(f"model.language_model.layers.1.self_attn.{n}" for n in ATTENTION_PROJECTION_NAMES),
            *(f"model.language_model.layers.1.mlp.{n}" for n in MLP_PROJECTION_NAMES),
            *(f"model.language_model.layers.2.linear_attn.{n}" for n in DELTANET_PROJECTION_NAMES),
            *(f"model.language_model.layers.2.mlp.{n}" for n in MLP_PROJECTION_NAMES),
            *(f"model.language_model.layers.3.self_attn.{n}" for n in ATTENTION_PROJECTION_NAMES),
            *(f"model.language_model.layers.3.mlp.{n}" for n in MLP_PROJECTION_NAMES),
        ]
    )
    assert discovered == expected_targets
    assert target_regex != "all-linear"
    for forbidden_path in (
        "visual.blocks.0.attn.out_proj",
        "visual.blocks.0.attn.qkv",
        "visual.merger.proj",
        "model.language_model.embed_tokens",
        "lm_head",
        "model.language_model.layers.0.linear_attn.conv1d",
        "model.language_model.layers.2.linear_attn.conv1d",
    ):
        assert forbidden_path not in discovered
        assert re.fullmatch(target_regex, forbidden_path) is None
        assert re.search(target_regex, forbidden_path) is None

    # Verify UnslothBackend.build_peft_kwargs produces identical regex & vision=False guardrails.
    probe_base = _HybridQwen38MiniModel(vocab_size=processor.vocab_size, hidden_size=16)
    peft_kwargs, backend_discovered = UnslothBackend().build_peft_kwargs(probe_base, micro_cfg)
    assert backend_discovered == discovered
    assert peft_kwargs["target_modules"] == target_regex
    assert peft_kwargs["target_modules"] != "all-linear"
    assert peft_kwargs["finetune_vision_layers"] is False

    assert report_a.vision_trainable_params == []
    assert report_a.deltanet_layers_covered == [0, 2]
    assert report_a.attention_layers_covered == [1, 3]
    assert report_a.mlp_layers_covered == [0, 1, 2, 3]
    assert 0 < report_a.trainable_param_count < report_a.total_param_count
    for param_name in report_a.trainable_param_names:
        lowered = param_name.lower()
        assert not any(sub in lowered for sub in VISION_FORBIDDEN_SUBSTRINGS)
        assert not any(sub in lowered for sub in EMBED_HEAD_SKIP_SUBSTRINGS)
        assert "conv1d" not in lowered

    # Verify a real collated batch drives gradients ONLY into language-subtree LoRA params
    # (including DeltaNet layers 0 & 2) and leaves vision/embed/lm_head/conv1d untouched.
    grad_probe, _, _, _ = _build_initialized_hybrid_lora_model(
        vocab_size=processor.vocab_size,
        run_config=micro_cfg,
        seed=1234,
    )
    grad_probe.train()
    probe_out = grad_probe(**mixed_batch)
    assert probe_out.loss.ndim == 0 and torch.isfinite(probe_out.loss)
    probe_out.loss.backward()
    deltanet_grads_seen: set[int] = set()
    for p_name, p in grad_probe.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all()
            if ".linear_attn." in p_name:
                layer_idx = int(p_name.split(".layers.", 1)[1].split(".", 1)[0])
                deltanet_grads_seen.add(layer_idx)
        else:
            assert p.grad is None
    assert deltanet_grads_seen == {0, 2}

    # Confirm safety verifier rejects a vision parameter leak on the hybrid model.
    grad_probe.visual.blocks[0].attn.out_proj.weight.requires_grad_(True)
    with pytest.raises(LoRACoverageError, match="visual"):
        verify_trainable_parameters(grad_probe, required_deltanet_layers=2)

    # Snapshot initial frozen base + initial trainable LoRA weights to verify later mutations.
    initial_frozen_a = {
        name: param.detach().clone()
        for name, param in model_a.named_parameters()
        if not param.requires_grad
    }
    initial_trainable_a = {
        name: param.detach().clone()
        for name, param in model_a.named_parameters()
        if param.requires_grad
    }

    # ------------------------------------------------------------------
    # 4. End-to-End CPU Micro-Training & Interrupted Resume Equivalence (Task 4)
    # ------------------------------------------------------------------
    # Run A: 4 continuous steps over real tokenized examples from Step 1.
    run_a_dir = tmp_path / "run_continuous"
    res_a = run_cpu_micro_sft(
        model=model_a,
        examples=tokenized_examples,
        pad_token_id=tokenizer.pad_token_id,
        config=micro_cfg,
        work_dir=run_a_dir,
        total_steps=4,
        save_every_steps=1,
    )
    assert isinstance(res_a, SftRunResult)
    assert res_a.global_step == 4
    assert res_a.resumed_from is None
    assert res_a.verification_level == "cpu_micro_test"
    assert [Path(p).name for p in res_a.checkpoint_dirs] == [
        "checkpoint-1",
        "checkpoint-2",
        "checkpoint-3",
        "checkpoint-4",
    ]
    manifest_a = RunManifest.model_validate_json(
        Path(res_a.manifest_path).read_text(encoding="utf-8")
    )
    assert manifest_a.verification_level == "cpu_micro_test"
    assert manifest_a.model_repo == run_cfg.model.repo_id
    assert manifest_a.model_revision == run_cfg.model.revision

    # Verify frozen base/vision weights stayed untouched and trainable LoRA weights actually updated.
    for name, param in model_a.named_parameters():
        if not param.requires_grad:
            assert torch.equal(param.detach(), initial_frozen_a[name])
        else:
            assert not torch.allclose(param.detach(), initial_trainable_a[name])

    # Run B1: 2 steps -> save full checkpoint-2.
    model_b1, _, _, _ = _build_initialized_hybrid_lora_model(
        vocab_size=processor.vocab_size,
        run_config=micro_cfg,
        seed=1234,
    )
    run_b_dir = tmp_path / "run_resumed"
    res_b1 = run_cpu_micro_sft(
        model=model_b1,
        examples=tokenized_examples,
        pad_token_id=tokenizer.pad_token_id,
        config=micro_cfg,
        work_dir=run_b_dir,
        total_steps=4,
        save_every_steps=1,
        stop_at_step=2,
    )
    assert res_b1.global_step == 2
    ckpt_step2 = Path(res_b1.checkpoint_dirs[-1])
    assert ckpt_step2.name == "checkpoint-2"
    for req_file in REQUIRED_CHECKPOINT_FILES:
        assert (ckpt_step2 / req_file).is_file()

    # Run B2: Fresh model with identically initialized frozen base weights + deliberately
    # perturbed trainable LoRA weights -> resume from checkpoint-2 -> finish steps 3 and 4.
    model_b2, _, _, _ = _build_initialized_hybrid_lora_model(
        vocab_size=processor.vocab_size,
        run_config=micro_cfg,
        seed=1234,
    )
    with torch.no_grad():
        for name, param in model_b2.named_parameters():
            if param.requires_grad:
                param.fill_(7.75)
                assert not torch.allclose(param, initial_trainable_a[name])

    res_b2 = run_cpu_micro_sft(
        model=model_b2,
        examples=tokenized_examples,
        pad_token_id=tokenizer.pad_token_id,
        config=micro_cfg,
        work_dir=run_b_dir,
        total_steps=4,
        save_every_steps=1,
        resume_from=ckpt_step2,
    )
    assert res_b2.global_step == 4
    assert res_b2.resumed_from == str(ckpt_step2)
    assert [Path(p).name for p in res_b2.checkpoint_dirs] == [
        "checkpoint-3",
        "checkpoint-4",
    ]

    # Assert exact continuous vs interrupted-resume equivalence on LR, loss, weights, and step-3/4 optimizer state.
    assert torch.isfinite(torch.tensor(res_a.final_loss)) and res_a.final_loss > 0.0
    assert abs(res_a.final_lr - res_b2.final_lr) < 1e-12
    assert abs(res_a.final_loss - res_b2.final_loss) < 1e-5

    for (name_a, param_a), (name_b, param_b) in zip(
        model_a.named_parameters(), model_b2.named_parameters()
    ):
        assert name_a == name_b
        assert torch.allclose(param_a, param_b, atol=1e-5, rtol=1e-5)

    step_states_a: dict[int, dict[str, object]] = {}
    step_exp_avgs_a: dict[int, list[torch.Tensor]] = {}
    for step_idx in (3, 4):
        ckpt_a = run_a_dir / "checkpoints" / f"checkpoint-{step_idx}"
        ckpt_b = run_b_dir / "checkpoints" / f"checkpoint-{step_idx}"
        for req_file in REQUIRED_CHECKPOINT_FILES:
            assert (ckpt_a / req_file).is_file()
            assert (ckpt_b / req_file).is_file()

        opt_a = torch.load(ckpt_a / "optimizer.pt", map_location="cpu", weights_only=True)
        opt_b = torch.load(ckpt_b / "optimizer.pt", map_location="cpu", weights_only=True)
        assert opt_a["state"].keys() == opt_b["state"].keys()
        assert len(opt_a["state"]) == len(initial_trainable_a)
        step_exp_avgs_a[step_idx] = []
        for param_id in opt_a["state"]:
            assert int(opt_a["state"][param_id]["step"]) == step_idx
            assert opt_a["state"][param_id]["step"] == opt_b["state"][param_id]["step"]
            assert torch.allclose(
                opt_a["state"][param_id]["exp_avg"],
                opt_b["state"][param_id]["exp_avg"],
                atol=1e-6,
                rtol=1e-6,
            )
            assert torch.allclose(
                opt_a["state"][param_id]["exp_avg_sq"],
                opt_b["state"][param_id]["exp_avg_sq"],
                atol=1e-6,
                rtol=1e-6,
            )
            step_exp_avgs_a[step_idx].append(opt_a["state"][param_id]["exp_avg"].clone())

        # Also restore step-3 and step-4 checkpoints via public `load_full_checkpoint`
        # into fresh perturbed models to verify adapter weights + trainer_state match.
        probe_a, state_a = _restore_perturbed_probe_from_checkpoint(
            ckpt_a,
            vocab_size=processor.vocab_size,
            run_config=micro_cfg,
            fill_value=-3.5,
            total_steps=4,
        )
        probe_b, state_b = _restore_perturbed_probe_from_checkpoint(
            ckpt_b,
            vocab_size=processor.vocab_size,
            run_config=micro_cfg,
            fill_value=8.5,
            total_steps=4,
        )
        step_states_a[step_idx] = state_a
        assert state_a["global_step"] == state_b["global_step"] == step_idx
        assert state_a["sample_cursor"] == state_b["sample_cursor"]
        assert abs(float(state_a["last_lr"]) - float(state_b["last_lr"])) < 1e-12
        assert abs(float(state_a["last_loss"]) - float(state_b["last_loss"])) < 1e-5

        for (n_a, p_a), (n_b, p_b) in zip(
            probe_a.named_parameters(), probe_b.named_parameters()
        ):
            assert n_a == n_b
            assert torch.allclose(p_a, p_b, atol=1e-5, rtol=1e-5)

    # Confirm steps 3 and 4 genuinely advanced optimizer state, LR, and loss.
    assert step_states_a[3]["last_lr"] != step_states_a[4]["last_lr"]
    assert step_states_a[3]["last_loss"] != step_states_a[4]["last_loss"]
    assert any(
        not torch.allclose(avg3, avg4)
        for avg3, avg4 in zip(step_exp_avgs_a[3], step_exp_avgs_a[4])
    )
