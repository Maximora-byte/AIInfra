from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model
from safetensors.torch import load_file as load_safetensors
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from aiinfra.colab_runners.drive_sync import (
    resolve_and_verify_checkpoint,
    sync_checkpoint_to_drive,
    verify_adapter_only_checkpoint,
)
from aiinfra.config_schema import RunConfig, ShortCompareRules, load_run_config
from aiinfra.data_pipeline import generate_local_smoke_samples
from aiinfra.templates.qwen38 import OfflineQwen38Tokenizer, TokenizedExample, tokenize_sample_with_labels
from aiinfra.training.backends import (
    TrainableParamReport,
    build_language_lora_target_regex,
    discover_language_lora_targets,
    verify_trainable_parameters,
)
from aiinfra.training.sft import REQUIRED_CHECKPOINT_FILES, SftRunResult, run_sft

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"


def _build_in_memory_fast_tokenizer() -> PreTrainedTokenizerFast:
    """Build a real PreTrainedTokenizerFast purely in memory covering OfflineQwen38Tokenizer IDs."""
    vocab = {f"<tok_{i}>": i for i in range(320)}
    vocab["<|endoftext|>"] = vocab.pop("<tok_256>")
    vocab["<|im_end|>"] = vocab.pop("<tok_258>")
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<tok_0>"))
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
    )


class _TinyRealQwen2HybridBackend:
    """In-memory test backend returning a real Qwen2ForCausalLM + real PEFT LoRA (zero downloads)."""

    name = "hf"

    def __init__(self, *, seed: int = 1234, corrupt_lora_fill: float | None = None) -> None:
        self.seed = seed
        self.corrupt_lora_fill = corrupt_lora_fill
        self._tokenizer = _build_in_memory_fast_tokenizer()

    def load_model_and_tokenizer(self, config: RunConfig) -> tuple[Any, Any]:
        del config
        torch.manual_seed(self.seed)
        qcfg = Qwen2Config(
            vocab_size=320,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            pad_token_id=self._tokenizer.pad_token_id,
            eos_token_id=self._tokenizer.eos_token_id,
        )
        model = Qwen2ForCausalLM(qcfg)

        # Attach frozen vision leaf-name collision + real DeltaNet-named projection wired into forward.
        model.visual = nn.Module()  # type: ignore[attr-defined]
        model.visual.blocks = nn.ModuleList([nn.Module()])  # type: ignore[attr-defined]
        model.visual.blocks[0].attn = nn.Module()  # type: ignore[attr-defined]
        model.visual.blocks[0].attn.out_proj = nn.Linear(32, 32, bias=False)  # type: ignore[attr-defined]
        for param in model.visual.parameters():
            param.requires_grad_(False)

        layer0 = model.model.layers[0]
        layer0.linear_attn = nn.Module()  # type: ignore[attr-defined]
        layer0.linear_attn.in_proj_qkv = nn.Linear(32, 32, bias=False)  # type: ignore[attr-defined]

        def _deltanet_hook(module: nn.Module, inputs: Any, output: torch.Tensor) -> torch.Tensor:
            del inputs
            return output + 0.05 * module.linear_attn.in_proj_qkv(output)

        layer0.register_forward_hook(_deltanet_hook)
        return model, SimpleNamespace(tokenizer=self._tokenizer)

    def apply_lora(
        self, model: Any, config: RunConfig
    ) -> tuple[Any, list[str], TrainableParamReport]:
        torch.manual_seed(self.seed)
        discovered = discover_language_lora_targets(model)
        assert any("linear_attn.in_proj_qkv" in path for path in discovered)
        assert not any("visual" in path for path in discovered)
        target_regex = build_language_lora_target_regex(discovered)
        peft_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=4,
            lora_alpha=8,
            lora_dropout=config.stage.lora_dropout,
            target_modules=target_regex,
            bias="none",
        )
        peft_model = get_peft_model(model, peft_cfg)
        if self.corrupt_lora_fill is not None:
            with torch.no_grad():
                for param in peft_model.parameters():
                    if param.requires_grad:
                        param.fill_(self.corrupt_lora_fill)
        report = verify_trainable_parameters(peft_model, required_deltanet_layers=1)
        return peft_model, discovered, report


def _build_run_config(*, max_steps: int, save_steps: int) -> RunConfig:
    cfg = load_run_config(
        model_path=CONFIGS_DIR / "models" / "qwen38_27b_official.yaml",
        hardware_path=CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml",
        storage_path=CONFIGS_DIR / "storage" / "drive_primary.yaml",
        data_path=CONFIGS_DIR / "data" / "smoke_local.yaml",
        stage_path=CONFIGS_DIR / "stages" / "sft_smoke.yaml",
    )
    return cfg.model_copy(
        update={
            "stage": cfg.stage.model_copy(
                update={
                    "per_device_train_batch_size": 2,
                    "gradient_accumulation_steps": 1,
                    "learning_rate": 5e-4,
                    "max_steps": max_steps,
                    "save_steps": save_steps,
                }
            )
        }
    )


def _build_examples() -> tuple[list[TokenizedExample], list[TokenizedExample], int]:
    tok = OfflineQwen38Tokenizer()
    all_samples = generate_local_smoke_samples()
    train_examples = [tokenize_sample_with_labels(s, tok, max_seq_length=512) for s in all_samples[:4]]
    eval_examples = [tokenize_sample_with_labels(s, tok, max_seq_length=512) for s in all_samples[4:6]]
    return train_examples, eval_examples, tok.pad_token_id


def test_real_run_sft_with_trl_sfttrainer_checkpoint_drive_verify_and_resume(tmp_path: Path) -> None:
    train_examples, eval_examples, pad_token_id = _build_examples()
    cfg_2 = _build_run_config(max_steps=2, save_steps=2)

    callback_events: list[tuple[Path, int, set[str]]] = []
    drive_run = tmp_path / "drive" / "checkpoints" / "sft_smoke"

    def _on_ckpt_saved(ckpt_dir: Path, step: int) -> None:
        # _PostCheckpointCallback must fire ONLY AFTER Trainer wrote all required checkpoint files.
        present = {p.name for p in ckpt_dir.iterdir() if p.is_file()}
        for required in REQUIRED_CHECKPOINT_FILES:
            assert required in present, f"Missing {required!r} when callback fired at step {step}"
        verify_adapter_only_checkpoint(ckpt_dir)
        callback_events.append((ckpt_dir, step, present))
        sync_checkpoint_to_drive(
            local_ckpt_dir=ckpt_dir,
            drive_run_dir=drive_run,
            base_repo_id=cfg_2.model.repo_id,
            base_revision=cfg_2.model.revision,
            config_sha256="a" * 64,
            dataset_sha256="b" * 64,
            step=step,
        )

    # 1. Run production run_sft for 2 steps -> real SFTTrainer writes checkpoint-2
    res_2 = run_sft(
        config=cfg_2,
        train_examples=train_examples,
        eval_examples=eval_examples,
        work_dir=tmp_path / "work_2to4",
        pad_token_id=pad_token_id,
        on_checkpoint_saved=_on_ckpt_saved,
        backend=_TinyRealQwen2HybridBackend(seed=1234),
    )
    assert isinstance(res_2, SftRunResult)
    assert res_2.global_step == 2
    assert len(callback_events) == 1
    assert callback_events[0][1] == 2

    ckpt_2 = Path(res_2.checkpoint_dirs[-1])
    assert ckpt_2.name == "checkpoint-2"
    for required in REQUIRED_CHECKPOINT_FILES:
        assert (ckpt_2 / required).is_file()
    hashes_2 = verify_adapter_only_checkpoint(ckpt_2)
    assert "adapter_model.safetensors" in hashes_2

    restored_drive_ckpt2 = resolve_and_verify_checkpoint(
        drive_run_dir=drive_run,
        expected_base_revision=cfg_2.model.revision,
        expected_config_sha256="a" * 64,
        expected_dataset_sha256="b" * 64,
    )
    assert restored_drive_ckpt2 == drive_run / "checkpoint-2"

    # 2. Resume production run_sft(..., resume_from=ckpt_2) to max_steps=4
    cfg_4 = _build_run_config(max_steps=4, save_steps=2)
    res_4 = run_sft(
        config=cfg_4,
        train_examples=train_examples,
        eval_examples=eval_examples,
        work_dir=tmp_path / "work_2to4",
        pad_token_id=pad_token_id,
        resume_from=restored_drive_ckpt2,
        on_checkpoint_saved=_on_ckpt_saved,
        backend=_TinyRealQwen2HybridBackend(seed=1234),
    )
    assert res_4.global_step == 4
    assert res_4.resumed_from == str(restored_drive_ckpt2)
    assert [step for _, step, _ in callback_events] == [2, 4]

    ckpt_4 = Path(res_4.checkpoint_dirs[-1])
    assert ckpt_4.name == "checkpoint-4"
    verify_adapter_only_checkpoint(ckpt_4)

    state_4 = json.loads((ckpt_4 / "trainer_state.json").read_text(encoding="utf-8"))
    assert state_4["global_step"] == 4
    logged_steps = [entry["step"] for entry in state_4["log_history"] if "loss" in entry]
    assert logged_steps == [1, 2, 3, 4]

    opt_4 = torch.load(ckpt_4 / "optimizer.pt", map_location="cpu", weights_only=True)
    assert len(opt_4["state"]) > 0
    assert all(int(st["step"]) == 4 for st in opt_4["state"].values())


def test_real_run_sft_continuous_vs_interrupted_resume_equivalence(tmp_path: Path) -> None:
    train_examples, eval_examples, pad_token_id = _build_examples()
    cfg_4 = _build_run_config(max_steps=4, save_steps=2)

    # (A) Continuous 4-step production run_sft
    res_cont = run_sft(
        config=cfg_4,
        train_examples=train_examples,
        eval_examples=eval_examples,
        work_dir=tmp_path / "work_continuous",
        pad_token_id=pad_token_id,
        backend=_TinyRealQwen2HybridBackend(seed=1234),
    )
    assert res_cont.global_step == 4
    ckpt_cont_4 = Path(res_cont.checkpoint_dirs[-1])
    assert ckpt_cont_4.name == "checkpoint-4"

    # (B1) Interrupted at step 2 with identical 4-step schedule -> checkpoint-2
    res_b1 = run_sft(
        config=cfg_4,
        train_examples=train_examples,
        eval_examples=eval_examples,
        work_dir=tmp_path / "work_resumed",
        pad_token_id=pad_token_id,
        backend=_TinyRealQwen2HybridBackend(seed=1234),
        stop_at_step=2,
    )
    assert res_b1.global_step == 2
    ckpt_b1_2 = Path(res_b1.checkpoint_dirs[-1])
    assert ckpt_b1_2.name == "checkpoint-2"
    verify_adapter_only_checkpoint(ckpt_b1_2)

    # (B2) Resume from checkpoint-2 on deliberately corrupted LoRA weights (9.99)
    # so Trainer must restore adapter weights, optimizer, scheduler, and RNG from checkpoint-2
    res_b2 = run_sft(
        config=cfg_4,
        train_examples=train_examples,
        eval_examples=eval_examples,
        work_dir=tmp_path / "work_resumed",
        pad_token_id=pad_token_id,
        resume_from=ckpt_b1_2,
        backend=_TinyRealQwen2HybridBackend(seed=1234, corrupt_lora_fill=9.99),
    )
    assert res_b2.global_step == 4
    assert res_b2.resumed_from == str(ckpt_b1_2)
    ckpt_b2_4 = Path(res_b2.checkpoint_dirs[-1])
    assert ckpt_b2_4.name == "checkpoint-4"

    # Compare continuous vs 2+2 resumed: log_history (loss & LR per step), final adapter weights, and optimizer state
    state_cont = json.loads((ckpt_cont_4 / "trainer_state.json").read_text(encoding="utf-8"))
    state_res = json.loads((ckpt_b2_4 / "trainer_state.json").read_text(encoding="utf-8"))
    cont_entries = [e for e in state_cont["log_history"] if "loss" in e]
    res_entries = [e for e in state_res["log_history"] if "loss" in e]
    assert [e["step"] for e in cont_entries] == [1, 2, 3, 4]
    assert [e["step"] for e in res_entries] == [1, 2, 3, 4]
    for e_c, e_r in zip(cont_entries, res_entries):
        assert e_c["step"] == e_r["step"]
        assert abs(float(e_c["loss"]) - float(e_r["loss"])) < 1e-6
        assert abs(float(e_c["learning_rate"]) - float(e_r["learning_rate"])) < 1e-12

    assert abs(res_cont.final_lr - res_b2.final_lr) < 1e-12

    weights_cont = load_safetensors(str(ckpt_cont_4 / "adapter_model.safetensors"))
    weights_res = load_safetensors(str(ckpt_b2_4 / "adapter_model.safetensors"))
    assert set(weights_cont.keys()) == set(weights_res.keys())
    assert any("linear_attn.in_proj_qkv" in k for k in weights_cont.keys())
    for key in weights_cont:
        assert torch.allclose(weights_cont[key], weights_res[key], atol=1e-6, rtol=1e-6)

    opt_cont = torch.load(ckpt_cont_4 / "optimizer.pt", map_location="cpu", weights_only=True)
    opt_res = torch.load(ckpt_b2_4 / "optimizer.pt", map_location="cpu", weights_only=True)
    assert opt_cont["state"].keys() == opt_res["state"].keys()
    for param_id in opt_cont["state"]:
        assert int(opt_cont["state"][param_id]["step"]) == 4
        assert int(opt_res["state"][param_id]["step"]) == 4
        assert torch.allclose(
            opt_cont["state"][param_id]["exp_avg"],
            opt_res["state"][param_id]["exp_avg"],
            atol=1e-6,
            rtol=1e-6,
        )
        assert torch.allclose(
            opt_cont["state"][param_id]["exp_avg_sq"],
            opt_res["state"][param_id]["exp_avg_sq"],
            atol=1e-6,
            rtol=1e-6,
        )


def test_real_run_sft_enforces_short_compare_max_token_budget_and_resume(tmp_path: Path) -> None:
    from aiinfra.training.manifest import RunManifest

    train_examples, eval_examples, pad_token_id = _build_examples()
    # Deterministic per-example non-padding tokens -> measure 1 step and 2 steps under real SFTTrainer.
    cfg_measure = _build_run_config(max_steps=2, save_steps=50)
    res_two_steps = run_sft(
        config=cfg_measure,
        train_examples=train_examples,
        eval_examples=eval_examples,
        work_dir=tmp_path / "measure_2",
        pad_token_id=pad_token_id,
        backend=_TinyRealQwen2HybridBackend(seed=1234),
    )
    assert res_two_steps.global_step == 2
    assert res_two_steps.stopped_by_token_budget is False
    assert res_two_steps.tokens_trained > 0

    cfg_one_step = _build_run_config(max_steps=1, save_steps=1)
    res_one_step = run_sft(
        config=cfg_one_step,
        train_examples=train_examples,
        eval_examples=eval_examples,
        work_dir=tmp_path / "measure_1",
        pad_token_id=pad_token_id,
        backend=_TinyRealQwen2HybridBackend(seed=1234),
    )
    assert 0 < res_one_step.tokens_trained < res_two_steps.tokens_trained

    # Configure max_steps=10 and save_steps=50, with max_token_budget between step 1 and step 2 tokens.
    budget = res_one_step.tokens_trained + 1
    assert budget <= res_two_steps.tokens_trained
    rules = ShortCompareRules(
        identical_eval_suite="configs/eval/eval_v1.yaml",
        max_train_samples=100,
        max_token_budget=budget,
        max_eval_new_tokens=64,
        seed=42,
        weights={"coding": 1.0},
    )
    cfg_budget = _build_run_config(max_steps=10, save_steps=50)
    cfg_budget = cfg_budget.model_copy(
        update={"stage": cfg_budget.stage.model_copy(update={"short_compare_rules": rules})}
    )

    res_budget = run_sft(
        config=cfg_budget,
        train_examples=train_examples,
        eval_examples=eval_examples,
        work_dir=tmp_path / "budget_stop",
        pad_token_id=pad_token_id,
        backend=_TinyRealQwen2HybridBackend(seed=1234),
    )
    assert res_budget.global_step == 2
    assert res_budget.stopped_by_token_budget is True
    assert res_budget.tokens_trained == res_two_steps.tokens_trained
    assert res_budget.tokens_trained >= budget
    assert len(res_budget.checkpoint_dirs) == 1
    assert Path(res_budget.checkpoint_dirs[-1]).name == "checkpoint-2"
    manifest = RunManifest.model_validate_json(
        Path(res_budget.manifest_path).read_text(encoding="utf-8")
    )
    assert manifest.tokens_trained == res_budget.tokens_trained

    # Resume from step-1 checkpoint under the same token budget -> accumulates step-1 + step-2 tokens and stops at step 2.
    cfg_resume_seed = _build_run_config(max_steps=10, save_steps=1)
    res_step1 = run_sft(
        config=cfg_resume_seed,
        train_examples=train_examples,
        eval_examples=eval_examples,
        work_dir=tmp_path / "budget_resume",
        pad_token_id=pad_token_id,
        backend=_TinyRealQwen2HybridBackend(seed=1234),
        stop_at_step=1,
    )
    ckpt_1 = Path(res_step1.checkpoint_dirs[-1])
    assert ckpt_1.name == "checkpoint-1"

    res_resumed_budget = run_sft(
        config=cfg_budget,
        train_examples=train_examples,
        eval_examples=eval_examples,
        work_dir=tmp_path / "budget_resume",
        pad_token_id=pad_token_id,
        resume_from=ckpt_1,
        backend=_TinyRealQwen2HybridBackend(seed=1234),
    )
    assert res_resumed_budget.global_step == 2
    assert res_resumed_budget.stopped_by_token_budget is True
    assert res_resumed_budget.tokens_trained == res_two_steps.tokens_trained


def test_real_run_sft_short_circuits_when_resumed_checkpoint_reached_token_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transformers import Trainer
    from aiinfra.training.manifest import RunManifest

    train_examples, eval_examples, pad_token_id = _build_examples()
    cfg_seed = _build_run_config(max_steps=4, save_steps=1)
    res_step2 = run_sft(
        config=cfg_seed,
        train_examples=train_examples,
        eval_examples=eval_examples,
        work_dir=tmp_path / "seed_work",
        pad_token_id=pad_token_id,
        backend=_TinyRealQwen2HybridBackend(seed=1234),
        stop_at_step=2,
    )
    ckpt_2 = Path(res_step2.checkpoint_dirs[-1])
    prior_step = res_step2.global_step
    prior_tokens = res_step2.tokens_trained
    assert prior_step == 2
    assert prior_tokens > 0
    ckpt_state = json.loads((ckpt_2 / "trainer_state.json").read_text(encoding="utf-8"))
    assert ckpt_state["num_input_tokens_seen"] == prior_tokens

    # Resume with max_token_budget already reached (== prior_tokens) -> must short-circuit with 0 optimizer steps.
    rules = ShortCompareRules(
        identical_eval_suite="configs/eval/eval_v1.yaml",
        max_train_samples=100,
        max_token_budget=prior_tokens,
        max_eval_new_tokens=64,
        seed=42,
        weights={"coding": 1.0},
    )
    cfg_budget = _build_run_config(max_steps=10, save_steps=1)
    cfg_budget = cfg_budget.model_copy(
        update={"stage": cfg_budget.stage.model_copy(update={"short_compare_rules": rules})}
    )

    optimizer_steps = 0
    orig_opt_step = torch.optim.AdamW.step

    def _counting_opt_step(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal optimizer_steps
        optimizer_steps += 1
        return orig_opt_step(self, *args, **kwargs)

    trainer_train_calls = 0
    orig_trainer_train = Trainer.train

    def _counting_trainer_train(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal trainer_train_calls
        trainer_train_calls += 1
        return orig_trainer_train(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", _counting_opt_step)
    monkeypatch.setattr(Trainer, "train", _counting_trainer_train)

    saved_events: list[tuple[Path, int]] = []
    res_short = run_sft(
        config=cfg_budget,
        train_examples=train_examples,
        eval_examples=eval_examples,
        work_dir=tmp_path / "resume_already_done",
        pad_token_id=pad_token_id,
        resume_from=ckpt_2,
        on_checkpoint_saved=lambda p, s: saved_events.append((p, s)),
        backend=_TinyRealQwen2HybridBackend(seed=1234),
    )

    assert optimizer_steps == 0
    assert trainer_train_calls == 0
    assert saved_events == []
    assert res_short.global_step == prior_step
    assert res_short.tokens_trained == prior_tokens
    assert res_short.stopped_by_token_budget is True
    assert res_short.resumed_from == str(ckpt_2)
    assert res_short.checkpoint_dirs == []
    assert Path(res_short.manifest_path).is_file()
    manifest = RunManifest.model_validate_json(
        Path(res_short.manifest_path).read_text(encoding="utf-8")
    )
    assert manifest.tokens_trained == prior_tokens

    # Also verify resuming a checkpoint with num_input_tokens_seen == 0 under token_budget
    # records num_input_tokens_seen cleanly when saved and ignores skipped-batch collator counts.
    legacy_ckpt = tmp_path / "legacy_ckpt" / "checkpoint-1"
    res_step1 = run_sft(
        config=cfg_seed,
        train_examples=train_examples,
        eval_examples=eval_examples,
        work_dir=tmp_path / "legacy_seed",
        pad_token_id=pad_token_id,
        backend=_TinyRealQwen2HybridBackend(seed=1234),
        stop_at_step=1,
    )
    import shutil

    shutil.copytree(res_step1.checkpoint_dirs[-1], legacy_ckpt)
    legacy_state_path = legacy_ckpt / "trainer_state.json"
    legacy_state = json.loads(legacy_state_path.read_text(encoding="utf-8"))
    legacy_state["num_input_tokens_seen"] = 0
    legacy_state_path.write_text(json.dumps(legacy_state, indent=2), encoding="utf-8")

    step2_only_tokens = prior_tokens - res_step1.tokens_trained
    rules_after_legacy = rules.model_copy(update={"max_token_budget": step2_only_tokens})
    cfg_legacy_resume = cfg_budget.model_copy(
        update={"stage": cfg_budget.stage.model_copy(update={"short_compare_rules": rules_after_legacy})}
    )
    res_legacy_resume = run_sft(
        config=cfg_legacy_resume,
        train_examples=train_examples,
        eval_examples=eval_examples,
        work_dir=tmp_path / "legacy_resume_work",
        pad_token_id=pad_token_id,
        resume_from=legacy_ckpt,
        backend=_TinyRealQwen2HybridBackend(seed=1234),
    )
    assert res_legacy_resume.global_step == 2
    assert res_legacy_resume.stopped_by_token_budget is True
    assert res_legacy_resume.tokens_trained == step2_only_tokens
    saved_legacy_state = json.loads(
        (Path(res_legacy_resume.checkpoint_dirs[-1]) / "trainer_state.json").read_text(encoding="utf-8")
    )
    assert saved_legacy_state["num_input_tokens_seen"] == step2_only_tokens


