from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from aiinfra.config_schema import RunConfig, ShortCompareRules, StageConfig, load_run_config
from aiinfra.data_pipeline.schema import CanonicalSample, ChatMessage
from aiinfra.templates.qwen38 import OfflineQwen38Tokenizer, TokenizedExample, tokenize_sample_with_labels
from aiinfra.training.backends import (
    ATTENTION_PROJECTION_NAMES,
    DELTANET_PROJECTION_NAMES,
    EMBED_HEAD_SKIP_SUBSTRINGS,
    MLP_PROJECTION_NAMES,
    VISION_FORBIDDEN_SUBSTRINGS,
    HuggingFaceBackend,
    LoRACoverageError,
    TrainableParamReport,
    TrainingBackend,
    UnslothBackend,
    build_language_lora_target_regex,
    discover_language_lora_targets,
    get_backend,
    verify_trainable_parameters,
)
from aiinfra.training.dpo import run_dpo
from aiinfra.training.grpo import (
    CompositeCodeSecurityReward,
    RewardResult,
    VerifiableRewardFn,
    run_grpo,
)
from aiinfra.training.manifest import RunManifest, build_run_manifest, write_run_manifest
from aiinfra.training.sft import (
    ADAPTER_WEIGHT_CANDIDATES,
    REQUIRED_CHECKPOINT_FILES,
    SftRunResult,
    load_full_checkpoint,
    run_cpu_micro_sft,
    run_sft,
    save_full_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"


class _LoRALinear(nn.Module):
    """Frozen linear base with optional trainable rank-r LoRA adapter."""

    def __init__(self, in_features: int, out_features: int, rank: int = 2, enable_lora: bool = True) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        self.base.weight.requires_grad_(False)
        self.enable_lora = enable_lora
        if enable_lora:
            self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.02)
            self.lora_B = nn.Parameter(torch.randn(out_features, rank) * 0.02)
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.enable_lora and self.lora_A is not None and self.lora_B is not None:
            out = out + (x @ self.lora_A.t()) @ self.lora_B.t()
        return out


class _TinyHybridInnerModel(nn.Module):
    """Miniature Qwen3.8-shaped model containing Vision + Language (DeltaNet + Attn + MLP)."""

    def __init__(self, vocab_size: int = 320, hidden_size: int = 16, include_lora: bool = True) -> None:
        super().__init__()
        # Vision subtree including a deliberate leaf-name collision (`out_proj`).
        self.visual = nn.Module()
        self.visual.blocks = nn.ModuleList([nn.Module()])
        self.visual.blocks[0].attn = nn.Module()
        self.visual.blocks[0].attn.qkv = nn.Linear(hidden_size, hidden_size, bias=False)
        self.visual.blocks[0].attn.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.visual.blocks[0].attn.qkv.weight.requires_grad_(False)
        self.visual.blocks[0].attn.out_proj.weight.requires_grad_(False)
        self.visual.merger = nn.Module()
        self.visual.merger.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.visual.merger.proj.weight.requires_grad_(False)

        # Language subtree mirroring Qwen3.8 `model.language_model.layers.*`.
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.model.language_model.embed_tokens.weight.requires_grad_(False)

        layer0 = nn.Module()
        layer0.linear_attn = nn.Module()
        if include_lora:
            layer0.linear_attn.in_proj_qkv = _LoRALinear(hidden_size, hidden_size)
            layer0.linear_attn.in_proj_z = _LoRALinear(hidden_size, hidden_size)
            layer0.linear_attn.in_proj_a = _LoRALinear(hidden_size, hidden_size)
            layer0.linear_attn.in_proj_b = _LoRALinear(hidden_size, hidden_size)
            layer0.linear_attn.ba_proj = _LoRALinear(hidden_size, hidden_size)
            layer0.linear_attn.out_proj = _LoRALinear(hidden_size, hidden_size)
        else:
            for name in DELTANET_PROJECTION_NAMES:
                lin = nn.Linear(hidden_size, hidden_size, bias=False)
                lin.weight.requires_grad_(False)
                setattr(layer0.linear_attn, name, lin)
        layer0.linear_attn.conv1d = nn.Conv1d(hidden_size, hidden_size, kernel_size=1)
        for p in layer0.linear_attn.conv1d.parameters():
            p.requires_grad_(False)

        layer0.mlp = nn.Module()
        for name in MLP_PROJECTION_NAMES:
            mod = _LoRALinear(hidden_size, hidden_size) if include_lora else nn.Linear(hidden_size, hidden_size, bias=False)
            if not include_lora:
                mod.weight.requires_grad_(False)
            setattr(layer0.mlp, name, mod)

        layer1 = nn.Module()
        layer1.self_attn = nn.Module()
        for name in ATTENTION_PROJECTION_NAMES:
            mod = _LoRALinear(hidden_size, hidden_size) if include_lora else nn.Linear(hidden_size, hidden_size, bias=False)
            if not include_lora:
                mod.weight.requires_grad_(False)
            setattr(layer1.self_attn, name, mod)

        layer1.mlp = nn.Module()
        for name in MLP_PROJECTION_NAMES:
            mod = _LoRALinear(hidden_size, hidden_size) if include_lora else nn.Linear(hidden_size, hidden_size, bias=False)
            if not include_lora:
                mod.weight.requires_grad_(False)
            setattr(layer1.mlp, name, mod)

        self.model.language_model.layers = nn.ModuleList([layer0, layer1])
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight.requires_grad_(False)
        self.dropout = nn.Dropout(p=0.1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        del attention_mask
        h = self.model.language_model.embed_tokens(input_ids)
        h = self.dropout(h)

        l0 = self.model.language_model.layers[0]
        dn = (
            l0.linear_attn.in_proj_qkv(h)
            + l0.linear_attn.in_proj_z(h)
            + l0.linear_attn.in_proj_a(h)
            + l0.linear_attn.in_proj_b(h)
            + l0.linear_attn.ba_proj(h)
        )
        h = h + torch.tanh(l0.linear_attn.out_proj(dn))
        h = h + l0.mlp.down_proj(F.silu(l0.mlp.gate_proj(h)) * l0.mlp.up_proj(h))

        l1 = self.model.language_model.layers[1]
        attn = (
            l1.self_attn.q_proj(h)
            + l1.self_attn.k_proj(h)
            + l1.self_attn.v_proj(h)
        )
        h = h + l1.self_attn.o_proj(torch.tanh(attn))
        h = h + l1.mlp.down_proj(F.silu(l1.mlp.gate_proj(h)) * l1.mlp.up_proj(h))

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


def _build_test_run_config(stage_file: str = "sft_smoke.yaml") -> RunConfig:
    return load_run_config(
        model_path=CONFIGS_DIR / "models" / "qwen38_27b_official.yaml",
        hardware_path=CONFIGS_DIR / "hardware" / "g4_96gb_bf16.yaml",
        storage_path=CONFIGS_DIR / "storage" / "drive_primary.yaml",
        data_path=CONFIGS_DIR / "data" / "smoke_local.yaml",
        stage_path=CONFIGS_DIR / "stages" / stage_file,
    )


def _build_tokenized_micro_examples(count: int = 4) -> tuple[list[TokenizedExample], int]:
    tokenizer = OfflineQwen38Tokenizer()
    examples: list[TokenizedExample] = []
    for idx in range(count):
        sample = CanonicalSample(
            sample_id=f"micro-{idx}",
            group_id=f"grp-{idx}",
            source_repo="local/micro-sft",
            source_revision="f8da4afee6ecfe80f98795d2685d1569a5a74a57",
            domain="security_code",
            enable_thinking=(idx % 2 == 0),
            messages=[
                ChatMessage(role="system", content="You are a careful security auditor."),
                ChatMessage(role="user", content=f"Check buffer index {idx} for bounds."),
                ChatMessage(
                    role="assistant",
                    thinking=f"Inspecting index {idx} bounds condition." if idx % 2 == 0 else None,
                    content=f"Validate index {idx} < len(buf) before indexing.",
                ),
            ],
        )
        ex = tokenize_sample_with_labels(sample, tokenizer, max_seq_length=512)
        assert ex.supervised_token_count > 0
        examples.append(ex)
    return examples, tokenizer.pad_token_id


def test_discover_language_lora_targets_excludes_vision_and_never_uses_all_linear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _TinyHybridInnerModel(include_lora=False)
    targets = discover_language_lora_targets(model)

    assert isinstance(targets, list)
    assert targets == sorted(targets)
    assert "all-linear" not in targets

    expected_targets = sorted(
        [
            *(f"model.language_model.layers.0.linear_attn.{n}" for n in DELTANET_PROJECTION_NAMES),
            *(f"model.language_model.layers.0.mlp.{n}" for n in MLP_PROJECTION_NAMES),
            *(f"model.language_model.layers.1.self_attn.{n}" for n in ATTENTION_PROJECTION_NAMES),
            *(f"model.language_model.layers.1.mlp.{n}" for n in MLP_PROJECTION_NAMES),
        ]
    )
    assert targets == expected_targets

    # Ensure vision leaf-name collision (`out_proj`), merger, embed, lm_head, and conv1d are absent.
    assert "visual.blocks.0.attn.out_proj" not in targets
    assert "visual.blocks.0.attn.qkv" not in targets
    assert "visual.merger.proj" not in targets
    assert "lm_head" not in targets
    assert "model.language_model.embed_tokens" not in targets
    assert "model.language_model.layers.0.linear_attn.conv1d" not in targets
    for target in targets:
        lowered = target.lower()
        assert not any(sub in lowered for sub in VISION_FORBIDDEN_SUBSTRINGS)
        assert not any(sub in lowered for sub in EMBED_HEAD_SKIP_SUBSTRINGS)

    regex = build_language_lora_target_regex(targets)
    assert regex != "all-linear"
    for target in targets:
        assert re.fullmatch(regex, target) is not None
    for forbidden in (
        "visual.blocks.0.attn.out_proj",
        "visual.blocks.0.attn.qkv",
        "visual.merger.proj",
        "lm_head",
        "model.language_model.embed_tokens",
    ):
        assert re.fullmatch(regex, forbidden) is None
        assert re.search(regex, forbidden) is None

    # Verify UnslothBackend builds explicit language-only kwargs (never "all-linear").
    captured_kwargs: dict[str, object] = {}

    class _FakeFastModel:
        @staticmethod
        def from_pretrained(**kwargs):
            return model, OfflineQwen38Tokenizer()

        @staticmethod
        def get_peft_model(base_model, **kwargs):
            captured_kwargs.update(kwargs)
            return _TinyHybridInnerModel(include_lora=True)

    fake_unsloth = ModuleType("unsloth")
    fake_unsloth.FastModel = _FakeFastModel
    monkeypatch.setitem(sys.modules, "unsloth", fake_unsloth)

    cfg = _build_test_run_config()
    backend = UnslothBackend()
    peft_model, matched, report = backend.apply_lora(model, cfg)
    assert peft_model is not None
    assert matched == targets
    assert captured_kwargs["target_modules"] == regex
    assert captured_kwargs["target_modules"] != "all-linear"
    assert captured_kwargs["finetune_vision_layers"] is False
    assert captured_kwargs["finetune_language_layers"] is True
    assert captured_kwargs["finetune_attention_modules"] is True
    assert captured_kwargs["finetune_mlp_modules"] is True
    assert report.vision_trainable_params == []
    assert report.deltanet_layers_covered == [0]


def test_verify_trainable_parameters_catches_leaked_vision_lora_and_missing_deltanet() -> None:
    clean_model = _TinyHybridInnerModel(include_lora=True)
    report = verify_trainable_parameters(clean_model, required_deltanet_layers=1)
    assert isinstance(report, TrainableParamReport)
    assert report.vision_trainable_params == []
    assert report.deltanet_layers_covered == [0]
    assert report.attention_layers_covered == [1]
    assert report.mlp_layers_covered == [0, 1]
    assert 0 < report.trainable_param_count < report.total_param_count

    # 1) Leaked trainable vision param must raise LoRACoverageError.
    leaked_vision_model = _TinyHybridInnerModel(include_lora=True)
    leaked_vision_model.visual.blocks[0].register_parameter(
        "lora_A", nn.Parameter(torch.ones(2, 16), requires_grad=True)
    )
    with pytest.raises(LoRACoverageError, match="visual"):
        verify_trainable_parameters(leaked_vision_model, required_deltanet_layers=1)

    # 2) Missing DeltaNet coverage must raise LoRACoverageError.
    missing_dn_model = _TinyHybridInnerModel(include_lora=True)
    for name, param in missing_dn_model.named_parameters():
        if "linear_attn" in name:
            param.requires_grad_(False)
    with pytest.raises(LoRACoverageError, match="DeltaNet"):
        verify_trainable_parameters(missing_dn_model, required_deltanet_layers=1)

    # 3) Fewer DeltaNet layers covered than required must raise LoRACoverageError.
    with pytest.raises(LoRACoverageError):
        verify_trainable_parameters(clean_model, required_deltanet_layers=2)


def test_backend_factory_routes_unsloth_and_hf_without_silent_fallback() -> None:
    unsloth_backend = get_backend("unsloth")
    assert isinstance(unsloth_backend, UnslothBackend)
    assert isinstance(unsloth_backend, TrainingBackend)
    assert unsloth_backend.name == "unsloth"

    hf_backend = get_backend("hf")
    assert isinstance(hf_backend, HuggingFaceBackend)
    assert isinstance(hf_backend, TrainingBackend)
    assert hf_backend.name == "hf"

    cfg = _build_test_run_config()
    with pytest.raises(NotImplementedError):
        hf_backend.load_model_and_tokenizer(cfg)
    with pytest.raises(NotImplementedError):
        hf_backend.apply_lora(_TinyHybridInnerModel(), cfg)

    with pytest.raises(ValueError):
        get_backend("unknown_backend")
    with pytest.raises(ValueError):
        get_backend("")


def test_cpu_micro_training_continuous_vs_interrupted_resume_equivalence(tmp_path: Path) -> None:
    cfg = _build_test_run_config()
    # Override stage hyperparameters for fast, deterministic 4-step CPU micro-test.
    cfg = cfg.model_copy(
        update={
            "stage": cfg.stage.model_copy(
                update={
                    "per_device_train_batch_size": 2,
                    "gradient_accumulation_steps": 1,
                    "learning_rate": 1e-3,
                    "max_steps": 4,
                    "save_steps": 2,
                }
            )
        }
    )
    examples, pad_token_id = _build_tokenized_micro_examples(count=4)

    # (A) Continuous 4-step run
    torch.manual_seed(1234)
    model_a = _TinyHybridInnerModel(include_lora=True)
    seen_callbacks_a: list[tuple[int, set[str]]] = []

    def _on_save_a(ckpt_dir: Path, step: int) -> None:
        files = {p.name for p in ckpt_dir.iterdir() if p.is_file()}
        for required in REQUIRED_CHECKPOINT_FILES:
            assert required in files
        seen_callbacks_a.append((step, files))

    res_a = run_cpu_micro_sft(
        model=model_a,
        examples=examples,
        pad_token_id=pad_token_id,
        config=cfg,
        work_dir=tmp_path / "run_continuous",
        total_steps=4,
        save_every_steps=2,
        on_checkpoint_saved=_on_save_a,
    )
    assert isinstance(res_a, SftRunResult)
    assert res_a.execution_mode == "offline_fixture"
    assert res_a.global_step == 4
    assert res_a.resumed_from is None
    assert [step for step, _ in seen_callbacks_a] == [2, 4]

    # (B1) Interrupted run: stop after 2 steps and save full checkpoint
    torch.manual_seed(1234)
    model_b1 = _TinyHybridInnerModel(include_lora=True)
    seen_callbacks_b1: list[int] = []
    res_b1 = run_cpu_micro_sft(
        model=model_b1,
        examples=examples,
        pad_token_id=pad_token_id,
        config=cfg,
        work_dir=tmp_path / "run_resumed",
        total_steps=4,
        save_every_steps=2,
        stop_at_step=2,
        on_checkpoint_saved=lambda ckpt, step: seen_callbacks_b1.append(step),
    )
    assert res_b1.global_step == 2
    assert seen_callbacks_b1 == [2]
    ckpt_2 = Path(res_b1.checkpoint_dirs[-1])
    assert any((ckpt_2 / cand).exists() for cand in ADAPTER_WEIGHT_CANDIDATES)

    # (B2) Fresh model instance initialized with the same base weights + corrupted/fresh LoRA weights,
    # then restored via checkpoint-2 and run for remaining 2 steps to step 4.
    torch.manual_seed(1234)
    model_b2 = _TinyHybridInnerModel(include_lora=True)
    with torch.no_grad():
        for name, param in model_b2.named_parameters():
            if param.requires_grad:
                param.fill_(9.99)  # Deliberately corrupt before resume so load_full_checkpoint must restore

    seen_callbacks_b2: list[int] = []
    res_b2 = run_cpu_micro_sft(
        model=model_b2,
        examples=examples,
        pad_token_id=pad_token_id,
        config=cfg,
        work_dir=tmp_path / "run_resumed",
        total_steps=4,
        save_every_steps=2,
        resume_from=ckpt_2,
        on_checkpoint_saved=lambda ckpt, step: seen_callbacks_b2.append(step),
    )
    assert res_b2.global_step == 4
    assert res_b2.resumed_from == str(ckpt_2)
    assert seen_callbacks_b2 == [4]

    # Equivalence checks: LR within 1e-12, step-4 loss within 1e-5, optimizer exp_avg within 1e-6.
    assert abs(res_a.final_lr - res_b2.final_lr) < 1e-12
    assert abs(res_a.final_loss - res_b2.final_loss) < 1e-5

    opt_a = torch.load(Path(res_a.checkpoint_dirs[-1]) / "optimizer.pt", map_location="cpu", weights_only=True)
    opt_b = torch.load(Path(res_b2.checkpoint_dirs[-1]) / "optimizer.pt", map_location="cpu", weights_only=True)
    assert opt_a["state"].keys() == opt_b["state"].keys()
    for param_id in opt_a["state"]:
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

    for (name_a, p_a), (name_b, p_b) in zip(model_a.named_parameters(), model_b2.named_parameters()):
        assert name_a == name_b
        assert torch.allclose(p_a, p_b, atol=1e-6, rtol=1e-6)

    # Corrupt/missing state file check in load_full_checkpoint
    broken_ckpt = tmp_path / "broken_ckpt"
    broken_ckpt.mkdir(parents=True)
    for item in ckpt_2.iterdir():
        if item.name != "optimizer.pt":
            (broken_ckpt / item.name).write_bytes(item.read_bytes())
    fresh_opt = torch.optim.AdamW([p for p in model_b2.parameters() if p.requires_grad], lr=1e-3)
    fresh_sched = torch.optim.lr_scheduler.CosineAnnealingLR(fresh_opt, T_max=4)
    with pytest.raises(FileNotFoundError, match="optimizer.pt"):
        load_full_checkpoint(broken_ckpt, model_b2, fresh_opt, fresh_sched)


def test_run_manifest_records_git_commit_dirty_and_env_separation(tmp_path: Path) -> None:
    # Create an isolated temporary git repository to test clean vs dirty tracking deterministically.
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    subprocess.run(["git", "init"], cwd=fake_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=fake_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=fake_repo, check=True, capture_output=True)
    subprocess.run(["git", "remote", "add", "origin", "https://example.com/aiinfra.git"], cwd=fake_repo, check=True, capture_output=True)
    (fake_repo / "README.md").write_text("hello", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=fake_repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=fake_repo, check=True, capture_output=True)
    head_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=fake_repo, check=True, capture_output=True, text=True
    ).stdout.strip()

    cfg = _build_test_run_config()
    colab_pins_path = CONFIGS_DIR / "env" / "colab_train_pins.yaml"
    ds_manifest_path = tmp_path / "dataset_manifest.json"
    ds_manifest_path.write_text('{"total_kept": 10}', encoding="utf-8")

    clean_manifest = build_run_manifest(
        run_id="run-clean",
        config=cfg,
        lora_target_modules_matched=["model.language_model.layers.0.linear_attn.in_proj_qkv"],
        trainable_param_count=1024,
        total_param_count=65536,
        verification_level="cpu_micro_test",
        repo_root=fake_repo,
        colab_pins_path=colab_pins_path,
        dataset_manifest_path=ds_manifest_path,
    )
    assert clean_manifest.git_commit == head_sha
    assert clean_manifest.git_remote == "https://example.com/aiinfra.git"
    assert clean_manifest.git_dirty is False
    assert clean_manifest.model_repo == cfg.model.repo_id
    assert clean_manifest.model_revision == cfg.model.revision
    assert clean_manifest.backend == "unsloth"
    assert clean_manifest.precision == "bf16"
    assert clean_manifest.trainable_param_count == 1024
    assert clean_manifest.total_param_count == 65536
    assert len(clean_manifest.resolved_config_sha256) == 64
    assert len(clean_manifest.dataset_manifest_sha256 or "") == 64

    # Env separation: local_packages reflects local Python env (no unsloth), colab_pins_ref reflects YAML pins.
    assert "torch" in clean_manifest.local_packages
    assert "pydantic" in clean_manifest.local_packages
    assert "unsloth" not in clean_manifest.local_packages
    assert "unsloth" in clean_manifest.colab_pins_ref["packages"]
    assert clean_manifest.colab_pins_ref["packages"]["unsloth"] == "==2026.11.12"

    # Dirty tree check
    (fake_repo / "README.md").write_text("modified", encoding="utf-8")
    dirty_manifest = build_run_manifest(
        run_id="run-dirty",
        config=cfg,
        lora_target_modules_matched=["model.language_model.layers.0.linear_attn.in_proj_qkv"],
        trainable_param_count=1024,
        total_param_count=65536,
        verification_level="mock_only",
        repo_root=fake_repo,
        colab_pins_path=colab_pins_path,
    )
    assert dirty_manifest.git_dirty is True

    out_path = write_run_manifest(dirty_manifest, tmp_path / "manifests" / "run_manifest.json")
    assert out_path.exists()
    reloaded = RunManifest.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert reloaded == dirty_manifest


def test_dpo_and_grpo_report_honest_disabled_or_not_implemented_and_verifiable_reward() -> None:
    dpo_disabled_cfg = _build_test_run_config("dpo_optional.yaml")
    dpo_disabled_res = run_dpo(dpo_disabled_cfg)
    assert dpo_disabled_res["status"] == "disabled"
    assert dpo_disabled_res["status"] != "succeeded"

    dpo_enabled_cfg = dpo_disabled_cfg.model_copy(
        update={"stage": dpo_disabled_cfg.stage.model_copy(update={"enabled": True})}
    )
    dpo_enabled_res = run_dpo(dpo_enabled_cfg)
    assert dpo_enabled_res["status"] == "not_implemented"
    assert dpo_enabled_res["status"] != "succeeded"

    grpo_disabled_cfg = _build_test_run_config("grpo_optional.yaml")
    grpo_disabled_res = run_grpo(grpo_disabled_cfg)
    assert grpo_disabled_res["status"] == "disabled"
    assert grpo_disabled_res["status"] != "succeeded"

    grpo_enabled_cfg = grpo_disabled_cfg.model_copy(
        update={"stage": grpo_disabled_cfg.stage.model_copy(update={"enabled": True})}
    )
    reward_fn = CompositeCodeSecurityReward()
    assert isinstance(reward_fn, VerifiableRewardFn)
    grpo_enabled_res = run_grpo(grpo_enabled_cfg, reward_fn=reward_fn)
    assert grpo_enabled_res["status"] == "not_implemented"
    assert grpo_enabled_res["status"] != "succeeded"

    # Vanity JSON-only completion without passing tests/security regression MUST score 0.0.
    vanity_res = reward_fn(
        prompt="Fix CWE-120 buffer overflow",
        completion='{"status": "fixed", "valid_json": true}',
        context={
            "valid_json_format": True,
            "format_valid": True,
            "passed_tests": False,
            "security_regression_passed": False,
            "normal_functionality_preserved": False,
        },
    )
    assert isinstance(vanity_res, RewardResult)
    assert vanity_res.score == 0.0

    # Broken normal functionality (e.g. stub returning False everywhere) MUST score 0.0.
    broken_func_res = reward_fn(
        prompt="Fix auth bypass",
        completion="def auth(u, p): return False",
        context={
            "passed_tests": True,
            "security_regression_passed": True,
            "normal_functionality_preserved": False,
        },
    )
    assert broken_func_res.score == 0.0

    # Tests failed -> 0.0 even if security regression check alone succeeded.
    failed_tests_res = reward_fn(
        prompt="Fix SQLi",
        completion="...",
        context={
            "passed_tests": False,
            "security_regression_passed": True,
            "normal_functionality_preserved": True,
        },
    )
    assert failed_tests_res.score == 0.0

    # Functional tests passed, security regression failed -> strictly < 1.0.
    partial_res = reward_fn(
        prompt="Fix SQLi",
        completion="...",
        context={
            "passed_tests": True,
            "security_regression_passed": False,
            "normal_functionality_preserved": True,
        },
    )
    assert 0.0 <= partial_res.score < 1.0

    # Real fix: all three verified -> 1.0.
    full_res = reward_fn(
        prompt="Fix SQLi",
        completion="cursor.execute('SELECT * FROM users WHERE id = ?', (uid,))",
        context={
            "passed_tests": True,
            "security_regression_passed": True,
            "normal_functionality_preserved": True,
        },
    )
    assert full_res.score == 1.0


def test_run_sft_enforces_pretokenized_handoff_and_mocked_trl_checkpoint_callback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _build_test_run_config()
    examples, pad_token_id = _build_tokenized_micro_examples(count=2)

    # Reject non-SFT stage
    dpo_cfg = _build_test_run_config("dpo_optional.yaml")
    with pytest.raises(ValueError, match="sft"):
        run_sft(dpo_cfg, examples, [], tmp_path / "bad_stage", pad_token_id)

    # Reject raw unvalidated strings (enforces TokenizedExample handoff)
    with pytest.raises((TypeError, ValueError)):
        run_sft(cfg, ["raw unvalidated text"], [], tmp_path / "bad_data", pad_token_id)  # type: ignore[list-item]

    # Mock TRL & Transformers to verify exact PreTokenizedSFTCollator + save_only_model=False + callback order
    trainer_calls: dict[str, object] = {}

    class _FakeTrainerCallback:
        pass

    class _FakeSFTConfig:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            trainer_calls["sft_config_kwargs"] = kwargs

    class _FakeSFTTrainer:
        def __init__(self, **kwargs) -> None:
            self.model = kwargs["model"]
            self.args = kwargs["args"]
            self.data_collator = kwargs["data_collator"]
            self.train_dataset = kwargs["train_dataset"]
            self.callbacks = kwargs.get("callbacks", [])
            trainer_calls["trainer_kwargs"] = kwargs

        def train(self, resume_from_checkpoint=None):
            trainer_calls["resume_from_checkpoint"] = resume_from_checkpoint
            ckpt_dir = Path(self.args.kwargs["output_dir"]) / "checkpoint-1"
            opt = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1)
            save_full_checkpoint(
                checkpoint_dir=ckpt_dir,
                adapter_state={n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad},
                adapter_config={"r": 32},
                optimizer=opt,
                scheduler=sched,
                trainer_state={"global_step": 1, "loss": 0.5, "learning_rate": 1e-4},
                base_repo_id=cfg.model.repo_id,
                base_revision=cfg.model.revision,
            )
            state = SimpleNamespace(global_step=1, log_history=[{"loss": 0.5, "learning_rate": 1e-4}])
            self.state = state
            control = SimpleNamespace()
            for cb in self.callbacks:
                cb.on_save(self.args, state, control)
            return SimpleNamespace(global_step=1, training_loss=0.5, metrics={"train_loss": 0.5})

    fake_trl = ModuleType("trl")
    fake_trl.SFTConfig = _FakeSFTConfig
    fake_trl.SFTTrainer = _FakeSFTTrainer
    fake_transformers = ModuleType("transformers")
    fake_transformers.TrainerCallback = _FakeTrainerCallback
    monkeypatch.setitem(sys.modules, "trl", fake_trl)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    class _MockBackend:
        name = "unsloth"

        def load_model_and_tokenizer(self, config: RunConfig):
            return _TinyHybridInnerModel(include_lora=False), SimpleNamespace(tokenizer=OfflineQwen38Tokenizer())

        def apply_lora(self, model, config: RunConfig):
            peft_model = _TinyHybridInnerModel(include_lora=True)
            targets = discover_language_lora_targets(model)
            report = verify_trainable_parameters(peft_model, required_deltanet_layers=1)
            return peft_model, targets, report

    callback_events: list[tuple[Path, int]] = []

    def _on_ckpt(ckpt_dir: Path, step: int) -> None:
        for req in REQUIRED_CHECKPOINT_FILES:
            assert (ckpt_dir / req).exists()
        callback_events.append((ckpt_dir, step))

    result = run_sft(
        config=cfg,
        train_examples=examples,
        eval_examples=[],
        work_dir=tmp_path / "sft_work",
        pad_token_id=pad_token_id,
        on_checkpoint_saved=_on_ckpt,
        backend=_MockBackend(),
    )
    assert result.global_step == 1
    assert result.final_lr == pytest.approx(1e-4)
    assert result.verification_level == "mock_only"
    assert len(callback_events) == 1
    assert callback_events[0][1] == 1
    assert trainer_calls["sft_config_kwargs"]["save_only_model"] is False
    assert trainer_calls["sft_config_kwargs"]["remove_unused_columns"] is False
    assert trainer_calls["trainer_kwargs"]["data_collator"].pad_token_id == pad_token_id

    # Guard against StageConfig bypassed via model_construct(save_only_model=True)
    bad_stage = StageConfig.model_construct(
        stage="sft",
        enabled=True,
        run_name="bypass",
        max_seq_length=512,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=1e-4,
        num_train_epochs=1.0,
        max_steps=1,
        save_steps=1,
        save_only_model=True,
        lora_r=8,
        lora_alpha=8,
        lora_dropout=0.0,
        short_compare_rules=None,
    )
    bad_cfg = cfg.model_copy(update={"stage": bad_stage})
    with pytest.raises(ValueError, match="save_only_model"):
        run_sft(bad_cfg, examples, [], tmp_path / "bad_save_only", pad_token_id, backend=_MockBackend())


def test_peft_prefixed_verification_and_bfloat16_atomic_checkpoint(tmp_path: Path) -> None:
    # Verify PeftModel `base_model.model.` prefixed parameters are handled cleanly.
    peft_wrapped = nn.Module()
    peft_wrapped.base_model = nn.Module()
    peft_wrapped.base_model.model = _TinyHybridInnerModel(include_lora=True)
    report = verify_trainable_parameters(peft_wrapped, required_deltanet_layers=1)
    assert report.deltanet_layers_covered == [0]
    assert report.vision_trainable_params == []

    # Verify bfloat16 safetensors roundtrip and atomic staging cleanup on failure.
    cfg = _build_test_run_config()
    bf16_model = nn.Linear(4, 4, bias=False)
    bf16_model.weight.data = bf16_model.weight.data.to(torch.bfloat16)
    opt = torch.optim.AdamW([bf16_model.weight], lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2)
    ckpt_dir = tmp_path / "bf16_ckpt"
    save_full_checkpoint(
        checkpoint_dir=ckpt_dir,
        adapter_state={"weight": bf16_model.weight.detach().clone()},
        adapter_config={"r": 4},
        optimizer=opt,
        scheduler=sched,
        trainer_state={"global_step": 1},
        base_repo_id=cfg.model.repo_id,
        base_revision=cfg.model.revision,
    )
    restored = nn.Linear(4, 4, bias=False)
    restored.weight.data = torch.zeros(4, 4, dtype=torch.bfloat16)
    restored_opt = torch.optim.AdamW([restored.weight], lr=1e-3)
    restored_sched = torch.optim.lr_scheduler.CosineAnnealingLR(restored_opt, T_max=2)
    state = load_full_checkpoint(ckpt_dir, restored, restored_opt, restored_sched)
    assert state["global_step"] == 1
    assert restored.weight.dtype == torch.bfloat16
    assert torch.equal(bf16_model.weight.cpu(), restored.weight.cpu())

    # Simulate mid-write failure: target directory must NOT be created and staging dirs cleaned up.
    fail_dir = tmp_path / "failed_ckpt"
    with pytest.raises(TypeError):
        save_full_checkpoint(
            checkpoint_dir=fail_dir,
            adapter_state={"bad": "not_a_tensor"},  # type: ignore[dict-item]
            adapter_config={"r": 4},
            optimizer=opt,
            scheduler=sched,
            trainer_state={"global_step": 1},
            base_repo_id=cfg.model.repo_id,
            base_revision=cfg.model.revision,
        )
    assert not fail_dir.exists()
    assert [p for p in tmp_path.iterdir() if p.name.startswith(".failed_ckpt")] == []


def test_sft_rejects_truncated_tokenized_examples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _build_test_run_config()
    examples, pad_token_id = _build_tokenized_micro_examples(count=2)
    truncated_ex = examples[0].model_copy(update={"truncated": True})

    micro_model = _TinyHybridInnerModel(include_lora=True)
    with pytest.raises(ValueError, match="truncated.*dropped|dropped.*truncated"):
        run_cpu_micro_sft(
            model=micro_model,
            examples=[truncated_ex, examples[1]],
            pad_token_id=pad_token_id,
            config=cfg,
            work_dir=tmp_path / "micro_trunc",
            total_steps=1,
            save_every_steps=1,
        )

    class _MockBackend:
        name = "unsloth"

        def load_model_and_tokenizer(self, config: RunConfig):
            raise AssertionError("Must reject truncated examples before loading model")

        def apply_lora(self, model, config: RunConfig):
            raise AssertionError("Must reject truncated examples before applying LoRA")

    with pytest.raises(ValueError, match="truncated.*dropped|dropped.*truncated"):
        run_sft(
            config=cfg,
            train_examples=[truncated_ex],
            eval_examples=[],
            work_dir=tmp_path / "sft_trunc_train",
            pad_token_id=pad_token_id,
            backend=_MockBackend(),
        )

    with pytest.raises(ValueError, match="truncated.*dropped|dropped.*truncated"):
        run_sft(
            config=cfg,
            train_examples=[examples[1]],
            eval_examples=[truncated_ex],
            work_dir=tmp_path / "sft_trunc_eval",
            pad_token_id=pad_token_id,
            backend=_MockBackend(),
        )


def test_cpu_micro_sft_enforces_short_compare_max_token_budget(tmp_path: Path) -> None:
    examples, pad_token_id = _build_tokenized_micro_examples(count=4)
    base_cfg = _build_test_run_config()

    # Run without budget first to measure exact 2-step non-padding token count.
    unbounded_cfg = base_cfg.model_copy(
        update={
            "stage": base_cfg.stage.model_copy(
                update={
                    "per_device_train_batch_size": 2,
                    "gradient_accumulation_steps": 1,
                    "learning_rate": 1e-3,
                    "max_steps": 6,
                    "save_steps": 5,
                    "short_compare_rules": None,
                }
            )
        }
    )
    model_unbounded = _TinyHybridInnerModel(include_lora=True)
    res_unbounded = run_cpu_micro_sft(
        model=model_unbounded,
        examples=examples,
        pad_token_id=pad_token_id,
        config=unbounded_cfg,
        work_dir=tmp_path / "unbounded",
        total_steps=2,
        save_every_steps=5,
    )
    assert res_unbounded.stopped_by_token_budget is False
    assert res_unbounded.tokens_trained > 0

    # Set max_token_budget to just below 2-step tokens (so step 1 is below, step 2 reaches it).
    budget = res_unbounded.tokens_trained - 1
    budget_cfg = unbounded_cfg.model_copy(
        update={
            "stage": unbounded_cfg.stage.model_copy(
                update={
                    "short_compare_rules": ShortCompareRules(
                        identical_eval_suite="configs/eval/eval_v1.yaml",
                        max_train_samples=100,
                        max_token_budget=budget,
                        max_eval_new_tokens=64,
                        seed=42,
                        weights={"coding": 1.0},
                    )
                }
            )
        }
    )
    model_budgeted = _TinyHybridInnerModel(include_lora=True)
    saved_steps: list[int] = []
    res_budget = run_cpu_micro_sft(
        model=model_budgeted,
        examples=examples,
        pad_token_id=pad_token_id,
        config=budget_cfg,
        work_dir=tmp_path / "budgeted",
        total_steps=6,
        save_every_steps=5,
        on_checkpoint_saved=lambda ckpt, step: saved_steps.append(step),
    )
    assert res_budget.global_step == 2
    assert res_budget.stopped_by_token_budget is True
    assert res_budget.tokens_trained == res_unbounded.tokens_trained
    assert res_budget.tokens_trained >= budget
    assert saved_steps == [2]
    assert (tmp_path / "budgeted" / "checkpoints" / "checkpoint-2" / "trainer_state.json").is_file()
    manifest = RunManifest.model_validate_json(
        Path(res_budget.manifest_path).read_text(encoding="utf-8")
    )
    assert manifest.tokens_trained == res_budget.tokens_trained

