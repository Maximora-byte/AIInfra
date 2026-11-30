from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

from aiinfra.config_schema import ExportConfig, load_yaml_model
from aiinfra.export import (
    ExportArtifact,
    ExportReport,
    ExportResourcePlan,
    MergedWeightVerification,
    MergeVerificationError,
    MmprojPairing,
    ResourcePreflightError,
    SmokeCheckResult,
    StageDiskEstimate,
    UnsupportedExportError,
    check_export_resources,
    compute_staged_export_requirements,
    export_gguf_and_mmproj,
    merge_lora_preserving_multimodal,
    run_post_export_smoke,
    verify_merged_multimodal_dir,
)
from aiinfra.export.merger import (
    MERGED_MANIFEST_FILENAME,
    build_directory_integrity_manifest,
    verify_directory_integrity_manifest,
)
from aiinfra.training.sft import _save_safetensors_file

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPORT_YAML = REPO_ROOT / "configs" / "export" / "export_v1.yaml"
VISION_MANIFEST = REPO_ROOT / "eval_assets" / "vision_regression" / "manifest.json"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _create_merged_multimodal_fixture(
    merged_dir: Path,
    *,
    include_vision_weights: bool = True,
    create_all_shards: bool = True,
    use_single_safetensors: bool = False,
    chat_template_in_tokenizer_cfg: bool = False,
) -> Path:
    merged_dir.mkdir(parents=True, exist_ok=True)
    (merged_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_8ForConditionalGeneration"],
                "model_type": "qwen3_8",
                "vision_config": {"hidden_size": 1152},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    tok_cfg: dict[str, Any] = {
        "tokenizer_class": "Qwen2TokenizerFast",
        "eos_token": "<|im_end|>",
    }
    if chat_template_in_tokenizer_cfg:
        tok_cfg["chat_template"] = "{% for m in messages %}{{ m.content }}{% endfor %}"
    else:
        (merged_dir / "chat_template.jinja").write_text(
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}",
            encoding="utf-8",
        )
    (merged_dir / "tokenizer_config.json").write_text(
        json.dumps(tok_cfg, indent=2),
        encoding="utf-8",
    )
    (merged_dir / "preprocessor_config.json").write_text(
        json.dumps({"processor_class": "Qwen3_8Processor", "size": {"height": 224, "width": 224}}),
        encoding="utf-8",
    )

    if use_single_safetensors:
        tensors = {
            "model.language_model.layers.0.self_attn.q_proj.weight": torch.zeros((2, 2), dtype=torch.float32),
            "model.language_model.layers.1.linear_attn.in_proj_qkv.weight": torch.ones((2, 2), dtype=torch.float32),
        }
        if include_vision_weights:
            tensors["visual.blocks.0.attn.qkv.weight"] = torch.ones((2, 2), dtype=torch.float32)
            tensors["visual.merger.mlp.0.weight"] = torch.ones((2, 2), dtype=torch.float32)
        _save_safetensors_file(tensors, merged_dir / "model.safetensors")
        return merged_dir

    weight_map: dict[str, str] = {
        "model.language_model.embed_tokens.weight": "model-00001-of-00002.safetensors",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": "model-00001-of-00002.safetensors",
        "model.language_model.layers.1.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
    }
    if include_vision_weights:
        weight_map["visual.blocks.0.attn.qkv.weight"] = "model-00002-of-00002.safetensors"
        weight_map["visual.merger.mlp.0.weight"] = "model-00002-of-00002.safetensors"

    (merged_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 128}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    tensors_by_shard: dict[str, dict[str, torch.Tensor]] = {}
    for idx, (tensor_name, shard_name) in enumerate(sorted(weight_map.items())):
        tensors_by_shard.setdefault(shard_name, {})[tensor_name] = torch.full(
            (2, 2), float(idx + 1), dtype=torch.float32
        )
    shard_names = sorted(tensors_by_shard.keys())
    if not create_all_shards:
        shard_names = shard_names[:1]
        if len(tensors_by_shard) == 1:
            shard_names = []
    for shard_name in shard_names:
        _save_safetensors_file(tensors_by_shard[shard_name], merged_dir / shard_name)
    return merged_dir


class _FakeConverter:
    def __init__(
        self,
        *,
        fail_mmproj_msg: str | None = None,
        fail_quant: str | None = None,
        version: str = "llama.cpp-b4812-qwen38",
    ) -> None:
        self.name = "llama.cpp"
        self.version = version
        self.fail_mmproj_msg = fail_mmproj_msg
        self.fail_quant = fail_quant
        self.calls: list[tuple[str, str]] = []

    def convert_language_gguf(self, merged_dir: Path, output_dir: Path, quant: str) -> Path:
        self.calls.append(("language", quant))
        if self.fail_quant == quant:
            raise UnsupportedExportError(f"Quantization {quant} unsupported for qwen3_8")
        assert (merged_dir / "config.json").is_file()
        out_path = output_dir / f"qwen38-27b-{quant}.gguf"
        out_path.write_bytes(f"GGUF-LANG:{quant}:{merged_dir.name}".encode("utf-8"))
        return out_path

    def convert_mmproj(self, merged_dir: Path, output_dir: Path) -> Path:
        self.calls.append(("mmproj", "F16"))
        if self.fail_mmproj_msg is not None:
            raise UnsupportedExportError(self.fail_mmproj_msg)
        assert (merged_dir / "preprocessor_config.json").is_file()
        out_path = output_dir / "mmproj-F16.gguf"
        out_path.write_bytes(f"GGUF-MMPROJ:F16:{merged_dir.name}".encode("utf-8"))
        return out_path


def test_staged_resource_preflight_distinguishes_host_ram_vram_temp_disk_and_cleanup_policy() -> None:
    cfg_cleanup = load_yaml_model(EXPORT_YAML, ExportConfig)
    assert cfg_cleanup.cleanup_intermediates is True

    #cleanup_intermediates=False keeps base + merged + F16 GGUF + quants + mmproj (196 + 10 = 206 GB)
    cfg_no_cleanup = cfg_cleanup.model_copy(update={"cleanup_intermediates": False})
    plan_no_cleanup = compute_staged_export_requirements(cfg_no_cleanup)
    assert isinstance(plan_no_cleanup, ExportResourcePlan)
    assert plan_no_cleanup.cleanup_intermediates is False
    assert plan_no_cleanup.peak_temp_disk_gb == pytest.approx(206.0)
    assert plan_no_cleanup.required_host_ram_gb == pytest.approx(96.0)
    assert plan_no_cleanup.required_drive_free_gb == pytest.approx(88.0)
    assert set(plan_no_cleanup.stages.keys()) == {
        "merge_bf16",
        "convert_f16_gguf",
        "quantize_gguf",
        "export_mmproj",
        "sync_to_drive",
    }
    assert all(
        isinstance(stage, StageDiskEstimate) and stage.cleaned_after_stage == []
        for stage in plan_no_cleanup.stages.values()
    )

    with pytest.raises(ResourcePreflightError, match=r"(?i)temp.?disk"):
        check_export_resources(
            host_ram_gb=128.0,
            gpu_vram_gb=96.0,
            temp_disk_free_gb=150.0,
            drive_free_gb=200.0,
            cfg=cfg_no_cleanup,
        )

    # cleanup_intermediates=True has staged peak ~118-120 GB and passes with 130 GB temp disk.
    plan_cleanup = check_export_resources(
        host_ram_gb=128.0,
        gpu_vram_gb=96.0,
        temp_disk_free_gb=130.0,
        drive_free_gb=200.0,
        cfg=cfg_cleanup,
    )
    assert plan_cleanup.cleanup_intermediates is True
    assert 115.0 <= plan_cleanup.peak_temp_disk_gb <= 125.0
    assert "base_cache" in plan_cleanup.stages["merge_bf16"].cleaned_after_stage
    assert "f16_gguf" in plan_cleanup.stages["quantize_gguf"].cleaned_after_stage

    # Low host RAM fails explicitly mentioning host RAM.
    with pytest.raises(ResourcePreflightError, match=r"(?i)host.?ram"):
        check_export_resources(
            host_ram_gb=31.5,
            gpu_vram_gb=96.0,
            temp_disk_free_gb=130.0,
            drive_free_gb=200.0,
            cfg=cfg_cleanup,
        )

    # Low Google Drive free space fails explicitly mentioning Drive.
    with pytest.raises(ResourcePreflightError, match=r"(?i)drive"):
        check_export_resources(
            host_ram_gb=128.0,
            gpu_vram_gb=96.0,
            temp_disk_free_gb=130.0,
            drive_free_gb=50.0,
            cfg=cfg_cleanup,
        )

    # Insufficient GPU VRAM fails explicitly mentioning GPU VRAM.
    with pytest.raises(ResourcePreflightError, match=r"(?i)vram"):
        check_export_resources(
            host_ram_gb=128.0,
            gpu_vram_gb=12.0,
            temp_disk_free_gb=130.0,
            drive_free_gb=200.0,
            cfg=cfg_cleanup,
            min_gpu_vram_gb=24.0,
        )


def test_verify_merged_multimodal_dir_checks_visual_weight_keys_not_just_json(
    tmp_path: Path,
) -> None:
    # 1. JSON configs + language-only weights (missing visual.*) MUST fail!
    lang_only_dir = _create_merged_multimodal_fixture(
        tmp_path / "merged_lang_only",
        include_vision_weights=False,
    )
    with pytest.raises(MergeVerificationError, match=r"(?i)visual|vision"):
        verify_merged_multimodal_dir(lang_only_dir)

    # 2. Adding visual.* tensors + shards passes and counts both language & vision tensors.
    mm_dir = _create_merged_multimodal_fixture(
        tmp_path / "merged_multimodal",
        include_vision_weights=True,
        create_all_shards=True,
    )
    verified = verify_merged_multimodal_dir(mm_dir)
    assert isinstance(verified, MergedWeightVerification)
    assert verified.language_tensor_count == 3
    assert verified.vision_tensor_count == 2
    assert verified.processor_preserved is True
    assert verified.reload_verified is False
    assert sorted(verified.shard_files_verified) == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    assert "config.json" in verified.config_files_verified
    assert "preprocessor_config.json" in verified.config_files_verified

    # 3. Missing referenced shard file on disk raises MergeVerificationError.
    missing_shard_dir = _create_merged_multimodal_fixture(
        tmp_path / "merged_missing_shard",
        include_vision_weights=True,
        create_all_shards=False,
    )
    with pytest.raises(MergeVerificationError, match=r"(?i)shard|missing"):
        verify_merged_multimodal_dir(missing_shard_dir)

    # 4. Single model.safetensors header verification also enforces visual.* weights.
    single_lang_dir = _create_merged_multimodal_fixture(
        tmp_path / "single_lang_only",
        include_vision_weights=False,
        use_single_safetensors=True,
    )
    with pytest.raises(MergeVerificationError, match=r"(?i)visual|vision"):
        verify_merged_multimodal_dir(single_lang_dir)

    single_mm_dir = _create_merged_multimodal_fixture(
        tmp_path / "single_mm",
        include_vision_weights=True,
        use_single_safetensors=True,
        chat_template_in_tokenizer_cfg=True,
    )
    single_verified = verify_merged_multimodal_dir(single_mm_dir, reload_checker=lambda _: True)
    assert single_verified.language_tensor_count == 2
    assert single_verified.vision_tensor_count == 2
    assert single_verified.reload_verified is True

    # 5. Missing/escaped shard or failing reload_checker raises MergeVerificationError.
    escaped_dir = _create_merged_multimodal_fixture(
        tmp_path / "merged_escaped_shard",
        include_vision_weights=True,
    )
    escaped_index = json.loads((escaped_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    escaped_index["weight_map"]["visual.blocks.0.attn.qkv.weight"] = "../outside.safetensors"
    (escaped_dir / "model.safetensors.index.json").write_text(json.dumps(escaped_index), encoding="utf-8")
    with pytest.raises(MergeVerificationError, match=r"(?i)escape"):
        verify_merged_multimodal_dir(escaped_dir)

    with pytest.raises(MergeVerificationError, match=r"(?i)reload"):
        verify_merged_multimodal_dir(mm_dir, reload_checker=lambda _: False)

    # 6. merge_lora_preserving_multimodal copies processor/chat_template from base_model_dir and verifies.
    base_dir = _create_merged_multimodal_fixture(tmp_path / "base_model", include_vision_weights=True)
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text('{"peft_type":"LORA"}', encoding="utf-8")
    out_merged = tmp_path / "out_merged"

    def _fake_merge_fn(base: Path, adapter: Path, out: Path) -> None:
        assert base == base_dir
        assert adapter == adapter_dir
        # Simulate a merge function that writes weights & config.json but forgets preprocessor_config.json!
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text((base / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
        (out / "model.safetensors.index.json").write_text(
            (base / "model.safetensors.index.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        for shard in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
            (out / shard).write_bytes((base / shard).read_bytes())

    merged_res = merge_lora_preserving_multimodal(
        base_dir,
        adapter_dir,
        out_merged,
        merge_fn=_fake_merge_fn,
        reload_checker=lambda p: (p / "preprocessor_config.json").is_file(),
    )
    assert merged_res.processor_preserved is True
    assert merged_res.reload_verified is True
    assert merged_res.vision_tensor_count == 2


def test_unsupported_mmproj_records_limitation_preserves_merged_and_never_marks_verified(
    tmp_path: Path,
) -> None:
    cfg = load_yaml_model(EXPORT_YAML, ExportConfig)
    merged_dir = _create_merged_multimodal_fixture(tmp_path / "merged_bf16", include_vision_weights=True)
    before_files = {
        p.relative_to(merged_dir).as_posix(): _sha256_bytes(p.read_bytes())
        for p in sorted(merged_dir.rglob("*"))
        if p.is_file()
    }

    unsupported_msg = "Qwen3.8 mmproj unsupported in llama.cpp rev XYZ"
    converter = _FakeConverter(fail_mmproj_msg=unsupported_msg)
    export_dir = tmp_path / "exports"
    report_path = export_dir / "export_report.json"

    report = export_gguf_and_mmproj(
        merged_dir=merged_dir,
        output_dir=export_dir,
        cfg=cfg,
        converter=converter,
        smoke_results={
            "is_real_artifact_load": True,
            "capability_verification": {
                "text_chat": "verified_real_load",
                "tool_calls": "verified_real_load",
                "vision_mmproj": "verified_real_load",
            },
        },
        report_path=report_path,
    )

    assert isinstance(report, ExportReport)
    assert report.verified is False
    assert report.mmproj_pairing is None
    assert report.capability_verification["vision_mmproj"] == "unsupported"
    assert any(unsupported_msg in item for item in report.unsupported_limitations)
    assert report.converter_name == "llama.cpp"
    assert report.converter_version == "llama.cpp-b4812-qwen38"

    lang_artifacts = [a for a in report.artifacts if a.role == "language_gguf"]
    assert [a.quant for a in lang_artifacts] == ["Q4_K_M", "IQ3_M"]
    for artifact in lang_artifacts:
        artifact_path = Path(artifact.path)
        assert artifact_path.is_file()
        assert artifact.sha256 == _sha256_bytes(artifact_path.read_bytes())
        assert artifact.size_bytes == artifact_path.stat().st_size

    # Full merged multimodal dir must remain completely intact!
    after_files = {
        p.relative_to(merged_dir).as_posix(): _sha256_bytes(p.read_bytes())
        for p in sorted(merged_dir.rglob("*"))
        if p.is_file()
    }
    assert after_files == before_files

    assert report_path.is_file()
    persisted = ExportReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    assert persisted == report

    # Partial quant failure is also recorded in unsupported_limitations and never marked verified.
    partial_quant_converter = _FakeConverter(fail_quant="IQ3_M")
    partial_report = export_gguf_and_mmproj(
        merged_dir=merged_dir,
        output_dir=tmp_path / "exports_partial_quant",
        cfg=cfg,
        converter=partial_quant_converter,
        smoke_results={
            "is_real_artifact_load": True,
            "capability_verification": {
                "text_chat": "verified_real_load",
                "tool_calls": "verified_real_load",
                "vision_mmproj": "verified_real_load",
            },
        },
    )
    assert partial_report.verified is False
    assert any("IQ3_M" in item for item in partial_report.unsupported_limitations)
    assert [a.quant for a in partial_report.artifacts if a.role == "language_gguf"] == ["Q4_K_M"]
    assert partial_report.mmproj_pairing is not None
    assert list(partial_report.mmproj_pairing.paired_language_ggufs.keys()) == ["qwen38-27b-Q4_K_M.gguf"]


def test_mock_smoke_never_produces_verified_real_load_status_while_real_load_does(
    tmp_path: Path,
) -> None:
    cfg = load_yaml_model(EXPORT_YAML, ExportConfig)
    merged_dir = _create_merged_multimodal_fixture(tmp_path / "merged_bf16", include_vision_weights=True)
    manifest = json.loads(VISION_MANIFEST.read_text(encoding="utf-8"))
    expected_by_image = {
        case["image_path"]: " | ".join(case["expected_substrings"])
        for case in manifest["cases"]
    }
    assert len(expected_by_image) == 3

    def _passing_text_runner(prompt: str) -> str:
        if "tool" in prompt.lower() or "function" in prompt.lower() or "<tool_call>" in prompt:
            return (
                "<think>\nNeed to inspect README.md using read_file.\n</think>\n\n"
                "<tool_call>\n"
                "<function=read_file>\n"
                "<parameter=path>\n"
                "README.md\n"
                "</parameter>\n"
                "</function>\n"
                "</tool_call>"
            )
        return "<think>\n2 + 2 equals 4.\n</think>\n\n4"

    def _passing_vision_runner(image_path: Path, prompt: str) -> str:
        del prompt
        assert image_path.is_file()
        return expected_by_image[image_path.name]

    # 1. Mock runner (is_real_artifact_load=False) MUST cap capabilities at "mock_only" and keep verified=False.
    mock_smoke = run_post_export_smoke(
        text_runner=_passing_text_runner,
        vision_runner=_passing_vision_runner,
        vision_manifest=VISION_MANIFEST,
        is_real_artifact_load=False,
    )
    assert isinstance(mock_smoke, SmokeCheckResult)
    assert mock_smoke.is_real_artifact_load is False
    assert mock_smoke.text_passed is True
    assert mock_smoke.tool_call_passed is True
    assert mock_smoke.vision_passed is True
    assert mock_smoke.capability_verification == {
        "text_chat": "mock_only",
        "tool_calls": "mock_only",
        "vision_mmproj": "mock_only",
    }

    mock_report = export_gguf_and_mmproj(
        merged_dir=merged_dir,
        output_dir=tmp_path / "export_mock",
        cfg=cfg,
        converter=_FakeConverter(),
        smoke_results=mock_smoke.model_dump(),
        report_path=tmp_path / "export_mock" / "export_report.json",
    )
    assert mock_report.verified is False
    assert mock_report.capability_verification["text_chat"] == "mock_only"

    # Defense-in-depth: forged capability_verification with is_real_artifact_load=False cannot set verified=True.
    forged_report = export_gguf_and_mmproj(
        merged_dir=merged_dir,
        output_dir=tmp_path / "export_forged",
        cfg=cfg,
        converter=_FakeConverter(),
        smoke_results={
            "is_real_artifact_load": False,
            "capability_verification": {
                "text_chat": "verified_real_load",
                "tool_calls": "verified_real_load",
                "vision_mmproj": "verified_real_load",
            },
        },
    )
    assert forged_report.verified is False
    assert forged_report.capability_verification["text_chat"] == "mock_only"

    # 2. Real artifact load passing text+<think>, XML <tool_call>, and all 3 vision cases yields verified=True.
    real_smoke = run_post_export_smoke(
        text_runner=_passing_text_runner,
        vision_runner=_passing_vision_runner,
        vision_manifest=VISION_MANIFEST,
        is_real_artifact_load=True,
    )
    assert real_smoke.is_real_artifact_load is True
    assert real_smoke.capability_verification == {
        "text_chat": "verified_real_load",
        "tool_calls": "verified_real_load",
        "vision_mmproj": "verified_real_load",
    }
    assert real_smoke.details["vision_cases_passed"] == 3

    real_export_dir = tmp_path / "export_real"
    real_report_path = real_export_dir / "export_report.json"
    real_report = export_gguf_and_mmproj(
        merged_dir=merged_dir,
        output_dir=real_export_dir,
        cfg=cfg,
        converter=_FakeConverter(),
        smoke_results=real_smoke.model_dump(),
        report_path=real_report_path,
    )
    assert real_report.verified is True
    assert real_report.unsupported_limitations == []
    assert real_report.capability_verification == {
        "text_chat": "verified_real_load",
        "tool_calls": "verified_real_load",
        "vision_mmproj": "verified_real_load",
    }
    assert isinstance(real_report.mmproj_pairing, MmprojPairing)
    mmproj_artifact = next(a for a in real_report.artifacts if a.role == "mmproj")
    assert real_report.mmproj_pairing.mmproj_path == mmproj_artifact.path
    assert real_report.mmproj_pairing.mmproj_sha256 == mmproj_artifact.sha256
    assert real_report.mmproj_pairing.paired_language_ggufs == {
        "qwen38-27b-Q4_K_M.gguf": next(
            a.sha256 for a in real_report.artifacts if a.quant == "Q4_K_M"
        ),
        "qwen38-27b-IQ3_M.gguf": next(
            a.sha256 for a in real_report.artifacts if a.quant == "IQ3_M"
        ),
    }

    # 3. Failing XML or missing <think> on real load marks failed and never verified.
    bad_smoke = run_post_export_smoke(
        text_runner=lambda prompt: "plain answer without think or xml",
        vision_runner=_passing_vision_runner,
        vision_manifest=VISION_MANIFEST,
        is_real_artifact_load=True,
    )
    assert bad_smoke.text_passed is False
    assert bad_smoke.tool_call_passed is False
    assert bad_smoke.capability_verification["text_chat"] == "failed"
    assert bad_smoke.capability_verification["tool_calls"] == "failed"
    assert bad_smoke.capability_verification["vision_mmproj"] == "verified_real_load"

    # 4. Omitting vision_runner leaves vision_mmproj unverified and report.verified=False when export_mmproj=True.
    no_vision_smoke = run_post_export_smoke(
        text_runner=_passing_text_runner,
        vision_runner=None,
        vision_manifest=VISION_MANIFEST,
        is_real_artifact_load=True,
    )
    assert no_vision_smoke.vision_passed is None
    assert no_vision_smoke.capability_verification["vision_mmproj"] == "unverified"
    no_vision_report = export_gguf_and_mmproj(
        merged_dir=merged_dir,
        output_dir=tmp_path / "export_no_vision_smoke",
        cfg=cfg,
        converter=_FakeConverter(),
        smoke_results=no_vision_smoke.model_dump(),
    )
    assert no_vision_report.verified is False

    # 5. Inconsistent smoke_results claiming verified_real_load when text_passed=False is clamped to failed.
    inconsistent_report = export_gguf_and_mmproj(
        merged_dir=merged_dir,
        output_dir=tmp_path / "export_inconsistent",
        cfg=cfg,
        converter=_FakeConverter(),
        smoke_results={
            "is_real_artifact_load": True,
            "text_passed": False,
            "tool_call_passed": True,
            "vision_passed": True,
            "capability_verification": {
                "text_chat": "verified_real_load",
                "tool_calls": "verified_real_load",
                "vision_mmproj": "verified_real_load",
            },
        },
    )
    assert inconsistent_report.capability_verification["text_chat"] == "failed"
    assert inconsistent_report.verified is False


def test_real_peft_merge_passes_low_cpu_mem_usage_and_falls_back_from_dtype_to_torch_dtype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_dir = _create_merged_multimodal_fixture(
        tmp_path / "base_model",
        include_vision_weights=True,
        use_single_safetensors=True,
    )
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text('{"peft_type":"LORA"}', encoding="utf-8")

    def _run_mocked_merge(
        *,
        pre_v5_transformers: bool,
        out_dir: Path,
    ) -> list[dict[str, Any]]:
        load_calls: list[dict[str, Any]] = []

        class _FakeMergedModel:
            def save_pretrained(self, save_directory: str, *, safe_serialization: bool = False) -> None:
                assert safe_serialization is True
                dest = Path(save_directory)
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(base_dir / "config.json", dest / "config.json")
                shutil.copy2(base_dir / "model.safetensors", dest / "model.safetensors")

        class _FakePeftLoaded:
            def merge_and_unload(self) -> _FakeMergedModel:
                return _FakeMergedModel()

        class _FakeAutoModel:
            @classmethod
            def from_pretrained(cls, model_path: str, **kwargs: Any) -> str:
                assert model_path == str(base_dir)
                load_calls.append(dict(kwargs))
                if pre_v5_transformers and "dtype" in kwargs:
                    raise TypeError("from_pretrained() got an unexpected keyword argument 'dtype'")
                return "fake-base-model"

        class _FakeProcessor:
            @classmethod
            def from_pretrained(cls, model_path: str) -> _FakeProcessor:
                assert model_path == str(base_dir)
                return cls()

            def save_pretrained(self, save_directory: str) -> None:
                dest = Path(save_directory)
                shutil.copy2(base_dir / "preprocessor_config.json", dest / "preprocessor_config.json")
                shutil.copy2(base_dir / "tokenizer_config.json", dest / "tokenizer_config.json")

        class _FakePeftModel:
            @classmethod
            def from_pretrained(cls, base_model: Any, adapter_path: str) -> _FakePeftLoaded:
                assert base_model == "fake-base-model"
                assert adapter_path == str(adapter_dir)
                return _FakePeftLoaded()

        fake_transformers = ModuleType("transformers")
        fake_transformers.AutoModelForCausalLM = _FakeAutoModel  # type: ignore[attr-defined]
        fake_transformers.AutoModelForImageTextToText = _FakeAutoModel  # type: ignore[attr-defined]
        fake_transformers.AutoProcessor = _FakeProcessor  # type: ignore[attr-defined]

        fake_peft = ModuleType("peft")
        fake_peft.PeftModel = _FakePeftModel  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
        monkeypatch.setitem(sys.modules, "peft", fake_peft)

        verified = merge_lora_preserving_multimodal(base_dir, adapter_dir, out_dir)
        assert verified.vision_tensor_count == 2
        assert verified.processor_preserved is True
        return load_calls

    v5_calls = _run_mocked_merge(pre_v5_transformers=False, out_dir=tmp_path / "merged_v5")
    assert v5_calls == [{"dtype": "auto", "low_cpu_mem_usage": True}]

    pre_v5_calls = _run_mocked_merge(pre_v5_transformers=True, out_dir=tmp_path / "merged_pre_v5")
    assert pre_v5_calls == [
        {"dtype": "auto", "low_cpu_mem_usage": True},
        {"torch_dtype": "auto", "low_cpu_mem_usage": True},
    ]


def test_vision_smoke_records_clean_failure_on_non_string_runner_output() -> None:
    smoke = run_post_export_smoke(
        text_runner=lambda prompt: (
            "<think>inspect</think><tool_call><function=read_file><parameter=path>README.md</parameter></function></tool_call>"
            if "tool" in prompt.lower()
            else "<think>reasoning</think>4"
        ),
        vision_runner=lambda _img, _prompt: None,  # type: ignore[arg-type, return-value]
        vision_manifest=VISION_MANIFEST,
        is_real_artifact_load=True,
    )
    assert smoke.text_passed is True
    assert smoke.tool_call_passed is True
    assert smoke.vision_passed is False
    assert smoke.capability_verification["vision_mmproj"] == "failed"
    assert smoke.details["vision"]["vision_cases_passed"] == 0
    assert len(smoke.details["vision"]["cases"]) == 3
    assert all(
        case["passed"] is False and "non-str" in case["error"].lower()
        for case in smoke.details["vision"]["cases"]
    )


def test_staged_resource_preflight_same_filesystem_increases_peak_and_enforces_combined_disk() -> None:
    cfg_cleanup = load_yaml_model(EXPORT_YAML, ExportConfig)
    cfg_no_cleanup = cfg_cleanup.model_copy(update={"cleanup_intermediates": False})

    sep_cleanup = compute_staged_export_requirements(cfg_cleanup, same_filesystem=False)
    same_cleanup = compute_staged_export_requirements(cfg_cleanup, same_filesystem=True)
    assert sep_cleanup.peak_temp_disk_gb == pytest.approx(120.0)
    assert same_cleanup.peak_temp_disk_gb > sep_cleanup.peak_temp_disk_gb
    assert same_cleanup.peak_temp_disk_gb == pytest.approx(206.0)

    sep_no_cleanup = compute_staged_export_requirements(cfg_no_cleanup, same_filesystem=False)
    same_no_cleanup = compute_staged_export_requirements(cfg_no_cleanup, same_filesystem=True)
    assert sep_no_cleanup.peak_temp_disk_gb == pytest.approx(206.0)
    assert same_no_cleanup.peak_temp_disk_gb > sep_no_cleanup.peak_temp_disk_gb
    assert same_no_cleanup.peak_temp_disk_gb == pytest.approx(260.0)

    # 150 GB passes when temp and Drive are separate filesystems (120 + 88),
    # but MUST fail when temp and Drive share one filesystem (206 > 150)!
    check_export_resources(
        host_ram_gb=128.0,
        gpu_vram_gb=96.0,
        temp_disk_free_gb=150.0,
        drive_free_gb=150.0,
        cfg=cfg_cleanup,
        same_filesystem=False,
    )
    with pytest.raises(ResourcePreflightError, match=r"(?i)temp.?disk|same.?filesystem"):
        check_export_resources(
            host_ram_gb=128.0,
            gpu_vram_gb=96.0,
            temp_disk_free_gb=150.0,
            drive_free_gb=150.0,
            cfg=cfg_cleanup,
            same_filesystem=True,
        )

    passed_same = check_export_resources(
        host_ram_gb=128.0,
        gpu_vram_gb=96.0,
        temp_disk_free_gb=220.0,
        drive_free_gb=220.0,
        cfg=cfg_cleanup,
        same_filesystem=True,
    )
    assert passed_same.peak_temp_disk_gb == pytest.approx(206.0)


def test_verify_merged_multimodal_dir_rejects_zero_byte_truncated_and_header_mismatched_shards(
    tmp_path: Path,
) -> None:
    # 1. Valid sharded safetensors dir passes verification & produces complete size_bytes + sha256 manifest.
    valid_dir = _create_merged_multimodal_fixture(
        tmp_path / "valid_sharded",
        include_vision_weights=True,
        create_all_shards=True,
    )
    verified = verify_merged_multimodal_dir(valid_dir)
    assert verified.language_tensor_count == 3
    assert verified.vision_tensor_count == 2
    assert verified.shard_files_verified == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]

    manifest = build_directory_integrity_manifest(valid_dir)
    assert "files_size_bytes" in manifest
    assert "files_sha256" in manifest
    assert "total_bytes" in manifest
    assert "verified_at" in manifest
    expected_rel_paths = sorted(
        p.relative_to(valid_dir).as_posix()
        for p in valid_dir.rglob("*")
        if p.is_file() and p.name != MERGED_MANIFEST_FILENAME
    )
    assert sorted(manifest["files_size_bytes"].keys()) == expected_rel_paths
    assert sorted(manifest["files_sha256"].keys()) == expected_rel_paths
    assert manifest["total_bytes"] == sum((valid_dir / rel).stat().st_size for rel in expected_rel_paths)
    for rel in expected_rel_paths:
        raw = (valid_dir / rel).read_bytes()
        assert manifest["files_size_bytes"][rel] == len(raw)
        assert manifest["files_sha256"][rel] == _sha256_bytes(raw)
    verify_directory_integrity_manifest(valid_dir, manifest)

    # 2. 0-byte shard file with valid index.json MUST fail.
    zero_byte_dir = _create_merged_multimodal_fixture(tmp_path / "zero_byte_shard")
    (zero_byte_dir / "model-00002-of-00002.safetensors").write_bytes(b"")
    with pytest.raises(MergeVerificationError, match=r"(?i)0-byte|empty|small|corrupt"):
        verify_merged_multimodal_dir(zero_byte_dir)

    # 3. Truncated shard file (valid header, truncated tensor payload bytes) MUST fail.
    truncated_dir = _create_merged_multimodal_fixture(tmp_path / "truncated_shard")
    shard2 = truncated_dir / "model-00002-of-00002.safetensors"
    shard2.write_bytes(shard2.read_bytes()[:-4])
    with pytest.raises(MergeVerificationError, match=r"(?i)offset|truncat|corrupt|size"):
        verify_merged_multimodal_dir(truncated_dir)

    # 4. Non-safetensors garbage shard bytes MUST fail.
    garbage_dir = _create_merged_multimodal_fixture(tmp_path / "garbage_shard")
    (garbage_dir / "model-00002-of-00002.safetensors").write_bytes(
        b"safetensors-shard:model-00002-of-00002.safetensors"
    )
    with pytest.raises(MergeVerificationError, match=r"(?i)header|corrupt|safetensors"):
        verify_merged_multimodal_dir(garbage_dir)

    # 5. Valid safetensors shard missing a tensor mapped to it in weight_map MUST fail.
    missing_tensor_dir = _create_merged_multimodal_fixture(tmp_path / "missing_tensor_in_shard")
    _save_safetensors_file(
        {"visual.blocks.0.attn.qkv.weight": torch.ones((2, 2), dtype=torch.float32)},
        missing_tensor_dir / "model-00002-of-00002.safetensors",
    )
    with pytest.raises(MergeVerificationError, match=r"visual\.merger\.mlp\.0\.weight"):
        verify_merged_multimodal_dir(missing_tensor_dir)

    # 6. Single-file model.safetensors with truncated payload bytes MUST fail.
    truncated_single_dir = _create_merged_multimodal_fixture(
        tmp_path / "truncated_single",
        use_single_safetensors=True,
    )
    single_file = truncated_single_dir / "model.safetensors"
    single_file.write_bytes(single_file.read_bytes()[:-4])
    with pytest.raises(MergeVerificationError, match=r"(?i)offset|truncat|corrupt|size"):
        verify_merged_multimodal_dir(truncated_single_dir)

    # 7. Directory manifest verification catches both size truncation AND same-size SHA256 corruption.
    same_size_corrupt_dir = tmp_path / "same_size_corrupt"
    shutil.copytree(valid_dir, same_size_corrupt_dir)
    target_shard = same_size_corrupt_dir / "model-00001-of-00002.safetensors"
    orig_bytes = bytearray(target_shard.read_bytes())
    orig_bytes[-1] ^= 0xFF
    target_shard.write_bytes(bytes(orig_bytes))
    with pytest.raises(MergeVerificationError, match=r"(?i)sha256|mismatch"):
        verify_directory_integrity_manifest(same_size_corrupt_dir, manifest)

    target_shard.write_bytes(bytes(orig_bytes[:-1]))
    with pytest.raises(MergeVerificationError, match=r"(?i)size|mismatch"):
        verify_directory_integrity_manifest(same_size_corrupt_dir, manifest)

