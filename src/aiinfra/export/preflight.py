"""Stage-aware host RAM, GPU VRAM, temp disk, and Google Drive resource preflight for export."""

from __future__ import annotations

from pydantic import BaseModel, Field

from aiinfra.config_schema import ExportConfig


class ResourcePreflightError(RuntimeError):
    """Raised when host RAM, GPU VRAM, temp disk, or Drive free space is insufficient for export."""


class StageDiskEstimate(BaseModel):
    """Disk and host RAM estimate for a single export stage."""

    stage: str
    retained_files: list[str] = Field(default_factory=list)
    cleaned_after_stage: list[str] = Field(default_factory=list)
    required_temp_disk_gb: float
    required_host_ram_gb: float


class ExportResourcePlan(BaseModel):
    """Full stage-by-stage resource plan across temp disk, host RAM, and Google Drive."""

    cleanup_intermediates: bool
    same_filesystem: bool = False
    stages: dict[str, StageDiskEstimate]
    peak_temp_disk_gb: float
    required_host_ram_gb: float
    required_drive_free_gb: float


def compute_staged_export_requirements(
    cfg: ExportConfig,
    safety_margin_gb: float = 10.0,
    same_filesystem: bool = False,
) -> ExportResourcePlan:
    """Compute per-stage temp disk, host RAM, and retained Google Drive space requirements."""
    if safety_margin_gb < 0.0:
        raise ValueError(f"safety_margin_gb must be >= 0.0, got {safety_margin_gb}")

    base_gb = cfg.base_cache_gb
    merged_gb = cfg.merged_bf16_gb
    f16_gb = cfg.f16_gguf_gb
    quants_gb = len(cfg.gguf_quants) * cfg.quant_gb_each
    mmproj_gb = cfg.mmproj_gb if cfg.export_mmproj else 0.0

    quant_labels = [f"gguf:{quant}" for quant in cfg.gguf_quants]
    merge_ram_gb = cfg.min_host_ram_gb
    convert_ram_gb = cfg.min_host_ram_gb
    mmproj_ram_gb = min(cfg.min_host_ram_gb, max(16.0, cfg.mmproj_gb * 8.0)) if cfg.export_mmproj else 4.0
    quant_ram_gb = min(cfg.min_host_ram_gb, max(32.0, cfg.f16_gguf_gb))
    sync_ram_gb = min(cfg.min_host_ram_gb, 8.0)

    stages: dict[str, StageDiskEstimate] = {}
    if cfg.cleanup_intermediates and not same_filesystem:
        # Stage 1: Merge LoRA into BF16 using base cache -> purge base cache afterwards.
        stages["merge_bf16"] = StageDiskEstimate(
            stage="merge_bf16",
            retained_files=["merged_bf16"],
            cleaned_after_stage=["base_cache"],
            required_temp_disk_gb=round(base_gb + merged_gb + safety_margin_gb, 4),
            required_host_ram_gb=merge_ram_gb,
        )

        # Stage 2: Convert merged BF16 -> intermediate F16 GGUF.
        # If mmproj is skipped, merged_bf16 can be synced & purged immediately after convert.
        convert_cleaned = [] if cfg.export_mmproj else ["merged_bf16"]
        convert_retained = (
            ["merged_bf16", "f16_gguf"] if cfg.export_mmproj else ["f16_gguf"]
        )
        stages["convert_f16_gguf"] = StageDiskEstimate(
            stage="convert_f16_gguf",
            retained_files=convert_retained,
            cleaned_after_stage=convert_cleaned,
            required_temp_disk_gb=round(merged_gb + f16_gb + safety_margin_gb, 4),
            required_host_ram_gb=convert_ram_gb,
        )

        # Stage 3: Export mmproj from merged_bf16 (when enabled), then sync & purge merged_bf16.
        if cfg.export_mmproj:
            stages["export_mmproj"] = StageDiskEstimate(
                stage="export_mmproj",
                retained_files=["f16_gguf", "mmproj"],
                cleaned_after_stage=["merged_bf16"],
                required_temp_disk_gb=round(merged_gb + f16_gb + mmproj_gb + safety_margin_gb, 4),
                required_host_ram_gb=mmproj_ram_gb,
            )
        else:
            stages["export_mmproj"] = StageDiskEstimate(
                stage="export_mmproj",
                retained_files=["f16_gguf"],
                cleaned_after_stage=[],
                required_temp_disk_gb=round(f16_gb + safety_margin_gb, 4),
                required_host_ram_gb=mmproj_ram_gb,
            )

        # Stage 4: Quantize F16 GGUF -> configured GGUF profiles, then purge F16 GGUF.
        quant_retained = [*quant_labels, "mmproj"] if cfg.export_mmproj else [*quant_labels]
        stages["quantize_gguf"] = StageDiskEstimate(
            stage="quantize_gguf",
            retained_files=quant_retained,
            cleaned_after_stage=["f16_gguf"],
            required_temp_disk_gb=round(f16_gb + quants_gb + mmproj_gb + safety_margin_gb, 4),
            required_host_ram_gb=quant_ram_gb,
        )

        # Stage 5: Sync final quantized GGUF + mmproj to Google Drive and clean temp copies.
        stages["sync_to_drive"] = StageDiskEstimate(
            stage="sync_to_drive",
            retained_files=[],
            cleaned_after_stage=list(quant_retained),
            required_temp_disk_gb=round(quants_gb + mmproj_gb + safety_margin_gb, 4),
            required_host_ram_gb=sync_ram_gb,
        )
    elif cfg.cleanup_intermediates and same_filesystem:
        # Temp staging and Drive export dir share one physical filesystem:
        # merged_bf16 is synced to Drive right after merge while local merged_bf16 stays until GGUF/mmproj finish.
        stages["merge_bf16"] = StageDiskEstimate(
            stage="merge_bf16",
            retained_files=["merged_bf16"],
            cleaned_after_stage=["base_cache"],
            required_temp_disk_gb=round(base_gb + merged_gb + safety_margin_gb, 4),
            required_host_ram_gb=merge_ram_gb,
        )

        stages["convert_f16_gguf"] = StageDiskEstimate(
            stage="convert_f16_gguf",
            retained_files=["merged_bf16", "drive:merged_bf16", "f16_gguf"],
            cleaned_after_stage=[],
            required_temp_disk_gb=round(merged_gb + merged_gb + f16_gb + safety_margin_gb, 4),
            required_host_ram_gb=convert_ram_gb,
        )

        mmproj_retained = (
            ["merged_bf16", "drive:merged_bf16", "f16_gguf", "mmproj"]
            if cfg.export_mmproj
            else ["merged_bf16", "drive:merged_bf16", "f16_gguf"]
        )
        stages["export_mmproj"] = StageDiskEstimate(
            stage="export_mmproj",
            retained_files=mmproj_retained,
            cleaned_after_stage=[],
            required_temp_disk_gb=round(
                merged_gb + merged_gb + f16_gb + mmproj_gb + safety_margin_gb, 4
            ),
            required_host_ram_gb=mmproj_ram_gb,
        )

        retained_outputs = (
            ["drive:merged_bf16", *quant_labels, "mmproj"]
            if cfg.export_mmproj
            else ["drive:merged_bf16", *quant_labels]
        )
        stages["quantize_gguf"] = StageDiskEstimate(
            stage="quantize_gguf",
            retained_files=list(retained_outputs),
            cleaned_after_stage=["merged_bf16", "f16_gguf"],
            required_temp_disk_gb=round(
                merged_gb + merged_gb + f16_gb + quants_gb + mmproj_gb + safety_margin_gb, 4
            ),
            required_host_ram_gb=quant_ram_gb,
        )

        stages["sync_to_drive"] = StageDiskEstimate(
            stage="sync_to_drive",
            retained_files=list(retained_outputs),
            cleaned_after_stage=[],
            required_temp_disk_gb=round(
                merged_gb + quants_gb + mmproj_gb + safety_margin_gb, 4
            ),
            required_host_ram_gb=sync_ram_gb,
        )
    else:
        # All intermediates coexist on temp disk across stages without cleanup;
        # when same_filesystem=True, synced drive:merged_bf16 also resides on the same filesystem.
        drive_merged_extra = merged_gb if same_filesystem else 0.0
        drive_merged_label = ["drive:merged_bf16"] if same_filesystem else []

        merge_files = ["base_cache", "merged_bf16"]
        stages["merge_bf16"] = StageDiskEstimate(
            stage="merge_bf16",
            retained_files=list(merge_files),
            cleaned_after_stage=[],
            required_temp_disk_gb=round(base_gb + merged_gb + safety_margin_gb, 4),
            required_host_ram_gb=merge_ram_gb,
        )

        convert_files = [*merge_files, *drive_merged_label, "f16_gguf"]
        stages["convert_f16_gguf"] = StageDiskEstimate(
            stage="convert_f16_gguf",
            retained_files=list(convert_files),
            cleaned_after_stage=[],
            required_temp_disk_gb=round(
                base_gb + merged_gb + drive_merged_extra + f16_gb + safety_margin_gb, 4
            ),
            required_host_ram_gb=convert_ram_gb,
        )

        mmproj_files = [*convert_files, "mmproj"] if cfg.export_mmproj else list(convert_files)
        stages["export_mmproj"] = StageDiskEstimate(
            stage="export_mmproj",
            retained_files=list(mmproj_files),
            cleaned_after_stage=[],
            required_temp_disk_gb=round(
                base_gb
                + merged_gb
                + drive_merged_extra
                + f16_gb
                + mmproj_gb
                + safety_margin_gb,
                4,
            ),
            required_host_ram_gb=mmproj_ram_gb,
        )

        quant_files = [*mmproj_files, *quant_labels]
        all_coexisting_gb = (
            base_gb
            + merged_gb
            + drive_merged_extra
            + f16_gb
            + quants_gb
            + mmproj_gb
            + safety_margin_gb
        )
        stages["quantize_gguf"] = StageDiskEstimate(
            stage="quantize_gguf",
            retained_files=list(quant_files),
            cleaned_after_stage=[],
            required_temp_disk_gb=round(all_coexisting_gb, 4),
            required_host_ram_gb=quant_ram_gb,
        )

        stages["sync_to_drive"] = StageDiskEstimate(
            stage="sync_to_drive",
            retained_files=list(quant_files),
            cleaned_after_stage=[],
            required_temp_disk_gb=round(all_coexisting_gb, 4),
            required_host_ram_gb=sync_ram_gb,
        )

    peak_temp_disk_gb = max(est.required_temp_disk_gb for est in stages.values())
    required_host_ram_gb = max(est.required_host_ram_gb for est in stages.values())
    required_drive_free_gb = round(merged_gb + quants_gb + mmproj_gb, 4)

    return ExportResourcePlan(
        cleanup_intermediates=cfg.cleanup_intermediates,
        same_filesystem=same_filesystem,
        stages=stages,
        peak_temp_disk_gb=peak_temp_disk_gb,
        required_host_ram_gb=required_host_ram_gb,
        required_drive_free_gb=required_drive_free_gb,
    )


def check_export_resources(
    host_ram_gb: float,
    gpu_vram_gb: float,
    temp_disk_free_gb: float,
    drive_free_gb: float,
    cfg: ExportConfig,
    min_gpu_vram_gb: float = 0.0,
    safety_margin_gb: float = 10.0,
    same_filesystem: bool = False,
) -> ExportResourcePlan:
    """Validate host RAM, GPU VRAM, temp disk, and Drive free space against staged export plan."""
    for name, value in (
        ("host_ram_gb", host_ram_gb),
        ("gpu_vram_gb", gpu_vram_gb),
        ("temp_disk_free_gb", temp_disk_free_gb),
        ("drive_free_gb", drive_free_gb),
        ("min_gpu_vram_gb", min_gpu_vram_gb),
    ):
        if value < 0.0:
            raise ValueError(f"{name} must be >= 0.0, got {value}")

    plan = compute_staged_export_requirements(
        cfg,
        safety_margin_gb=safety_margin_gb,
        same_filesystem=same_filesystem,
    )
    failures: list[str] = []

    if host_ram_gb < plan.required_host_ram_gb:
        failures.append(
            f"Host RAM {host_ram_gb:.2f} GB < required {plan.required_host_ram_gb:.2f} GB"
        )
    if gpu_vram_gb < min_gpu_vram_gb:
        failures.append(
            f"GPU VRAM {gpu_vram_gb:.2f} GB < required {min_gpu_vram_gb:.2f} GB"
        )
    if temp_disk_free_gb < plan.peak_temp_disk_gb:
        bottleneck_stages = [
            stage_name
            for stage_name, est in plan.stages.items()
            if est.required_temp_disk_gb == plan.peak_temp_disk_gb
        ]
        failures.append(
            f"Temp disk free {temp_disk_free_gb:.2f} GB < staged peak "
            f"{plan.peak_temp_disk_gb:.2f} GB (cleanup_intermediates={cfg.cleanup_intermediates}, "
            f"same_filesystem={same_filesystem}, peak_stages={bottleneck_stages})"
        )
    if drive_free_gb < plan.required_drive_free_gb:
        failures.append(
            f"Google Drive free space {drive_free_gb:.2f} GB < required retained outputs "
            f"{plan.required_drive_free_gb:.2f} GB"
        )

    if failures:
        raise ResourcePreflightError(
            "Export resource preflight failed: " + "; ".join(failures)
        )
    return plan
