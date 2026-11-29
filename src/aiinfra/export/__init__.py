"""Stage-aware multimodal BF16 merge, GGUF + mmproj export, and real-load smoke gates."""

from aiinfra.export.gguf import (
    CapabilityStatus,
    ConverterBackend,
    ExportArtifact,
    ExportReport,
    MmprojPairing,
    UnsupportedExportError,
    export_gguf_and_mmproj,
)
from aiinfra.export.merger import (
    MergedWeightVerification,
    MergeVerificationError,
    merge_lora_preserving_multimodal,
    verify_merged_multimodal_dir,
)
from aiinfra.export.preflight import (
    ExportResourcePlan,
    ResourcePreflightError,
    StageDiskEstimate,
    check_export_resources,
    compute_staged_export_requirements,
)
from aiinfra.export.smoke import (
    SmokeCheckResult,
    run_post_export_smoke,
)

__all__ = [
    "CapabilityStatus",
    "ConverterBackend",
    "ExportArtifact",
    "ExportReport",
    "ExportResourcePlan",
    "MergeVerificationError",
    "MergedWeightVerification",
    "MmprojPairing",
    "ResourcePreflightError",
    "SmokeCheckResult",
    "StageDiskEstimate",
    "UnsupportedExportError",
    "check_export_resources",
    "compute_staged_export_requirements",
    "export_gguf_and_mmproj",
    "merge_lora_preserving_multimodal",
    "run_post_export_smoke",
    "verify_merged_multimodal_dir",
]
