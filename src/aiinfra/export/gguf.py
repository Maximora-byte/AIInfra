"""GGUF + matched mmproj export with SHA256 digests, limitation tracking, and real-load gates."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Protocol, get_args, runtime_checkable

from pydantic import BaseModel, Field

from aiinfra.config_schema import ExportConfig
from aiinfra.export.merger import verify_merged_multimodal_dir
from aiinfra.export.smoke import CapabilityStatus, SmokeCheckResult, _sha256_file

_CAPABILITY_KEYS: tuple[str, ...] = ("text_chat", "tool_calls", "vision_mmproj")
_CAPABILITY_FLAG_KEYS: dict[str, str] = {
    "text_chat": "text_passed",
    "tool_calls": "tool_call_passed",
    "vision_mmproj": "vision_passed",
}
_VALID_CAPABILITY_STATUSES: frozenset[str] = frozenset(get_args(CapabilityStatus))


class UnsupportedExportError(RuntimeError):
    """Raised by a converter backend when GGUF quantization or mmproj export is unsupported."""


class ExportArtifact(BaseModel):
    """Single exported file artifact with cryptographic SHA256 digest and role."""

    path: str
    sha256: str
    size_bytes: int
    quant: str
    role: Literal["language_gguf", "mmproj", "merged_bf16"]


class MmprojPairing(BaseModel):
    """Explicit pairing mapping between produced mmproj GGUF and language GGUFs by SHA256."""

    mmproj_path: str
    mmproj_sha256: str
    paired_language_ggufs: dict[str, str] = Field(default_factory=dict)


class ExportReport(BaseModel):
    """Honest export report tracking artifacts, converter version, limitations, and verification."""

    merged_dir: str
    artifacts: list[ExportArtifact] = Field(default_factory=list)
    converter_name: str
    converter_version: str
    mmproj_pairing: MmprojPairing | None = None
    unsupported_limitations: list[str] = Field(default_factory=list)
    capability_verification: dict[str, CapabilityStatus]
    verified: bool


@runtime_checkable
class ConverterBackend(Protocol):
    """Protocol for GGUF and multimodal projector conversion backends."""

    name: str
    version: str

    def convert_language_gguf(self, merged_dir: Path, output_dir: Path, quant: str) -> Path:
        """Convert merged BF16 directory to a quantized language GGUF file."""
        ...

    def convert_mmproj(self, merged_dir: Path, output_dir: Path) -> Path:
        """Convert merged BF16 vision tower/projector to a matched mmproj GGUF file."""
        ...


def _infer_mmproj_quant_label(mmproj_path: Path) -> str:
    lowered = mmproj_path.name.lower()
    if "bf16" in lowered:
        return "BF16"
    if "f16" in lowered:
        return "F16"
    return "mmproj"


def _normalize_smoke_payload(
    smoke_results: SmokeCheckResult | Mapping[str, Any] | None,
) -> tuple[bool, dict[str, CapabilityStatus]]:
    caps: dict[str, CapabilityStatus] = {key: "unverified" for key in _CAPABILITY_KEYS}
    if smoke_results is None:
        return False, caps

    data = (
        smoke_results.model_dump()
        if isinstance(smoke_results, SmokeCheckResult)
        else dict(smoke_results)
    )
    is_real_load = bool(data.get("is_real_artifact_load", False))
    raw_caps = data.get("capability_verification")
    if isinstance(raw_caps, Mapping):
        for key in _CAPABILITY_KEYS:
            val = raw_caps.get(key)
            if val is None:
                continue
            if val not in _VALID_CAPABILITY_STATUSES:
                raise ValueError(f"Invalid capability status {val!r} for {key!r}")
            # Never allow verified_real_load without an explicit real artifact load flag.
            if val == "verified_real_load" and not is_real_load:
                caps[key] = "mock_only"
            else:
                caps[key] = val  # type: ignore[assignment]

    for key, flag_key in _CAPABILITY_FLAG_KEYS.items():
        if flag_key in data:
            flag_val = data[flag_key]
            if flag_val is False:
                caps[key] = "failed"
            elif flag_val is None and key == "vision_mmproj" and caps[key] == "verified_real_load":
                caps[key] = "unverified"
    return is_real_load, caps


def export_gguf_and_mmproj(
    merged_dir: Path,
    output_dir: Path,
    cfg: ExportConfig,
    converter: ConverterBackend,
    smoke_results: SmokeCheckResult | Mapping[str, Any] | None = None,
    report_path: Path | None = None,
) -> ExportReport:
    """Export language GGUFs and matched mmproj while preserving merged weights and honesty gates."""
    merged_path = Path(merged_dir)
    out_path = Path(output_dir)

    if not isinstance(converter.name, str) or not converter.name.strip():
        raise ValueError("converter.name must be a non-empty string")
    if not isinstance(converter.version, str) or not converter.version.strip():
        raise ValueError("converter.version must be a non-empty string")

    verify_merged_multimodal_dir(merged_path)
    out_path.mkdir(parents=True, exist_ok=True)

    artifacts: list[ExportArtifact] = []
    paired_language_ggufs: dict[str, str] = {}
    unsupported_limitations: list[str] = []

    for quant in cfg.gguf_quants:
        try:
            gguf_file = Path(converter.convert_language_gguf(merged_path, out_path, quant))
        except UnsupportedExportError as exc:
            unsupported_limitations.append(str(exc))
            continue
        if not gguf_file.is_file():
            raise FileNotFoundError(
                f"Converter {converter.name!r} returned missing GGUF path: {gguf_file}"
            )
        digest = _sha256_file(gguf_file)
        artifacts.append(
            ExportArtifact(
                path=str(gguf_file),
                sha256=digest,
                size_bytes=gguf_file.stat().st_size,
                quant=quant,
                role="language_gguf",
            )
        )
        paired_language_ggufs[gguf_file.name] = digest

    mmproj_pairing: MmprojPairing | None = None
    mmproj_unsupported = False
    if cfg.export_mmproj:
        try:
            mmproj_file = Path(converter.convert_mmproj(merged_path, out_path))
        except UnsupportedExportError as exc:
            unsupported_limitations.append(str(exc))
            mmproj_unsupported = True
        else:
            if not mmproj_file.is_file():
                raise FileNotFoundError(
                    f"Converter {converter.name!r} returned missing mmproj path: {mmproj_file}"
                )
            mmproj_sha256 = _sha256_file(mmproj_file)
            artifacts.append(
                ExportArtifact(
                    path=str(mmproj_file),
                    sha256=mmproj_sha256,
                    size_bytes=mmproj_file.stat().st_size,
                    quant=_infer_mmproj_quant_label(mmproj_file),
                    role="mmproj",
                )
            )
            mmproj_pairing = MmprojPairing(
                mmproj_path=str(mmproj_file),
                mmproj_sha256=mmproj_sha256,
                paired_language_ggufs=paired_language_ggufs,
            )

    is_real_load, capability_verification = _normalize_smoke_payload(smoke_results)
    if mmproj_unsupported:
        capability_verification["vision_mmproj"] = "unsupported"

    target_capabilities: tuple[str, ...] = (
        ("text_chat", "tool_calls", "vision_mmproj")
        if cfg.export_mmproj
        else ("text_chat", "tool_calls")
    )
    language_artifacts = [a for a in artifacts if a.role == "language_gguf"]
    verified = (
        is_real_load
        and len(unsupported_limitations) == 0
        and len(language_artifacts) == len(cfg.gguf_quants)
        and (not cfg.export_mmproj or mmproj_pairing is not None)
        and all(capability_verification[cap] == "verified_real_load" for cap in target_capabilities)
    )

    report = ExportReport(
        merged_dir=str(merged_path),
        artifacts=artifacts,
        converter_name=converter.name,
        converter_version=converter.version,
        mmproj_pairing=mmproj_pairing,
        unsupported_limitations=unsupported_limitations,
        capability_verification=capability_verification,
        verified=verified,
    )

    if report_path is not None:
        rpath = Path(report_path)
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(json.dumps(report.model_dump(), indent=2) + "\n", encoding="utf-8")

    return report
