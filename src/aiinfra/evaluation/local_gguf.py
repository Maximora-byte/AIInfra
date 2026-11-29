"""Local llama.cpp GGUF launch profile builder (text-only default vs. optional vision)."""

from __future__ import annotations

from pathlib import Path

from aiinfra.config_schema import LocalGgufProfile, LocalGgufProfilesConfig


def _resolve_profile(
    profile_name: str, profiles_cfg: LocalGgufProfilesConfig
) -> LocalGgufProfile:
    if profile_name in {"default_text_only", profiles_cfg.default_text_only.name}:
        return profiles_cfg.default_text_only
    if profile_name in {"optional_vision", profiles_cfg.optional_vision.name}:
        return profiles_cfg.optional_vision
    raise ValueError(
        f"Unknown local GGUF profile {profile_name!r}; expected 'default_text_only' or 'optional_vision'"
    )


def build_llama_server_command(
    profile_name: str,
    profiles_cfg: LocalGgufProfilesConfig,
    gguf_path: Path,
    mmproj_path: Path | None = None,
    llama_server_bin: str = "llama-server",
    port: int = 8080,
) -> list[str]:
    """Build deterministic `llama-server` CLI arguments respecting text-only vs. optional vision."""
    if not llama_server_bin.strip():
        raise ValueError("llama_server_bin must be non-empty")
    if port <= 0 or port > 65535:
        raise ValueError(f"port must be in 1..65535, got {port}")

    profile = _resolve_profile(profile_name, profiles_cfg)
    cmd = [
        llama_server_bin,
        "-m",
        str(gguf_path),
        "-ngl",
        str(profile.n_gpu_layers),
        "-c",
        str(profile.ctx_size),
        "-t",
        str(profile.threads),
        "--port",
        str(port),
    ]

    if profile.load_mmproj:
        if mmproj_path is None:
            raise ValueError(
                f"Profile {profile.name!r} has load_mmproj=True and requires a non-None mmproj_path"
            )
        cmd.extend(["--mmproj", str(mmproj_path)])

    return cmd
