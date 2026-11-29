"""Hardware, host RAM, temp disk, and actual Google Drive free-space verification."""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
from pathlib import Path

import torch
from pydantic import BaseModel

from aiinfra.config_schema import HardwareConfig, StorageConfig

_BYTES_PER_GIB = float(1024**3)


class HardwareMismatchError(RuntimeError):
    """Raised when actual GPU, host RAM, temp disk, or Drive free space violates profile bounds."""


class HardwareProbe(BaseModel):
    """Snapshot of probed compute, host RAM, temp disk, and Google Drive free space."""

    gpu_name: str | None
    gpu_vram_gb: float
    host_ram_gb: float
    temp_disk_free_gb: float
    drive_free_gb: float | None = None


def _probe_gpu() -> tuple[str | None, float]:
    if not torch.cuda.is_available():
        return None, 0.0
    props = torch.cuda.get_device_properties(0)
    return str(props.name), round(float(props.total_memory) / _BYTES_PER_GIB, 2)


def _probe_host_ram_gb() -> float:
    if sys.platform == "win32":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return round(float(status.ullTotalPhys) / _BYTES_PER_GIB, 2)
        return 0.0

    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    total_bytes = int(parts[1]) * 1024
                    return round(float(total_bytes) / _BYTES_PER_GIB, 2)

    if hasattr(os, "sysconf"):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            if isinstance(page_size, int) and isinstance(phys_pages, int) and page_size > 0 and phys_pages > 0:
                return round(float(page_size * phys_pages) / _BYTES_PER_GIB, 2)
        except (ValueError, OSError):
            pass

    return 0.0


def _resolve_existing_temp_anchor(temp_dir: Path) -> Path:
    candidate = Path(temp_dir).expanduser()
    for path in (candidate, *candidate.parents):
        if path.exists():
            return path
    raise FileNotFoundError(f"No existing filesystem ancestor found for temp_dir={temp_dir}")


def _resolve_drive_anchor(drive_dir: Path) -> Path | None:
    candidate = Path(drive_dir).expanduser()
    if candidate.exists():
        return candidate
    # On Colab, `/content/drive/MyDrive` is mounted before `/content/drive/MyDrive/AIInfra` exists.
    if candidate.parent.exists() and candidate.parent.name in {"MyDrive", "Shared drives"}:
        return candidate.parent
    return None


def _disk_free_gb(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return round(float(usage.free) / _BYTES_PER_GIB, 2)


def probe_hardware(temp_dir: Path, drive_dir: Path | None = None) -> HardwareProbe:
    """Dynamically probe GPU VRAM, host RAM, temp disk free space, and actual Drive free space."""
    gpu_name, gpu_vram_gb = _probe_gpu()
    host_ram_gb = _probe_host_ram_gb()
    temp_anchor = _resolve_existing_temp_anchor(Path(temp_dir))
    temp_disk_free_gb = _disk_free_gb(temp_anchor)

    drive_free_gb: float | None = None
    if drive_dir is not None:
        drive_anchor = _resolve_drive_anchor(Path(drive_dir))
        if drive_anchor is not None:
            drive_free_gb = _disk_free_gb(drive_anchor)

    return HardwareProbe(
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        host_ram_gb=host_ram_gb,
        temp_disk_free_gb=temp_disk_free_gb,
        drive_free_gb=drive_free_gb,
    )


def validate_hardware_against_profile(
    probe: HardwareProbe,
    profile: HardwareConfig,
    storage: StorageConfig | None = None,
) -> None:
    """Fail fast on insufficient VRAM, host RAM, temp disk, or actual Drive free space."""
    failures: list[str] = []

    if probe.gpu_vram_gb < profile.min_vram_gb:
        failures.append(
            f"GPU VRAM {probe.gpu_vram_gb:.2f} GB < required {profile.min_vram_gb:.2f} GB "
            f"(detected GPU={probe.gpu_name!r}, profile={profile.name!r})"
        )
    if probe.host_ram_gb < profile.min_host_ram_gb:
        failures.append(
            f"Host RAM {probe.host_ram_gb:.2f} GB < required {profile.min_host_ram_gb:.2f} GB "
            f"(profile={profile.name!r})"
        )
    if probe.temp_disk_free_gb < profile.min_temp_disk_gb:
        failures.append(
            f"Temp disk free {probe.temp_disk_free_gb:.2f} GB < required "
            f"{profile.min_temp_disk_gb:.2f} GB (profile={profile.name!r})"
        )
    if (
        storage is not None
        and probe.drive_free_gb is not None
        and probe.drive_free_gb < storage.min_drive_free_gb
    ):
        failures.append(
            f"Google Drive actual free space {probe.drive_free_gb:.2f} GB < required "
            f"{storage.min_drive_free_gb:.2f} GB (drive_root={storage.drive_root!r})"
        )

    if failures:
        raise HardwareMismatchError(
            "Hardware/storage guard rejected configuration without silent downgrade: "
            + "; ".join(failures)
        )
