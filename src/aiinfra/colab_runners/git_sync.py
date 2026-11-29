"""Immutable commit Git repository sync for Colab local working disk."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from aiinfra.config_schema import IMMUTABLE_SHA_RE

_IMMUTABLE_COMMIT_PATTERN = re.compile(IMMUTABLE_SHA_RE)


class GitSyncError(RuntimeError):
    """Raised when repository cloning, fetching, immutable commit checkout, or cleanliness fails."""


def _run_git(args: list[str], cwd: Path | None = None) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd is not None else None,
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise GitSyncError(f"git {' '.join(args)} failed: {stderr}")
    return proc.stdout


def _validate_commit_sha(commit: str) -> str:
    if not isinstance(commit, str) or _IMMUTABLE_COMMIT_PATTERN.fullmatch(commit) is None:
        raise GitSyncError(
            f"commit must be an immutable lowercase hex SHA matching {IMMUTABLE_SHA_RE}; "
            f"got {commit!r}"
        )
    return commit


def _ensure_commit_available(dest: Path, commit: str) -> None:
    probe = subprocess.run(
        ["git", "-C", str(dest), "cat-file", "-e", f"{commit}^{{commit}}"],
        check=False,
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        _run_git(["-C", str(dest), "fetch", "origin", commit])


def sync_git_repo(repo_url: str, commit: str, dest_dir: Path) -> dict[str, str]:
    """Clone or fetch `repo_url` into `dest_dir` and detach-checkout exact immutable `commit`."""
    if not isinstance(repo_url, str) or not repo_url.strip():
        raise GitSyncError("repo_url must be a non-empty string")
    clean_url = repo_url.strip()
    clean_commit = _validate_commit_sha(commit)
    dest = Path(dest_dir)

    if (dest / ".git").exists():
        origin_url = _run_git(["-C", str(dest), "remote", "get-url", "origin"]).strip()
        if origin_url != clean_url:
            raise GitSyncError(
                f"Existing repository at {dest} has origin {origin_url!r}, expected {clean_url!r}"
            )
        pre_status = _run_git(["-C", str(dest), "status", "--porcelain"]).strip()
        if pre_status:
            raise GitSyncError(
                f"Existing repository at {dest} has dirty working tree; refusing overwrite:\n{pre_status}"
            )
        _run_git(["-C", str(dest), "fetch", "--prune", "--tags", "origin"])
        _ensure_commit_available(dest, clean_commit)
    else:
        if dest.exists() and any(dest.iterdir()):
            raise GitSyncError(
                f"Destination directory {dest} exists and is non-empty without a .git directory"
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        _run_git(["clone", "--no-checkout", clean_url, str(dest)])
        _ensure_commit_available(dest, clean_commit)

    target_sha = _run_git(
        ["-C", str(dest), "rev-parse", "--verify", f"{clean_commit}^{{commit}}"]
    ).strip()
    if not target_sha.startswith(clean_commit):
        raise GitSyncError(
            f"Resolved commit {target_sha!r} does not match requested commit {clean_commit!r}"
        )

    _run_git(["-C", str(dest), "checkout", "--detach", target_sha])
    head_sha = _run_git(["-C", str(dest), "rev-parse", "HEAD"]).strip()
    if head_sha != target_sha:
        raise GitSyncError(f"HEAD verification failed: expected {target_sha}, got {head_sha}")

    post_status = _run_git(["-C", str(dest), "status", "--porcelain"]).strip()
    if post_status:
        raise GitSyncError(
            f"Checked out repository at {dest} is not clean after checkout:\n{post_status}"
        )

    return {
        "repo_url": clean_url,
        "commit": head_sha,
        "dest_dir": str(dest),
    }
