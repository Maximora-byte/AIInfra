"""Deduplication, group-isolated splitting, leakage detection, and dataset building."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from aiinfra.config_schema import DataMixConfig
from aiinfra.data_pipeline.schema import CanonicalSample, DatasetManifest, SourceStats

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")


def _normalize_whitespace(text: str) -> str:
    """Collapse whitespace runs without stripping digits, punctuation, or identifiers."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def _normalize_json_value(value: Any) -> Any:
    """Recursively normalize string whitespace in JSON structures while preserving digits."""
    if isinstance(value, str):
        return _normalize_whitespace(value)
    if isinstance(value, list):
        return [_normalize_json_value(item) for item in value]
    if isinstance(value, dict):
        return {
            _normalize_whitespace(str(k)): _normalize_json_value(v)
            for k, v in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    return value


def content_fingerprint(sample: CanonicalSample) -> str:
    """Compute a deterministic SHA-256 fingerprint normalizing whitespace only."""
    payload = {
        "tools": _normalize_json_value(sample.tools),
        "messages": [
            {
                "role": msg.role,
                "content": _normalize_whitespace(msg.content),
                "thinking": (
                    _normalize_whitespace(msg.thinking)
                    if msg.thinking is not None
                    else None
                ),
                "name": (
                    _normalize_whitespace(msg.name) if msg.name is not None else None
                ),
                "tool_calls": [
                    {
                        "name": _normalize_whitespace(tc.name),
                        "arguments": _normalize_json_value(tc.arguments),
                    }
                    for tc in msg.tool_calls
                ],
            }
            for msg in sample.messages
        ],
    }
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def deduplicate_samples(
    samples: list[CanonicalSample],
) -> tuple[list[CanonicalSample], int]:
    """Remove exact content duplicates while preserving numeric/identifier variants."""
    seen: set[str] = set()
    deduped: list[CanonicalSample] = []
    removed = 0
    for sample in samples:
        fp = content_fingerprint(sample)
        if fp in seen:
            removed += 1
            continue
        seen.add(fp)
        deduped.append(sample)
    return deduped, removed


def check_split_leakage(
    train: list[CanonicalSample],
    val: list[CanonicalSample],
    test: list[CanonicalSample],
) -> list[str]:
    """Detect any content fingerprint or group_id overlap across train/val/test."""
    splits: dict[str, list[CanonicalSample]] = {
        "train": train,
        "val": val,
        "test": test,
    }
    fp_index: dict[str, dict[str, list[str]]] = {}
    group_index: dict[str, dict[str, list[str]]] = {}

    for split_name, split_samples in splits.items():
        fps: dict[str, list[str]] = defaultdict(list)
        groups: dict[str, list[str]] = defaultdict(list)
        for sample in split_samples:
            fps[content_fingerprint(sample)].append(sample.sample_id)
            groups[sample.group_id].append(sample.sample_id)
        fp_index[split_name] = fps
        group_index[split_name] = groups

    violations: list[str] = []
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        for fp in sorted(set(fp_index[left]) & set(fp_index[right])):
            sample_ids = fp_index[left][fp] + fp_index[right][fp]
            violations.append(
                f"Content fingerprint overlap between {left} and {right}: "
                f"fingerprint={fp[:16]} sample_ids={sample_ids}"
            )
        for gid in sorted(set(group_index[left]) & set(group_index[right])):
            sample_ids = group_index[left][gid] + group_index[right][gid]
            violations.append(
                f"group_id overlap between {left} and {right}: "
                f"group_id={gid!r} sample_ids={sample_ids}"
            )
    return violations


def _resolve_source_maps(
    config: DataMixConfig,
) -> tuple[dict[str, str], dict[str, str]]:
    """Return (repo_or_name -> source_name, repo_or_name -> usage) lookup tables."""
    name_map: dict[str, str] = {}
    usage_map: dict[str, str] = {}
    for src in config.sources:
        name_map[src.repo_id] = src.name
        name_map[src.name] = src.name
        usage_map[src.repo_id] = src.usage
        usage_map[src.name] = src.usage
    return name_map, usage_map


def _group_sort_key(group_id: str, seed: int) -> str:
    """Compute a deterministic hash key for ordering groups before split slicing."""
    digest = hashlib.sha256(f"{seed}:{group_id}".encode("utf-8")).hexdigest()
    return f"{digest}:{group_id}"


def _assign_group_splits(
    kept_samples: list[CanonicalSample],
    config: DataMixConfig,
    usage_map: dict[str, str],
) -> tuple[list[CanonicalSample], list[CanonicalSample], list[CanonicalSample]]:
    """Assign each group_id exclusively to one of train, val, or test."""
    grouped: dict[str, list[CanonicalSample]] = defaultdict(list)
    group_usages: dict[str, set[str]] = defaultdict(set)

    for sample in kept_samples:
        grouped[sample.group_id].append(sample)
        group_usages[sample.group_id].add(usage_map.get(sample.source_repo, "train"))

    train_groups: list[str] = []
    val_groups: list[str] = []
    test_groups: list[str] = []
    flexible_groups: list[str] = []

    for gid in sorted(grouped):
        usages = group_usages[gid]
        if len(usages) > 1:
            raise ValueError(
                f"group_id={gid!r} spans conflicting configured usages: {sorted(usages)}"
            )
        usage = next(iter(usages))
        if usage == "val":
            val_groups.append(gid)
        elif usage == "formal_eval":
            test_groups.append(gid)
        else:
            flexible_groups.append(gid)

    ordered_groups = sorted(
        flexible_groups, key=lambda gid: _group_sort_key(gid, config.seed)
    )
    n_groups = len(ordered_groups)

    n_val = int(round(n_groups * config.val_ratio)) if config.val_ratio > 0.0 else 0
    n_test = int(round(n_groups * config.test_ratio)) if config.test_ratio > 0.0 else 0

    if config.val_ratio > 0.0 and n_val == 0 and n_groups >= 3:
        n_val = 1
    if config.test_ratio > 0.0 and n_test == 0 and (n_groups - n_val) >= 2:
        n_test = 1

    while n_val + n_test >= n_groups and (n_val > 0 or n_test > 0):
        if n_test >= n_val and n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1

    val_groups.extend(ordered_groups[:n_val])
    test_groups.extend(ordered_groups[n_val : n_val + n_test])
    train_groups.extend(ordered_groups[n_val + n_test :])

    train: list[CanonicalSample] = []
    val: list[CanonicalSample] = []
    test: list[CanonicalSample] = []

    for gid in train_groups:
        train.extend(grouped[gid])
    for gid in val_groups:
        val.extend(grouped[gid])
    for gid in test_groups:
        test.extend(grouped[gid])

    return train, val, test


def _write_split_jsonl(path: Path, samples: list[CanonicalSample]) -> str:
    """Write samples to UTF-8 JSONL with LF endings and return the file SHA-256."""
    content = "".join(sample.model_dump_json() + "\n" for sample in samples)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(content)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_datasets(
    samples: list[CanonicalSample],
    config: DataMixConfig,
    token_counter: Callable[[CanonicalSample], int],
    max_seq_length: int,
    output_dir: Path,
) -> DatasetManifest:
    """Deduplicate, drop over-length samples, enforce CoT floor, split by group, and persist."""
    if max_seq_length <= 0:
        raise ValueError(f"max_seq_length must be > 0, got {max_seq_length}")

    total_input = len(samples)
    deduped, duplicates_removed = deduplicate_samples(samples)

    name_map, usage_map = _resolve_source_maps(config)
    source_totals: dict[str, int] = defaultdict(int)
    source_kept: dict[str, int] = defaultdict(int)
    source_dropped: dict[str, int] = defaultdict(int)

    kept_samples: list[CanonicalSample] = []
    for sample in deduped:
        source_key = name_map.get(sample.source_repo, sample.source_repo)
        source_totals[source_key] += 1
        token_count = token_counter(sample)
        if token_count > max_seq_length:
            source_dropped[source_key] += 1
            continue
        source_kept[source_key] += 1
        kept_samples.append(sample)

    sources_stats: dict[str, SourceStats] = {}
    manifest_warnings: list[str] = []
    for source_key in sorted(source_totals):
        total = source_totals[source_key]
        kept = source_kept[source_key]
        dropped = source_dropped[source_key]
        drop_rate = (dropped / total) if total > 0 else 0.0
        sources_stats[source_key] = SourceStats(
            total=total,
            kept=kept,
            dropped_overlength=dropped,
            drop_rate=drop_rate,
        )
        if drop_rate > config.overlength_drop_warn_threshold:
            warning_msg = (
                f"WARNING: Source '{source_key}' overlength drop_rate={drop_rate:.2%} "
                f"({dropped}/{total}) exceeds threshold "
                f"{config.overlength_drop_warn_threshold:.2%} at max_seq_length={max_seq_length}"
            )
            manifest_warnings.append(warning_msg)
            logger.warning(warning_msg)

    total_kept = len(kept_samples)
    thinking_count = sum(1 for sample in kept_samples if sample.enable_thinking)
    thinking_ratio = (thinking_count / total_kept) if total_kept > 0 else 0.0
    if thinking_ratio < config.min_thinking_ratio:
        raise ValueError(
            f"thinking_ratio={thinking_ratio:.4f} ({thinking_count}/{total_kept}) "
            f"is below min_thinking_ratio={config.min_thinking_ratio:.4f}"
        )

    train, val, test = _assign_group_splits(kept_samples, config, usage_map)
    violations = check_split_leakage(train, val, test)
    if violations:
        raise ValueError(f"Split leakage detected: {violations}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    split_data = {"train": train, "val": val, "test": test}
    split_counts = {name: len(items) for name, items in split_data.items()}
    split_sha256 = {
        name: _write_split_jsonl(out_path / f"{name}.jsonl", items)
        for name, items in split_data.items()
    }

    manifest = DatasetManifest(
        created_at=datetime.now(timezone.utc).isoformat(),
        max_seq_length=max_seq_length,
        total_input=total_input,
        duplicates_removed=duplicates_removed,
        total_kept=total_kept,
        thinking_count=thinking_count,
        thinking_ratio=thinking_ratio,
        leakage_violations=len(violations),
        split_counts=split_counts,
        split_sha256=split_sha256,
        sources=sources_stats,
        warnings=manifest_warnings,
    )
    with (out_path / "dataset_manifest.json").open(
        "w", encoding="utf-8", newline="\n"
    ) as handle:
        handle.write(manifest.model_dump_json(indent=2) + "\n")

    return manifest
