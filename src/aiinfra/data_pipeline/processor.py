"""Deduplication, group-isolated splitting, leakage detection, and dataset building."""

from __future__ import annotations

import hashlib
import json
import logging
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from aiinfra.config_schema import DataMixConfig
from aiinfra.data_pipeline.schema import CanonicalSample, DatasetManifest, SourceStats

logger = logging.getLogger(__name__)


def _normalize_preserving_indentation(text: str) -> str:
    """Normalize line endings, trailing spaces/tabs, and outer blank lines while preserving indentation."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip(" \t") for line in normalized.split("\n")]
    start = 0
    while start < len(lines) and lines[start] == "":
        start += 1
    end = len(lines)
    while end > start and lines[end - 1] == "":
        end -= 1
    return "\n".join(lines[start:end])


def _normalize_json_value(value: Any) -> Any:
    """Recursively normalize string whitespace in JSON structures while preserving indentation."""
    if isinstance(value, str):
        return _normalize_preserving_indentation(value)
    if isinstance(value, list):
        return [_normalize_json_value(item) for item in value]
    if isinstance(value, dict):
        return {
            _normalize_preserving_indentation(str(k)): _normalize_json_value(v)
            for k, v in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    return value


def content_fingerprint(sample: CanonicalSample) -> str:
    """Compute a deterministic SHA-256 fingerprint normalizing outer blanks and line endings only."""
    payload = {
        "tools": _normalize_json_value(sample.tools),
        "messages": [
            {
                "role": msg.role,
                "content": _normalize_preserving_indentation(msg.content),
                "thinking": (
                    _normalize_preserving_indentation(msg.thinking)
                    if msg.thinking is not None
                    else None
                ),
                "name": (
                    _normalize_preserving_indentation(msg.name)
                    if msg.name is not None
                    else None
                ),
                "tool_calls": [
                    {
                        "name": _normalize_preserving_indentation(tc.name),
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
) -> tuple[dict[str, str], dict[str, str], dict[str, float]]:
    """Return (repo_or_name -> source_name, repo_or_name -> usage, repo_or_name -> weight) tables."""
    name_map: dict[str, str] = {}
    usage_map: dict[str, str] = {}
    weight_map: dict[str, float] = {}
    for src in config.sources:
        name_map[src.repo_id] = src.name
        name_map[src.name] = src.name
        usage_map[src.repo_id] = src.usage
        usage_map[src.name] = src.usage
        weight_map[src.repo_id] = src.weight
        weight_map[src.name] = src.weight
    return name_map, usage_map, weight_map


def _downsample_by_source_weights(
    kept_samples: list[CanonicalSample],
    config: DataMixConfig,
    name_map: dict[str, str],
    weight_map: dict[str, float],
) -> tuple[list[CanonicalSample], dict[str, int]]:
    """Deterministically down-sample groups for sources with relative weight < 1.0."""
    weighted_dropped: dict[str, int] = defaultdict(int)
    if not kept_samples or not config.sources:
        return kept_samples, weighted_dropped

    groups_by_source: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for idx, sample in enumerate(kept_samples):
        source_key = name_map.get(sample.source_repo, sample.source_repo)
        groups_by_source[source_key][sample.group_id].append(idx)

    source_weights = {
        sk: weight_map.get(sk, 1.0) for sk in sorted(groups_by_source)
    }
    max_weight = max(source_weights.values())
    min_weight = min(source_weights.values())
    if min_weight >= max_weight or max_weight <= 0.0:
        return kept_samples, weighted_dropped

    rng = random.Random(config.seed)
    dropped_indices: set[int] = set()
    for source_key in sorted(groups_by_source):
        keep_ratio = source_weights[source_key] / max_weight
        if keep_ratio >= 1.0:
            continue
        gids = sorted(groups_by_source[source_key].keys())
        target_groups = max(1, int(round(len(gids) * keep_ratio)))
        if target_groups >= len(gids):
            continue
        kept_gids = set(rng.sample(gids, target_groups))
        for gid in gids:
            if gid not in kept_gids:
                idxs = groups_by_source[source_key][gid]
                dropped_indices.update(idxs)
                weighted_dropped[source_key] += len(idxs)

    if not dropped_indices:
        return kept_samples, weighted_dropped

    filtered = [
        sample
        for idx, sample in enumerate(kept_samples)
        if idx not in dropped_indices
    ]
    return filtered, weighted_dropped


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

    name_map, usage_map, weight_map = _resolve_source_maps(config)
    source_totals: dict[str, int] = defaultdict(int)
    source_kept_before_weight: dict[str, int] = defaultdict(int)
    source_dropped: dict[str, int] = defaultdict(int)

    kept_samples: list[CanonicalSample] = []
    for sample in deduped:
        source_key = name_map.get(sample.source_repo, sample.source_repo)
        source_totals[source_key] += 1
        token_count = token_counter(sample)
        if token_count > max_seq_length:
            source_dropped[source_key] += 1
            continue
        source_kept_before_weight[source_key] += 1
        kept_samples.append(sample)

    kept_samples, source_weighted_dropped = _downsample_by_source_weights(
        kept_samples=kept_samples,
        config=config,
        name_map=name_map,
        weight_map=weight_map,
    )

    sources_stats: dict[str, SourceStats] = {}
    manifest_warnings: list[str] = []
    for source_key in sorted(source_totals):
        total = source_totals[source_key]
        dropped = source_dropped[source_key]
        w_dropped = source_weighted_dropped.get(source_key, 0)
        kept = source_kept_before_weight[source_key] - w_dropped
        drop_rate = (dropped / total) if total > 0 else 0.0
        sources_stats[source_key] = SourceStats(
            total=total,
            kept=kept,
            dropped_overlength=dropped,
            weighted_dropped=w_dropped,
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

    total_weighted_dropped = sum(source_weighted_dropped.values())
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
        weighted_dropped=total_weighted_dropped,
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
