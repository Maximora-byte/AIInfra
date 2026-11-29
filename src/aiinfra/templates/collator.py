"""Pre-tokenized SFT collator preserving assistant-only loss labels verbatim."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from aiinfra.templates.qwen38 import TokenizedExample


class PreTokenizedSFTCollator:
    """Pad pre-tokenized SFT examples into PyTorch tensors without rebuilding or truncating."""

    def __init__(self, pad_token_id: int) -> None:
        if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int) or pad_token_id < 0:
            raise ValueError(f"pad_token_id must be a non-negative integer, got {pad_token_id!r}")
        self.pad_token_id = pad_token_id

    @staticmethod
    def _extract_fields(
        item: TokenizedExample | Mapping[str, Sequence[int]], idx: int
    ) -> tuple[list[int], list[int], list[int]]:
        if isinstance(item, TokenizedExample):
            input_ids = list(item.input_ids)
            attention_mask = list(item.attention_mask)
            labels = list(item.labels)
        elif isinstance(item, Mapping):
            missing = [k for k in ("input_ids", "attention_mask", "labels") if k not in item]
            if missing:
                raise ValueError(f"Example at index {idx} missing required keys: {missing}")
            input_ids = [int(x) for x in item["input_ids"]]
            attention_mask = [int(x) for x in item["attention_mask"]]
            labels = [int(x) for x in item["labels"]]
        else:
            raise TypeError(
                f"Expected TokenizedExample or mapping at index {idx}, got {type(item).__name__}"
            )

        if not input_ids:
            raise ValueError(f"Example at index {idx} has empty input_ids")
        if not (len(input_ids) == len(attention_mask) == len(labels)):
            raise ValueError(
                f"Mismatched sequence lengths at index {idx}: "
                f"input_ids={len(input_ids)}, attention_mask={len(attention_mask)}, "
                f"labels={len(labels)}"
            )
        if all(lbl == -100 for lbl in labels):
            raise ValueError(
                f"Example at index {idx} has all -100 labels (zero supervised tokens)"
            )
        return input_ids, attention_mask, labels

    def __call__(
        self, features: Sequence[TokenizedExample | Mapping[str, Sequence[int]]]
    ) -> dict[str, Any]:
        """Right-pad batch to the longest sequence in `features` while preserving labels verbatim."""
        if not features:
            raise ValueError("Cannot collate an empty batch")

        extracted = [self._extract_fields(item, idx) for idx, item in enumerate(features)]
        max_len = max(len(ids) for ids, _, _ in extracted)

        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for input_ids, attention_mask, labels in extracted:
            pad_len = max_len - len(input_ids)
            batch_input_ids.append(input_ids + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(attention_mask + [0] * pad_len)
            batch_labels.append(labels + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }
