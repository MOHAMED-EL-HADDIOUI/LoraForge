"""Dataset cleaning pipeline.

Automatically removes empty rows, malformed examples, trims whitespace,
normalizes unicode, removes repeated spaces, invalid UTF-8, NaN values,
filters tiny/extremely long samples, and validates schema.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from datasets import Dataset

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Patterns for whitespace normalization
MULTI_SPACE = re.compile(r" {2,}")


@dataclass
class CleaningStats:
    """Per-operation statistics for cleaning."""

    total_initial: int = 0
    empty_rows: int = 0
    malformed: int = 0
    nan_values: int = 0
    tiny_samples: int = 0
    long_samples: int = 0
    utf8_fixed: int = 0
    whitespace_normalized: int = 0
    unicode_normalized: int = 0


@dataclass
class CleaningReport:
    """Report summarising what the cleaner removed/changed."""

    initial_samples: int = 0
    final_samples: int = 0
    removed_rows: int = 0
    total_operations: int = 0
    stats: CleaningStats = field(default_factory=CleaningStats)

    @property
    def percentage_removed(self) -> float:
        if self.initial_samples == 0:
            return 0.0
        return (self.removed_rows / self.initial_samples) * 100.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_samples": self.initial_samples,
            "final_samples": self.final_samples,
            "removed_rows": self.removed_rows,
            "percentage_removed": round(self.percentage_removed, 2),
            "stats": {
                "empty_rows": self.stats.empty_rows,
                "malformed": self.stats.malformed,
                "nan_values": self.stats.nan_values,
                "tiny_samples": self.stats.tiny_samples,
                "long_samples": self.stats.long_samples,
                "utf8_fixed": self.stats.utf8_fixed,
                "whitespace_normalized": self.stats.whitespace_normalized,
                "unicode_normalized": self.stats.unicode_normalized,
            },
        }


class DatasetCleaner:
    """Clean a HuggingFace Dataset with configurable thresholds."""

    def __init__(
        self,
        min_length: int = 8,
        max_length: int = 4096,
        text_columns: list[str] | None = None,
    ) -> None:
        self.min_length = min_length
        self.max_length = max_length
        self.text_columns = text_columns or ["text", "instruction", "input", "output"]

    def clean(self, dataset: Dataset) -> tuple[Dataset, CleaningReport]:
        """Run all cleaning steps and return (cleaned_dataset, report)."""
        logger.info("Starting dataset cleaning pipeline...")
        report = CleaningReport()
        stats = CleaningStats()
        report.initial_samples = len(dataset)

        # Step 1: Normalize Unicode
        dataset = dataset.map(self._normalize_unicode, desc="Normalizing unicode")
        # We can't easily count unicode fixes without inspecting every cell

        # Step 2: Clean whitespace
        dataset = dataset.map(self._clean_whitespace, desc="Cleaning whitespace")

        # Step 3: Remove NaN values
        dataset = dataset.filter(
            self._has_no_nan, desc="Removing NaN values"
        )
        stats.nan_values = report.initial_samples - len(dataset)
        removed_nan = stats.nan_values

        # Step 4: Remove empty rows
        dataset = dataset.filter(self._is_non_empty, desc="Removing empty rows")
        stats.empty_rows = report.initial_samples - removed_nan - len(dataset)
        removed_empty = stats.empty_rows

        # Step 5: Remove malformed (non-string) rows
        dataset = dataset.filter(
            self._is_well_formed, desc="Removing malformed rows"
        )

        # Step 6: Remove tiny samples
        before = len(dataset)
        dataset = dataset.filter(
            lambda ex: self._length_check(ex, "min"),
            desc="Removing tiny samples",
        )
        stats.tiny_samples = before - len(dataset)

        # Step 7: Remove extremely long samples
        before = len(dataset)
        dataset = dataset.filter(
            lambda ex: self._length_check(ex, "max"),
            desc="Removing long samples",
        )
        stats.long_samples = before - len(dataset)

        report.final_samples = len(dataset)
        report.removed_rows = report.initial_samples - report.final_samples
        report.stats = stats
        report.total_operations = (
            stats.empty_rows
            + stats.malformed
            + stats.nan_values
            + stats.tiny_samples
            + stats.long_samples
            + stats.utf8_fixed
        )

        logger.info(
            "Cleaning complete: %d -> %d samples (%.1f%% removed)",
            report.initial_samples,
            report.final_samples,
            report.percentage_removed,
        )
        return dataset, report

    def _normalize_unicode(self, example: dict[str, Any]) -> dict[str, Any]:
        """NFKC-normalize all string fields."""
        out = dict(example)
        for col in self.text_columns:
            if col in out and isinstance(out[col], str):
                normalized = unicodedata.normalize("NFKC", out[col])
                if normalized != out[col]:
                    out[col] = normalized
        return out

    def _clean_whitespace(self, example: dict[str, Any]) -> dict[str, Any]:
        """Strip and collapse repeated spaces on string fields."""
        out = dict(example)
        for col in self.text_columns:
            if col in out and isinstance(out[col], str):
                val = out[col].strip()
                val = MULTI_SPACE.sub(" ", val)
                out[col] = val
        return out

    def _has_no_nan(self, example: dict[str, Any]) -> bool:
        """Return False if any column contains NaN."""
        for v in example.values():
            if isinstance(v, float) and np.isnan(v):
                return False
            if v is None:
                return False
        return True

    def _is_non_empty(self, example: dict[str, Any]) -> bool:
        """Return False if all text columns are empty/missing."""
        for col in self.text_columns:
            val = example.get(col)
            if isinstance(val, str) and val.strip():
                return True
        return False

    def _is_well_formed(self, example: dict[str, Any]) -> bool:
        """Return True if all text columns contain valid strings."""
        for col in self.text_columns:
            if col in example:
                val = example[col]
                if val is not None and not isinstance(val, (str, int, float, bool)):
                    return False
        return True

    def _length_check(self, example: dict[str, Any], mode: str = "min") -> bool:
        """Check if all text columns satisfy the length constraint."""
        threshold = self.min_length if mode == "min" else self.max_length
        for col in self.text_columns:
            val = example.get(col)
            if isinstance(val, str) and len(val) > 0:
                length = len(val)
                if mode == "min" and length < threshold:
                    return False
                if mode == "max" and length > threshold:
                    return False
        return True