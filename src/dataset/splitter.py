"""Dataset splitting utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from datasets import Dataset, DatasetDict  # type: ignore[attr-defined]
from src.utils.logging import get_logger
from src.utils.seed import set_seed

logger = get_logger(__name__)


@dataclass
class SplitReport:
    """Report summarising the dataset split."""

    total_samples: int = 0
    train_samples: int = 0
    val_samples: int = 0
    test_samples: int = 0
    train_ratio: float = 0.0
    val_ratio: float = 0.0
    test_ratio: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_samples": self.total_samples,
            "train_samples": self.train_samples,
            "val_samples": self.val_samples,
            "test_samples": self.test_samples,
            "train_ratio": self.train_ratio,
            "val_ratio": self.val_ratio,
            "test_ratio": self.test_ratio,
        }


class DatasetSplitter:
    """Split a Dataset into train/val/test sets."""

    def __init__(
        self,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42,
    ) -> None:
        if not (0.99 <= train_ratio + val_ratio + test_ratio <= 1.01):
            raise ValueError("Split ratios must sum to ~1.0")
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed

    def split(self, dataset: Dataset) -> tuple[DatasetDict, SplitReport]:
        """Split a dataset into train/val/test."""
        logger.info(
            "Splitting dataset (%d samples) into train=%.0f%% val=%.0f%% test=%.0f%%",
            len(dataset),
            self.train_ratio * 100,
            self.val_ratio * 100,
            self.test_ratio * 100,
        )

        total = len(dataset)
        set_seed(self.seed)

        # Shuffle the dataset
        dataset = dataset.shuffle(seed=self.seed)

        # Compute split points
        train_end = int(total * self.train_ratio)
        val_end = train_end + int(total * self.val_ratio)

        train_dataset = dataset.select(range(train_end))
        val_dataset = dataset.select(range(train_end, val_end))
        test_dataset = dataset.select(range(val_end, total))

        splits = DatasetDict(
            {
                "train": train_dataset,
                "validation": val_dataset,
                "test": test_dataset,
            }
        )

        report = SplitReport(
            total_samples=total,
            train_samples=len(train_dataset),
            val_samples=len(val_dataset),
            test_samples=len(test_dataset),
            train_ratio=self.train_ratio,
            val_ratio=self.val_ratio,
            test_ratio=self.test_ratio,
        )

        logger.info(
            "Split complete: train=%d val=%d test=%d",
            len(train_dataset),
            len(val_dataset),
            len(test_dataset),
        )
        return splits, report
