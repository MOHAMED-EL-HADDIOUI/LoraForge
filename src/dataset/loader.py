"""Dataset loader supporting HuggingFace datasets, CSV, JSON and JSONL."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from datasets import Dataset, load_dataset  # type: ignore[attr-defined]
from src.utils.logging import get_logger

if TYPE_CHECKING:
    from src.config import DatasetConfig

logger = get_logger(__name__)


class DatasetLoader:
    """Load raw data into a HuggingFace ``Dataset`` from multiple sources."""

    def __init__(self, config: DatasetConfig) -> None:
        self.config = config

    def load(self) -> Dataset:
        """Dispatch to the right loader based on the source path/string."""
        source = self.config.source
        path = Path(source)

        if self._is_huggingface_id(source):
            return self._load_huggingface(source)

        if not path.exists():
            raise FileNotFoundError(f"Dataset source not found: {source}")

        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            return self._load_jsonl(path)
        if suffix == ".json":
            return self._load_json(path)
        if suffix == ".csv":
            return self._load_csv(path)
        if suffix == ".parquet":
            return self._load_parquet(path)
        if suffix == ".txt":
            return self._load_text(path)
        raise ValueError(f"Unsupported dataset extension: {suffix}")

    @staticmethod
    def _is_huggingface_id(source: str) -> bool:
        """Heuristic: a HF id contains a '/' and does not look like a path."""
        return "/" in source and not Path(source).exists() and "." not in source.split("/")[-1]

    def _load_huggingface(self, name: str) -> Dataset:
        logger.info(
            "Loading HuggingFace dataset: %s (subset=%s, split=%s)",
            name,
            self.config.hf_subset,
            self.config.hf_split,
        )
        ds = load_dataset(
            name,
            self.config.hf_subset,
            split=self.config.hf_split,
        )
        if not isinstance(ds, Dataset):
            ds = Dataset.from_dict(ds.to_dict())
        return ds

    def _read_text(self, path: Path) -> list[str]:
        text = path.read_text(encoding="utf-8", errors="replace")
        return [ln for ln in text.splitlines() if ln.strip()]

    def _load_jsonl(self, path: Path) -> Dataset:
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        logger.info("Loaded %d rows from JSONL %s", len(rows), path.name)
        return Dataset.from_list(rows)

    def _load_json(self, path: Path) -> Dataset:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "data" in data:
            data = data["data"]
        if isinstance(data, list):
            return Dataset.from_list(data)
        raise ValueError(f"Unsupported JSON structure in {path}")

    def _load_csv(self, path: Path) -> Dataset:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = [dict(r) for r in reader]
        return Dataset.from_list(rows)

    def _load_parquet(self, path: Path) -> Dataset:
        return load_dataset("parquet", data_files=str(path))["train"]

    def _load_text(self, path: Path) -> Dataset:
        lines = self._read_text(path)
        return Dataset.from_dict({"text": lines})
