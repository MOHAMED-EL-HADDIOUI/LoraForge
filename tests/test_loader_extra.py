"""Additional loader tests for edge cases."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
from datasets import Dataset

from src.config import DatasetConfig
from src.dataset.loader import DatasetLoader


class TestDatasetLoaderExtra:
    def test_load_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.csv"
            path.write_text("text,label\nhello,1\nworld,0\n", encoding="utf-8")
            config = DatasetConfig(source=str(path))
            loader = DatasetLoader(config)
            dataset = loader.load()
            assert len(dataset) == 2
            assert dataset[0]["text"] == "hello"

    def test_load_parquet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.parquet"
            data = Dataset.from_list([{"text": "hello"}, {"text": "world"}])
            data.to_parquet(str(path))
            config = DatasetConfig(source=str(path))
            loader = DatasetLoader(config)
            dataset = loader.load()
            assert len(dataset) == 2

    def test_load_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.txt"
            path.write_text("line1\nline2\nline3\n", encoding="utf-8")
            config = DatasetConfig(source=str(path))
            loader = DatasetLoader(config)
            dataset = loader.load()
            assert len(dataset) == 3
            assert dataset[0]["text"] == "line1"

    def test_load_json_with_data_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.json"
            data = {"data": [{"text": "hello"}, {"text": "world"}]}
            path.write_text(json.dumps(data), encoding="utf-8")
            config = DatasetConfig(source=str(path))
            loader = DatasetLoader(config)
            dataset = loader.load()
            assert len(dataset) == 2

    def test_load_json_invalid_structure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.json"
            path.write_text(json.dumps("just a string"), encoding="utf-8")
            config = DatasetConfig(source=str(path))
            loader = DatasetLoader(config)
            with pytest.raises(ValueError, match="Unsupported JSON structure"):
                loader.load()

    def test_is_huggingface_id(self) -> None:
        assert DatasetLoader._is_huggingface_id("org/dataset-name") is True
        assert DatasetLoader._is_huggingface_id("datasets/raw/test.jsonl") is False
        assert DatasetLoader._is_huggingface_id("/absolute/path.jsonl") is False

    def test_load_jsonl_with_empty_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.jsonl"
            with path.open("w", encoding="utf-8") as f:
                f.write(json.dumps({"text": "hello"}) + "\n")
                f.write("\n")
                f.write(json.dumps({"text": "world"}) + "\n")
            config = DatasetConfig(source=str(path))
            loader = DatasetLoader(config)
            dataset = loader.load()
            assert len(dataset) == 2
