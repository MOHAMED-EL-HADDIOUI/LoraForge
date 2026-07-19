"""Tests for utility modules."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
import yaml

from src.utils.io import (
    dataset_hash,
    ensure_dir,
    environment_metadata,
    file_hash,
    load_json,
    load_yaml,
    save_json,
    save_yaml,
)
from src.utils.logging import configure_logging, get_logger
from src.utils.seed import get_device, set_seed


class TestSeedUtils:
    def test_set_seed(self) -> None:
        result = set_seed(42)
        assert result == 42

    def test_get_device_default(self) -> None:
        device = get_device()
        assert device in ("cuda", "cpu", "mps")


class TestIOutils:
    def test_ensure_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "dir"
            result = ensure_dir(path)
            assert result.exists()
            assert result.is_dir()

    def test_save_and_load_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.json"
            data = {"key": "value", "num": 42}
            save_json(data, path)
            assert path.exists()
            loaded = load_json(path)
            assert loaded == data

    def test_save_and_load_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.yaml"
            data = {"key": "value", "list": [1, 2, 3]}
            save_yaml(data, path)
            assert path.exists()
            loaded = load_yaml(path)
            assert loaded == data

    def test_file_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.txt"
            path.write_text("hello world", encoding="utf-8")
            h = file_hash(path)
            assert len(h) == 64  # SHA256

    def test_dataset_hash(self) -> None:
        texts = ["hello", "world", "hello"]
        h = dataset_hash(texts)
        assert len(h) == 64

    def test_environment_metadata(self) -> None:
        meta = environment_metadata()
        assert "torch" in meta
        assert "transformers" in meta
        assert isinstance(meta, dict)


class TestLoggingUtils:
    def test_get_logger(self) -> None:
        logger = get_logger("test_logger")
        assert logger.name == "test_logger"

    def test_configure_logging(self) -> None:
        import tempfile
        tmp = tempfile.mkdtemp()
        try:
            log_file = Path(tmp) / "test.log"
            configure_logging(log_file=str(log_file))
            logger = get_logger("test_configure")
            logger.info("Test message")
            assert log_file.exists()
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)
