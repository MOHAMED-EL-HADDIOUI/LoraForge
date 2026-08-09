"""Tests for dataset pipeline modules."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
from datasets import Dataset
from src.config import DatasetConfig, DatasetFormat
from src.dataset.cleaner import DatasetCleaner
from src.dataset.deduplicator import Deduplicator
from src.dataset.formatter import (
    ChatFormatter,
    CompletionFormatter,
    ConversationFormatter,
    InstructionFormatter,
    get_formatter,
)
from src.dataset.loader import DatasetLoader
from src.dataset.splitter import DatasetSplitter


class TestDatasetLoader:
    def test_load_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.jsonl"
            with path.open("w", encoding="utf-8") as f:
                f.write(json.dumps({"text": "hello"}) + "\n")
                f.write(json.dumps({"text": "world"}) + "\n")

            config = DatasetConfig(source=str(path))
            loader = DatasetLoader(config)
            dataset = loader.load()
            assert len(dataset) == 2
            assert dataset[0]["text"] == "hello"

    def test_load_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.json"
            data = [{"text": "hello"}, {"text": "world"}]
            path.write_text(json.dumps(data), encoding="utf-8")

            config = DatasetConfig(source=str(path))
            loader = DatasetLoader(config)
            dataset = loader.load()
            assert len(dataset) == 2

    def test_unsupported_ext(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.xyz"
            path.write_text("data", encoding="utf-8")
            config = DatasetConfig(source=str(path))
            loader = DatasetLoader(config)
            with pytest.raises(ValueError):
                loader.load()

    def test_missing_file(self) -> None:
        config = DatasetConfig(source="/nonexistent/path.jsonl")
        loader = DatasetLoader(config)
        with pytest.raises(FileNotFoundError):
            loader.load()


class TestDatasetCleaner:
    def test_clean_empty_text(self) -> None:
        data = Dataset.from_list(
            [
                {"text": "hello world", "output": "hi"},
                {"text": "", "output": ""},
                {"text": "   ", "output": "  "},
            ]
        )
        cleaner = DatasetCleaner(min_length=1, max_length=100)
        cleaned, report = cleaner.clean(data)
        assert len(cleaned) == 1
        assert report.initial_samples == 3

    def test_clean_nan_values(self) -> None:
        data = Dataset.from_list(
            [
                {"text": "hello", "score": float("nan")},
                {"text": "world", "score": 1.0},
            ]
        )
        cleaner = DatasetCleaner(min_length=1, max_length=100)
        cleaned, report = cleaner.clean(data)
        assert len(cleaned) == 1

    def test_clean_tiny_samples(self) -> None:
        data = Dataset.from_list(
            [
                {"text": "a"},  # too short
                {"text": "hello world"},  # ok
            ]
        )
        cleaner = DatasetCleaner(min_length=5, max_length=100)
        cleaned, _ = cleaner.clean(data)
        assert len(cleaned) == 1

    def test_clean_long_samples(self) -> None:
        data = Dataset.from_list(
            [
                {"text": "x" * 200},  # too long
                {"text": "hello world"},  # ok
            ]
        )
        cleaner = DatasetCleaner(min_length=1, max_length=100)
        cleaned, _ = cleaner.clean(data)
        assert len(cleaned) == 1

    def test_whitespace_normalization(self) -> None:
        data = Dataset.from_list(
            [
                {"text": "  hello   world  ", "output": "  test  "},
            ]
        )
        cleaner = DatasetCleaner(min_length=1, max_length=100)
        cleaned, _ = cleaner.clean(data)
        assert cleaned[0]["text"] == "hello world"
        assert cleaned[0]["output"] == "test"

    def test_unicode_normalization(self) -> None:
        data = Dataset.from_list(
            [
                {"text": "café\u0301", "output": "resumé"},
            ]
        )
        cleaner = DatasetCleaner(min_length=1, max_length=100)
        cleaned, _ = cleaner.clean(data)
        # NFKC normalization
        assert isinstance(cleaned[0]["text"], str)


class TestDeduplicator:
    def test_exact_dedup(self) -> None:
        data = Dataset.from_list(
            [
                {"text": "hello world"},
                {"text": "hello world"},
                {"text": "unique text"},
            ]
        )
        dedup = Deduplicator(strategy="exact", text_column="text")
        deduped, report = dedup.deduplicate(data)
        assert len(deduped) == 2
        assert report.removed_duplicates == 1

    def test_none_strategy(self) -> None:
        data = Dataset.from_list(
            [
                {"text": "hello"},
                {"text": "hello"},
            ]
        )
        dedup = Deduplicator(strategy="none")
        deduped, _ = dedup.deduplicate(data)
        assert len(deduped) == 2

    def test_minhash_dedup(self) -> None:
        data = Dataset.from_list(
            [
                {"text": "the quick brown fox jumps over the lazy dog"},
                {"text": "the quick brown fox jumps over the lazy dog"},
                {"text": "completely different text here"},
            ]
        )
        dedup = Deduplicator(
            strategy="minhash",
            text_column="text",
            minhash_threshold=0.8,
        )
        deduped, report = dedup.deduplicate(data)
        assert len(deduped) == 2
        assert report.removed_duplicates == 1

    def test_invalid_strategy(self) -> None:
        dedup = Deduplicator(strategy="invalid")
        data = Dataset.from_list([{"text": "test"}])
        with pytest.raises(ValueError):
            dedup.deduplicate(data)


class TestDatasetSplitter:
    def test_split(self) -> None:
        data = Dataset.from_list([{"text": f"sample {i}"} for i in range(100)])
        splitter = DatasetSplitter(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)
        splits, report = splitter.split(data)
        assert "train" in splits
        assert "validation" in splits
        assert "test" in splits
        assert report.total_samples == 100
        assert report.train_samples == 80
        assert report.val_samples == 10
        assert report.test_samples == 10

    def test_invalid_ratios(self) -> None:
        with pytest.raises(ValueError):
            DatasetSplitter(train_ratio=1.5, val_ratio=0.5, test_ratio=0.5)


class TestFormatters:
    def test_instruction_formatter(self) -> None:
        formatter = InstructionFormatter()
        example = {
            "instruction": "Explain gravity",
            "input": "What is it?",
            "output": "Gravity is a force.",
        }
        result = formatter.format(example)
        assert "### Instruction:" in result["text"]
        assert "### Input:" in result["text"]
        assert "### Response:" in result["text"]

        ref = formatter.extract_reference(example)
        assert ref == "Gravity is a force."

    def test_chat_formatter(self) -> None:
        formatter = ChatFormatter()
        example = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
            ]
        }
        result = formatter.format(example)
        assert "<|user|>" in result["text"]
        assert "<|assistant|>" in result["text"]

        ref = formatter.extract_reference(example)
        assert ref == "Hi there!"

    def test_completion_formatter(self) -> None:
        formatter = CompletionFormatter(text_column="text")
        example = {"text": "Hello world"}
        result = formatter.format(example)
        assert result["text"] == "Hello world"

    def test_conversation_formatter(self) -> None:
        formatter = ConversationFormatter()
        example = {
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ]
        }
        result = formatter.format(example)
        assert "USER:" in result["text"]
        assert "ASSISTANT:" in result["text"]

    def test_get_formatter_factory(self) -> None:
        fmt = get_formatter(DatasetFormat.INSTRUCTION)
        assert isinstance(fmt, InstructionFormatter)

        fmt = get_formatter(DatasetFormat.CHAT)
        assert isinstance(fmt, ChatFormatter)

        fmt = get_formatter(DatasetFormat.COMPLETION)
        assert isinstance(fmt, CompletionFormatter)

        fmt = get_formatter(DatasetFormat.CONVERSATION)
        assert isinstance(fmt, ConversationFormatter)

        with pytest.raises(ValueError):
            get_formatter("invalid")  # type: ignore
