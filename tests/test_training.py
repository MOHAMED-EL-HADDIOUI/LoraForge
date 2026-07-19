"""Tests for training modules (callbacks, checkpoint, trainer)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.training.callbacks import MemoryCallback, SpeedCallback, get_default_callbacks
from src.training.checkpoint import find_best_checkpoint, list_checkpoints, load_training_state


class TestCallbacks:
    def test_memory_callback_init(self) -> None:
        cb = MemoryCallback()
        assert cb.start_time is None

    def test_speed_callback_init(self) -> None:
        cb = SpeedCallback()
        assert cb.start_time is None
        assert cb.start_step == 0

    def test_get_default_callbacks(self) -> None:
        cbs = get_default_callbacks()
        assert len(cbs) == 2
        assert isinstance(cbs[0], MemoryCallback)
        assert isinstance(cbs[1], SpeedCallback)

    def test_memory_callback_on_train_begin(self) -> None:
        cb = MemoryCallback()
        args = MagicMock()
        state = MagicMock()
        control = MagicMock()
        cb.on_train_begin(args, state, control)
        assert cb.start_time is not None

    def test_speed_callback_on_train_begin(self) -> None:
        cb = SpeedCallback()
        args = MagicMock()
        state = MagicMock()
        state.global_step = 0
        control = MagicMock()
        cb.on_train_begin(args, state, control)
        assert cb.start_time is not None
        assert cb.start_step == 0

    def test_speed_callback_on_step_end(self) -> None:
        cb = SpeedCallback()
        args = MagicMock()
        args.logging_steps = 10
        state = MagicMock()
        state.global_step = 10
        control = MagicMock()
        cb.on_train_begin(args, state, control)
        cb.on_step_end(args, state, control)


class TestCheckpoint:
    def test_find_best_checkpoint_nonexistent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = find_best_checkpoint(Path(tmp) / "nonexistent")
            assert result is None

    def test_find_best_checkpoint_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = find_best_checkpoint(tmp)
            assert result is None

    def test_find_best_checkpoint_with_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # adapter_config.json must be directly in output_dir
            (Path(tmp) / "adapter_config.json").write_text("{}")
            result = find_best_checkpoint(tmp)
            assert result == str(Path(tmp))

    def test_find_best_checkpoint_with_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "checkpoint-100").mkdir()
            (Path(tmp) / "checkpoint-200").mkdir()
            result = find_best_checkpoint(tmp)
            assert result is not None
            assert "checkpoint-200" in result

    def test_list_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "checkpoint-100").mkdir()
            (Path(tmp) / "checkpoint-200").mkdir()
            (Path(tmp) / "other_dir").mkdir()
            result = list_checkpoints(tmp)
            assert len(result) == 2

    def test_list_checkpoints_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = list_checkpoints(tmp)
            assert result == []

    def test_list_checkpoints_nonexistent(self) -> None:
        result = list_checkpoints("/nonexistent/path")
        assert result == []

    def test_load_training_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "trainer_state.json"
            state_path.write_text('{"epoch": 1.0}', encoding="utf-8")
            result = load_training_state(tmp)
            assert result is not None
            assert result["epoch"] == 1.0

    def test_load_training_state_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = load_training_state(tmp)
            assert result is None
