"""Tests for LoRA hyperparameter sweep module."""

from __future__ import annotations

import tempfile
from unittest.mock import MagicMock, patch

import pytest

from src.sweeps.lora_search import LoRASweeper, SweepResult, SweepReport


class TestSweepResult:
    def test_defaults(self) -> None:
        r = SweepResult()
        assert r.params == {}
        assert r.best_metric == 0.0

    def test_to_dict(self) -> None:
        r = SweepResult(
            params={"lora": {"r": 8}},
            best_metric=0.5,
            best_metric_name="eval_loss",
            training_time_seconds=100.0,
            output_dir="/out",
            trainable_params=1000,
        )
        d = r.to_dict()
        assert d["params"]["lora"]["r"] == 8
        assert d["best_metric"] == 0.5
        assert d["trainable_params"] == 1000


class TestSweepReport:
    def test_defaults(self) -> None:
        r = SweepReport()
        assert r.n_trials == 0
        assert r.best_result is None

    def test_to_dict(self) -> None:
        r = SweepReport(
            experiment_name="test",
            n_trials=2,
            results=[SweepResult(params={"r": 8}, best_metric=0.5)],
            best_result=SweepResult(params={"r": 8}, best_metric=0.5),
            metric_name="eval_loss",
        )
        d = r.to_dict()
        assert d["experiment_name"] == "test"
        assert d["n_trials"] == 2
        assert d["best_result"] is not None


class TestLoRASweeper:
    def test_build_grid(self) -> None:
        from src.config import ExperimentConfig, SweepConfig
        config = ExperimentConfig(
            sweep=SweepConfig(
                param_grid={
                    "lora.r": [8, 16],
                    "lora.lora_alpha": [16, 32],
                }
            )
        )
        mock_splits = MagicMock()
        sweeper = LoRASweeper(config, mock_splits)
        grid = sweeper._build_grid()
        assert len(grid) == 4
        assert any(g["lora"]["r"] == 8 and g["lora"]["lora_alpha"] == 16 for g in grid)

    def test_set_nested(self) -> None:
        d: dict = {}
        LoRASweeper._set_nested(d, "lora.r", 8)
        assert d["lora"]["r"] == 8

    def test_set_nested_deep(self) -> None:
        d: dict = {}
        LoRASweeper._set_nested(d, "a.b.c.d", 42)
        assert d["a"]["b"]["c"]["d"] == 42

    def test_apply_overrides(self) -> None:
        from src.config import ExperimentConfig, LoRAConfig
        config = ExperimentConfig(lora=LoRAConfig(r=8, lora_alpha=16))
        mock_splits = MagicMock()
        sweeper = LoRASweeper(config, mock_splits)

        overrides = {"lora": {"r": 32, "lora_alpha": 64}}
        new_config = sweeper._apply_overrides(overrides)
        assert new_config.lora.r == 32
        assert new_config.lora.lora_alpha == 64

    def test_find_best(self) -> None:
        from src.config import ExperimentConfig
        config = ExperimentConfig()
        mock_splits = MagicMock()
        sweeper = LoRASweeper(config, mock_splits)

        results = [
            SweepResult(params={"r": 8}, best_metric=0.5),
            SweepResult(params={"r": 16}, best_metric=0.3),
            SweepResult(params={"r": 32}, best_metric=0.7),
        ]
        best = sweeper._find_best(results)
        assert best is not None
        assert best.best_metric == 0.3  # default: lower is better (eval_loss)

    def test_find_best_empty(self) -> None:
        from src.config import ExperimentConfig
        config = ExperimentConfig()
        mock_splits = MagicMock()
        sweeper = LoRASweeper(config, mock_splits)
        assert sweeper._find_best([]) is None

    def test_find_best_greater_is_better(self) -> None:
        from src.config import ExperimentConfig, TrainingConfig
        config = ExperimentConfig(training=TrainingConfig(greater_is_better=True))
        mock_splits = MagicMock()
        sweeper = LoRASweeper(config, mock_splits)

        results = [
            SweepResult(best_metric=0.5),
            SweepResult(best_metric=0.9),
        ]
        best = sweeper._find_best(results)
        assert best.best_metric == 0.9
