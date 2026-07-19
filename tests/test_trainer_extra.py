"""Additional tests for the trainer module with mocking."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.config import TrainingConfig
from src.training.trainer import SFTTrainerManager, TrainingReport, run_training


class TestTrainingReport:
    def test_defaults(self) -> None:
        r = TrainingReport()
        assert r.experiment_name == ""
        assert r.best_metric == 0.0

    def test_to_dict(self) -> None:
        r = TrainingReport(
            experiment_name="test",
            train_samples=100,
            val_samples=20,
            num_epochs=3,
            train_batch_size=4,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            total_steps=100,
            training_time_seconds=300.0,
            best_metric=0.5,
            best_metric_name="eval_loss",
            trainable_params=10000,
            total_params=1000000,
        )
        d = r.to_dict()
        assert d["experiment_name"] == "test"
        assert d["effective_batch_size"] == 16
        assert d["trainable_params"] == 10000


class TestSFTTrainerManager:
    @patch("src.training.trainer.SFTTrainer")
    def test_train(self, mock_sft_cls: MagicMock) -> None:
        config = TrainingConfig(
            output_dir=tempfile.mkdtemp(),
            run_name="test_run",
            num_train_epochs=1,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            bf16=False,
            fp16=False,
            report_to=[],
        )

        mock_trainer = MagicMock()
        mock_result = MagicMock()
        mock_result.metrics = {"train_steps": 10, "eval_loss": 0.5}
        mock_trainer.train.return_value = mock_result
        mock_trainer.state.best_model_checkpoint = None
        mock_sft_cls.return_value = mock_trainer

        mock_model = MagicMock()
        mock_model.config.max_seq_length = 512
        mock_model.parameters.return_value = iter([MagicMock(numel=lambda: 1000, requires_grad=True)])
        mock_tokenizer = MagicMock()
        mock_dataset = MagicMock()
        mock_dataset.__len__ = lambda self: 10

        manager = SFTTrainerManager(
            model=mock_model,
            tokenizer=mock_tokenizer,
            config=config,
            train_dataset=mock_dataset,
            eval_dataset=mock_dataset,
        )
        report = manager.train()
        assert report.experiment_name == "test_run"
        assert report.train_samples == 10


class TestRunTraining:
    @patch("src.training.trainer.SFTTrainerManager")
    def test_convenience(self, mock_cls: MagicMock) -> None:
        mock_manager = MagicMock()
        mock_manager.train.return_value = TrainingReport(experiment_name="test")
        mock_cls.return_value = mock_manager

        config = TrainingConfig(output_dir=tempfile.mkdtemp(), report_to=[])
        report = run_training(MagicMock(), MagicMock(), config, MagicMock())
        assert report.experiment_name == "test"
