"""Tests for configuration models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.config import (
    BenchmarkConfig,
    DatasetConfig,
    DatasetFormat,
    ExperimentConfig,
    GenerationConfig,
    JudgeConfig,
    LoRAConfig,
    ModelConfig,
    QuantizationConfig,
    SweepConfig,
    TrainingConfig,
)


class TestQuantizationConfig:
    def test_defaults(self) -> None:
        config = QuantizationConfig()
        assert config.enabled is True
        assert config.load_in_4bit is True
        assert config.bnb_4bit_quant_type == "nf4"
        assert config.bnb_4bit_use_double_quant is True

    def test_custom_values(self) -> None:
        config = QuantizationConfig(
            enabled=False,
            load_in_4bit=False,
            bnb_4bit_quant_type="fp4",
        )
        assert config.enabled is False
        assert config.bnb_4bit_quant_type == "fp4"


class TestLoRAConfig:
    def test_defaults(self) -> None:
        config = LoRAConfig()
        assert config.r == 8
        assert config.lora_alpha == 16
        assert config.scaling == 2.0

    def test_invalid_rank(self) -> None:
        with pytest.raises(ValueError):
            LoRAConfig(r=0)

    def test_invalid_alpha(self) -> None:
        with pytest.raises(ValueError):
            LoRAConfig(lora_alpha=-1)

    def test_invalid_dropout(self) -> None:
        with pytest.raises(ValueError):
            LoRAConfig(lora_dropout=1.5)

    def test_invalid_bias(self) -> None:
        with pytest.raises(ValueError):
            LoRAConfig(bias="invalid")

    def test_scaling(self) -> None:
        config = LoRAConfig(r=16, lora_alpha=64)
        assert config.scaling == 4.0


class TestTrainingConfig:
    def test_defaults(self) -> None:
        config = TrainingConfig()
        assert config.num_train_epochs == 3.0
        assert config.learning_rate == 2e-4
        assert config.seed == 42

    def test_custom_seed(self) -> None:
        config = TrainingConfig(seed=123)
        assert config.seed == 123


class TestDatasetConfig:
    def test_defaults(self) -> None:
        config = DatasetConfig()
        assert config.format == DatasetFormat.INSTRUCTION
        assert config.train_ratio == 0.8
        assert config.min_length == 8

    def test_invalid_split_ratios(self) -> None:
        with pytest.raises(ValueError):
            ExperimentConfig(dataset=DatasetConfig(train_ratio=1.5, val_ratio=0.5, test_ratio=0.5))


class TestGenerationConfig:
    def test_defaults(self) -> None:
        config = GenerationConfig()
        assert config.max_new_tokens == 256
        assert config.temperature == 0.7
        assert config.do_sample is True


class TestBenchmarkConfig:
    def test_defaults(self) -> None:
        config = BenchmarkConfig()
        assert config.test_split == "test"
        assert config.compute_bertscore is True


class TestJudgeConfig:
    def test_defaults(self) -> None:
        config = JudgeConfig()
        assert len(config.criteria) == 4
        assert "correctness" in config.criteria


class TestSweepConfig:
    def test_defaults(self) -> None:
        config = SweepConfig()
        assert config.enabled is False
        assert "lora.r" in config.param_grid
        assert "lora.lora_alpha" in config.param_grid


class TestModelConfig:
    def test_defaults(self) -> None:
        config = ModelConfig()
        assert "TinyLlama" in config.name_or_path

    def test_model_id(self) -> None:
        config = ModelConfig(name_or_path="test/model")
        assert config.model_id == "test/model"


class TestExperimentConfig:
    def test_defaults(self) -> None:
        config = ExperimentConfig()
        assert config.experiment_name == "loraforge-experiment"

    def test_custom_name(self) -> None:
        config = ExperimentConfig(experiment_name="my-test")
        assert config.experiment_name == "my-test"

    def test_invalid_splits(self) -> None:
        with pytest.raises(ValueError):
            ExperimentConfig(
                dataset=DatasetConfig(
                    train_ratio=1.0,
                    val_ratio=1.0,
                    test_ratio=1.0,
                )
            )