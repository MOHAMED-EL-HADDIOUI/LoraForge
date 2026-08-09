"""Tests for the benchmark evaluator."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from datasets import Dataset
from src.benchmarking.evaluator import (
    BenchmarkRunner,
    GenerationResult,
    ModelBenchmarkResults,
    run_benchmark,
)
from src.config import BenchmarkConfig, GenerationConfig


class TestGenerationResult:
    def test_defaults(self) -> None:
        r = GenerationResult()
        assert r.prompt == ""
        assert r.output == ""
        assert r.tokens_generated == 0
        assert r.generation_time_ms == 0.0

    def test_custom(self) -> None:
        r = GenerationResult(prompt="test", reference="ref", output="out", tokens_generated=10)
        assert r.prompt == "test"
        assert r.tokens_generated == 10


class TestModelBenchmarkResults:
    def test_defaults(self) -> None:
        r = ModelBenchmarkResults()
        assert r.model_name == ""
        assert len(r.generations) == 0

    def test_with_data(self) -> None:
        gen = GenerationResult(prompt="p", reference="r", output="o", tokens_generated=5)
        r = ModelBenchmarkResults(
            model_name="test",
            generations=[gen],
            avg_latency_ms=100.0,
            avg_tokens_per_second=50.0,
        )
        assert r.model_name == "test"
        assert len(r.generations) == 1


class TestBenchmarkRunner:
    @patch("src.benchmarking.evaluator.torch")
    def test_run(self, mock_torch: MagicMock) -> None:
        mock_torch.cuda.is_available.return_value = False
        mock_torch.cuda.synchronize = MagicMock()
        mock_torch.cuda.memory_allocated.return_value = 0

        config = BenchmarkConfig(
            compute_bertscore=False,
            compute_perplexity=False,
            batch_size=2,
            generation=GenerationConfig(
                max_new_tokens=10,
                temperature=0.7,
                top_p=0.9,
                top_k=50,
                do_sample=True,
                repetition_penalty=1.0,
                num_beams=1,
                seed=42,
            ),
        )

        mock_tokenizer = MagicMock()
        mock_tokenizer.model_max_length = 128
        mock_tokenizer.pad_token_id = 0
        mock_tokenizer.eos_token_id = 1
        mock_tokenizer.return_value = MagicMock(
            __getitem__=lambda self, key: {
                "input_ids": MagicMock(shape=(1, 5)),
                "attention_mask": MagicMock(shape=(1, 5)),
            },
        )
        mock_tokenizer.decode.return_value = "test output"

        mock_model = MagicMock()
        mock_model.device = "cpu"
        mock_model.generation_config = MagicMock()
        mock_model.generate.return_value = MagicMock()
        mock_model.generate.return_value.__getitem__ = lambda self, idx: MagicMock()
        mock_model.generate.return_value.__getitem__(0).__getitem__ = lambda self, idx: MagicMock(
            shape=(15,)
        )

        dataset = Dataset.from_list(
            [
                {"text": "What is 2+2?", "output": "4"},
                {"text": "What is 3+3?", "output": "6"},
            ]
        )

        runner = BenchmarkRunner(config, mock_tokenizer)
        results = runner.run(mock_model, dataset, model_name="test")

        assert results.model_name == "test"
        assert len(results.generations) > 0
        assert results.avg_latency_ms >= 0


class TestRunBenchmark:
    @patch("src.benchmarking.evaluator.BenchmarkRunner")
    def test_convenience_function(self, mock_runner_cls: MagicMock) -> None:
        config = BenchmarkConfig()
        mock_tokenizer = MagicMock()
        mock_model = MagicMock()
        mock_dataset = MagicMock()

        mock_runner = MagicMock()
        mock_runner.run.return_value = ModelBenchmarkResults(model_name="test")
        mock_runner_cls.return_value = mock_runner

        result = run_benchmark(mock_model, mock_dataset, config, mock_tokenizer, model_name="test")
        assert result.model_name == "test"
        mock_runner.run.assert_called_once()
