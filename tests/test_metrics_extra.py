"""Additional tests for metrics module edge cases."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.benchmarking.metrics import (
    BenchmarkMetrics,
    compute_all_metrics,
    compute_bertscore,
    compute_exact_match,
    compute_perplexity,
    compute_rouge,
    compute_token_accuracy,
)


class TestExactMatch:
    def test_partial_match(self) -> None:
        score = compute_exact_match(["hello", "world", "foo"], ["hello", "bar", "foo"])
        assert abs(score - 2 / 3) < 0.01

    def test_whitespace_handling(self) -> None:
        score = compute_exact_match(["  hello  "], ["hello"])
        assert score == 1.0


class TestRouge:
    def test_empty(self) -> None:
        scores = compute_rouge([], [])
        assert scores["rouge1"] == 0.0

    def test_partial(self) -> None:
        scores = compute_rouge(
            ["the cat sat on the mat"],
            ["the cat sat on the floor"],
        )
        assert 0.5 < scores["rougeL"] < 1.0


class TestBertScore:
    def test_empty(self) -> None:
        result = compute_bertscore([], [])
        assert result["f1"] == 0.0

    @patch("src.benchmarking.metrics.bert_score", create=True)
    def test_computed(self, mock_bert: MagicMock) -> None:
        import torch

        mock_bert.score.return_value = (
            torch.tensor([0.9]),
            torch.tensor([0.85]),
            torch.tensor([0.88]),
        )
        with patch.dict("sys.modules", {"bert_score": MagicMock(score=mock_bert.score)}):
            result = compute_bertscore(["test"], ["test"])
            assert "f1" in result


class TestPerplexity:
    def test_returns_zero(self) -> None:
        score = compute_perplexity(["test"], ["test"])
        assert score == 0.0


class TestTokenAccuracy:
    def test_empty(self) -> None:
        score = compute_token_accuracy([], [])
        assert score == 0.0

    def test_completely_different(self) -> None:
        score = compute_token_accuracy(["abc def"], ["xyz uvw"])
        assert score == 0.0


class TestComputeAllMetrics:
    def test_empty(self) -> None:
        metrics = compute_all_metrics([], [], compute_bertscore_flag=False)
        assert metrics.num_samples == 0

    def test_with_token_accuracy(self) -> None:
        metrics = compute_all_metrics(
            ["hello world"],
            ["hello world"],
            compute_bertscore_flag=False,
            compute_token_accuracy_flag=True,
        )
        assert metrics.token_accuracy == 1.0

    def test_benchmark_metrics_to_dict(self) -> None:
        m = BenchmarkMetrics(
            exact_match=0.5,
            bleu=0.6,
            rouge_l=0.7,
            rouge_1=0.8,
            rouge_2=0.4,
            bertscore_f1=0.9,
            bertscore_precision=0.85,
            bertscore_recall=0.88,
            perplexity=5.0,
            token_accuracy=0.75,
            num_samples=10,
            avg_latency_ms=100.0,
            avg_tokens_per_second=50.0,
            avg_memory_gb=2.0,
            total_generation_time_s=10.0,
            total_tokens_generated=500,
            estimated_cost_usd=0.0001,
        )
        d = m.to_dict()
        assert d["exact_match"] == 0.5
        assert d["estimated_cost_usd"] == 0.0001
        assert d["total_tokens_generated"] == 500
