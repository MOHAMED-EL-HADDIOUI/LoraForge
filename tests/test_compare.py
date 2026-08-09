"""Tests for comparison module edge cases."""

from __future__ import annotations

from src.benchmarking.compare import ComparisonRow, ComparisonTable, _get_direction, compare_results
from src.benchmarking.evaluator import GenerationResult, ModelBenchmarkResults
from src.benchmarking.metrics import BenchmarkMetrics


class TestGetDirection:
    def test_higher_is_better(self) -> None:
        assert _get_direction("BLEU") == "\u2191"
        assert _get_direction("ROUGE-L") == "\u2191"
        assert _get_direction("Exact Match") == "\u2191"

    def test_lower_is_better(self) -> None:
        assert _get_direction("Latency (ms)") == "\u2193"
        assert _get_direction("Perplexity") == "\u2193"
        assert _get_direction("Memory (GB)") == "\u2193"

    def test_cost_is_lower_better(self) -> None:
        assert _get_direction("Est. Cost ($)") == "\u2193"
        assert _get_direction("Tokens/sec") == "\u2191"


class TestComparisonTable:
    def test_empty_verdict(self) -> None:
        table = ComparisonTable(rows=[])
        assert "No metrics" in table.verdict
        assert table.verdict_level == "empty"

    def test_mixed_verdict(self) -> None:
        table = ComparisonTable(
            rows=[
                ComparisonRow(
                    metric="BLEU",
                    base_value=0.5,
                    tuned_value=0.7,
                    improvement=0.2,
                    improvement_pct=40.0,
                ),
                ComparisonRow(
                    metric="ROUGE-L",
                    base_value=0.7,
                    tuned_value=0.4,
                    improvement=-0.3,
                    improvement_pct=-42.9,
                ),
            ]
        )
        assert "Mixed" in table.verdict
        assert table.verdict_level == "mixed"

    def test_regressed_verdict(self) -> None:
        table = ComparisonTable(
            rows=[
                ComparisonRow(
                    metric="BLEU",
                    base_value=0.7,
                    tuned_value=0.3,
                    improvement=-0.4,
                    improvement_pct=-57.1,
                ),
                ComparisonRow(
                    metric="ROUGE-L",
                    base_value=0.8,
                    tuned_value=0.2,
                    improvement=-0.6,
                    improvement_pct=-75.0,
                ),
                ComparisonRow(
                    metric="Exact Match",
                    base_value=0.9,
                    tuned_value=0.1,
                    improvement=-0.8,
                    improvement_pct=-88.9,
                ),
            ]
        )
        assert "NOT worth it" in table.verdict
        assert table.verdict_level == "bad"

    def test_verdict_ignores_hardware_metrics(self) -> None:
        table = ComparisonTable(
            rows=[
                ComparisonRow(
                    metric="BLEU",
                    base_value=0.5,
                    tuned_value=0.7,
                    improvement=0.2,
                    improvement_pct=40.0,
                ),
                ComparisonRow(
                    metric="Latency (ms)",
                    base_value=100,
                    tuned_value=200,
                    improvement=-100,
                    improvement_pct=-100,
                ),
                ComparisonRow(
                    metric="Est. Cost ($)",
                    base_value=0.01,
                    tuned_value=0.03,
                    improvement=-0.02,
                    improvement_pct=-200,
                ),
            ]
        )
        assert "worth it" in table.verdict
        assert table.verdict_level == "good"


class TestCompareResults:
    def test_identical_results(self) -> None:
        metrics = BenchmarkMetrics(exact_match=1.0, bleu=0.9, rouge_l=0.85, num_samples=5)
        base = ModelBenchmarkResults(
            model_name="base",
            generations=[GenerationResult(prompt="p", reference="r", output="o")],
            metrics=metrics,
            avg_latency_ms=100.0,
            avg_tokens_per_second=50.0,
            avg_memory_gb=2.0,
        )
        tuned = ModelBenchmarkResults(
            model_name="tuned",
            generations=[GenerationResult(prompt="p", reference="r", output="o")],
            metrics=metrics,
            avg_latency_ms=100.0,
            avg_tokens_per_second=50.0,
            avg_memory_gb=2.0,
        )
        table = compare_results(base, tuned)
        for row in table.rows:
            assert row.improvement == 0.0

    def test_zero_base_values(self) -> None:
        base = ModelBenchmarkResults(
            model_name="base",
            generations=[],
            metrics=BenchmarkMetrics(exact_match=0.0, bleu=0.0, rouge_l=0.0, num_samples=0),
            avg_latency_ms=0.0,
        )
        tuned = ModelBenchmarkResults(
            model_name="tuned",
            generations=[],
            metrics=BenchmarkMetrics(exact_match=0.5, bleu=0.5, rouge_l=0.5, num_samples=0),
            avg_latency_ms=0.0,
        )
        table = compare_results(base, tuned)
        assert len(table.rows) > 0
