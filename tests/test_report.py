"""Tests for the report generator and visualizations."""

from __future__ import annotations

import tempfile
from pathlib import Path

from src.benchmarking.compare import ComparisonRow, ComparisonTable
from src.benchmarking.evaluator import GenerationResult, ModelBenchmarkResults
from src.benchmarking.metrics import BenchmarkMetrics
from src.benchmarking.report import ReportGenerator, generate_report, generate_visualizations


def _make_base_results() -> ModelBenchmarkResults:
    return ModelBenchmarkResults(
        model_name="base",
        generations=[
            GenerationResult(
                prompt="test1", reference="hello", output="hello", generation_time_ms=100
            ),
            GenerationResult(
                prompt="test2", reference="world", output="world", generation_time_ms=120
            ),
        ],
        metrics=BenchmarkMetrics(exact_match=1.0, bleu=0.9, rouge_l=0.85, num_samples=2),
        avg_latency_ms=110.0,
        avg_tokens_per_second=50.0,
        avg_memory_gb=2.5,
    )


def _make_tuned_results() -> ModelBenchmarkResults:
    return ModelBenchmarkResults(
        model_name="tuned",
        generations=[
            GenerationResult(
                prompt="test1", reference="hello", output="hello", generation_time_ms=110
            ),
            GenerationResult(
                prompt="test2", reference="world", output="world", generation_time_ms=130
            ),
        ],
        metrics=BenchmarkMetrics(exact_match=1.0, bleu=0.95, rouge_l=0.9, num_samples=2),
        avg_latency_ms=120.0,
        avg_tokens_per_second=45.0,
        avg_memory_gb=2.8,
    )


def _make_comparison() -> ComparisonTable:
    return ComparisonTable(
        rows=[
            ComparisonRow(
                metric="Exact Match",
                base_value=1.0,
                tuned_value=1.0,
                improvement=0.0,
                improvement_pct=0.0,
            ),
            ComparisonRow(
                metric="BLEU",
                base_value=0.9,
                tuned_value=0.95,
                improvement=0.05,
                improvement_pct=5.56,
            ),
            ComparisonRow(
                metric="ROUGE-L",
                base_value=0.85,
                tuned_value=0.9,
                improvement=0.05,
                improvement_pct=5.88,
            ),
        ]
    )


class TestReportGenerator:
    def test_generate_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            generator = ReportGenerator(output_dir=tmp)
            path = generator.generate(
                experiment_name="test-exp",
                comparison=_make_comparison(),
                base_results=_make_base_results(),
                tuned_results=_make_tuned_results(),
            )
            assert Path(path).exists()
            content = Path(path).read_text(encoding="utf-8")
            assert "test-exp" in content
            assert "LoraForge Experiment Report" in content

    def test_generate_with_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            generator = ReportGenerator(output_dir=tmp)
            config = {
                "lora": {
                    "r": 8,
                    "lora_alpha": 16,
                    "lora_dropout": 0.05,
                    "target_modules": ["q_proj"],
                    "bias": "none",
                }
            }
            path = generator.generate(
                experiment_name="config-test",
                comparison=_make_comparison(),
                base_results=_make_base_results(),
                tuned_results=_make_tuned_results(),
                config=config,
            )
            content = Path(path).read_text(encoding="utf-8")
            assert "Rank (r)" in content
            assert "8" in content

    def test_generate_with_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            generator = ReportGenerator(output_dir=tmp)
            path = generator.generate(
                experiment_name="reports-test",
                comparison=_make_comparison(),
                base_results=_make_base_results(),
                tuned_results=_make_tuned_results(),
                cleaning_report={
                    "initial_samples": 100,
                    "final_samples": 95,
                    "removed_rows": 5,
                    "percentage_removed": 5.0,
                },
                dedup_report={
                    "strategy": "exact",
                    "original_samples": 95,
                    "removed_duplicates": 3,
                    "duplicate_percentage": 3.16,
                },
                split_report={
                    "total_samples": 92,
                    "train_samples": 73,
                    "val_samples": 9,
                    "test_samples": 10,
                },
                training_report={
                    "experiment_name": "exp",
                    "output_dir": "/out",
                    "train_samples": 73,
                    "val_samples": 9,
                    "num_epochs": 3,
                    "train_batch_size": 4,
                    "gradient_accumulation_steps": 4,
                    "effective_batch_size": 16,
                    "learning_rate": 2e-4,
                    "lr_scheduler": "cosine",
                    "optim": "adamw",
                    "mixed_precision": "bf16",
                    "total_steps": 100,
                    "training_time_seconds": 300,
                    "best_metric": 0.5,
                    "best_metric_name": "eval_loss",
                    "best_checkpoint": "",
                    "trainable_params": 10000,
                    "total_params": 1000000,
                },
            )
            content = Path(path).read_text(encoding="utf-8")
            assert "Cleaning Statistics" in content
            assert "Deduplication Statistics" in content
            assert "Trainable params" in content
            assert "10,000" in content

    def test_generate_training_curves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            generator = ReportGenerator(output_dir=tmp)
            exp_dir = Path(tmp) / "exp"
            exp_dir.mkdir()
            charts_dir = exp_dir / "charts"
            charts_dir.mkdir()

            history = {
                "train_loss": [2.0, 1.5, 1.0, 0.8],
                "eval_loss": [2.1, 1.6, 1.1, 0.9],
                "learning_rate": [2e-4, 1.5e-4, 1e-4, 5e-5],
            }
            generator._generate_training_curves(history, charts_dir)
            assert (charts_dir / "training_curves.png").exists()

    def test_generate_sweep_heatmap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            generator = ReportGenerator(output_dir=tmp)
            exp_dir = Path(tmp) / "exp"
            exp_dir.mkdir()
            charts_dir = exp_dir / "charts"
            charts_dir.mkdir()

            sweep_results = [
                {"params": {"lora": {"r": 8, "lora_alpha": 16}}, "best_metric": 0.5},
                {"params": {"lora": {"r": 8, "lora_alpha": 32}}, "best_metric": 0.6},
                {"params": {"lora": {"r": 16, "lora_alpha": 16}}, "best_metric": 0.55},
                {"params": {"lora": {"r": 16, "lora_alpha": 32}}, "best_metric": 0.7},
            ]
            generator._generate_sweep_heatmap(sweep_results, charts_dir)
            assert (charts_dir / "sweep_heatmap.png").exists()

    def test_generate_sweep_heatmap_too_few_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            generator = ReportGenerator(output_dir=tmp)
            charts_dir = Path(tmp) / "charts"
            charts_dir.mkdir()
            # Only 1 rank value - should not generate heatmap
            sweep_results = [
                {"params": {"lora": {"r": 8, "lora_alpha": 16}}, "best_metric": 0.5},
                {"params": {"lora": {"r": 8, "lora_alpha": 32}}, "best_metric": 0.6},
            ]
            generator._generate_sweep_heatmap(sweep_results, charts_dir)
            assert not (charts_dir / "sweep_heatmap.png").exists()


class TestConvenienceFunctions:
    def test_generate_report_function(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = generate_report(
                experiment_name="convenience-test",
                comparison=_make_comparison(),
                base_results=_make_base_results(),
                tuned_results=_make_tuned_results(),
                output_dir=tmp,
            )
            assert Path(path).exists()

    def test_generate_visualizations_function(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            generate_visualizations(
                comparison=_make_comparison(),
                base_results=_make_base_results(),
                tuned_results=_make_tuned_results(),
                output_dir=tmp,
            )
            charts_dir = Path(tmp) / "charts"
            assert (charts_dir / "metric_comparison.png").exists()
            assert (charts_dir / "radar_chart.png").exists()
            assert (charts_dir / "latency_chart.png").exists()

    def test_generate_visualizations_with_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            generate_visualizations(
                comparison=_make_comparison(),
                base_results=_make_base_results(),
                tuned_results=_make_tuned_results(),
                output_dir=tmp,
                training_history={"train_loss": [1.0, 0.5], "eval_loss": [1.1, 0.6]},
            )
            assert (Path(tmp) / "charts" / "training_curves.png").exists()
