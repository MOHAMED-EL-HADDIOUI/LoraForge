"""Experiment report generation with visualizations and markdown."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from src.utils.io import ensure_dir, save_json, save_yaml
from src.utils.logging import get_logger

if TYPE_CHECKING:
    from src.benchmarking.compare import ComparisonTable
    from src.benchmarking.evaluator import ModelBenchmarkResults

logger = get_logger(__name__)

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 150


class ReportGenerator:
    """Generate experiment reports with tables, charts, and conclusions."""

    def __init__(self, output_dir: str | Path = "reports") -> None:
        self.output_dir = ensure_dir(output_dir)

    def generate(
        self,
        experiment_name: str,
        comparison: ComparisonTable,
        base_results: ModelBenchmarkResults,
        tuned_results: ModelBenchmarkResults,
        training_report: dict[str, Any] | None = None,
        cleaning_report: dict[str, Any] | None = None,
        dedup_report: dict[str, Any] | None = None,
        split_report: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
        env_metadata: dict[str, Any] | None = None,
        training_history: dict[str, list[float]] | None = None,
        sweep_results: list[dict[str, Any]] | None = None,
    ) -> str:
        """Generate a complete experiment report.

        Returns the path to the generated markdown report.
        """
        exp_dir = ensure_dir(self.output_dir / experiment_name)
        charts_dir = ensure_dir(exp_dir / "charts")

        # Generate visualizations
        self._generate_comparison_bar_chart(comparison, charts_dir)
        self._generate_radar_chart(comparison, charts_dir)
        self._generate_latency_chart(base_results, tuned_results, charts_dir)

        if training_history:
            self._generate_training_curves(training_history, charts_dir)

        if sweep_results:
            self._generate_sweep_heatmap(sweep_results, charts_dir)

        # Build markdown report
        report_path = exp_dir / "report.md"
        markdown = self._build_markdown(
            experiment_name=experiment_name,
            comparison=comparison,
            base_results=base_results,
            tuned_results=tuned_results,
            training_report=training_report,
            cleaning_report=cleaning_report,
            dedup_report=dedup_report,
            split_report=split_report,
            config=config,
            env_metadata=env_metadata,
        )

        report_path.write_text(markdown, encoding="utf-8")

        # Save structured data
        save_json(comparison.to_dict(), exp_dir / "comparison.json")
        if config:
            save_yaml(config, exp_dir / "config.yaml")

        logger.info("Report generated: %s", report_path)
        return str(report_path)

    def _build_markdown(
        self,
        experiment_name: str,
        comparison: ComparisonTable,
        base_results: ModelBenchmarkResults,
        tuned_results: ModelBenchmarkResults,
        training_report: dict[str, Any] | None = None,
        cleaning_report: dict[str, Any] | None = None,
        dedup_report: dict[str, Any] | None = None,
        split_report: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
        env_metadata: dict[str, Any] | None = None,
    ) -> str:
        """Build the full markdown report."""
        lines: list[str] = [
            f"# LoraForge Experiment Report: {experiment_name}",
            "",
            "> **Evidence over intuition.** This report quantitatively evaluates "
            "whether LoRA fine-tuning improved the model.",
            "",
            "---",
            "",
            "## 1. Verdict",
            "",
            comparison.verdict,
            "",
            "---",
            "",
            "## 2. Comparison Table",
            "",
            comparison.to_markdown(),
            "",
            "---",
            "",
            "## 3. Dataset Summary",
            "",
        ]

        if cleaning_report:
            lines.extend(
                [
                    "### Cleaning Statistics",
                    "",
                    f"- Initial samples: {cleaning_report.get('initial_samples', 'N/A')}",
                    f"- Final samples: {cleaning_report.get('final_samples', 'N/A')}",
                    f"- Removed: {cleaning_report.get('removed_rows', 'N/A')} "
                    f"({cleaning_report.get('percentage_removed', 'N/A')}%)",
                    "",
                ]
            )

        if dedup_report:
            lines.extend(
                [
                    "### Deduplication Statistics",
                    "",
                    f"- Strategy: {dedup_report.get('strategy', 'N/A')}",
                    f"- Original samples: {dedup_report.get('original_samples', 'N/A')}",
                    f"- Removed duplicates: {dedup_report.get('removed_duplicates', 'N/A')}",
                    f"- Duplicate percentage: {dedup_report.get('duplicate_percentage', 'N/A')}%",
                    "",
                ]
            )

        if split_report:
            lines.extend(
                [
                    "### Dataset Split",
                    "",
                    f"- Total: {split_report.get('total_samples', 'N/A')}",
                    f"- Train: {split_report.get('train_samples', 'N/A')}",
                    f"- Validation: {split_report.get('val_samples', 'N/A')}",
                    f"- Test: {split_report.get('test_samples', 'N/A')}",
                    "",
                ]
            )

        lines.extend(
            [
                "---",
                "",
                "## 4. Training Configuration",
                "",
            ]
        )

        if training_report:
            lines.extend(
                [
                    f"- **Model**: {training_report.get('experiment_name', 'N/A')}",
                    f"- **Output dir**: {training_report.get('output_dir', 'N/A')}",
                    f"- **Train samples**: {training_report.get('train_samples', 'N/A')}",
                    f"- **Val samples**: {training_report.get('val_samples', 'N/A')}",
                    f"- **Epochs**: {training_report.get('num_epochs', 'N/A')}",
                    f"- **Batch size**: {training_report.get('train_batch_size', 'N/A')}",
                    f"- **Gradient accumulation**: {training_report.get('gradient_accumulation_steps', 'N/A')}",
                    f"- **Effective batch size**: {training_report.get('effective_batch_size', 'N/A')}",
                    f"- **Learning rate**: {training_report.get('learning_rate', 'N/A')}",
                    f"- **LR scheduler**: {training_report.get('lr_scheduler', 'N/A')}",
                    f"- **Optimizer**: {training_report.get('optim', 'N/A')}",
                    f"- **Mixed precision**: {training_report.get('mixed_precision', 'N/A')}",
                    f"- **Total steps**: {training_report.get('total_steps', 'N/A')}",
                    f"- **Training time**: {training_report.get('training_time_seconds', 'N/A')}s",
                    f"- **Best metric ({training_report.get('best_metric_name', 'N/A')})**: "
                    f"{training_report.get('best_metric', 'N/A')}",
                    f"- **Trainable params**: {training_report.get('trainable_params', 'N/A'):,}",
                    f"- **Total params**: {training_report.get('total_params', 'N/A'):,}",
                    "",
                ]
            )

        if config:
            lora = config.get("lora", {})
            lines.extend(
                [
                    "### LoRA Configuration",
                    "",
                    f"- **Rank (r)**: {lora.get('r', 'N/A')}",
                    f"- **Alpha**: {lora.get('lora_alpha', 'N/A')}",
                    f"- **Dropout**: {lora.get('lora_dropout', 'N/A')}",
                    f"- **Target modules**: {lora.get('target_modules', 'N/A')}",
                    f"- **Bias**: {lora.get('bias', 'N/A')}",
                    "",
                ]
            )

        lines.extend(
            [
                "---",
                "",
                "## 5. Benchmark Results",
                "",
                f"- **Test samples**: {base_results.metrics.num_samples}",
                f"- **Base model**: {base_results.model_name}",
                f"- **Fine-tuned model**: {tuned_results.model_name}",
                "",
                "### Performance",
                "",
                f"- Base avg latency: {base_results.avg_latency_ms:.2f} ms",
                f"- Tuned avg latency: {tuned_results.avg_latency_ms:.2f} ms",
                f"- Base tokens/sec: {base_results.avg_tokens_per_second:.2f}",
                f"- Tuned tokens/sec: {tuned_results.avg_tokens_per_second:.2f}",
                "",
                "---",
                "",
                "## 6. Visualizations",
                "",
                "### Metric Comparison",
                "",
                "![Metric Comparison](charts/metric_comparison.png)",
                "",
                "### Radar Chart",
                "",
                "![Radar Chart](charts/radar_chart.png)",
                "",
                "### Latency Comparison",
                "",
                "![Latency Comparison](charts/latency_chart.png)",
                "",
                "---",
                "",
                "## 7. Environment",
                "",
            ]
        )

        if env_metadata:
            lines.append("| Package | Version |")
            lines.append("|---------|---------|")
            for pkg, ver in sorted(env_metadata.items()):
                lines.append(f"| {pkg} | {ver} |")
            lines.append("")

        lines.extend(
            [
                "---",
                "",
                "## 8. Conclusions",
                "",
                comparison.verdict,
                "",
                "### Key Findings",
                "",
            ]
        )

        for row in comparison.rows:
            if abs(row.improvement_pct) > 5:
                direction = "improved" if row.improvement > 0 else "degraded"
                lines.append(
                    f"- **{row.metric}**: {direction} by {abs(row.improvement_pct):.1f}% "
                    f"({row.base_value:.4f} → {row.tuned_value:.4f})"
                )

        lines.extend(
            [
                "",
                "---",
                "",
                "*Report generated by LoraForge — evidence over intuition.*",
                "",
            ]
        )

        return "\n".join(lines)

    def _generate_comparison_bar_chart(
        self,
        comparison: ComparisonTable,
        charts_dir: Path,
    ) -> None:
        """Generate a bar chart comparing base vs tuned metrics."""
        # Filter to text metrics only (skip performance)
        text_metrics = [
            r
            for r in comparison.rows
            if r.metric not in ("Latency (ms)", "Tokens/sec", "Memory (GB)")
        ]
        if not text_metrics:
            return

        metrics = [r.metric for r in text_metrics]
        base_vals = [r.base_value for r in text_metrics]
        tuned_vals = [r.tuned_value for r in text_metrics]

        x = np.arange(len(metrics))
        width = 0.35

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(x - width / 2, base_vals, width, label="Base", color="#4A90D9", alpha=0.8)
        ax.bar(x + width / 2, tuned_vals, width, label="Fine-Tuned", color="#E67E22", alpha=0.8)

        ax.set_xlabel("Metric")
        ax.set_ylabel("Score")
        ax.set_title("Base vs Fine-Tuned Model Comparison")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, rotation=45, ha="right")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

        plt.tight_layout()
        fig.savefig(charts_dir / "metric_comparison.png", bbox_inches="tight")
        plt.close(fig)

    def _generate_radar_chart(
        self,
        comparison: ComparisonTable,
        charts_dir: Path,
    ) -> None:
        """Generate a radar chart comparing base vs tuned."""
        text_metrics = [
            r
            for r in comparison.rows
            if r.metric not in ("Latency (ms)", "Tokens/sec", "Memory (GB)")
        ]
        if len(text_metrics) < 3:
            return

        metrics = [r.metric for r in text_metrics]
        base_vals = [r.base_value for r in text_metrics]
        tuned_vals = [r.tuned_value for r in text_metrics]

        # Normalize to [0, 1]
        max_vals = [max(abs(b), abs(t), 1e-9) for b, t in zip(base_vals, tuned_vals, strict=True)]
        base_norm = [b / m for b, m in zip(base_vals, max_vals, strict=True)]
        tuned_norm = [t / m for t, m in zip(tuned_vals, max_vals, strict=True)]

        num_vars = len(metrics)
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        angles += angles[:1]

        base_norm += base_norm[:1]
        tuned_norm += tuned_norm[:1]

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
        ax.plot(angles, base_norm, "o-", label="Base", color="#4A90D9", linewidth=2)
        ax.fill(angles, base_norm, alpha=0.1, color="#4A90D9")
        ax.plot(angles, tuned_norm, "o-", label="Fine-Tuned", color="#E67E22", linewidth=2)
        ax.fill(angles, tuned_norm, alpha=0.1, color="#E67E22")

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, size=10)
        ax.set_title("Model Performance Radar", size=14, pad=20)
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

        plt.tight_layout()
        fig.savefig(charts_dir / "radar_chart.png", bbox_inches="tight")
        plt.close(fig)

    def _generate_latency_chart(
        self,
        base_results: ModelBenchmarkResults,
        tuned_results: ModelBenchmarkResults,
        charts_dir: Path,
    ) -> None:
        """Generate a latency comparison chart."""
        base_latencies = [r.generation_time_ms for r in base_results.generations]
        tuned_latencies = [r.generation_time_ms for r in tuned_results.generations]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(base_latencies, bins=20, alpha=0.6, label="Base", color="#4A90D9")
        ax.hist(tuned_latencies, bins=20, alpha=0.6, label="Fine-Tuned", color="#E67E22")
        ax.set_xlabel("Latency (ms)")
        ax.set_ylabel("Frequency")
        ax.set_title("Generation Latency Distribution")
        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()
        fig.savefig(charts_dir / "latency_chart.png", bbox_inches="tight")
        plt.close(fig)

    def _generate_training_curves(
        self,
        training_history: dict[str, list[float]],
        charts_dir: Path,
    ) -> None:
        """Generate training and validation loss curves from training history.

        Args:
            training_history: Dict with keys like 'train_loss', 'eval_loss', 'learning_rate',
                             each mapping to a list of values per step/epoch.
            charts_dir: Directory to save the chart.
        """
        train_loss = training_history.get("train_loss", [])
        eval_loss = training_history.get("eval_loss", [])
        learning_rate = training_history.get("learning_rate", [])

        if not train_loss and not eval_loss:
            return

        fig, axes = plt.subplots(
            1, 2 if learning_rate else 1, figsize=(14 if learning_rate else 7, 5)
        )
        if not isinstance(axes, np.ndarray):
            axes = [axes]

        # Training / Validation Loss
        ax = axes[0]
        if train_loss:
            ax.plot(
                range(1, len(train_loss) + 1),
                train_loss,
                "o-",
                label="Train Loss",
                color="#4A90D9",
                linewidth=2,
                markersize=3,
            )
        if eval_loss:
            ax.plot(
                range(1, len(eval_loss) + 1),
                eval_loss,
                "s-",
                label="Eval Loss",
                color="#E67E22",
                linewidth=2,
                markersize=3,
            )
        ax.set_xlabel("Step / Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Training & Validation Loss")
        ax.legend()
        ax.grid(alpha=0.3)

        # Learning Rate Schedule
        if learning_rate and len(axes) > 1:
            ax = axes[1]
            ax.plot(range(1, len(learning_rate) + 1), learning_rate, "g-", linewidth=2)
            ax.set_xlabel("Step / Epoch")
            ax.set_ylabel("Learning Rate")
            ax.set_title("Learning Rate Schedule")
            ax.grid(alpha=0.3)

        plt.tight_layout()
        fig.savefig(charts_dir / "training_curves.png", bbox_inches="tight")
        plt.close(fig)

    def _generate_sweep_heatmap(
        self,
        sweep_results: list[dict[str, Any]],
        charts_dir: Path,
    ) -> None:
        """Generate a heatmap for LoRA rank/alpha hyperparameter sweep.

        Args:
            sweep_results: List of dicts, each with 'params' (containing 'lora.r' and 'lora.lora_alpha')
                          and 'best_metric'.
            charts_dir: Directory to save the chart.
        """
        if not sweep_results:
            return

        # Extract unique ranks and alphas
        ranks = sorted({r.get("params", {}).get("lora", {}).get("r", 0) for r in sweep_results})
        alphas = sorted(
            {r.get("params", {}).get("lora", {}).get("lora_alpha", 0) for r in sweep_results}
        )

        if len(ranks) < 2 or len(alphas) < 2:
            return

        # Build the metric matrix
        metric_matrix = np.full((len(ranks), len(alphas)), np.nan)
        for result in sweep_results:
            params = result.get("params", {})
            lora_params = params.get("lora", {})
            r = lora_params.get("r", 0)
            alpha = lora_params.get("lora_alpha", 0)
            metric = result.get("best_metric", 0.0)

            r_idx = ranks.index(r) if r in ranks else -1
            a_idx = alphas.index(alpha) if alpha in alphas else -1

            if r_idx >= 0 and a_idx >= 0:
                metric_matrix[r_idx, a_idx] = metric

        # Replace NaN with 0 for display
        metric_matrix_clean = np.nan_to_num(metric_matrix, nan=0.0)

        fig, ax = plt.subplots(figsize=(10, 7))
        sns.heatmap(
            metric_matrix_clean,
            annot=True,
            fmt=".4f",
            xticklabels=[str(a) for a in alphas],
            yticklabels=[str(r) for r in ranks],
            cmap="RdYlGn_r",
            ax=ax,
        )
        ax.set_xlabel("LoRA Alpha")
        ax.set_ylabel("LoRA Rank (r)")
        ax.set_title("Hyperparameter Sweep: Metric by Rank x Alpha")

        plt.tight_layout()
        fig.savefig(charts_dir / "sweep_heatmap.png", bbox_inches="tight")
        plt.close(fig)


def generate_report(
    experiment_name: str,
    comparison: ComparisonTable,
    base_results: ModelBenchmarkResults,
    tuned_results: ModelBenchmarkResults,
    output_dir: str | Path = "reports",
    **kwargs: Any,
) -> str:
    """Convenience function to generate a report."""
    generator = ReportGenerator(output_dir=output_dir)
    return generator.generate(
        experiment_name=experiment_name,
        comparison=comparison,
        base_results=base_results,
        tuned_results=tuned_results,
        **kwargs,
    )


def generate_visualizations(
    comparison: ComparisonTable,
    base_results: ModelBenchmarkResults,
    tuned_results: ModelBenchmarkResults,
    output_dir: str | Path,
    training_history: dict[str, list[float]] | None = None,
    sweep_results: list[dict[str, Any]] | None = None,
) -> None:
    """Generate only the visualizations (no report)."""
    generator = ReportGenerator(output_dir=output_dir)
    charts_dir = ensure_dir(Path(output_dir) / "charts")
    generator._generate_comparison_bar_chart(comparison, charts_dir)
    generator._generate_radar_chart(comparison, charts_dir)
    generator._generate_latency_chart(base_results, tuned_results, charts_dir)
    if training_history:
        generator._generate_training_curves(training_history, charts_dir)
    if sweep_results:
        generator._generate_sweep_heatmap(sweep_results, charts_dir)
