"""Comparative analysis between base and fine-tuned models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.utils.logging import get_logger

if TYPE_CHECKING:
    from src.benchmarking.evaluator import ModelBenchmarkResults

logger = get_logger(__name__)

# Metrics where a lower value is better. Improvement for these is always
# computed as (base - tuned) so that a positive improvement uniformly means
# "the fine-tuned model performed better".
LOWER_IS_BETTER = {
    "Perplexity",
    "Latency (ms)",
    "Memory (GB)",
    "Est. Cost ($)",
}

# Performance/cost metrics are reported in the table but must never drive
# the verdict on whether fine-tuning helped - only text-quality metrics do.
HARDWARE_METRICS = {
    "Latency (ms)",
    "Memory (GB)",
    "Est. Cost ($)",
    "Tokens/sec",
}

# Fallback keywords when a metric name is not explicitly mapped above.
_LOWER_IS_BETTER_KEYWORDS = {"latency", "perplexity", "time", "memory"}


@dataclass
class ComparisonRow:
    """A single row in the comparison table."""

    metric: str = ""
    base_value: float = 0.0
    tuned_value: float = 0.0
    improvement: float = 0.0
    improvement_pct: float = 0.0
    direction: str = "↑"  # ↑ means higher is better, ↓ means lower is better

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "base_value": round(self.base_value, 4),
            "tuned_value": round(self.tuned_value, 4),
            "improvement": round(self.improvement, 4),
            "improvement_pct": round(self.improvement_pct, 2),
            "direction": self.direction,
        }


@dataclass
class ComparisonTable:
    """Complete comparison table between base and tuned models."""

    rows: list[ComparisonRow] = field(default_factory=list)

    def to_dict(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self.rows]

    def to_markdown(self) -> str:
        """Render the comparison table as markdown."""
        lines = [
            "| Metric | Base | Fine-Tuned | Improvement | % Change |",
            "|--------|------|------------|-------------|----------|",
        ]
        for row in self.rows:
            sign = "+" if row.improvement >= 0 else ""
            pct_sign = "+" if row.improvement_pct >= 0 else ""
            lines.append(
                f"| {row.metric} | {row.base_value:.4f} | {row.tuned_value:.4f} "
                f"| {sign}{row.improvement:.4f} {row.direction} "
                f"| {pct_sign}{row.improvement_pct:.2f}% |"
            )
        return "\n".join(lines)

    @property
    def verdict(self) -> str:
        """Determine if fine-tuning was worth it based on quality metrics."""
        quality_rows = [r for r in self.rows if r.metric not in HARDWARE_METRICS]
        total = len(quality_rows)
        if total == 0:
            return "No metrics to evaluate."

        # Improvement is already direction-normalised, so a positive value
        # always means the fine-tuned model did better.
        improvements = sum(1 for r in quality_rows if r.improvement > 0)
        regressions = sum(1 for r in quality_rows if r.improvement < 0)

        if improvements >= total * 0.6:
            return (
                f"✅ **Fine-tuning was worth it.** {improvements}/{total} quality metrics improved."
            )
        if regressions >= total * 0.6:
            return (
                f"❌ **Fine-tuning was NOT worth it.** "
                f"{regressions}/{total} quality metrics regressed."
            )
        return (
            f"⚠️ **Mixed results.** {improvements}/{total} quality metrics improved, "
            f"{regressions}/{total} regressed. Further investigation recommended."
        )

    @property
    def verdict_level(self) -> str:
        """Structured verdict category: good/bad/mixed/empty."""
        quality_rows = [r for r in self.rows if r.metric not in HARDWARE_METRICS]
        total = len(quality_rows)
        if total == 0:
            return "empty"
        improvements = sum(1 for r in quality_rows if r.improvement > 0)
        regressions = sum(1 for r in quality_rows if r.improvement < 0)
        if improvements >= total * 0.6:
            return "good"
        if regressions >= total * 0.6:
            return "bad"
        return "mixed"


def _get_direction(metric_name: str) -> str:
    """Return ↑ if higher is better, ↓ if lower is better."""
    if metric_name in LOWER_IS_BETTER:
        return "↓"
    name_lower = metric_name.lower().replace(" ", "_")
    if any(keyword in name_lower for keyword in _LOWER_IS_BETTER_KEYWORDS):
        return "↓"
    return "↑"


def compare_results(
    base: ModelBenchmarkResults,
    tuned: ModelBenchmarkResults,
) -> ComparisonTable:
    """Compare base vs fine-tuned model results."""
    logger.info("Comparing base model vs fine-tuned model...")

    rows: list[ComparisonRow] = []

    # Compare metrics
    base_metrics = base.metrics.to_dict()
    tuned_metrics = tuned.metrics.to_dict()

    metric_labels: dict[str, str] = {
        "exact_match": "Exact Match",
        "bleu": "BLEU",
        "rouge_1": "ROUGE-1",
        "rouge_2": "ROUGE-2",
        "rouge_l": "ROUGE-L",
        "bertscore_f1": "BERTScore F1",
        "token_accuracy": "Token Accuracy",
    }

    for key, label in metric_labels.items():
        base_val = float(base_metrics.get(key, 0.0))
        tuned_val = float(tuned_metrics.get(key, 0.0))
        direction = _get_direction(label)

        # negative improvement means the tuned model is worse
        improvement = tuned_val - base_val if direction == "↑" else base_val - tuned_val

        improvement_pct = (improvement / max(abs(base_val), 1e-9)) * 100 if base_val != 0 else 0.0

        rows.append(
            ComparisonRow(
                metric=label,
                base_value=base_val,
                tuned_value=tuned_val,
                improvement=improvement,
                improvement_pct=improvement_pct,
                direction=direction,
            )
        )

    # Performance metrics
    performance_rows: list[tuple[str, float, float]] = [
        ("Latency (ms)", base.avg_latency_ms, tuned.avg_latency_ms),
        ("Tokens/sec", base.avg_tokens_per_second, tuned.avg_tokens_per_second),
        ("Memory (GB)", base.avg_memory_gb, tuned.avg_memory_gb),
        ("Est. Cost ($)", base.metrics.estimated_cost_usd, tuned.metrics.estimated_cost_usd),
    ]

    for label, base_val, tuned_val in performance_rows:
        direction = _get_direction(label)
        improvement = tuned_val - base_val if direction == "↑" else base_val - tuned_val

        improvement_pct = (improvement / max(abs(base_val), 1e-9)) * 100 if base_val != 0 else 0.0

        rows.append(
            ComparisonRow(
                metric=label,
                base_value=base_val,
                tuned_value=tuned_val,
                improvement=improvement,
                improvement_pct=improvement_pct,
                direction=direction,
            )
        )

    table = ComparisonTable(rows=rows)
    logger.info("Comparison complete. Verdict: %s", table.verdict)
    return table
