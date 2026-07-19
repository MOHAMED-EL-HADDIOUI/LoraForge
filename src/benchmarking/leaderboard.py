"""Benchmark leaderboard for comparing multiple experiments.

Produces a leaderboard.csv that ranks experiments by their metrics.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from src.utils.io import ensure_dir
from src.utils.logging import get_logger

logger = get_logger(__name__)


class Leaderboard:
    """Maintain and export a benchmark leaderboard across experiments."""

    def __init__(self, output_dir: str | Path = "reports") -> None:
        self.output_dir = ensure_dir(output_dir)
        self.entries: list[dict[str, Any]] = []

    def add_entry(
        self,
        experiment_name: str,
        base_model: str,
        lora_r: int,
        lora_alpha: int,
        metrics: dict[str, float],
        training_time_s: float = 0.0,
        **extra: Any,
    ) -> None:
        """Add an experiment to the leaderboard."""
        entry = {
            "experiment": experiment_name,
            "base_model": base_model,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "exact_match": metrics.get("exact_match", 0.0),
            "bleu": metrics.get("bleu", 0.0),
            "rouge_l": metrics.get("rouge_l", 0.0),
            "rouge_1": metrics.get("rouge_1", 0.0),
            "rouge_2": metrics.get("rouge_2", 0.0),
            "bertscore_f1": metrics.get("bertscore_f1", 0.0),
            "latency_ms": metrics.get("avg_latency_ms", 0.0),
            "tokens_per_sec": metrics.get("avg_tokens_per_second", 0.0),
            "memory_gb": metrics.get("avg_memory_gb", 0.0),
            "estimated_cost_usd": metrics.get("estimated_cost_usd", 0.0),
            "training_time_s": training_time_s,
        }
        entry.update(extra)
        self.entries.append(entry)
        logger.info("Added entry to leaderboard: %s", experiment_name)

    def load_from_file(self, csv_path: str | Path) -> None:
        """Load existing leaderboard entries from CSV."""
        path = Path(csv_path)
        if not path.exists():
            return

        with path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                entry: dict[str, Any] = {}
                for k, v in row.items():
                    if k is None:
                        continue
                    try:
                        entry[k] = float(v)
                    except (ValueError, TypeError):
                        entry[k] = v
                self.entries.append(entry)

    def to_csv(self, filename: str = "leaderboard.csv") -> str:
        """Export the leaderboard to CSV, sorted by ROUGE-L (descending)."""
        if not self.entries:
            logger.warning("No entries to export.")
            return ""

        # Sort by ROUGE-L descending
        sorted_entries = sorted(self.entries, key=lambda e: e.get("rouge_l", 0), reverse=True)

        # Add rank
        for i, entry in enumerate(sorted_entries):
            entry["rank"] = i + 1

        # Determine columns
        columns = ["rank"] + [k for k in sorted_entries[0].keys() if k != "rank"]

        output_path = self.output_dir / filename
        with output_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(sorted_entries)

        logger.info("Leaderboard exported: %s (%d entries)", output_path, len(sorted_entries))
        return str(output_path)

    def to_markdown(self) -> str:
        """Render the leaderboard as a markdown table."""
        if not self.entries:
            return "No experiments logged."

        sorted_entries = sorted(self.entries, key=lambda e: e.get("rouge_l", 0), reverse=True)

        lines = [
            "| Rank | Experiment | Model | r | alpha | BLEU | ROUGE-L | BERTScore | EM | Latency | Cost |",
            "|------|-----------|-------|---|-------|------|---------|-----------|----|---------|-----|",
        ]

        for i, entry in enumerate(sorted_entries):
            lines.append(
                f"| {i + 1} "
                f"| {entry.get('experiment', '')} "
                f"| {entry.get('base_model', '')} "
                f"| {entry.get('lora_r', '')} "
                f"| {entry.get('lora_alpha', '')} "
                f"| {entry.get('bleu', 0):.4f} "
                f"| {entry.get('rouge_l', 0):.4f} "
                f"| {entry.get('bertscore_f1', 0):.4f} "
                f"| {entry.get('exact_match', 0):.4f} "
                f"| {entry.get('latency_ms', 0):.1f}ms "
                f"| ${entry.get('estimated_cost_usd', 0):.6f} |"
            )

        return "\n".join(lines)

    def get_best(self, metric: str = "rouge_l") -> dict[str, Any] | None:
        """Return the entry with the highest value for the given metric."""
        if not self.entries:
            return None
        return max(self.entries, key=lambda e: e.get(metric, 0))
