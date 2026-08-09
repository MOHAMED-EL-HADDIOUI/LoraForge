"""Rich HTML report generation for LoraForge experiments.

Generates a self-contained HTML file with embedded charts, tables,
collapsible sections, and styled metrics.
"""

from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.utils.io import ensure_dir
from src.utils.logging import get_logger

if TYPE_CHECKING:
    from src.benchmarking.compare import ComparisonTable
    from src.benchmarking.evaluator import ModelBenchmarkResults

logger = get_logger(__name__)


def _img_to_base64(path: str | Path) -> str:
    """Convert an image file to a base64 data URI."""
    p = Path(path)
    if not p.exists():
        return ""
    suffix = p.suffix.lower().lstrip(".")
    mime = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "svg": "image/svg+xml",
    }.get(suffix, "image/png")
    data = p.read_bytes()
    encoded = base64.b64encode(data).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


class HTMLReportGenerator:
    """Generate a self-contained HTML experiment report."""

    CSS = """
    :root {
        --primary: #4A90D9;
        --accent: #E67E22;
        --success: #27AE60;
        --danger: #E74C3C;
        --warning: #F39C12;
        --bg: #FAFBFC;
        --card-bg: #FFFFFF;
        --text: #2C3E50;
        --border: #E1E8ED;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        background: var(--bg); color: var(--text); line-height: 1.6;
        max-width: 1100px; margin: 0 auto; padding: 2rem;
    }
    h1 { font-size: 2rem; margin-bottom: 0.5rem; color: var(--primary); }
    h2 { font-size: 1.4rem; margin: 2rem 0 1rem; border-bottom: 2px solid var(--border); padding-bottom: 0.5rem; }
    h3 { font-size: 1.1rem; margin: 1rem 0 0.5rem; }
    .subtitle { color: #7F8C8D; font-size: 0.95rem; margin-bottom: 2rem; }
    .card {
        background: var(--card-bg); border: 1px solid var(--border);
        border-radius: 8px; padding: 1.5rem; margin: 1rem 0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    .verdict {
        font-size: 1.2rem; font-weight: 600; padding: 1rem;
        border-radius: 8px; text-align: center; margin: 1rem 0;
    }
    .verdict.good { background: #D5F5E3; color: #1E8449; border: 1px solid #82E0AA; }
    .verdict.bad { background: #FADBD8; color: #C0392B; border: 1px solid #F1948A; }
    .verdict.mixed { background: #FEF9E7; color: #B7950B; border: 1px solid #F9E79F; }
    table { width: 100%; border-collapse: collapse; margin: 1rem 0; }
    th, td { padding: 0.6rem 1rem; text-align: left; border-bottom: 1px solid var(--border); }
    th { background: var(--bg); font-weight: 600; color: #5D6D7E; }
    tr:hover { background: #F8F9FA; }
    .improved { color: var(--success); font-weight: 600; }
    .regressed { color: var(--danger); font-weight: 600; }
    .metric-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 1rem; margin: 1rem 0; }
    .metric-card {
        background: var(--card-bg); border: 1px solid var(--border);
        border-radius: 8px; padding: 1rem; text-align: center;
    }
    .metric-value { font-size: 1.8rem; font-weight: 700; color: var(--primary); }
    .metric-label { font-size: 0.85rem; color: #7F8C8D; margin-top: 0.25rem; }
    img.chart { width: 100%; border-radius: 8px; margin: 1rem 0; }
    figure { margin: 1.5rem 0; }
    figcaption { font-size: 0.85rem; color: #7F8C8D; text-align: center; margin-top: 0.25rem; }
    .legend { font-size: 0.85rem; color: #5D6D7E; text-align: center; margin: 0.5rem 0 1.5rem; }
    details { margin: 1rem 0; }
    summary {
        cursor: pointer; font-weight: 600; padding: 0.5rem;
        background: var(--bg); border-radius: 4px;
    }
    summary:hover { background: #E8EDF2; }
    .config-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
    .config-item { font-size: 0.9rem; }
    .config-item strong { color: #5D6D7E; }
    code { background: #F0F3F5; padding: 0.15rem 0.4rem; border-radius: 3px; font-size: 0.9em; }
    footer { margin-top: 3rem; padding-top: 1rem; border-top: 1px solid var(--border); color: #95A5A6; font-size: 0.85rem; text-align: center; }
    """

    def __init__(self, output_dir: str | Path = "reports") -> None:
        self.output_dir = ensure_dir(output_dir)

    def generate(
        self,
        experiment_name: str,
        comparison: ComparisonTable,
        base_results: ModelBenchmarkResults,
        tuned_results: ModelBenchmarkResults,
        charts_dir: str | Path | None = None,
        config: dict[str, Any] | None = None,
        cleaning_report: dict[str, Any] | None = None,
        dedup_report: dict[str, Any] | None = None,
        split_report: dict[str, Any] | None = None,
        training_report: dict[str, Any] | None = None,
        env_metadata: dict[str, Any] | None = None,
    ) -> str:
        """Generate the HTML report and return its path."""
        exp_dir = ensure_dir(self.output_dir / experiment_name)
        html_path = exp_dir / "report.html"

        charts_dir = (
            Path(charts_dir) if charts_dir else self.output_dir / experiment_name / "charts"
        )

        html = self._build_html(
            experiment_name=experiment_name,
            comparison=comparison,
            base_results=base_results,
            tuned_results=tuned_results,
            charts_dir=charts_dir,
            config=config,
            cleaning_report=cleaning_report,
            dedup_report=dedup_report,
            split_report=split_report,
            training_report=training_report,
            env_metadata=env_metadata,
        )

        html_path.write_text(html, encoding="utf-8")
        logger.info("HTML report generated: %s", html_path)
        return str(html_path)

    def _build_html(
        self,
        experiment_name: str,
        comparison: ComparisonTable,
        base_results: ModelBenchmarkResults,
        tuned_results: ModelBenchmarkResults,
        charts_dir: Path,
        config: dict[str, Any] | None = None,
        cleaning_report: dict[str, Any] | None = None,
        dedup_report: dict[str, Any] | None = None,
        split_report: dict[str, Any] | None = None,
        training_report: dict[str, Any] | None = None,
        env_metadata: dict[str, Any] | None = None,
    ) -> str:
        verdict = comparison.verdict
        verdict_class = comparison.verdict_level

        sections = []

        # Header
        sections.append(f"""
        <h1>LoraForge Experiment Report</h1>
        <p class="subtitle">{experiment_name} &mdash; Generated {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
        """)

        # Verdict
        sections.append(f'<div class="verdict {verdict_class}">{verdict}</div>')
        sections.append(
            '<p class="legend">&#9650; improvement &nbsp;|&nbsp; &#9660; regression &nbsp;|&nbsp; &bull; no change</p>'
        )

        # Summary metrics
        sections.append(self._build_metrics_grid(comparison))

        # Comparison table
        sections.append("<h2>Comparison Table</h2>")
        sections.append(self._build_comparison_table(comparison))

        # Charts
        chart_files = [
            ("metric_comparison.png", "Metric Comparison"),
            ("radar_chart.png", "Radar Chart"),
            ("latency_chart.png", "Latency Distribution"),
            ("training_curves.png", "Training Curves"),
            ("sweep_heatmap.png", "Hyperparameter Sweep"),
        ]
        has_charts = any((charts_dir / f).exists() for f, _ in chart_files)
        if has_charts:
            sections.append("<h2>Visualizations</h2>")
            for filename, title in chart_files:
                chart_path = charts_dir / filename
                if chart_path.exists():
                    b64 = _img_to_base64(chart_path)
                    if b64:
                        sections.append(
                            f'<figure><img class="chart" src="{b64}" alt="{title}" />'
                            f"<figcaption>{title}</figcaption></figure>"
                        )
        else:
            sections.append("<h2>Visualizations</h2>")
            sections.append(
                '<p class="subtitle">No chart data available - run '
                "<code>loraforge benchmark</code> to regenerate charts.</p>"
            )

        # Dataset summary
        if cleaning_report or dedup_report or split_report:
            sections.append("<h2>Dataset</h2>")
            sections.append("<div class='card'>")
            if cleaning_report:
                sections.append(f"""
                <h3>Cleaning</h3>
                <p>Initial: {cleaning_report.get("initial_samples", "N/A")} samples &rarr;
                Final: {cleaning_report.get("final_samples", "N/A")} samples
                ({cleaning_report.get("percentage_removed", "N/A")}% removed)</p>
                """)
            if dedup_report:
                sections.append(f"""
                <h3>Deduplication</h3>
                <p>Strategy: {dedup_report.get("strategy", "N/A")} |
                Removed: {dedup_report.get("removed_duplicates", "N/A")} duplicates
                ({dedup_report.get("duplicate_percentage", "N/A")}%)</p>
                """)
            if split_report:
                sections.append(f"""
                <h3>Split</h3>
                <p>Train: {split_report.get("train_samples", "N/A")} |
                Val: {split_report.get("val_samples", "N/A")} |
                Test: {split_report.get("test_samples", "N/A")}</p>
                """)
            sections.append("</div>")

        # Training config
        if training_report or config:
            sections.append("<h2>Training Configuration</h2>")
            sections.append("<details><summary>Click to expand</summary><div class='card'>")
            if training_report:
                sections.append("<div class='config-grid'>")
                for key, label in [
                    ("num_epochs", "Epochs"),
                    ("learning_rate", "Learning Rate"),
                    ("train_batch_size", "Batch Size"),
                    ("gradient_accumulation_steps", "Grad Accum"),
                    ("optim", "Optimizer"),
                    ("mixed_precision", "Precision"),
                    ("training_time_seconds", "Time (s)"),
                    ("trainable_params", "Trainable Params"),
                ]:
                    val = training_report.get(key, "N/A")
                    if isinstance(val, (int, float)) and key == "trainable_params":
                        val = f"{val:,}"
                    sections.append(
                        f"<div class='config-item'><strong>{label}:</strong> {val}</div>"
                    )
                sections.append("</div>")
            if config:
                lora = config.get("lora", {})
                sections.append("<h3>LoRA</h3><div class='config-grid'>")
                for key, label in [
                    ("r", "Rank"),
                    ("lora_alpha", "Alpha"),
                    ("lora_dropout", "Dropout"),
                    ("target_modules", "Targets"),
                ]:
                    sections.append(
                        f"<div class='config-item'><strong>{label}:</strong> {lora.get(key, 'N/A')}</div>"
                    )
                sections.append("</div>")
            sections.append("</div></details>")

        # Environment
        if env_metadata:
            sections.append("<h2>Environment</h2>")
            sections.append("<details><summary>Click to expand</summary><div class='card'><table>")
            sections.append("<tr><th>Package</th><th>Version</th></tr>")
            for pkg, ver in sorted(env_metadata.items()):
                sections.append(f"<tr><td>{pkg}</td><td><code>{ver}</code></td></tr>")
            sections.append("</table></div></details>")

        # Footer
        sections.append("""
        <footer>
            Generated by <strong>LoraForge</strong> &mdash; Evidence over intuition.<br>
            <a href="https://github.com/yourusername/loraforge">GitHub</a>
        </footer>
        """)

        body = "\n".join(sections)
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{experiment_name} - LoraForge Report</title>
    <style>{self.CSS}</style>
</head>
<body>
<main>
{body}
</main>
</body>
</html>"""

    def _build_metrics_grid(self, comparison: ComparisonTable) -> str:
        cards = []
        for row in comparison.rows[:6]:
            css_class = (
                "improved" if row.improvement > 0 else ("regressed" if row.improvement < 0 else "")
            )
            arrow = (
                "\u25b2" if row.improvement > 0 else ("\u25bc" if row.improvement < 0 else "\u2022")
            )
            sign = "+" if row.improvement >= 0 else ""
            cards.append(f"""
            <div class="metric-card">
                <div class="metric-value">{row.tuned_value:.4f}</div>
                <div class="metric-label">{row.metric}</div>
                <div class="{css_class}">{arrow} {sign}{row.improvement_pct:.1f}%</div>
            </div>
            """)
        return f'<div class="metric-grid">{"".join(cards)}</div>'

    def _build_comparison_table(self, comparison: ComparisonTable) -> str:
        rows = []
        for row in comparison.rows:
            css_class = (
                "improved" if row.improvement > 0 else ("regressed" if row.improvement < 0 else "")
            )
            arrow = (
                "\u25b2" if row.improvement > 0 else ("\u25bc" if row.improvement < 0 else "\u2022")
            )
            sign = "+" if row.improvement >= 0 else ""
            rows.append(f"""
            <tr>
                <th scope="row">{row.metric}</th>
                <td>{row.base_value:.4f}</td>
                <td>{row.tuned_value:.4f}</td>
                <td class="{css_class}">{arrow} {sign}{row.improvement:.4f}</td>
                <td class="{css_class}">{arrow} {sign}{row.improvement_pct:.2f}%</td>
            </tr>
            """)
        return f"""
        <table>
            <caption class="legend">Improvement values are direction-normalised (positive = fine-tuned model did better).</caption>
            <tr><th scope="col">Metric</th><th scope="col">Base</th><th scope="col">Fine-Tuned</th><th scope="col">Improvement</th><th scope="col">% Change</th></tr>
            {"".join(rows)}
        </table>
        """


def generate_html_report(
    experiment_name: str,
    comparison: ComparisonTable,
    base_results: ModelBenchmarkResults,
    tuned_results: ModelBenchmarkResults,
    output_dir: str | Path = "reports",
    **kwargs: Any,
) -> str:
    """Convenience function to generate an HTML report."""
    generator = HTMLReportGenerator(output_dir=output_dir)
    return generator.generate(
        experiment_name=experiment_name,
        comparison=comparison,
        base_results=base_results,
        tuned_results=tuned_results,
        **kwargs,
    )
