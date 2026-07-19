"""LoraForge CLI - Typer-based command-line interface."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

import typer
from typing_extensions import Annotated

from src.benchmarking.compare import compare_results
from src.benchmarking.evaluator import BenchmarkRunner
from src.benchmarking.report import ReportGenerator
from src.config import ExperimentConfig
from src.dataset.cleaner import DatasetCleaner
from src.dataset.deduplicator import Deduplicator
from src.dataset.formatter import get_formatter
from src.dataset.loader import DatasetLoader
from src.dataset.splitter import DatasetSplitter
from src.export.adapter import AdapterExporter
from src.export.merge import ModelMerger
from src.models.base_model import BaseModelLoader, load_base_model
from src.models.lora import print_trainable_params
from src.models.tokenizer import TokenizerLoader
from src.sweeps.lora_search import LoRASweeper
from src.training.trainer import SFTTrainerManager
from src.utils.io import (
    environment_metadata,
    git_commit_hash,
    gpu_info,
    load_yaml,
    save_json,
    save_yaml,
)
from src.utils.logging import configure_logging, get_logger
from src.utils.seed import set_seed, get_device

logger = get_logger(__name__)

app = typer.Typer(
    name="loraforge",
    help="LoraForge: End-to-end LoRA experimentation framework.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)


def _load_config(config_path: str) -> ExperimentConfig:
    """Load and validate experiment configuration from YAML files."""
    raw = load_yaml(config_path)
    return ExperimentConfig(**raw)


def _setup_training(config: ExperimentConfig) -> tuple:
    """Set up datasets, model, tokenizer for training."""
    # Load dataset
    loader = DatasetLoader(config.dataset)
    dataset = loader.load()

    # Clean
    if config.dataset.clean:
        cleaner = DatasetCleaner(
            min_length=config.dataset.min_length,
            max_length=config.dataset.max_length,
        )
        dataset, cleaning_report = cleaner.clean(dataset)
    else:
        cleaning_report = None

    # Deduplicate
    if config.dataset.deduplicate and config.dataset.deduplicate != "none":
        dedup = Deduplicator(
            strategy=config.dataset.deduplicate,
            text_column=config.dataset.text_column,
        )
        dataset, dedup_report = dedup.deduplicate(dataset)
    else:
        dedup_report = None

    # Split
    splitter = DatasetSplitter(
        train_ratio=config.dataset.train_ratio,
        val_ratio=config.dataset.val_ratio,
        test_ratio=config.dataset.test_ratio,
        seed=config.training.seed,
    )
    splits, split_report = splitter.split(dataset)

    # Format
    formatter = get_formatter(
        config.dataset.format,
        instruction_column=config.dataset.instruction_column,
        input_column=config.dataset.input_column,
        output_column=config.dataset.output_column,
        text_column=config.dataset.text_column,
        messages_column=config.dataset.messages_column,
    )

    train_dataset = formatter.format_dataset(splits["train"])
    eval_dataset = formatter.format_dataset(splits["validation"])

    # Load model and tokenizer
    model_loader = BaseModelLoader(config.model)
    model = model_loader.load()

    tokenizer = TokenizerLoader(config.model).load()

    # Apply PEFT
    from src.models.lora import get_lora_config, get_peft_model
    peft_config = get_lora_config(config.lora)
    model = get_peft_model(model, peft_config)
    print_trainable_params(model)

    return model, tokenizer, train_dataset, eval_dataset, cleaning_report, dedup_report, split_report


@app.command()
def clean(
    config: Annotated[str, typer.Argument(help="Path to experiment config YAML.")] = "configs/dataset.yaml",
    output: Annotated[Optional[str], typer.Option("--output", "-o", help="Output path for cleaned dataset.")] = None,
) -> None:
    """Clean a dataset and save it to disk."""
    configure_logging()
    logger.info("Cleaning dataset using config: %s", config)

    experiment_config = ExperimentConfig(dataset=load_yaml(config))
    loader = DatasetLoader(experiment_config.dataset)
    dataset = loader.load()

    cleaner = DatasetCleaner(
        min_length=experiment_config.dataset.min_length,
        max_length=experiment_config.dataset.max_length,
    )
    cleaned_dataset, report = cleaner.clean(dataset)

    output_path = output or "datasets/cleaned/cleaned_dataset"
    cleaned_dataset.to_json(f"{output_path}.jsonl")
    save_json(report.to_dict(), f"{output_path}_report.json")

    logger.info("Cleaning complete. Report: %s", report.to_dict())
    typer.echo(f"Cleaning complete: {report.initial_samples} -> {report.final_samples} samples")
    typer.echo(f"Report saved to: {output_path}_report.json")


@app.command()
def train(
    config: Annotated[str, typer.Argument(help="Path to experiment config YAML.")] = "configs/dataset.yaml",
    experiment_name: Annotated[Optional[str], typer.Option("--name", "-n", help="Experiment name (overrides config).")] = None,
) -> None:
    """Fine-tune a model using LoRA/QLoRA."""
    configure_logging()
    logger.info("Starting training with config: %s", config)

    raw_config = load_yaml(config)
    experiment_config = ExperimentConfig(**raw_config)

    if experiment_name:
        experiment_config.experiment_name = experiment_name
        experiment_config.training.run_name = experiment_name

    set_seed(experiment_config.training.seed)

    # Set up
    model, tokenizer, train_dataset, eval_dataset, cleaning_report, dedup_report, split_report = (
        _setup_training(experiment_config)
    )

    # Train
    trainer = SFTTrainerManager(
        model=model,
        tokenizer=tokenizer,
        config=experiment_config.training,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )
    training_report = trainer.train()

    # Export adapter
    exporter = AdapterExporter(
        output_dir=str(Path(experiment_config.training.output_dir) / experiment_config.experiment_name / "adapter")
    )
    adapter_path = exporter.export(model, adapter_name="final_adapter")

    # Save reports
    output_dir = Path(experiment_config.training.output_dir) / experiment_config.experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(training_report.to_dict(), output_dir / "training_report.json")
    save_yaml(raw_config, output_dir / "config.yaml")

    typer.echo(f"\n✅ Training complete!")
    typer.echo(f"   Experiment: {experiment_config.experiment_name}")
    typer.echo(f"   Output: {output_dir}")
    typer.echo(f"   Adapter: {adapter_path}")
    typer.echo(f"   Best {training_report.best_metric_name}: {training_report.best_metric:.4f}")


@app.command()
def benchmark(
    config: Annotated[str, typer.Argument(help="Path to experiment config YAML.")] = "configs/dataset.yaml",
    adapter_path: Annotated[str, typer.Option("--adapter", "-a", help="Path to LoRA adapter.")] = "outputs/adapters/lora_adapter",
    experiment: Annotated[Optional[str], typer.Option("--experiment", "-e", help="Experiment name.")] = None,
) -> None:
    """Benchmark base vs fine-tuned model on the same test set."""
    configure_logging()
    logger.info("Starting benchmark with config: %s", config)

    raw_config = load_yaml(config)
    experiment_config = ExperimentConfig(**raw_config)

    # Load dataset
    loader = DatasetLoader(experiment_config.dataset)
    dataset = loader.load()

    # Clean and dedup
    if experiment_config.dataset.clean:
        cleaner = DatasetCleaner(
            min_length=experiment_config.dataset.min_length,
            max_length=experiment_config.dataset.max_length,
        )
        dataset, _ = cleaner.clean(dataset)

    if experiment_config.dataset.deduplicate and experiment_config.dataset.deduplicate != "none":
        dedup = Deduplicator(strategy=experiment_config.dataset.deduplicate)
        dataset, _ = dedup.deduplicate(dataset)

    # Split
    splitter = DatasetSplitter(
        train_ratio=experiment_config.dataset.train_ratio,
        val_ratio=experiment_config.dataset.val_ratio,
        test_ratio=experiment_config.dataset.test_ratio,
        seed=experiment_config.training.seed,
    )
    splits, _ = splitter.split(dataset)
    test_dataset = splits["test"]

    # Format
    formatter = get_formatter(
        experiment_config.dataset.format,
        instruction_column=experiment_config.dataset.instruction_column,
        input_column=experiment_config.dataset.input_column,
        output_column=experiment_config.dataset.output_column,
        text_column=experiment_config.dataset.text_column,
        messages_column=experiment_config.dataset.messages_column,
    )
    test_dataset = formatter.format_dataset(test_dataset)

    # Extract reference outputs
    def extract_ref(ex):
        return {"output": formatter.extract_reference(ex)}
    test_dataset = test_dataset.map(extract_ref, desc="Extracting references")

    # Tokenizer
    tokenizer = TokenizerLoader(experiment_config.model).load()

    # Benchmark runner
    runner = BenchmarkRunner(
        config=experiment_config.benchmark,
        tokenizer=tokenizer,
    )

    # Base model
    typer.echo("Loading base model...")
    base_model = load_base_model(experiment_config.model)
    base_results = runner.run(
        base_model,
        test_dataset,
        model_name="base",
    )
    del base_model

    # Fine-tuned model
    typer.echo("Loading fine-tuned model...")
    from peft import PeftModel
    tuned_model = load_base_model(experiment_config.model)
    tuned_model = PeftModel.from_pretrained(tuned_model, adapter_path)

    tuned_results = runner.run(
        tuned_model,
        test_dataset,
        model_name="fine-tuned",
    )
    del tuned_model

    # Compare
    comparison = compare_results(base_results, tuned_results)

    # Generate report
    exp_name = experiment or experiment_config.experiment_name
    generator = ReportGenerator(
        output_dir=experiment_config.benchmark.results_dir,
    )
    report_path = generator.generate(
        experiment_name=exp_name,
        comparison=comparison,
        base_results=base_results,
        tuned_results=tuned_results,
        config=raw_config,
        env_metadata=environment_metadata(),
    )

    # Print table
    typer.echo("\n" + comparison.to_markdown())
    typer.echo(f"\n📊 Verdict: {comparison.verdict}")
    typer.echo(f"\n📄 Report: {report_path}")

    # Save comparison table
    output_dir = Path(experiment_config.training.output_dir) / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(comparison.to_dict(), output_dir / "benchmark_comparison.json")


@app.command()
def sweep(
    config: Annotated[str, typer.Argument(help="Path to experiment config YAML.")] = "configs/dataset.yaml",
    experiment_name: Annotated[Optional[str], typer.Option("--name", "-n", help="Experiment name.")] = None,
) -> None:
    """Run automated LoRA hyperparameter sweep."""
    configure_logging()
    logger.info("Starting sweep with config: %s", config)

    raw_config = load_yaml(config)
    raw_config["sweep"] = raw_config.get("sweep", {"enabled": True})
    raw_config["sweep"]["enabled"] = True

    experiment_config = ExperimentConfig(**raw_config)
    if experiment_name:
        experiment_config.experiment_name = experiment_name

    set_seed(experiment_config.training.seed)

    # Load and prepare dataset
    loader = DatasetLoader(experiment_config.dataset)
    dataset = loader.load()

    if experiment_config.dataset.clean:
        cleaner = DatasetCleaner(
            min_length=experiment_config.dataset.min_length,
            max_length=experiment_config.dataset.max_length,
        )
        dataset, _ = cleaner.clean(dataset)

    if experiment_config.dataset.deduplicate and experiment_config.dataset.deduplicate != "none":
        dedup = Deduplicator(strategy=experiment_config.dataset.deduplicate)
        dataset, _ = dedup.deduplicate(dataset)

    splitter = DatasetSplitter(
        train_ratio=experiment_config.dataset.train_ratio,
        val_ratio=experiment_config.dataset.val_ratio,
        test_ratio=experiment_config.dataset.test_ratio,
        seed=experiment_config.training.seed,
    )
    splits, _ = splitter.split(dataset)

    # Run sweep
    sweeper = LoRASweeper(experiment_config, splits)
    report = sweeper.run()

    typer.echo(f"\n✅ Sweep complete!")
    typer.echo(f"   Trials: {report.n_trials}")
    if report.best_result:
        typer.echo(f"   Best params: {report.best_result.params}")
        typer.echo(f"   Best {report.metric_name}: {report.best_result.best_metric:.4f}")


@app.command()
def export(
    adapter_path: Annotated[str, typer.Argument(help="Path to LoRA adapter.")],
    output_dir: Annotated[str, typer.Option("--output", "-o", help="Output directory.")] = "outputs/merged",
    model_name: Annotated[str, typer.Option("--name", "-n", help="Model name.")] = "merged_model",
    model_id: Annotated[str, typer.Option("--model-id", "-m", help="Base model ID.")] = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
) -> None:
    """Export a merged model from a LoRA adapter."""
    configure_logging()
    logger.info("Exporting merged model from adapter: %s", adapter_path)

    model_config = {
        "name_or_path": model_id,
        "trust_remote_code": False,
        "torch_dtype": "auto",
        "quantization": {"enabled": False, "load_in_4bit": False},
    }
    from src.config import ModelConfig
    mc = ModelConfig(**model_config)

    path = merge_and_save(
        model_config=mc,
        adapter_path=adapter_path,
        output_dir=output_dir,
        model_name=model_name,
    )
    typer.echo(f"\n✅ Merged model saved to: {path}")


@app.command()
def report(
    experiment_dir: Annotated[str, typer.Argument(help="Path to experiment output directory.")],
    output: Annotated[Optional[str], typer.Option("--output", "-o", help="Output report path.")] = None,
) -> None:
    """Regenerate the experiment report from saved results."""
    configure_logging()
    logger.info("Regenerating report for: %s", experiment_dir)

    exp_path = Path(experiment_dir)
    if not exp_path.exists():
        typer.echo(f"❌ Experiment directory not found: {experiment_dir}", err=True)
        raise typer.Exit(1)

    # Find saved artifacts
    comparison_path = exp_path / "benchmark_comparison.json"
    if not comparison_path.exists():
        typer.echo("No benchmark comparison found. Run benchmark first.", err=True)
        raise typer.Exit(1)

    from src.utils.io import load_json
    comparison_data = load_json(comparison_path)

    # Rebuild a simple markdown table from json
    lines = [
        f"# Experiment Report: {exp_path.name}",
        "",
        "| Metric | Base | Fine-Tuned | Improvement | % Change |",
        "|--------|------|------------|-------------|----------|",
    ]
    for row in comparison_data:
        sign = "+" if row["improvement"] >= 0 else ""
        lines.append(
            f"| {row['metric']} | {row['base_value']:.4f} | {row['tuned_value']:.4f} "
            f"| {sign}{row['improvement']:.4f} | {sign}{row['improvement_pct']:.2f}% |"
        )

    output_path = output or str(exp_path / "regenerated_report.md")
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")
    typer.echo(f"✅ Report regenerated: {output_path}")


@app.command()
def html_report(
    experiment_dir: Annotated[str, typer.Argument(help="Path to experiment output directory.")],
    output: Annotated[Optional[str], typer.Option("--output", "-o", help="Output HTML path.")] = None,
) -> None:
    """Generate a rich HTML report from benchmark results."""
    configure_logging()

    exp_path = Path(experiment_dir)
    if not exp_path.exists():
        typer.echo(f"❌ Experiment directory not found: {experiment_dir}", err=True)
        raise typer.Exit(1)

    comparison_path = exp_path / "benchmark_comparison.json"
    if not comparison_path.exists():
        typer.echo("No benchmark comparison found. Run benchmark first.", err=True)
        raise typer.Exit(1)

    from src.benchmarking.compare import ComparisonRow, ComparisonTable
    from src.benchmarking.evaluator import ModelBenchmarkResults, GenerationResult
    from src.benchmarking.metrics import BenchmarkMetrics
    from src.benchmarking.html_report import HTMLReportGenerator

    comparison_data = load_json(comparison_path)
    rows = [
        ComparisonRow(
            metric=r["metric"], base_value=r["base_value"], tuned_value=r["tuned_value"],
            improvement=r["improvement"], improvement_pct=r["improvement_pct"],
            direction=r.get("direction", "↑"),
        )
        for r in comparison_data
    ]
    comparison = ComparisonTable(rows=rows)

    # Create minimal results for the HTML report
    base_results = ModelBenchmarkResults(model_name="base", metrics=BenchmarkMetrics())
    tuned_results = ModelBenchmarkResults(model_name="tuned", metrics=BenchmarkMetrics())

    generator = HTMLReportGenerator(output_dir=str(exp_path.parent))
    report_path = generator.generate(
        experiment_name=exp_path.name,
        comparison=comparison,
        base_results=base_results,
        tuned_results=tuned_results,
    )
    typer.echo(f"✅ HTML report: {report_path}")


@app.command()
def publish(
    adapter_path: Annotated[str, typer.Argument(help="Path to LoRA adapter.")],
    repo_id: Annotated[str, typer.Option("--repo", "-r", help="HuggingFace repo id (e.g. user/model-name).")],
    token: Annotated[Optional[str], typer.Option("--token", "-t", help="HuggingFace API token.")] = None,
    model_id: Annotated[str, typer.Option("--model-id", "-m", help="Base model ID.")] = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    experiment_name: Annotated[str, typer.Option("--name", "-n", help="Experiment name.")] = "loraforge-experiment",
) -> None:
    """Publish adapter, tokenizer, and model card to HuggingFace Hub."""
    configure_logging()
    logger.info("Publishing adapter to HuggingFace Hub: %s", repo_id)

    from pathlib import Path as P
    adapter_p = P(adapter_path)
    if not adapter_p.exists():
        typer.echo(f"❌ Adapter not found: {adapter_path}", err=True)
        raise typer.Exit(1)

    try:
        from huggingface_hub import HfApi
    except ImportError:
        typer.echo("❌ huggingface_hub not installed. Run: pip install huggingface_hub", err=True)
        raise typer.Exit(1)

    api = HfApi(token=token)

    # Create repo if it doesn't exist
    try:
        api.create_repo(repo_id, exist_ok=True, repo_type="model")
        typer.echo(f"📁 Repository: {repo_id}")
    except Exception as e:
        typer.echo(f"⚠️  Could not create repo: {e}")

    # Upload adapter files
    typer.echo("📤 Uploading adapter files...")
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(adapter_p),
        token=token,
    )
    typer.echo("✅ Adapter uploaded.")

    # Generate and upload model card if it exists
    model_card_path = adapter_p / "MODEL_CARD.md"
    if model_card_path.exists():
        typer.echo("📤 Uploading model card...")
        api.upload_file(
            repo_id=repo_id,
            path_or_fileobj=str(model_card_path),
            path_in_repo="README.md",
            token=token,
        )
        typer.echo("✅ Model card uploaded.")

    typer.echo(f"\n🎉 Published to: https://huggingface.co/{repo_id}")


def merge_and_save(
    model_config: ModelConfig,
    adapter_path: str | Path,
    output_dir: str | Path = "outputs/merged",
    model_name: str = "merged_model",
) -> str:
    """Merge adapter into base model and save."""
    from src.export.merge import ModelMerger
    model_loader = BaseModelLoader(model_config)
    base_model = model_loader.load(device_map="cpu")
    merger = ModelMerger(output_dir=output_dir)
    return merger.merge(base_model, adapter_path, model_name=model_name)


def main() -> None:
    """Entry point for the CLI."""
    app()


if __name__ == "__main__":
    main()