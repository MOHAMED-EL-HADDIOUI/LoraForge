"""Automated LoRA hyperparameter sweeps.

Supports grid search over rank and alpha values,
collects metrics, and determines the best adapter.
"""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.dataset.formatter import get_formatter
from src.models.base_model import load_base_and_peft
from src.models.lora import print_trainable_params
from src.models.tokenizer import load_tokenizer
from src.training.trainer import SFTTrainerManager
from src.utils.io import save_json
from src.utils.logging import get_logger
from src.utils.seed import set_seed

if TYPE_CHECKING:
    from datasets import DatasetDict  # type: ignore[attr-defined]
    from src.config import ExperimentConfig

logger = get_logger(__name__)


@dataclass
class SweepResult:
    """Result from a single sweep trial."""

    params: dict[str, Any] = field(default_factory=dict)
    best_metric: float = 0.0
    best_metric_name: str = "eval_loss"
    training_time_seconds: float = 0.0
    output_dir: str = ""
    trainable_params: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "params": self.params,
            "best_metric": self.best_metric,
            "best_metric_name": self.best_metric_name,
            "training_time_seconds": round(self.training_time_seconds, 2),
            "output_dir": self.output_dir,
            "trainable_params": self.trainable_params,
        }


@dataclass
class SweepReport:
    """Report summarising the entire hyperparameter sweep."""

    experiment_name: str = ""
    n_trials: int = 0
    results: list[SweepResult] = field(default_factory=list)
    best_result: SweepResult | None = None
    metric_name: str = "eval_loss"

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "n_trials": self.n_trials,
            "metric_name": self.metric_name,
            "best_result": self.best_result.to_dict() if self.best_result else None,
            "results": [r.to_dict() for r in self.results],
        }


class LoRASweeper:
    """Run automated LoRA hyperparameter sweeps."""

    def __init__(
        self,
        config: ExperimentConfig,
        splits: DatasetDict,
    ) -> None:
        self.config = config
        self.splits = splits
        self.sweep_config = config.sweep

    def run(self) -> SweepReport:
        """Execute the hyperparameter sweep."""
        set_seed(self.config.training.seed)
        logger.info(
            "Starting LoRA sweep: %s",
            self.sweep_config.param_grid,
        )

        report = SweepReport(
            experiment_name=self.config.experiment_name,
            metric_name=self.sweep_config.metric,
        )

        # Build the parameter grid
        grid = self._build_grid()
        logger.info("Grid contains %d configurations", len(grid))

        results: list[SweepResult] = []
        for i, params in enumerate(grid):
            logger.info(
                "Trial %d/%d: %s",
                i + 1,
                len(grid),
                params,
            )

            result = self._run_trial(params, trial_id=i)
            results.append(result)

        report.results = results
        report.n_trials = len(results)

        # Find best result
        best = self._find_best(results)
        report.best_result = best
        if best:
            logger.info(
                "Best result: %s (%.4f)",
                best.params,
                best.best_metric,
            )

        # Save sweep report
        save_json(
            report.to_dict(),
            Path(self.config.training.output_dir)
            / self.config.experiment_name
            / "sweep_report.json",
        )

        return report

    def _build_grid(self) -> list[dict[str, Any]]:
        """Build a flat list of parameter dicts from the param_grid."""
        grid = self.sweep_config.param_grid
        if not grid:
            return [{}]

        keys = list(grid.keys())
        value_lists = [grid[k] for k in keys]
        combinations = list(itertools.product(*value_lists))

        param_list = []
        for combo in combinations:
            params: dict[str, Any] = {}
            for key, value in zip(keys, combo, strict=True):
                # Support dotted keys like "lora.r"
                self._set_nested(params, key, value)
            param_list.append(params)
        return param_list

    @staticmethod
    def _set_nested(d: dict[str, Any], key: str, value: Any) -> None:
        """Set a value in a nested dict using dotted keys."""
        parts = key.split(".")
        current = d
        for part in parts[:-1]:
            if part not in current:
                current[part] = {}
            current = current[part]
        current[parts[-1]] = value

    def _run_trial(
        self,
        overrides: dict[str, Any],
        trial_id: int,
    ) -> SweepResult:
        """Run a single trial with parameter overrides."""
        trial_config = self._apply_overrides(overrides)
        trial_name = f"sweep_trial_{trial_id:03d}"

        # Set output directory. The trainer appends run_name, so the base
        # output dir is just outputs/<experiment> and each trial lands in
        # outputs/<experiment>/<sweep_trial_XXX> (no double nesting).
        trial_config.training.run_name = trial_name
        trial_config.training.output_dir = str(
            Path(self.config.training.output_dir) / self.config.experiment_name
        )

        # Load tokenizer
        tokenizer = load_tokenizer(trial_config.model)

        # Format datasets
        formatter = get_formatter(
            trial_config.dataset.format,
            instruction_column=trial_config.dataset.instruction_column,
            input_column=trial_config.dataset.input_column,
            output_column=trial_config.dataset.output_column,
            text_column=trial_config.dataset.text_column,
            messages_column=trial_config.dataset.messages_column,
        )

        train_dataset = formatter.format_dataset(self.splits["train"])
        eval_dataset = formatter.format_dataset(self.splits["validation"])

        # Load model
        model, peft_config = load_base_and_peft(
            trial_config.model,
            trial_config.lora,
        )
        print_trainable_params(model)

        # Train
        trainer = SFTTrainerManager(
            model=model,
            tokenizer=tokenizer,
            config=trial_config.training,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
        )

        training_report = trainer.train()

        # Record result
        result = SweepResult(
            params=overrides,
            best_metric=training_report.best_metric,
            best_metric_name=training_report.best_metric_name,
            training_time_seconds=training_report.training_time_seconds,
            output_dir=training_report.output_dir,
            trainable_params=training_report.trainable_params,
        )

        # Clean up to free memory
        del model
        import torch

        torch.cuda.empty_cache()

        return result

    def _apply_overrides(
        self,
        overrides: dict[str, Any],
    ) -> ExperimentConfig:
        """Apply sweep parameter overrides to a copy of the base config."""
        config = copy.deepcopy(self.config)

        # Apply LoRA overrides
        lora_overrides = overrides.get("lora", {})
        for key, value in lora_overrides.items():
            if hasattr(config.lora, key):
                setattr(config.lora, key, value)

        # Apply training overrides
        training_overrides = overrides.get("training", {})
        for key, value in training_overrides.items():
            if hasattr(config.training, key):
                setattr(config.training, key, value)

        return config

    def _find_best(
        self,
        results: list[SweepResult],
    ) -> SweepResult | None:
        """Find the best result based on the configured metric."""
        if not results:
            return None

        greater_is_better = self.config.training.greater_is_better
        key_func = lambda r: r.best_metric  # noqa: E731

        if greater_is_better:
            return max(results, key=key_func)
        return min(results, key=key_func)


def run_sweep(
    config: ExperimentConfig,
    splits: DatasetDict,
) -> SweepReport:
    """Convenience function to run a sweep."""
    sweeper = LoRASweeper(config, splits)
    return sweeper.run()
