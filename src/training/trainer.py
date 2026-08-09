"""Training orchestration using TRL SFTTrainer."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.training.callbacks import get_default_callbacks
from src.utils.logging import get_logger
from src.utils.seed import set_seed
from trl import SFTConfig, SFTTrainer

if TYPE_CHECKING:
    from datasets import Dataset  # type: ignore[attr-defined]
    from src.config import TrainingConfig
    from transformers import PreTrainedModel, PreTrainedTokenizer

logger = get_logger(__name__)


@dataclass
class TrainingReport:
    """Report summarising the training run."""

    experiment_name: str = ""
    output_dir: str = ""
    run_name: str = ""
    train_samples: int = 0
    val_samples: int = 0
    num_epochs: float = 0.0
    train_batch_size: int = 0
    gradient_accumulation_steps: int = 0
    learning_rate: float = 0.0
    lr_scheduler: str = ""
    optim: str = ""
    mixed_precision: str = ""
    total_steps: int = 0
    training_time_seconds: float = 0.0
    best_metric: float = 0.0
    best_metric_name: str = "eval_loss"
    best_checkpoint: str = ""
    trainable_params: int = 0
    total_params: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "output_dir": self.output_dir,
            "run_name": self.run_name,
            "train_samples": self.train_samples,
            "val_samples": self.val_samples,
            "num_epochs": self.num_epochs,
            "train_batch_size": self.train_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "effective_batch_size": self.train_batch_size * self.gradient_accumulation_steps,
            "learning_rate": self.learning_rate,
            "lr_scheduler": self.lr_scheduler,
            "optim": self.optim,
            "mixed_precision": self.mixed_precision,
            "total_steps": self.total_steps,
            "training_time_seconds": round(self.training_time_seconds, 2),
            "best_metric": self.best_metric,
            "best_metric_name": self.best_metric_name,
            "best_checkpoint": self.best_checkpoint,
            "trainable_params": self.trainable_params,
            "total_params": self.total_params,
        }


class SFTTrainerManager:
    """Manages the full training lifecycle using TRL SFTTrainer."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        config: TrainingConfig,
        train_dataset: Dataset,
        eval_dataset: Dataset | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.trainer: SFTTrainer | None = None

    def train(self) -> TrainingReport:
        """Run training and return a report."""
        set_seed(self.config.seed)
        logger.info("Starting training run: %s", self.config.run_name or "unnamed")

        # Resolve output directory
        output_dir = Path(self.config.output_dir)
        if self.config.run_name:
            output_dir = output_dir / self.config.run_name
        output_dir.mkdir(parents=True, exist_ok=True)

        # Build SFT config
        sft_config = SFTConfig(
            output_dir=str(output_dir),
            num_train_epochs=self.config.num_train_epochs,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            per_device_eval_batch_size=self.config.per_device_eval_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            lr_scheduler_type=self.config.lr_scheduler_type,
            warmup_ratio=self.config.warmup_ratio,
            weight_decay=self.config.weight_decay,
            max_grad_norm=self.config.max_grad_norm,
            optim=self.config.optim,
            bf16=self.config.bf16,
            fp16=self.config.fp16,
            gradient_checkpointing=self.config.gradient_checkpointing,
            gradient_checkpointing_kwargs=self.config.gradient_checkpointing_kwargs,
            logging_steps=self.config.logging_steps,
            eval_strategy=self.config.eval_strategy,
            save_strategy=self.config.save_strategy,
            save_total_limit=self.config.save_total_limit,
            load_best_model_at_end=self.config.load_best_model_at_end,
            metric_for_best_model=self.config.metric_for_best_model,
            greater_is_better=self.config.greater_is_better,
            seed=self.config.seed,
            report_to=self.config.report_to or [],
            run_name=self.config.run_name,
            dataloader_num_workers=self.config.dataloader_num_workers,
            dataset_text_field="text",
            max_length=(
                self.model.config.max_seq_length
                if hasattr(self.model.config, "max_seq_length")
                else 2048
            ),
            packing=False,
        )

        callbacks = get_default_callbacks()

        # Build trainer
        self.trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            args=sft_config,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            callbacks=callbacks,
        )  # type: ignore[call-arg]  # trainers accept tokenizer= even though recent stubs omit it

        # Train
        start_time = time.time()
        train_result = self.trainer.train(resume_from_checkpoint=self.config.resume_from_checkpoint)
        training_time = time.time() - start_time

        # Save the final model
        self.trainer.save_model()

        # Gather metrics
        metrics = train_result.metrics if hasattr(train_result, "metrics") else {}
        best_checkpoint = getattr(self.trainer.state, "best_model_checkpoint", None) or ""

        # Count params
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        mixed_precision = "bf16" if self.config.bf16 else ("fp16" if self.config.fp16 else "fp32")

        # Build report
        report = TrainingReport(
            experiment_name=self.config.run_name or "experiment",
            output_dir=str(output_dir),
            run_name=self.config.run_name or "",
            train_samples=len(self.train_dataset),
            val_samples=len(self.eval_dataset) if self.eval_dataset else 0,
            num_epochs=self.config.num_train_epochs,
            train_batch_size=self.config.per_device_train_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            lr_scheduler=self.config.lr_scheduler_type,
            optim=self.config.optim,
            mixed_precision=mixed_precision,
            total_steps=int(metrics.get("train_steps", 0)),
            training_time_seconds=training_time,
            best_metric=metrics.get(self.config.metric_for_best_model, 0.0),
            best_metric_name=self.config.metric_for_best_model,
            best_checkpoint=best_checkpoint,
            trainable_params=trainable_params,
            total_params=total_params,
        )

        logger.info(
            "Training complete in %.2fs (best %s: %.4f)",
            training_time,
            report.best_metric_name,
            report.best_metric,
        )
        return report


def run_training(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    config: TrainingConfig,
    train_dataset: Dataset,
    eval_dataset: Dataset | None = None,
) -> TrainingReport:
    """Convenience function to run training."""
    manager = SFTTrainerManager(model, tokenizer, config, train_dataset, eval_dataset)
    return manager.train()
