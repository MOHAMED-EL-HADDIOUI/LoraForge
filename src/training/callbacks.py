"""Training callbacks for monitoring and logging."""

from __future__ import annotations

import time
from typing import Any

import torch
from src.utils.logging import get_logger
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

logger = get_logger(__name__)


class MemoryCallback(TrainerCallback):
    """Log GPU memory usage at the end of each logging step."""

    def __init__(self) -> None:
        self.start_time: float | None = None

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self.start_time = time.time()
        logger.info("Training started")

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Log memory usage and throughput."""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / (1024**3)  # GB
            reserved = torch.cuda.memory_reserved() / (1024**3)
            logger.debug(
                "Step %d | GPU mem: %.2f GB allocated, %.2f GB reserved",
                state.global_step,
                allocated,
                reserved,
            )


class SpeedCallback(TrainerCallback):
    """Log training speed (samples/sec)."""

    def __init__(self) -> None:
        self.start_time: float | None = None
        self.start_step: int = 0

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self.start_time = time.time()
        self.start_step = state.global_step

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if state.global_step % max(args.logging_steps, 1) == 0 and self.start_time:
            elapsed = time.time() - self.start_time
            steps = state.global_step - self.start_step
            if elapsed > 0 and steps > 0:
                sps = steps / elapsed
                logger.info("Speed: %.2f steps/sec", sps)


def get_default_callbacks() -> list[TrainerCallback]:
    """Return the default set of training callbacks."""
    return [MemoryCallback(), SpeedCallback()]
