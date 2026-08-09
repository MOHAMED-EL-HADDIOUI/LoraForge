"""Checkpoint management utilities."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, cast

from src.utils.logging import get_logger

logger = get_logger(__name__)

CHECKPOINT_PATTERN = re.compile(r"checkpoint-(\d+)")


def find_best_checkpoint(output_dir: str | Path) -> str | None:
    """Find the best checkpoint directory in the output directory.

    Looks for the checkpoint with the lowest step number (first checkpoint)
    or the one marked as 'best' by the trainer.
    """
    output_dir = Path(output_dir)
    if not output_dir.exists():
        logger.warning("Output directory does not exist: %s", output_dir)
        return None

    # Check for best model
    best_model_dir = output_dir / "best"
    if best_model_dir.exists():
        return str(best_model_dir)

    # Find all checkpoint directories
    checkpoints = []
    for d in output_dir.iterdir():
        if d.is_dir():
            match = CHECKPOINT_PATTERN.match(d.name)
            if match:
                checkpoints.append((int(match.group(1)), d))

    if not checkpoints:
        # Maybe the model was saved directly in output_dir
        if (output_dir / "adapter_config.json").exists():
            return str(output_dir)
        return None

    # Sort by step number and return the last (most recent)
    checkpoints.sort(key=lambda x: x[0])
    best_path = str(checkpoints[-1][1])
    logger.info("Found best checkpoint: %s", best_path)
    return best_path


def load_training_state(output_dir: str | Path) -> dict[str, Any] | None:
    """Load training state from a checkpoint directory."""
    from src.utils.io import load_json

    output_dir = Path(output_dir)
    state_path = output_dir / "trainer_state.json"
    if state_path.exists():
        return cast("dict[str, Any] | None", load_json(state_path))
    return None


def list_checkpoints(output_dir: str | Path) -> list[str]:
    """List all checkpoint directories in the output directory."""
    output_dir = Path(output_dir)
    if not output_dir.exists():
        return []

    checkpoints = []
    for d in output_dir.iterdir():
        if d.is_dir() and CHECKPOINT_PATTERN.match(d.name):
            checkpoints.append(str(d))
    return sorted(checkpoints)
