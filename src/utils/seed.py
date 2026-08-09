"""Deterministic seeding utilities."""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> int:
    """Seed every RNG used by the framework for reproducible runs.

    Returns the seed that was actually applied (useful for logging).
    """
    seed = int(seed)
    random.seed(seed)
    # Legacy global numpy RNG is intentionally seeded too, since torch/datasets
    # components may draw from np.random directly during data loading.
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    try:
        from transformers import set_seed as hf_set_seed

        hf_set_seed(seed)
    except Exception:  # pragma: no cover - transformers always present in prod
        pass
    return seed


def get_device(device: str | None = None) -> str:
    """Resolve a device string, defaulting to CUDA when available."""
    if device and device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
