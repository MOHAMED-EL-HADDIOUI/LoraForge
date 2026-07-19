#!/usr/bin/env python3
"""LoraForge training entry point.

Usage:
    python train.py [--config CONFIG] [--name EXPERIMENT_NAME]

Examples:
    python train.py
    python train.py --config configs/dataset.yaml --name my-experiment
"""

from __future__ import annotations

import sys

if __name__ == "__main__":
    from src.cli import app

    sys.argv = ["loraforge", "train", *sys.argv[1:]]
    app()