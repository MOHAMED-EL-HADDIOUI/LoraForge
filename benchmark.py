#!/usr/bin/env python3
"""LoraForge benchmarking entry point.

Usage:
    python benchmark.py [--config CONFIG] --adapter ADAPTER_PATH [--experiment NAME]

Examples:
    python benchmark.py --adapter outputs/adapters/lora_adapter
    python benchmark.py --config configs/dataset.yaml --adapter outputs/adapters/lora_adapter
"""

from __future__ import annotations

import sys

if __name__ == "__main__":
    from src.cli import app

    sys.argv = ["loraforge", "benchmark", *sys.argv[1:]]
    app()