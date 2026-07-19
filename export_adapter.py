#!/usr/bin/env python3
"""LoraForge adapter export entry point.

Usage:
    python export_adapter.py ADAPTER_PATH [--output DIR] [--name MODEL_NAME] [--model-id MODEL_ID]

Examples:
    python export_adapter.py outputs/adapters/lora_adapter
    python export_adapter.py outputs/adapters/lora_adapter --name my-merged-model
"""

from __future__ import annotations

import sys

if __name__ == "__main__":
    from src.cli import app

    sys.argv = ["loraforge", "export", *sys.argv[1:]]
    app()