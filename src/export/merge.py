"""Model merging: combine base model with LoRA adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from peft import PeftModel
from transformers import PreTrainedModel

from src.config import ModelConfig
from src.models.base_model import load_base_model
from src.models.tokenizer import load_tokenizer
from src.utils.io import ensure_dir
from src.utils.logging import get_logger

logger = get_logger(__name__)


class ModelMerger:
    """Merge a LoRA adapter into the base model and save."""

    def __init__(self, output_dir: str | Path = "outputs/merged") -> None:
        self.output_dir = ensure_dir(output_dir)

    def merge(
        self,
        base_model: PreTrainedModel,
        adapter_path: str | Path,
        model_name: str = "merged_model",
        dtype: torch.dtype = torch.float16,
    ) -> str:
        """Merge LoRA adapter into base model and save.

        Args:
            base_model: The base model (must match the adapter).
            adapter_path: Path to the saved LoRA adapter.
            model_name: Name for the merged model directory.
            dtype: Torch dtype for the merged weights.

        Returns:
            Path to the saved merged model.
        """
        logger.info("Loading adapter from: %s", adapter_path)
        peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))

        logger.info("Merging LoRA weights into base model...")
        merged_model = peft_model.merge_and_unload()

        merged_model = merged_model.to(dtype=dtype)

        output_path = ensure_dir(self.output_dir / model_name)
        logger.info("Saving merged model to: %s", output_path)

        merged_model.save_pretrained(
            str(output_path),
            safe_serialization=True,
        )

        logger.info("Merged model saved successfully to %s", output_path)
        return str(output_path)


def merge_and_save(
    model_config: ModelConfig,
    adapter_path: str | Path,
    output_dir: str | Path = "outputs/merged",
    model_name: str = "merged_model",
) -> str:
    """Convenience function to merge and save."""
    logger.info("Loading base model for merging...")
    base_model = load_base_model(model_config, device_map="cpu")

    merger = ModelMerger(output_dir=output_dir)
    return merger.merge(base_model, adapter_path, model_name=model_name)