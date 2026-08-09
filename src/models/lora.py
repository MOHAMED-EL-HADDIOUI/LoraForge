"""LoRA adapter configuration and application."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from peft import LoraConfig, PeftModel
from peft import get_peft_model as peft_get_peft_model
from src.utils.logging import get_logger

if TYPE_CHECKING:
    from src.config import LoRAConfig
    from transformers import PreTrainedModel

logger = get_logger(__name__)


def get_lora_config(config: LoRAConfig) -> LoraConfig:
    """Convert a LoRAConfig Pydantic model to a PEFT LoraConfig."""
    return LoraConfig(
        r=config.r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.target_modules,
        bias=config.bias,
        task_type=config.task_type,
        init_lora_weights=config.init_lora_weights,
        modules_to_save=config.modules_to_save or None,
    )


def get_peft_model(model: PreTrainedModel, peft_config: LoraConfig) -> PeftModel:
    """Apply LoRA configuration to a base model."""
    logger.info(
        "Applying LoRA (r=%d, alpha=%d, dropout=%.2f, targets=%s)",
        peft_config.r,
        peft_config.lora_alpha,
        peft_config.lora_dropout,
        peft_config.target_modules,
    )
    peft_model = peft_get_peft_model(model, peft_config)
    return peft_model  # type: ignore[return-value]  # PeftMixedModel not produced for causal-LM configs


def count_trainable_params(model: PreTrainedModel) -> dict[str, Any]:
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total,
        "trainable_params": trainable,
        "frozen_params": total - trainable,
        "trainable_percentage": round((trainable / max(total, 1)) * 100, 4),
    }


def print_trainable_params(model: PreTrainedModel) -> None:
    """Log trainable parameter summary."""
    info = count_trainable_params(model)
    logger.info(
        "Trainable: %d / %d (%.4f%%)",
        info["trainable_params"],
        info["total_params"],
        info["trainable_percentage"],
    )
