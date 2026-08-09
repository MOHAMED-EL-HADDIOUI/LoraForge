"""Base model loading with optional 4-bit QLoRA quantization."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from src.models.lora import get_lora_config, get_peft_model
from src.utils.logging import get_logger
from src.utils.seed import set_seed
from transformers import (
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    PreTrainedModel,
)

if TYPE_CHECKING:
    from src.config import LoRAConfig, ModelConfig

logger = get_logger(__name__)


class BaseModelLoader:
    """Load and optionally quantize a HuggingFace causal LM."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    def load(self, device_map: str = "auto") -> PreTrainedModel:
        """Load the base model with optional 4-bit quantization."""
        logger.info("Loading base model: %s", self.config.name_or_path)

        kwargs: dict[str, Any] = {
            "trust_remote_code": self.config.trust_remote_code,
            "device_map": device_map,
            "revision": self.config.revision,
        }

        # Set torch dtype
        if self.config.torch_dtype == "auto":
            kwargs["torch_dtype"] = "auto"
        elif self.config.torch_dtype == "bfloat16":
            kwargs["torch_dtype"] = torch.bfloat16
        elif self.config.torch_dtype == "float16":
            kwargs["torch_dtype"] = torch.float16
        else:
            kwargs["torch_dtype"] = torch.float32

        # Configure quantization if enabled
        quant = self.config.quantization
        if quant.enabled and quant.load_in_4bit:
            compute_dtype = self._resolve_compute_dtype(quant.bnb_4bit_compute_dtype)
            storage_dtype = self._resolve_storage_dtype(quant.bnb_4bit_quant_storage)
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=quant.bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=quant.bnb_4bit_use_double_quant,
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_quant_storage=storage_dtype,
            )

        model = AutoModelForCausalLM.from_pretrained(
            self.config.name_or_path,
            **kwargs,
        )

        # Enable gradient checkpointing when configured
        if self.config.quantization.enabled:
            model.config.use_cache = False

        model.config.max_seq_length = self.config.max_seq_length

        logger.info("Base model loaded successfully (%d params)", model.num_parameters())
        return model

    @staticmethod
    def _resolve_compute_dtype(dtype_str: str) -> torch.dtype:
        mapping = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
            "float64": torch.float64,
        }
        return mapping.get(dtype_str, torch.bfloat16)

    @staticmethod
    def _resolve_storage_dtype(dtype_str: str) -> torch.dtype:
        mapping = {
            "uint8": torch.uint8,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        return mapping.get(dtype_str, torch.uint8)


def load_base_model(
    config: ModelConfig,
    device_map: str = "auto",
) -> PreTrainedModel:
    """Convenience function to load a base model."""
    loader = BaseModelLoader(config)
    return loader.load(device_map=device_map)


def load_base_and_peft(
    model_config: ModelConfig,
    lora_config: LoRAConfig,
    device_map: str = "auto",
) -> tuple[PreTrainedModel, Any]:
    """Load base model and apply LoRA PEFT adapter.

    Returns (peft_model, peft_config).
    """
    set_seed(42)

    model = load_base_model(model_config, device_map=device_map)
    peft_config = get_lora_config(lora_config)
    peft_model = get_peft_model(model, peft_config)

    return peft_model, peft_config  # type: ignore[return-value]
