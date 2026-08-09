"""LoRA adapter export functionality."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from src.utils.io import ensure_dir
from src.utils.logging import get_logger

if TYPE_CHECKING:
    from pathlib import Path

    from peft import PeftModel
    from transformers import PreTrainedModel

logger = get_logger(__name__)


class AdapterExporter:
    """Export LoRA adapters in safetensors format."""

    def __init__(self, output_dir: str | Path = "outputs/adapters") -> None:
        self.output_dir = ensure_dir(output_dir)

    def export(
        self,
        model: PeftModel,
        adapter_name: str = "lora_adapter",
        save_tokenizer: bool = True,
        **kwargs: Any,
    ) -> str:
        """Export the LoRA adapter to disk.

        Args:
            model: The PEFT model containing the adapter.
            adapter_name: Name for the adapter directory.
            save_tokenizer: Whether to save tokenizer with adapter.

        Returns:
            Path to the saved adapter directory.
        """
        adapter_path = ensure_dir(self.output_dir / adapter_name)
        logger.info("Exporting adapter to: %s", adapter_path)

        # Save the adapter weights and config
        model.save_pretrained(
            str(adapter_path),
            safe_serialization=True,
            **kwargs,
        )

        if save_tokenizer and hasattr(model, "tokenizer") and model.tokenizer is not None:
            model.tokenizer.save_pretrained(str(adapter_path))

        logger.info("Adapter exported successfully to %s", adapter_path)
        return str(adapter_path)

    @staticmethod
    def get_adapter_info(model: PeftModel) -> dict[str, Any]:
        """Get metadata about the adapter."""
        adapter_config: Any = cast("Any", model.peft_config.get("default", {}))
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        return {
            "r": getattr(adapter_config, "r", None),
            "lora_alpha": getattr(adapter_config, "lora_alpha", None),
            "lora_dropout": getattr(adapter_config, "lora_dropout", None),
            "target_modules": getattr(adapter_config, "target_modules", None),
            "trainable_params": trainable_params,
            "adapter_size_mb": round(trainable_params * 4 / (1024 * 1024), 2),  # FP32 estimate
        }


def export_adapter(
    model: PeftModel,
    output_dir: str | Path = "outputs/adapters",
    adapter_name: str = "lora_adapter",
) -> str:
    """Convenience function to export an adapter."""
    exporter = AdapterExporter(output_dir=output_dir)
    return exporter.export(model, adapter_name=adapter_name)


def push_to_hub(
    model: PreTrainedModel,
    repo_id: str,
    token: str | None = None,
) -> None:
    """Push a model to the HuggingFace Hub (optional)."""
    try:
        model.push_to_hub(repo_id, use_auth_token=token)  # type: ignore[arg-type]
        logger.info("Model pushed to Hub: %s", repo_id)
    except Exception as e:
        logger.warning("Failed to push to Hub: %s", e)
