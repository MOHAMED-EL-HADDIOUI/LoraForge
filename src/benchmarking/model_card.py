"""Model Card generation for LoRA adapters.

Automatically generates MODEL_CARD.md including dataset info, base model,
LoRA config, benchmark results, limitations, and intended use.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any

from src.utils.io import ensure_dir
from src.utils.logging import get_logger

if TYPE_CHECKING:
    from pathlib import Path

    from src.benchmarking.compare import ComparisonTable

logger = get_logger(__name__)


class ModelCardGenerator:
    """Generate a HuggingFace-style MODEL_CARD.md for a fine-tuned adapter."""

    def __init__(self, output_dir: str | Path = "outputs") -> None:
        self.output_dir = ensure_dir(output_dir)

    def generate(
        self,
        experiment_name: str,
        base_model_id: str,
        lora_config: dict[str, Any],
        comparison: ComparisonTable,
        config: dict[str, Any] | None = None,
        cleaning_report: dict[str, Any] | None = None,
        split_report: dict[str, Any] | None = None,
        training_report: dict[str, Any] | None = None,
    ) -> str:
        """Generate MODEL_CARD.md and return its path."""
        exp_dir = ensure_dir(self.output_dir / experiment_name)
        card_path = exp_dir / "MODEL_CARD.md"

        markdown = self._build_card(
            experiment_name=experiment_name,
            base_model_id=base_model_id,
            lora_config=lora_config,
            comparison=comparison,
            config=config,
            cleaning_report=cleaning_report,
            split_report=split_report,
            training_report=training_report,
        )

        card_path.write_text(markdown, encoding="utf-8")
        logger.info("Model card generated: %s", card_path)
        return str(card_path)

    def _build_card(
        self,
        experiment_name: str,
        base_model_id: str,
        lora_config: dict[str, Any],
        comparison: ComparisonTable,
        config: dict[str, Any] | None = None,
        cleaning_report: dict[str, Any] | None = None,
        split_report: dict[str, Any] | None = None,
        training_report: dict[str, Any] | None = None,
    ) -> str:
        lines = [
            f"# {experiment_name}",
            "",
            f"> LoRA adapter fine-tuned on **{base_model_id}** using LoraForge.",
            "",
            "---",
            "",
            "## Base Model",
            "",
            f"- **Model**: [{base_model_id}](https://huggingface.co/{base_model_id})",
            "- **Architecture**: Causal Language Model",
            "- **License**: See base model card",
            "",
            "## LoRA Configuration",
            "",
            f"- **Rank (r)**: {lora_config.get('r', 'N/A')}",
            f"- **Alpha**: {lora_config.get('lora_alpha', 'N/A')}",
            f"- **Dropout**: {lora_config.get('lora_dropout', 'N/A')}",
            f"- **Target Modules**: {', '.join(lora_config.get('target_modules', []))}",
            f"- **Bias**: {lora_config.get('bias', 'none')}",
            "",
        ]

        if training_report:
            lines.extend(
                [
                    "## Training Details",
                    "",
                    f"- **Epochs**: {training_report.get('num_epochs', 'N/A')}",
                    f"- **Learning Rate**: {training_report.get('learning_rate', 'N/A')}",
                    f"- **Batch Size**: {training_report.get('train_batch_size', 'N/A')}",
                    f"- **Gradient Accumulation**: {training_report.get('gradient_accumulation_steps', 'N/A')}",
                    f"- **Optimizer**: {training_report.get('optim', 'N/A')}",
                    f"- **Mixed Precision**: {training_report.get('mixed_precision', 'N/A')}",
                    f"- **Training Time**: {training_report.get('training_time_seconds', 'N/A')}s",
                    f"- **Trainable Parameters**: {training_report.get('trainable_params', 'N/A'):,}",
                    f"- **Total Parameters**: {training_report.get('total_params', 'N/A'):,}",
                    "",
                ]
            )

        if cleaning_report:
            lines.extend(
                [
                    "## Dataset",
                    "",
                    f"- **Initial Samples**: {cleaning_report.get('initial_samples', 'N/A')}",
                    f"- **After Cleaning**: {cleaning_report.get('final_samples', 'N/A')}",
                    f"- **Removed**: {cleaning_report.get('removed_rows', 'N/A')} "
                    f"({cleaning_report.get('percentage_removed', 'N/A')}%)",
                    "",
                ]
            )

        if split_report:
            lines.extend(
                [
                    f"- **Train**: {split_report.get('train_samples', 'N/A')} samples",
                    f"- **Validation**: {split_report.get('val_samples', 'N/A')} samples",
                    f"- **Test**: {split_report.get('test_samples', 'N/A')} samples",
                    "",
                ]
            )

        lines.extend(
            [
                "## Benchmark Results",
                "",
                comparison.to_markdown(),
                "",
                "### Verdict",
                "",
                comparison.verdict,
                "",
                "---",
                "",
                "## Intended Use",
                "",
                "This adapter is intended for research and educational purposes. "
                "It was fine-tuned on a specific dataset and may not generalize to "
                "domains outside its training distribution.",
                "",
                "## Limitations",
                "",
                "- Performance is dependent on the fine-tuning dataset quality and coverage",
                "- May exhibit biases present in the training data",
                "- Not suitable for production use without additional safety testing",
                "- Benchmark results are dataset-specific and may not transfer to other tasks",
                "",
                "## How to Use",
                "",
                "```python",
                "from peft import PeftModel",
                "from transformers import AutoModelForCausalLM, AutoTokenizer",
                "",
                "# Load base model",
                f'model = AutoModelForCausalLM.from_pretrained("{base_model_id}")',
                f'tokenizer = AutoTokenizer.from_pretrained("{base_model_id}")',
                "",
                "# Load LoRA adapter",
                'model = PeftModel.from_pretrained(model, "path/to/adapter")',
                "",
                "# Generate",
                'inputs = tokenizer("Your prompt", return_tensors="pt")',
                "outputs = model.generate(**inputs, max_new_tokens=256)",
                "print(tokenizer.decode(outputs[0], skip_special_tokens=True))",
                "```",
                "",
                "---",
                "",
                f"*Generated by LoraForge on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*",
                "",
            ]
        )

        return "\n".join(lines)


def generate_model_card(
    experiment_name: str,
    base_model_id: str,
    lora_config: dict[str, Any],
    comparison: ComparisonTable,
    output_dir: str | Path = "outputs",
    **kwargs: Any,
) -> str:
    """Convenience function to generate a model card."""
    generator = ModelCardGenerator(output_dir=output_dir)
    return generator.generate(
        experiment_name=experiment_name,
        base_model_id=base_model_id,
        lora_config=lora_config,
        comparison=comparison,
        **kwargs,
    )
