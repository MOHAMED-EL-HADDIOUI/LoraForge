"""Benchmark evaluator that runs both base and fine-tuned models on identical prompts."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from src.benchmarking.metrics import BenchmarkMetrics, compute_all_metrics
from src.utils.logging import get_logger
from src.utils.seed import set_seed

if TYPE_CHECKING:
    from datasets import Dataset  # type: ignore[attr-defined]
    from src.config import BenchmarkConfig
    from transformers import PreTrainedModel, PreTrainedTokenizer

logger = get_logger(__name__)


@dataclass
class GenerationResult:
    """Result of generating from a single model on one prompt."""

    prompt: str = ""
    reference: str = ""
    output: str = ""
    tokens_generated: int = 0
    generation_time_ms: float = 0.0
    tokens_per_second: float = 0.0
    memory_allocated_gb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "reference": self.reference,
            "output": self.output,
            "tokens_generated": self.tokens_generated,
            "generation_time_ms": round(self.generation_time_ms, 2),
            "tokens_per_second": round(self.tokens_per_second, 2),
            "memory_allocated_gb": round(self.memory_allocated_gb, 4),
        }


@dataclass
class ModelBenchmarkResults:
    """Aggregated results from benchmarking one model."""

    model_name: str = ""
    generations: list[GenerationResult] = field(default_factory=list)
    metrics: BenchmarkMetrics = field(default_factory=BenchmarkMetrics)
    avg_latency_ms: float = 0.0
    avg_tokens_per_second: float = 0.0
    avg_memory_gb: float = 0.0
    total_generation_time_s: float = 0.0
    failed_samples: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "generations": [g.to_dict() for g in self.generations],
            "metrics": self.metrics.to_dict(),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "avg_tokens_per_second": round(self.avg_tokens_per_second, 2),
            "avg_memory_gb": round(self.avg_memory_gb, 4),
            "total_generation_time_s": round(self.total_generation_time_s, 2),
            "failed_samples": self.failed_samples,
        }


class BenchmarkRunner:
    """Run both base and fine-tuned models on the same test prompts."""

    def __init__(
        self,
        config: BenchmarkConfig,
        tokenizer: PreTrainedTokenizer,
    ) -> None:
        self.config = config
        self.tokenizer = tokenizer

    @staticmethod
    def _sync_device() -> None:
        """Synchronize CUDA when available (no-op on CPU)."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def run(
        self,
        model: PreTrainedModel,
        dataset: Dataset,
        model_name: str = "model",
        prompt_column: str = "text",
        reference_column: str = "output",
    ) -> ModelBenchmarkResults:
        """Run generation on a dataset and compute metrics."""
        logger.info(
            "Benchmarking %s on %d samples...",
            model_name,
            len(dataset),
        )

        gen_config = self.config.generation
        results = ModelBenchmarkResults(model_name=model_name)
        set_seed(gen_config.seed)

        device = model.device
        total_generation_time = 0.0
        total_tokens = 0

        gen_kwargs = {
            "max_new_tokens": gen_config.max_new_tokens,
            "temperature": gen_config.temperature,
            "top_p": gen_config.top_p,
            "top_k": gen_config.top_k,
            "do_sample": gen_config.do_sample,
            "repetition_penalty": gen_config.repetition_penalty,
            "num_beams": gen_config.num_beams,
            "seed": gen_config.seed,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }

        # Use the model's generation config
        model.generation_config.pad_token_id = self.tokenizer.pad_token_id
        model.generation_config.eos_token_id = self.tokenizer.eos_token_id

        # Warm-up pass: force lazy CUDA/CPU initialisation so it never
        # inflates the measured latency or memory of the first sample.
        if len(dataset) > 0:
            try:
                warm_prompt = dataset[0].get(prompt_column, "")
                if warm_prompt:
                    warm_inputs = self.tokenizer(
                        warm_prompt,
                        return_tensors="pt",
                        truncation=True,
                        max_length=self.tokenizer.model_max_length,
                    ).to(device)
                    model.generate(**warm_inputs, **gen_kwargs)  # type: ignore[operator]
                    self._sync_device()
            except Exception as warmup_err:
                logger.warning("Warm-up generation failed (continuing): %s", warmup_err)

        for i, example in enumerate(dataset):
            prompt = example.get(prompt_column, "")
            reference = example.get(reference_column, "")

            if not prompt:
                continue

            try:
                # Tokenize prompt
                inputs = self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.tokenizer.model_max_length,
                ).to(device)

                self._sync_device()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                start_time = time.time()

                output_ids = model.generate(**inputs, **gen_kwargs)  # type: ignore[operator]

                self._sync_device()
                elapsed_s = time.time() - start_time

                # Decode (skip input tokens)
                input_len = inputs["input_ids"].shape[1]
                generated_ids = output_ids[0][input_len:]
                output_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                if not isinstance(output_text, str):
                    output_text = "".join(output_text)
                tokens_gen = len(generated_ids)

                total_generation_time += elapsed_s
                total_tokens += tokens_gen

                mem_gb = 0.0
                if torch.cuda.is_available():
                    mem_gb = torch.cuda.max_memory_allocated() / (1024**3)

                results.generations.append(
                    GenerationResult(
                        prompt=prompt,
                        reference=reference,
                        output=output_text.strip(),
                        tokens_generated=tokens_gen,
                        generation_time_ms=elapsed_s * 1000,
                        tokens_per_second=tokens_gen / max(elapsed_s, 1e-9),
                        memory_allocated_gb=mem_gb,
                    )
                )
            except Exception as sample_err:
                logger.warning(
                    "Skipping sample %d (%s...): %s",
                    i,
                    prompt[:60],
                    sample_err,
                )
                results.failed_samples += 1
                continue

            if (i + 1) % max(len(dataset) // 5, 1) == 0:
                logger.info("  Processed %d/%d samples", i + 1, len(dataset))

        # Compute aggregate metrics
        results.avg_latency_ms = sum(r.generation_time_ms for r in results.generations) / max(
            len(results.generations), 1
        )
        results.avg_tokens_per_second = sum(r.tokens_per_second for r in results.generations) / max(
            len(results.generations), 1
        )
        results.avg_memory_gb = sum(r.memory_allocated_gb for r in results.generations) / max(
            len(results.generations), 1
        )
        results.total_generation_time_s = total_generation_time

        # Compute text metrics
        predictions = [r.output for r in results.generations]
        references = [r.reference for r in results.generations]
        results.metrics = compute_all_metrics(
            predictions=predictions,
            references=references,
            compute_bertscore_flag=self.config.compute_bertscore,
            compute_perplexity_flag=self.config.compute_perplexity,
            compute_token_accuracy_flag=self.config.compute_token_accuracy,
        )

        # Populate performance metrics
        results.metrics.avg_latency_ms = results.avg_latency_ms
        results.metrics.avg_tokens_per_second = results.avg_tokens_per_second
        results.metrics.avg_memory_gb = results.avg_memory_gb
        results.metrics.total_generation_time_s = total_generation_time
        results.metrics.total_tokens_generated = total_tokens

        # Estimate inference cost: $0.0002 per 1K tokens (approximate GPU cost)
        results.metrics.estimated_cost_usd = (total_tokens / 1000.0) * 0.0002

        logger.info(
            "Benchmark complete for %s: %.2f ms avg latency, %.2f tok/s",
            model_name,
            results.avg_latency_ms,
            results.avg_tokens_per_second,
        )
        return results


def run_benchmark(
    model: PreTrainedModel,
    dataset: Dataset,
    config: BenchmarkConfig,
    tokenizer: PreTrainedTokenizer,
    model_name: str = "model",
) -> ModelBenchmarkResults:
    """Convenience function to run a benchmark."""
    runner = BenchmarkRunner(config, tokenizer)
    return runner.run(model, dataset, model_name=model_name)
