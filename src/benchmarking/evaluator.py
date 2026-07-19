"""Benchmark evaluator that runs both base and fine-tuned models on identical prompts."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedModel, PreTrainedTokenizer

from src.config import BenchmarkConfig, GenerationConfig
from src.benchmarking.metrics import BenchmarkMetrics, compute_all_metrics
from src.utils.logging import get_logger
from src.utils.seed import set_seed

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


class BenchmarkRunner:
    """Run both base and fine-tuned models on the same test prompts."""

    def __init__(
        self,
        config: BenchmarkConfig,
        tokenizer: PreTrainedTokenizer,
    ) -> None:
        self.config = config
        self.tokenizer = tokenizer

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

        device = model.device
        total_generation_time = 0.0
        total_tokens = 0

        # Use the model's generation config
        model.generation_config.pad_token_id = self.tokenizer.pad_token_id
        model.generation_config.eos_token_id = self.tokenizer.eos_token_id

        for i, example in enumerate(dataset):
            prompt = example.get(prompt_column, "")
            reference = example.get(reference_column, "")

            if not prompt:
                continue

            # Tokenize prompt
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=self.tokenizer.model_max_length,
            ).to(device)

            # Generate
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start_time = time.time()

            output_ids = model.generate(
                **inputs,
                max_new_tokens=gen_config.max_new_tokens,
                temperature=gen_config.temperature,
                top_p=gen_config.top_p,
                top_k=gen_config.top_k,
                do_sample=gen_config.do_sample,
                repetition_penalty=gen_config.repetition_penalty,
                num_beams=gen_config.num_beams,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

            torch.cuda.synchronize() if torch.cuda.is_available() else None
            elapsed_s = time.time() - start_time

            # Decode (skip input tokens)
            input_len = inputs["input_ids"].shape[1]
            generated_ids = output_ids[0][input_len:]
            output_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            tokens_gen = len(generated_ids)

            total_generation_time += elapsed_s
            total_tokens += tokens_gen

            mem_gb = 0.0
            if torch.cuda.is_available():
                mem_gb = torch.cuda.memory_allocated() / (1024**3)

            gen_result = GenerationResult(
                prompt=prompt,
                reference=reference,
                output=output_text.strip(),
                tokens_generated=tokens_gen,
                generation_time_ms=elapsed_s * 1000,
                tokens_per_second=tokens_gen / max(elapsed_s, 1e-9),
                memory_allocated_gb=mem_gb,
            )
            results.generations.append(gen_result)

            if (i + 1) % max(len(dataset) // 5, 1) == 0:
                logger.info("  Processed %d/%d samples", i + 1, len(dataset))

        # Compute aggregate metrics
        results.avg_latency_ms = (
            sum(r.generation_time_ms for r in results.generations)
            / max(len(results.generations), 1)
        )
        results.avg_tokens_per_second = (
            sum(r.tokens_per_second for r in results.generations)
            / max(len(results.generations), 1)
        )
        results.avg_memory_gb = (
            sum(r.memory_allocated_gb for r in results.generations)
            / max(len(results.generations), 1)
        )
        results.total_generation_time_s = total_generation_time

        # Compute text metrics
        predictions = [r.output for r in results.generations]
        references = [r.reference for r in results.generations]
        results.metrics = compute_all_metrics(
            predictions=predictions,
            references=references,
            compute_bertscore=self.config.compute_bertscore,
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