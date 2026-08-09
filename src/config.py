"""Pydantic configuration models for LoraForge.

All configuration is expressed as strongly-typed Pydantic models so that the
framework can validate every value before a single GPU-cycle is spent.  The
models are composed so that a single ``ExperimentConfig`` describes an entire
run end-to-end.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class DatasetFormat(StrEnum):
    """Supported dataset shapes that drive the prompt formatter."""

    INSTRUCTION = "instruction"
    CHAT = "chat"
    COMPLETION = "completion"
    CONVERSATION = "conversation"


class QuantizationConfig(BaseModel):
    """4-bit QLoRA quantization settings."""

    enabled: bool = Field(True, description="Enable 4-bit quantization (QLoRA).")
    load_in_4bit: bool = Field(True, description="Load the base model in 4-bit.")
    bnb_4bit_quant_type: str = Field("nf4", description="Quantization type (nf4 or fp4).")
    bnb_4bit_use_double_quant: bool = Field(
        True, description="Apply nested quantization for extra memory savings."
    )
    bnb_4bit_compute_dtype: str = Field("bfloat16", description="Compute dtype for 4-bit matmuls.")
    bnb_4bit_quant_storage: str = Field("uint8", description="Storage dtype for weights.")


class ModelConfig(BaseModel):
    """Base model configuration."""

    name_or_path: str = Field(
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        description="HuggingFace model id or local path.",
    )
    trust_remote_code: bool = Field(False, description="Allow remote model code.")
    max_seq_length: int = Field(2048, description="Maximum sequence length.")
    torch_dtype: str = Field("auto", description="Torch dtype for the base model.")
    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)  # type: ignore[arg-type]
    revision: str = Field("main", description="Model revision/branch to load.")

    @property
    def model_id(self) -> str:
        return self.name_or_path


class LoRAConfig(BaseModel):
    """PEFT LoRA adapter configuration."""

    r: int = Field(8, description="LoRA rank (dimension).")
    lora_alpha: int = Field(16, description="LoRA alpha scaling factor.")
    lora_dropout: float = Field(0.05, description="LoRA dropout probability.")
    target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "v_proj"],
        description="Module names to apply LoRA to.",
    )
    bias: Literal["none", "all", "lora_only"] = Field(
        "none", description="Bias training mode (none, all, lora_only)."
    )
    task_type: str = Field("CAUSAL_LM", description="PEFT task type.")
    init_lora_weights: bool = Field(True, description="Initialize LoRA weights randomly.")
    modules_to_save: list[str] = Field(
        default_factory=list, description="Non-LoRA modules to keep trainable."
    )

    @model_validator(mode="after")
    def _validate(self) -> LoRAConfig:
        if self.r <= 0:
            raise ValueError("LoRA rank (r) must be positive.")
        if self.lora_alpha <= 0:
            raise ValueError("lora_alpha must be positive.")
        if not 0.0 <= self.lora_dropout < 1.0:
            raise ValueError("lora_dropout must be in [0, 1).")
        if self.bias not in {"none", "all", "lora_only"}:
            raise ValueError("bias must be one of none/all/lora_only.")
        return self

    @property
    def scaling(self) -> float:
        return self.lora_alpha / self.r


class TrainingConfig(BaseModel):
    """SFT training configuration."""

    output_dir: str = Field("outputs", description="Root output directory.")
    num_train_epochs: float = Field(3.0, description="Number of training epochs.")
    per_device_train_batch_size: int = Field(4, description="Train micro-batch size.")
    per_device_eval_batch_size: int = Field(4, description="Eval micro-batch size.")
    gradient_accumulation_steps: int = Field(4, description="Gradient accumulation.")
    learning_rate: float = Field(2e-4, description="Peak learning rate.")
    lr_scheduler_type: str = Field("cosine", description="LR scheduler.")
    warmup_ratio: float = Field(0.03, description="Warmup ratio.")
    weight_decay: float = Field(0.0, description="Weight decay.")
    max_grad_norm: float = Field(0.3, description="Gradient clipping norm.")
    optim: str = Field("paged_adamw_8bit", description="Optimizer.")
    bf16: bool = Field(True, description="Use bfloat16 mixed precision.")
    fp16: bool = Field(False, description="Use fp16 mixed precision.")
    gradient_checkpointing: bool = Field(True, description="Enable grad checkpointing.")
    gradient_checkpointing_kwargs: dict[str, Any] = Field(
        default_factory=lambda: {"use_reentrant": False}
    )
    logging_steps: int = Field(10, description="Logging frequency (steps).")
    eval_strategy: str = Field("epoch", description="Eval strategy (no/step/epoch).")
    save_strategy: str = Field("epoch", description="Checkpoint save strategy.")
    save_total_limit: int = Field(2, description="Max checkpoints to keep.")
    load_best_model_at_end: bool = Field(True, description="Load best checkpoint at end.")
    metric_for_best_model: str = Field("eval_loss", description="Best-model metric.")
    greater_is_better: bool = Field(False, description="Best-model direction.")
    seed: int = Field(42, description="Random seed for reproducibility.")
    report_to: list[str] = Field(
        default_factory=lambda: ["wandb"], description="Logging integrations."
    )
    run_name: str | None = Field(None, description="Optional W&B run name.")
    early_stopping_patience: int = Field(3, description="Early stopping patience.")
    early_stopping_threshold: float = Field(0.0, description="Early stopping threshold.")
    dataloader_num_workers: int = Field(0, description="DataLoader workers.")
    resume_from_checkpoint: str | None = Field(None, description="Resume checkpoint path.")


class DatasetConfig(BaseModel):
    """Dataset pipeline configuration."""

    source: str = Field(
        "datasets/raw/dataset.jsonl",
        description="Path or HF dataset id for the raw dataset.",
    )
    format: DatasetFormat = Field(DatasetFormat.INSTRUCTION, description="Dataset format.")
    text_column: str = Field("text", description="Raw text column (for completion data).")
    instruction_column: str = Field("instruction", description="Instruction column.")
    input_column: str = Field("input", description="Optional input column.")
    output_column: str = Field("output", description="Target/output column.")
    messages_column: str = Field("messages", description="Chat messages column.")
    hf_subset: str | None = Field(None, description="HF dataset subset/config name.")
    hf_split: str = Field("train", description="HF dataset split to load.")
    min_length: int = Field(8, description="Minimum sample token/char length.")
    max_length: int = Field(4096, description="Maximum sample length (chars).")
    train_ratio: float = Field(0.8, description="Train split ratio.")
    val_ratio: float = Field(0.1, description="Validation split ratio.")
    test_ratio: float = Field(0.1, description="Test split ratio.")
    clean: bool = Field(True, description="Run the cleaning pipeline.")
    deduplicate: str = Field("exact", description="Dedup strategy: none/exact/minhash/embedding.")
    minhash_num_perm: int = Field(128, description="MinHash permutations.")
    minhash_threshold: float = Field(0.9, description="MinHash similarity threshold.")
    embedding_threshold: float = Field(0.95, description="Embedding sim threshold.")
    cache_dir: str = Field("datasets/processed", description="Processed dataset dir.")


class GenerationConfig(BaseModel):
    """Identical generation settings shared by both models during benchmarking."""

    max_new_tokens: int = Field(256, description="Max tokens to generate.")
    temperature: float = Field(0.7, description="Sampling temperature.")
    top_p: float = Field(0.9, description="Nucleus sampling probability.")
    top_k: int = Field(50, description="Top-k sampling.")
    do_sample: bool = Field(True, description="Whether to sample.")
    repetition_penalty: float = Field(1.0, description="Repetition penalty.")
    num_beams: int = Field(1, description="Beams for greedy/beam search.")
    seed: int = Field(42, description="Generation seed for determinism.")


class BenchmarkConfig(BaseModel):
    """Benchmark / evaluation configuration."""

    test_split: str = Field("test", description="Split used for benchmarking.")
    generation: GenerationConfig = Field(default_factory=GenerationConfig)  # type: ignore[arg-type]
    compute_bertscore: bool = Field(True, description="Compute BERTScore.")
    compute_perplexity: bool = Field(True, description="Compute perplexity.")
    compute_token_accuracy: bool = Field(False, description="Compute token-level accuracy.")
    batch_size: int = Field(8, description="Generation batch size.")
    judge: JudgeConfig | None = Field(None, description="LLM-as-a-judge config.")
    results_dir: str = Field("reports", description="Benchmark results directory.")


class JudgeConfig(BaseModel):
    """LLM-as-a-judge configuration."""

    model_name_or_path: str = Field(
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        description="Judge model id or path.",
    )
    criteria: list[str] = Field(
        default_factory=lambda: ["correctness", "helpfulness", "faithfulness", "completeness"],
        description="Scoring criteria.",
    )
    max_new_tokens: int = Field(64, description="Max tokens for judge reasoning.")
    device: str = Field("auto", description="Judge device.")


class SweepConfig(BaseModel):
    """Hyperparameter sweep configuration."""

    enabled: bool = Field(False, description="Enable sweep mode.")
    param_grid: dict[str, list[Any]] = Field(
        default_factory=lambda: {
            "lora.r": [8, 16, 32],
            "lora.lora_alpha": [16, 32, 64],
        },
        description="Flat dotted key -> list of values grid.",
    )
    max_parallel: int = Field(1, description="Parallel sweep jobs (sequential by default).")
    metric: str = Field("eval_loss", description="Metric used to rank adapters.")


class ExperimentConfig(BaseModel):
    """Top-level configuration composing every pipeline stage."""

    experiment_name: str = Field("loraforge-experiment", description="Unique experiment name.")
    model: ModelConfig = Field(default_factory=ModelConfig)  # type: ignore[arg-type]
    lora: LoRAConfig = Field(default_factory=LoRAConfig)  # type: ignore[arg-type]
    training: TrainingConfig = Field(default_factory=TrainingConfig)  # type: ignore[arg-type]
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)  # type: ignore[arg-type]
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)  # type: ignore[arg-type]
    sweep: SweepConfig = Field(default_factory=SweepConfig)  # type: ignore[arg-type]

    @model_validator(mode="after")
    def _validate_splits(self) -> ExperimentConfig:
        total = self.dataset.train_ratio + self.dataset.val_ratio + self.dataset.test_ratio
        if not (0.99 <= total <= 1.01):
            raise ValueError("Dataset split ratios must sum to 1.0.")
        return self
