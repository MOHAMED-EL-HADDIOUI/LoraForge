<p align="center">
  <img src="docs/logo.svg" alt="LoraForge" width="200">
</p>

<h1 align="center">LoraForge 🔧</h1>

<p align="center">
  <b>Evidence over intuition.</b> An end-to-end LoRA experimentation framework that proves whether fine-tuning actually improves a model through measurable evaluation.
</p>

<p align="center">
  <a href="https://github.com/MOHAMED-EL-HADDIOUI/LoraForge"><img src="https://img.shields.io/badge/GitHub-LoraForge-181717?logo=github&logoColor=white" alt="GitHub"></a>
  <a href="https://www.linkedin.com/in/mohamed-el-haddioui-ba8ba8170/"><img src="https://img.shields.io/badge/LinkedIn-Mohamed_El_Haddioui-0A66C2?logo=linkedin&logoColor=white" alt="LinkedIn"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12+-blue.svg" alt="Python 3.12+"></a>
  <a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/License-Apache%202.0-yellow.svg" alt="License: Apache 2.0"></a>
</p>

---

## Overview

LoraForge is a complete, production-quality framework for LoRA (Low-Rank Adaptation) fine-tuning experimentation. It's **not** a script that simply fine-tunes a model — it's a benchmark-driven pipeline that answers one question:

> **Was the fine-tuning actually worth doing?**

The framework:
- Curates, cleans, and deduplicates datasets
- Fine-tunes any HuggingFace causal LM with QLoRA
- Benchmarks the fine-tuned model **against the untouched base model** using the **exact same test set** and **identical generation settings**
- Generates quantitative comparison tables, visualizations, and experiment reports
- Exports lightweight LoRA adapters and merged models
- Supports automated hyperparameter sweeps (rank × alpha grid search)

The benchmark is the product. Every claim must be backed by reproducible evidence.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      LoraForge CLI                       │
│  clean │ train │ benchmark │ sweep │ export │ report     │
└───────────────────────┬─────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────┐
│                    Config Pipeline                       │
│  Pydantic models │ YAML configs │ Hydra-compatible       │
└───────────────────────┬─────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────┐
│                   Dataset Pipeline                       │
│  Loader → Cleaner → Deduplicator → Splitter → Formatter  │
└───────────────────────┬─────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────┐
│                   Model Pipeline                         │
│  Base Model (4-bit QLoRA) → LoRA Adapter → Tokenizer    │
└───────────────────────┬─────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────┐
│                  Training Pipeline                       │
│  SFTTrainer │ Callbacks │ Checkpointing │ W&B Logging   │
└───────────────────────┬─────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────┐
│                Benchmark Pipeline ★★★★★                  │
│  Base Model ──┐                                          │
│               ├── Same Test Set → Compare → Report       │
│  Fine-Tuned ──┘                                          │
└─────────────────────────────────────────────────────────┘
```

---

## Installation

### Prerequisites

- Python 3.12+
- CUDA-capable GPU (recommended) or CPU-only for lightweight testing
- pip

### Install from source

```bash
# Clone the repository
git clone https://github.com/MOHAMED-EL-HADDIOUI/LoraForge.git
cd LoraForge

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -e ".[dev]"

# Optional: W&B support
pip install -e ".[wandb]"

# Optional: GGUF export
pip install -e ".[gguf]"
```

---

## Dataset Preparation

### Supported Formats

LoraForge supports multiple data sources and formats:

| Source | Extension | Description |
|--------|-----------|-------------|
| HuggingFace Datasets | (ID) | Load any HF dataset by name |
| JSONL | `.jsonl` | One JSON object per line |
| JSON | `.json` | Array of objects |
| CSV | `.csv` | Comma-separated values |
| Parquet | `.parquet` | Apache Parquet files |
| Text | `.txt` | One sample per line |

### Supported Dataset Formats

| Format | Description | Columns |
|--------|-------------|---------|
| `instruction` | Instruction-response pairs | `instruction`, `input`, `output` |
| `chat` | Chat message sequences | `messages` |
| `completion` | Raw text completion | `text` |
| `conversation` | Multi-turn conversations | `messages` |

### Dataset Pipeline

```bash
# Clean a dataset
loraforge clean configs/dataset.yaml

# Specify output path
loraforge clean configs/dataset.yaml --output datasets/cleaned/my_data
```

The cleaning pipeline automatically:
- Removes empty rows and malformed examples
- Trims whitespace and normalizes Unicode (NFKC)
- Removes NaN values
- Filters tiny (< 8 chars) and extremely long (> 4096 chars) samples
- Removes exact duplicates
- Supports MinHash near-deduplication

---

## Training Workflow

### Basic Training

```bash
# Train with default config (TinyLlama on instruction dataset)
loraforge train configs/dataset.yaml

# Train with custom experiment name
loraforge train configs/dataset.yaml --name my-first-experiment

# Or use the training entry point
python train.py --config configs/dataset.yaml --name my-experiment
```

### Configuration

Training configuration is managed through YAML files. See `configs/` for examples:

- `configs/model.yaml` — Base model (TinyLlama, Mistral, Llama 3, etc.)
- `configs/training.yaml` — Training hyperparameters
- `configs/lora.yaml` — LoRA adapter parameters
- `configs/dataset.yaml` — Dataset pipeline configuration
- `configs/benchmark.yaml` — Benchmark settings

Example: Fine-tune with custom LoRA parameters:

```yaml
# configs/lora.yaml
r: 16
lora_alpha: 32
lora_dropout: 0.1
target_modules:
  - "q_proj"
  - "v_proj"
  - "k_proj"
  - "o_proj"
```

### Supported Base Models

Any HuggingFace causal language model:

- **TinyLlama** (1.1B) — Fast for prototyping
- **Mistral-7B** — Strong performance
- **Llama 3** (8B, 70B) — Latest Meta models
- **Qwen2** (0.5B–72B) — Strong multilingual
- **Phi-3** (3.8B) — Efficient small model
- **Gemma** (2B, 7B) — Google's open models

### QLoRA Quantization

4-bit QLoRA is enabled by default:

```yaml
# configs/model.yaml (quantization section)
quantization:
  enabled: true
  load_in_4bit: true
  bnb_4bit_quant_type: "nf4"  # or "fp4"
  bnb_4bit_use_double_quant: true
  bnb_4bit_compute_dtype: "bfloat16"
```

---

## Hyperparameter Sweeps

Automated grid search over LoRA rank and alpha values:

```bash
# Run sweep with config
loraforge sweep configs/dataset.yaml

# Or via entry point
python -c "from src.cli import app; app(['sweep', 'configs/dataset.yaml'])"
```

Default search space:

| Parameter | Values |
|-----------|--------|
| `lora.r` | 8, 16, 32 |
| `lora.lora_alpha` | 16, 32, 64 |

This generates 9 combinations (3×3). Each configuration is trained and evaluated, and the best adapter is automatically identified.

Custom search space:

```yaml
# In config
sweep:
  enabled: true
  param_grid:
    lora.r: [4, 8, 16, 32, 64]
    lora.lora_alpha: [16, 32, 64, 128]
  metric: "eval_loss"  # Metric to optimize
```

---

## Benchmark Workflow ⭐

**This is the core of the project.**

```bash
# Run benchmark
loraforge benchmark configs/dataset.yaml --adapter outputs/adapters/lora_adapter

# Or via entry point
python benchmark.py --adapter outputs/adapters/lora_adapter
```

What happens:
1. Loads the **base model** (untouched, no adapter)
2. Loads the **fine-tuned model** (base + LoRA adapter)
3. Runs **both models** on the **exact same held-out test set**
4. Uses **identical generation parameters** (temperature, top-p, max tokens, seed)
5. Computes comprehensive metrics for both
6. Generates a **comparison table** showing improvements (or lack thereof)

### Metrics

| Metric | Description |
|--------|-------------|
| **Exact Match** | Exact string match accuracy |
| **BLEU** | N-gram overlap precision |
| **ROUGE-1/2/L** | Recall-oriented overlap metrics |
| **BERTScore** | Semantic similarity with BERT embeddings |
| **Perplexity** | Model confidence (lower = better) |
| **Token Accuracy** | Per-token prediction accuracy |
| **Latency** | Generation time in ms |
| **Tokens/second** | Generation throughput |
| **Memory usage** | GPU memory consumption |

### LLM-as-a-Judge (Optional)

Configure an evaluator model to score outputs on:
- Correctness
- Helpfulness
- Faithfulness
- Completeness

---

## Example Results

| Metric | Base | Fine-Tuned | Improvement |
|--------|------|------------|-------------|
| BLEU | 32.4 | 45.8 | **+13.4** |
| ROUGE-L | 0.44 | 0.59 | **+34%** |
| Exact Match | 51% | 73% | **+22%** |
| BERTScore | 0.87 | 0.92 | **+0.05** |

The framework generates a **verdict**:
- ✅ **Fine-tuning was worth it.** (≥60% metrics improved)
- ❌ **Fine-tuning was NOT worth it.** (≥60% metrics regressed)
- ⚠️ **Mixed results.** (Investigation recommended)

---

## Adapter Export

```bash
# Export a merged model (base + LoRA weights merged)
loraforge export outputs/adapters/lora_adapter --output outputs/merged --name my-model

# Or via entry point
python export_adapter.py outputs/adapters/lora_adapter --name my-merged-model

# Specify a different base model
python export_adapter.py outputs/adapters/lora_adapter --model-id mistralai/Mistral-7B-v0.1
```

---

## CLI Reference

| Command | Description |
|---------|-------------|
| `loraforge clean [config]` | Clean a dataset and save statistics |
| `loraforge train [config]` | Fine-tune with LoRA/QLoRA |
| `loraforge benchmark [config]` | Benchmark base vs fine-tuned |
| `loraforge sweep [config]` | Run hyperparameter sweep |
| `loraforge export <adapter>` | Export merged model |
| `loraforge report <dir>` | Regenerate experiment report |

### Options

```
loraforge clean CONFIG --output PATH
loraforge train CONFIG --name NAME
loraforge benchmark CONFIG --adapter PATH --experiment NAME
loraforge sweep CONFIG --name NAME
loraforge export ADAPTER --output DIR --name NAME --model-id ID
loraforge report DIR --output PATH
```

---

## Output Structure

```
outputs/
├── my-experiment/
│   ├── adapter/
│   │   ├── adapter_config.json
│   │   ├── adapter_model.safetensors
│   │   └── tokenizer.json
│   ├── checkpoint-xxx/
│   ├── config.yaml
│   ├── training_report.json
│   └── benchmark_comparison.json
│
reports/
├── my-experiment/
│   ├── report.md
│   ├── comparison.json
│   ├── config.yaml
│   └── charts/
│       ├── metric_comparison.png
│       ├── radar_chart.png
│       └── latency_chart.png

datasets/
├── raw/          # Raw input datasets
├── cleaned/      # Cleaned output datasets
└── processed/    # Processed/cached datasets
```

---

## Reproducibility Guarantees

Every experiment saves:

| Artifact | Purpose |
|----------|---------|
| `config.yaml` | Full experiment configuration |
| Random seed | Deterministic execution |
| Git commit hash | Code version tracking |
| Package versions | Dependency pinning |
| GPU information | Hardware context |
| Dataset hash | Data integrity verification |
| Model hash | Model version verification |

---

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=term-missing

# Run specific test file
pytest tests/test_config.py -v
```

The test suite covers:
- Configuration validation (all Pydantic models)
- Dataset cleaning (empty rows, NaN, length filtering, whitespace)
- Deduplication (exact, MinHash)
- Dataset splitting
- Prompt formatting (all 4 formats)
- Evaluation metrics (EM, BLEU, ROUGE, token accuracy)
- Comparison tables and verdict logic
- Report generation
- Utility functions (IO, logging, seeding)

---

## Configuration Reference

### ExperimentConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `experiment_name` | str | `loraforge-experiment` | Unique experiment name |
| `model` | ModelConfig | — | Base model configuration |
| `lora` | LoRAConfig | — | LoRA adapter configuration |
| `training` | TrainingConfig | — | Training parameters |
| `dataset` | DatasetConfig | — | Dataset pipeline config |
| `benchmark` | BenchmarkConfig | — | Benchmark settings |
| `sweep` | SweepConfig | — | Hyperparameter sweep |

### LoRAConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `r` | int | 8 | LoRA rank (dimension) |
| `lora_alpha` | int | 16 | LoRA alpha scaling |
| `lora_dropout` | float | 0.05 | LoRA dropout |
| `target_modules` | list[str] | ["q_proj", "v_proj"] | Target modules |
| `bias` | str | "none" | Bias mode |
| `task_type` | str | "CAUSAL_LM" | Task type |

### TrainingConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `num_train_epochs` | float | 3.0 | Number of epochs |
| `per_device_train_batch_size` | int | 4 | Train batch size |
| `learning_rate` | float | 2e-4 | Peak learning rate |
| `lr_scheduler_type` | str | "cosine" | LR scheduler |
| `bf16` | bool | True | Use bfloat16 |
| `gradient_checkpointing` | bool | True | Enable grad checkpointing |
| `logging_steps` | int | 10 | Logging frequency |
| `seed` | int | 42 | Random seed |

---

## Limitations

- **Single GPU training**: DDP/multi-GPU not yet supported (planned)
- **No quantization-aware training**: QLoRA only for inference efficiency
- **BERTScore requires internet**: Downloads model on first use
- **MinHash dedup is approximate**: May miss some near-duplicates
- **LLM-as-a-judge requires separate model**: Additional GPU memory needed
- **No streaming for large datasets**: Datasets are loaded entirely in memory

---

## Future Improvements

- [ ] Multi-GPU (DDP/DeepSpeed) support
- [ ] DoRA (Weight-Decomposed Low-Rank Adaptation)
- [ ] LoRA-FA (Frozen Adapter)
- [ ] AdaLoRA (Adaptive Budget Allocation)
- [ ] Quantized LoRA (QLoRA with lower precision adapters)
- [ ] Distributed hyperparameter search (Optuna/Ray)
- [ ] Web dashboard (Gradio/Streamlit)
- [ ] ONNX/TensorRT export
- [ ] Continuous benchmark regression testing
- [ ] Support for vision-language models (LLaVA, etc.)

---

## License

Apache 2.0

---

## Contributing

Contributions welcome! Please ensure:

1. All tests pass (`pytest`)
2. Code is typed (`mypy src/`)
3. Code is formatted (`black src/`)
4. No linting errors (`ruff src/`)

---

## About the Author

Created by **Mohamed El Haddioui** — ML engineer passionate about fine-tuning and evaluation-driven development.

- [GitHub](https://github.com/MOHAMED-EL-HADDIOUI/LoraForge)
- [LinkedIn](https://www.linkedin.com/in/mohamed-el-haddioui-ba8ba8170/)

---

*Built with ❤️ for the open-source ML community. Evidence over intuition.*