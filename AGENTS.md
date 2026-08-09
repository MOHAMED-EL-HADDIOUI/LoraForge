# AGENTS.md

LoraForge: a Python framework for LoRA/QLoRA fine-tuning with base-vs-tuned benchmarking ("evidence over intuition"). Single package, no monorepo.

## Setup

- Python >= 3.12. Install with `pip install -e ".[dev]"` (includes pytest, ruff, black, mypy). Optional extras: `.[wandb]`, `.[gguf]`, `.[hub]`.
- Code imports as top-level `src.*` (e.g. `from src.config import ExperimentConfig`). Run commands from the repo root; the package is usable without install because `src` is a namespace package found via sys.path.

## Commands

- Entry point: `loraforge <cmd>` (Typer app in `src/cli.py`). Subcommands: `clean`, `train`, `benchmark`, `sweep`, `export`, `report`, `html_report`, `publish`.
- Root scripts `train.py`, `benchmark.py`, `export_adapter.py` are thin wrappers that rewrite `sys.argv` and call the same Typer app — they contain no logic. Edit `src/cli.py`, not these.
- Verification gate (matches `.github/workflows/ci.yml`, run in this order):
  1. `ruff check src/ tests/`
  2. `ruff format --check src/ tests/`
  3. `black --check src/ tests/`
  4. `mypy src/ --ignore-missing-imports`
  5. `pytest` (from root)
- Code style: ruff+black line-length 100, `target-version py312`; E501 is ignored. mypy runs on `src/` only (tests excluded) with `disallow_untyped_defs` — all src functions need annotations.
- Coverage: `pytest --cov=src`; `src/cli.py` is omitted from coverage.

## Testing

- Tests are 100% offline and CPU-only: model/tokenizer/network calls are mocked (`unittest.mock.patch`). Never write tests that download models or require a GPU — CI has neither.
- Single file: `pytest tests/test_config.py -v`. All tests import via `src.*`, so run pytest from repo root.
- No fixtures directory or conftest; tests use `tempfile.TemporaryDirectory` for disk work.

## Config & architecture gotchas

- Every run is driven by ONE YAML parsed into `ExperimentConfig` (pydantic, `src/config.py`) with strict defaults — `configs/*.yaml` are per-section examples, not a merged file. `loraforge train configs/dataset.yaml` works only because defaults fill in `model`, `lora`, `training`, `benchmark`.
- Exception: `loraforge clean` takes a dataset-only YAML (`ExperimentConfig(dataset=...)`).
- Default base model is `TinyLlama/TinyLlama-1.1B-Chat-v1.0`; 4-bit QLoRA (bitsandbytes nf4) is enabled by default in `configs/model.yaml`. Real training/benchmark runs need a GPU; CPU only works with `quantization.enabled: false`.
- `TrainingConfig.report_to` defaults to `["wandb"]` — `loraforge train` will attempt W&B logging and fail/annoy without a `wandb` login. Set `report_to: []` in the training section for offline runs.
- Train writes adapter to `outputs/<experiment_name>/adapter`; `benchmark` takes it via `--adapter` and needs the same base model + dataset config for a fair comparison.
- BERTScore downloads a model on first use (needs internet). MinHash dedup is a hand-rolled LSH implementation (no datasketch dependency).

## Repo conventions

- `outputs/`, `reports/`, `datasets/cleaned/`, `datasets/processed/`, `wandb/` are gitignored (only `.gitkeep` files are committed). Datasets only under `datasets/raw/` are tracked.
- Docker requires the NVIDIA container runtime; compose mounts `datasets`, `outputs`, `reports`, `configs` and a named `hf_cache` volume for HF models.
- `QWEN.md` and `file.md` are empty/pitch files, not instructions — ignore them.
- No existing instruction files (no CLAUDE.md, no opencode.json).
