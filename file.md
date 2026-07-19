5️⃣ Fine-tuning — "LoraForge"
LoRA pipeline on a domain dataset, base model to benchmark
Curates and cleans a narrow domain dataset, trains a low-rank adapter on an open base model, then benchmarks the fine-tuned checkpoint against the untouched base on the same held-out set. The comparison table is what proves the run was worth it — not a feeling that outputs "look better."

Stack: HuggingFace Transformers + PEFT + TRL, bitsandbytes, single GPU/Kaggle, Weights & Biases
Key features: data cleaning/dedup, LoRA rank/alpha sweep, base-vs-tuned benchmark, exportable lightweight adapter
Why it matters: most "I fine-tuned a model" claims skip the benchmark — this project's whole point is the proof