"""Comprehensive evaluation metrics for benchmarking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BenchmarkMetrics:
    """Container for all computed evaluation metrics."""

    exact_match: float = 0.0
    bleu: float = 0.0
    rouge_l: float = 0.0
    rouge_1: float = 0.0
    rouge_2: float = 0.0
    bertscore_f1: float = 0.0
    bertscore_precision: float = 0.0
    bertscore_recall: float = 0.0
    perplexity: float = 0.0
    token_accuracy: float = 0.0
    num_samples: int = 0
    avg_latency_ms: float = 0.0
    avg_tokens_per_second: float = 0.0
    avg_memory_gb: float = 0.0
    total_generation_time_s: float = 0.0
    total_tokens_generated: int = 0
    estimated_cost_usd: float = 0.0

    def to_dict(self) -> dict[str, float | int]:
        return {
            "exact_match": round(self.exact_match, 4),
            "bleu": round(self.bleu, 4),
            "rouge_l": round(self.rouge_l, 4),
            "rouge_1": round(self.rouge_1, 4),
            "rouge_2": round(self.rouge_2, 4),
            "bertscore_f1": round(self.bertscore_f1, 4),
            "bertscore_precision": round(self.bertscore_precision, 4),
            "bertscore_recall": round(self.bertscore_recall, 4),
            "perplexity": round(self.perplexity, 4),
            "token_accuracy": round(self.token_accuracy, 4),
            "num_samples": self.num_samples,
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "avg_tokens_per_second": round(self.avg_tokens_per_second, 2),
            "avg_memory_gb": round(self.avg_memory_gb, 4),
            "total_generation_time_s": round(self.total_generation_time_s, 2),
            "total_tokens_generated": self.total_tokens_generated,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
        }


def compute_exact_match(predictions: list[str], references: list[str]) -> float:
    """Compute exact match accuracy."""
    if not predictions or not references:
        return 0.0
    matches = sum(
        1 for p, r in zip(predictions, references, strict=False) if p.strip() == r.strip()
    )
    return matches / len(predictions)


def compute_bleu(predictions: list[str], references: list[str]) -> float:
    """Compute BLEU score using NLTK."""
    try:
        from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
    except ImportError:
        return 0.0

    # Tokenize references and predictions
    ref_tokens = [[r.split()] for r in references]
    pred_tokens = [p.split() for p in predictions]

    smoothie = SmoothingFunction().method4
    try:
        score = corpus_bleu(
            ref_tokens,
            pred_tokens,
            smoothing_function=smoothie,
        )
        return float(score)
    except Exception:
        return 0.0


def compute_rouge(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Compute ROUGE scores."""
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    scores: dict[str, list[float]] = {"rouge1": [], "rouge2": [], "rougeL": []}
    for p, r in zip(predictions, references, strict=False):
        result = scorer.score(r, p)
        scores["rouge1"].append(result["rouge1"].fmeasure)
        scores["rouge2"].append(result["rouge2"].fmeasure)
        scores["rougeL"].append(result["rougeL"].fmeasure)

    return {
        "rouge1": float(np.mean(scores["rouge1"])) if scores["rouge1"] else 0.0,
        "rouge2": float(np.mean(scores["rouge2"])) if scores["rouge2"] else 0.0,
        "rougeL": float(np.mean(scores["rougeL"])) if scores["rougeL"] else 0.0,
    }


def compute_bertscore(
    predictions: list[str],
    references: list[str],
    lang: str = "en",
) -> dict[str, float]:
    """Compute BERTScore (F1, precision, recall)."""
    try:
        from bert_score import score as bert_score_fn
    except ImportError:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0}

    try:
        P, R, F1 = bert_score_fn(
            predictions,
            references,
            lang=lang,
            verbose=False,
            device="cpu",
        )
        return {
            "f1": float(F1.mean().item()),
            "precision": float(P.mean().item()),
            "recall": float(R.mean().item()),
        }
    except Exception:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0}


def compute_perplexity(
    predictions: list[str],
    references: list[str],
) -> float:
    """Compute perplexity approximation based on ROUGE/overlap.

    True perplexity requires a model, so we use a simple approximation.
    This will be replaced with model-based perplexity in the evaluator.
    """
    return 0.0  # Placeholder - real perplexity computed during inference


def compute_token_accuracy(predictions: list[str], references: list[str]) -> float:
    """Compute token-level accuracy between predictions and references."""
    if not predictions or not references:
        return 0.0

    total_tokens = 0
    matching_tokens = 0

    for p, r in zip(predictions, references, strict=False):
        pred_tokens = p.strip().split()
        ref_tokens = r.strip().split()

        min_len = min(len(pred_tokens), len(ref_tokens))
        for i in range(min_len):
            if pred_tokens[i] == ref_tokens[i]:
                matching_tokens += 1
        total_tokens += max(len(ref_tokens), 1)

    return matching_tokens / max(total_tokens, 1)


def compute_all_metrics(
    predictions: list[str],
    references: list[str],
    compute_bertscore_flag: bool = True,
    compute_perplexity_flag: bool = True,
    compute_token_accuracy_flag: bool = False,
) -> BenchmarkMetrics:
    """Compute all available metrics at once."""
    metrics = BenchmarkMetrics(num_samples=len(predictions))

    if not predictions or not references:
        return metrics

    metrics.exact_match = compute_exact_match(predictions, references)
    metrics.bleu = compute_bleu(predictions, references)

    rouge_scores = compute_rouge(predictions, references)
    metrics.rouge_1 = rouge_scores.get("rouge1", 0.0)
    metrics.rouge_2 = rouge_scores.get("rouge2", 0.0)
    metrics.rouge_l = rouge_scores.get("rougeL", 0.0)

    if compute_bertscore_flag:
        bert = compute_bertscore(predictions, references)
        metrics.bertscore_f1 = bert.get("f1", 0.0)
        metrics.bertscore_precision = bert.get("precision", 0.0)
        metrics.bertscore_recall = bert.get("recall", 0.0)

    if compute_token_accuracy_flag:
        metrics.token_accuracy = compute_token_accuracy(predictions, references)

    return metrics
