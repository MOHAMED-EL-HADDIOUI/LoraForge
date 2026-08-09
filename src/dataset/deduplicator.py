"""Dataset deduplication module.

Supports exact deduplication, MinHash near-deduplication,
and embedding-based similarity deduplication.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from src.utils.logging import get_logger

if TYPE_CHECKING:
    from datasets import Dataset  # type: ignore[attr-defined]

logger = get_logger(__name__)


@dataclass
class DedupReport:
    """Report summarising deduplication results."""

    original_samples: int = 0
    removed_duplicates: int = 0
    final_samples: int = 0
    duplicate_percentage: float = 0.0
    strategy: str = "exact"

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_samples": self.original_samples,
            "removed_duplicates": self.removed_duplicates,
            "final_samples": self.final_samples,
            "duplicate_percentage": round(self.duplicate_percentage, 2),
            "strategy": self.strategy,
        }


class Deduplicator:
    """Remove duplicate entries from a HuggingFace Dataset."""

    def __init__(
        self,
        strategy: str = "exact",
        text_column: str = "text",
        minhash_num_perm: int = 128,
        minhash_threshold: float = 0.9,
        embedding_threshold: float = 0.95,
    ) -> None:
        self.strategy = strategy
        self.text_column = text_column
        self.minhash_num_perm = minhash_num_perm
        self.minhash_threshold = minhash_threshold
        self.embedding_threshold = embedding_threshold

    def deduplicate(self, dataset: Dataset) -> tuple[Dataset, DedupReport]:
        """Run the configured deduplication strategy."""
        logger.info("Running deduplication (strategy='%s')...", self.strategy)
        report = DedupReport(
            original_samples=len(dataset),
            strategy=self.strategy,
        )

        if self.strategy == "none":
            report.final_samples = len(dataset)
            return dataset, report

        if self.strategy == "exact":
            dataset = self._exact_dedup(dataset)
        elif self.strategy == "minhash":
            dataset = self._minhash_dedup(dataset)
        elif self.strategy == "embedding":
            dataset = self._embedding_dedup(dataset)
        else:
            raise ValueError(f"Unknown dedup strategy: {self.strategy}")

        report.final_samples = len(dataset)
        report.removed_duplicates = report.original_samples - report.final_samples
        report.duplicate_percentage = (
            report.removed_duplicates / max(report.original_samples, 1)
        ) * 100.0
        logger.info(
            "Dedup complete: %d -> %d (removed %d duplicates, %.1f%%)",
            report.original_samples,
            report.final_samples,
            report.removed_duplicates,
            report.duplicate_percentage,
        )
        return dataset, report

    def _get_text(self, example: dict[str, Any]) -> str:
        """Extract text from the primary text column."""
        text = example.get(self.text_column, "")
        if isinstance(text, str):
            return text.strip()
        return str(text)

    def _exact_dedup(self, dataset: Dataset) -> Dataset:
        """Remove exact duplicate rows using hash-based dedup."""
        seen: set[str] = set()

        def is_unique(example: dict[str, Any]) -> bool:
            text = self._get_text(example)
            if not text:
                return True
            h = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if h in seen:
                return False
            seen.add(h)
            return True

        return dataset.filter(is_unique, desc="Exact deduplication")

    def _minhash_dedup(self, dataset: Dataset) -> Dataset:
        """MinHash-based near-deduplication using token-level shingles."""
        texts = [self._get_text(ex) for ex in dataset]
        if not texts:
            return dataset

        # Generate MinHash signatures
        signatures = []
        for text in texts:
            sig = self._minhash_signature(text)
            signatures.append(sig)

        # LSH: buckets based on bands
        num_bands = 16
        rows_per_band = self.minhash_num_perm // num_bands
        bands: list[dict[tuple[int, ...], list[int]]] = [{} for _ in range(num_bands)]

        for idx, sig in enumerate(signatures):
            for band_i in range(num_bands):
                start = band_i * rows_per_band
                end = start + rows_per_band
                band_key = tuple(sig[start:end])
                if band_key not in bands[band_i]:
                    bands[band_i][band_key] = []
                bands[band_i][band_key].append(idx)

        # Collect near-duplicate pairs
        duplicate_idxs: set[int] = set()
        for band in bands:
            for bucket_idxs in band.values():
                if len(bucket_idxs) > 1:
                    for i in range(len(bucket_idxs)):
                        for j in range(i + 1, len(bucket_idxs)):
                            a, b = bucket_idxs[i], bucket_idxs[j]
                            sim = self._jaccard_similarity(signatures[a], signatures[b])
                            if sim >= self.minhash_threshold:
                                duplicate_idxs.add(b)

        keep = [i for i in range(len(dataset)) if i not in duplicate_idxs]
        return dataset.select(keep)

    def _minhash_signature(self, text: str) -> list[int]:
        """Compute a MinHash signature for a text."""
        tokens = set(text.lower().split())
        if not tokens:
            return [0] * self.minhash_num_perm

        p = (1 << 61) - 1  # Large prime
        # Token hashing uses hashlib (not the built-in, process-randomised
        # hash()) so signatures are reproducible across processes and runs.
        # Hashes are reduced modulo p, so p itself is a safe "empty" sentinel.
        sig: list[int] = [p] * self.minhash_num_perm
        for token in tokens:
            token_hash = int.from_bytes(hashlib.sha256(token.encode("utf-8")).digest(), "big") % p
            for i in range(self.minhash_num_perm):
                h = (token_hash + (i + 1) * token_hash + i) % p
                if h < sig[i]:
                    sig[i] = h
        return sig

    @staticmethod
    def _jaccard_similarity(sig_a: list[int], sig_b: list[int]) -> float:
        """Estimate Jaccard similarity from MinHash signatures."""
        matches = sum(1 for a, b in zip(sig_a, sig_b, strict=True) if a == b)
        return matches / max(len(sig_a), 1)

    def _embedding_dedup(self, dataset: Dataset) -> Dataset:
        """Embedding-based near-deduplication using sentence embeddings."""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            logger.warning("sentence-transformers not installed; falling back to exact dedup.")
            return self._exact_dedup(dataset)

        logger.info("Computing embeddings for deduplication...")
        texts = [self._get_text(ex) for ex in dataset]
        if not texts:
            return dataset

        model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
        embeddings = model.encode(texts, show_progress_bar=True, normalize_embeddings=True)

        # Greedy dedup: keep first, remove similar
        duplicate_idxs: set[int] = set()
        for i in range(len(embeddings)):
            if i in duplicate_idxs:
                continue
            for j in range(i + 1, len(embeddings)):
                if j in duplicate_idxs:
                    continue
                sim = float(np.dot(embeddings[i], embeddings[j]))
                if sim >= self.embedding_threshold:
                    duplicate_idxs.add(j)

        keep = [i for i in range(len(dataset)) if i not in duplicate_idxs]
        logger.info("Embedding dedup: %d -> %d", len(dataset), len(keep))
        return dataset.select(keep)
