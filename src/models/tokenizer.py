"""Tokenizer loading and configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.utils.logging import get_logger
from transformers import AutoTokenizer, PreTrainedTokenizer

if TYPE_CHECKING:
    from src.config import ModelConfig

logger = get_logger(__name__)


class TokenizerLoader:
    """Load and configure a tokenizer for a HuggingFace model."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config

    def load(self) -> PreTrainedTokenizer:
        """Load the tokenizer with proper padding and truncation settings."""
        logger.info(  # nosemgrep: python.lang.security.audit.logging.logger-credential-leak.python-logger-credential-disclosure  # noqa: E501  # model name, not a secret
            "Loading tokenizer for: %s", self.config.name_or_path
        )
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.name_or_path,
            trust_remote_code=self.config.trust_remote_code,
            revision=self.config.revision,
            use_fast=True,
        )

        # Set padding token if not set (often missing for causal LMs)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        # Configure model max length
        if hasattr(self.config, "max_seq_length") and self.config.max_seq_length:
            tokenizer.model_max_length = self.config.max_seq_length

        logger.info(  # nosemgrep: python.lang.security.audit.logging.logger-credential-leak.python-logger-credential-disclosure
            "Tokenizer loaded (vocab_size=%d, pad_token=%s, max_length=%d)",  # noqa: E501  # non-sensitive tokenizer metadata
            len(tokenizer),
            tokenizer.pad_token,
            tokenizer.model_max_length,
        )
        return tokenizer  # type: ignore[return-value]  # transformers backend union resolves to PreTrainedTokenizer at runtime


def load_tokenizer(config: ModelConfig) -> PreTrainedTokenizer:
    """Convenience function to load a tokenizer."""
    loader = TokenizerLoader(config)
    return loader.load()
