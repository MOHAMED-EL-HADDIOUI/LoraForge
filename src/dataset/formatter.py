"""Prompt formatter abstraction.

Supports instruction, chat, completion, and conversation dataset formats.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from src.config import DatasetFormat
from src.utils.logging import get_logger

if TYPE_CHECKING:
    from datasets import Dataset  # type: ignore[attr-defined]

logger = get_logger(__name__)


class Formatter(ABC):
    """Abstract base for prompt formatters."""

    @abstractmethod
    def format(self, example: dict[str, Any]) -> dict[str, Any]:
        """Format a single example into a 'text' field."""
        ...

    def format_dataset(self, dataset: Dataset) -> Dataset:
        """Apply formatting to an entire dataset."""
        logger.info("Formatting dataset with %s...", self.__class__.__name__)
        return dataset.map(self.format, desc="Formatting prompts")

    @abstractmethod
    def extract_reference(self, example: dict[str, Any]) -> str:
        """Extract the expected output for benchmark evaluation."""
        ...


class InstructionFormatter(Formatter):
    """Format instruction-input-output triplets."""

    def __init__(
        self,
        instruction_column: str = "instruction",
        input_column: str = "input",
        output_column: str = "output",
    ) -> None:
        self.instruction_column = instruction_column
        self.input_column = input_column
        self.output_column = output_column

    def format(self, example: dict[str, Any]) -> dict[str, Any]:
        instruction = example.get(self.instruction_column, "").strip()
        input_text = example.get(self.input_column, "").strip()
        output = example.get(self.output_column, "").strip()

        if input_text:
            prompt = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
        else:
            prompt = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"

        return {"text": prompt}

    def extract_reference(self, example: dict[str, Any]) -> str:
        return str(example.get(self.output_column, "")).strip()


class ChatFormatter(Formatter):
    """Format chat messages into a conversation template."""

    def __init__(
        self,
        messages_column: str = "messages",
        system_prompt: str | None = None,
    ) -> None:
        self.messages_column = messages_column
        self.system_prompt = system_prompt

    def format(self, example: dict[str, Any]) -> dict[str, Any]:
        messages = example.get(self.messages_column, [])
        if not messages:
            return {"text": "", "output": ""}

        parts: list[str] = []
        if self.system_prompt:
            parts.append(f"<|system|>\n{self.system_prompt.strip()}\n")

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "").strip()
            if role == "user":
                parts.append(f"<|user|>\n{content}\n")
            elif role == "assistant":
                parts.append(f"<|assistant|>\n{content}\n")

        prompt = "".join(parts)
        return {"text": prompt}

    def extract_reference(self, example: dict[str, Any]) -> str:
        messages = example.get(self.messages_column, [])
        for msg in reversed(messages):
            if msg.get("role") == "assistant":
                return str(msg.get("content", "")).strip()
        return ""


class CompletionFormatter(Formatter):
    """Format simple text completions."""

    def __init__(self, text_column: str = "text") -> None:
        self.text_column = text_column

    def format(self, example: dict[str, Any]) -> dict[str, Any]:
        text = example.get(self.text_column, "").strip()
        return {"text": text}

    def extract_reference(self, example: dict[str, Any]) -> str:
        text = str(example.get(self.text_column, "")).strip()
        # For completion, return the full text as reference
        return text


class ConversationFormatter(Formatter):
    """Format multi-turn conversations with separator tokens."""

    def __init__(
        self,
        messages_column: str = "messages",
        user_token: str = "USER: ",
        assistant_token: str = "ASSISTANT: ",
        sep_token: str = "\n",
    ) -> None:
        self.messages_column = messages_column
        self.user_token = user_token
        self.assistant_token = assistant_token
        self.sep_token = sep_token

    def format(self, example: dict[str, Any]) -> dict[str, Any]:
        messages = example.get(self.messages_column, [])
        if not messages:
            return {"text": "", "output": ""}

        parts: list[str] = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "").strip()
            if role == "user":
                parts.append(f"{self.user_token}{content}")
            elif role == "assistant":
                parts.append(f"{self.assistant_token}{content}")

        prompt = self.sep_token.join(parts)
        return {"text": prompt}

    def extract_reference(self, example: dict[str, Any]) -> str:
        messages = example.get(self.messages_column, [])
        for msg in reversed(messages):
            if msg.get("role") == "assistant":
                return str(msg.get("content", "")).strip()
        return ""


def get_formatter(config_format: DatasetFormat, **kwargs: Any) -> Formatter:
    """Factory: return the appropriate formatter for the given format."""
    if config_format == DatasetFormat.INSTRUCTION:
        return InstructionFormatter(
            instruction_column=kwargs.get("instruction_column", "instruction"),
            input_column=kwargs.get("input_column", "input"),
            output_column=kwargs.get("output_column", "output"),
        )
    if config_format == DatasetFormat.CHAT:
        return ChatFormatter(
            messages_column=kwargs.get("messages_column", "messages"),
        )
    if config_format == DatasetFormat.COMPLETION:
        return CompletionFormatter(
            text_column=kwargs.get("text_column", "text"),
        )
    if config_format == DatasetFormat.CONVERSATION:
        return ConversationFormatter(
            messages_column=kwargs.get("messages_column", "messages"),
        )
    raise ValueError(f"Unknown dataset format: {config_format}")
