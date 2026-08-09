"""Additional formatter tests for edge cases."""

from __future__ import annotations

from datasets import Dataset
from src.config import DatasetFormat
from src.dataset.formatter import (
    ChatFormatter,
    CompletionFormatter,
    ConversationFormatter,
    InstructionFormatter,
    get_formatter,
)


class TestInstructionFormatterEdgeCases:
    def test_no_input(self) -> None:
        formatter = InstructionFormatter()
        example = {"instruction": "What is 2+2?", "input": "", "output": "4"}
        result = formatter.format(example)
        assert "### Input:" not in result["text"]
        assert "### Instruction:" in result["text"]
        assert "### Response:" in result["text"]

    def test_extract_reference(self) -> None:
        formatter = InstructionFormatter()
        example = {"instruction": "test", "input": "", "output": "answer"}
        assert formatter.extract_reference(example) == "answer"

    def test_format_dataset(self) -> None:
        formatter = InstructionFormatter()
        data = Dataset.from_list(
            [
                {"instruction": "q1", "input": "", "output": "a1"},
                {"instruction": "q2", "input": "ctx", "output": "a2"},
            ]
        )
        formatted = formatter.format_dataset(data)
        assert len(formatted) == 2
        assert "text" in formatted.column_names


class TestChatFormatterEdgeCases:
    def test_empty_messages(self) -> None:
        formatter = ChatFormatter()
        example = {"messages": []}
        result = formatter.format(example)
        assert result["text"] == ""

    def test_system_prompt(self) -> None:
        formatter = ChatFormatter(system_prompt="You are helpful.")
        example = {"messages": [{"role": "user", "content": "Hi"}]}
        result = formatter.format(example)
        assert "<|system|>" in result["text"]
        assert "You are helpful." in result["text"]

    def test_extract_reference(self) -> None:
        formatter = ChatFormatter()
        example = {
            "messages": [
                {"role": "user", "content": "Q"},
                {"role": "assistant", "content": "A"},
                {"role": "user", "content": "Q2"},
                {"role": "assistant", "content": "A2"},
            ]
        }
        assert formatter.extract_reference(example) == "A2"

    def test_no_assistant_messages(self) -> None:
        formatter = ChatFormatter()
        example = {"messages": [{"role": "user", "content": "Q"}]}
        assert formatter.extract_reference(example) == ""


class TestCompletionFormatterEdgeCases:
    def test_empty_text(self) -> None:
        formatter = CompletionFormatter()
        example = {"text": ""}
        result = formatter.format(example)
        assert result["text"] == ""

    def test_format_dataset(self) -> None:
        formatter = CompletionFormatter()
        data = Dataset.from_list([{"text": "hello"}, {"text": "world"}])
        formatted = formatter.format_dataset(data)
        assert len(formatted) == 2


class TestConversationFormatterEdgeCases:
    def test_empty_messages(self) -> None:
        formatter = ConversationFormatter()
        example = {"messages": []}
        result = formatter.format(example)
        assert result["text"] == ""

    def test_custom_tokens(self) -> None:
        formatter = ConversationFormatter(
            user_token="Human: ",
            assistant_token="Bot: ",
            sep_token=" | ",
        )
        example = {
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ]
        }
        result = formatter.format(example)
        assert "Human: Hi" in result["text"]
        assert "Bot: Hello" in result["text"]
        assert " | " in result["text"]

    def test_extract_reference_no_assistant(self) -> None:
        formatter = ConversationFormatter()
        example = {"messages": [{"role": "user", "content": "Q"}]}
        assert formatter.extract_reference(example) == ""

    def test_format_dataset(self) -> None:
        formatter = ConversationFormatter()
        data = Dataset.from_list(
            [
                {
                    "messages": [
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": "Hello"},
                    ]
                },
            ]
        )
        formatted = formatter.format_dataset(data)
        assert "USER:" in formatted[0]["text"]


class TestGetFormatterEdgeCases:
    def test_all_formats(self) -> None:
        for fmt in DatasetFormat:
            formatter = get_formatter(fmt)
            assert formatter is not None

    def test_format_dataset_on_all(self) -> None:
        for fmt in DatasetFormat:
            formatter = get_formatter(fmt)
            if fmt == DatasetFormat.INSTRUCTION:
                data = Dataset.from_list([{"instruction": "q", "input": "", "output": "a"}])
            elif fmt == DatasetFormat.CHAT:
                data = Dataset.from_list(
                    [
                        {
                            "messages": [
                                {"role": "user", "content": "Q"},
                                {"role": "assistant", "content": "A"},
                            ]
                        }
                    ]
                )
            elif fmt == DatasetFormat.COMPLETION:
                data = Dataset.from_list([{"text": "hello"}])
            elif fmt == DatasetFormat.CONVERSATION:
                data = Dataset.from_list(
                    [
                        {
                            "messages": [
                                {"role": "user", "content": "Q"},
                                {"role": "assistant", "content": "A"},
                            ]
                        }
                    ]
                )
            formatted = formatter.format_dataset(data)
            assert len(formatted) == 1
            assert "text" in formatted.column_names
