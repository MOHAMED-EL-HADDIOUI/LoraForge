"""Tests for model loading, LoRA, and tokenizer modules."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.config import LoRAConfig, ModelConfig, QuantizationConfig
from src.models.lora import count_trainable_params, get_lora_config


class TestLoRAConfig:
    def test_get_lora_config(self) -> None:
        config = LoRAConfig(
            r=16, lora_alpha=32, lora_dropout=0.1, target_modules=["q_proj", "v_proj"]
        )
        peft_config = get_lora_config(config)
        assert peft_config.r == 16
        assert peft_config.lora_alpha == 32
        assert peft_config.lora_dropout == 0.1
        assert "q_proj" in peft_config.target_modules

    def test_count_trainable_params(self) -> None:
        mock_model = MagicMock()
        param1 = MagicMock(numel=lambda: 1000, requires_grad=True)
        param2 = MagicMock(numel=lambda: 500, requires_grad=False)
        # Return a fresh iterator each time parameters() is called
        mock_model.parameters.side_effect = lambda: iter([param1, param2])

        result = count_trainable_params(mock_model)
        assert result["trainable_params"] == 1000
        assert result["frozen_params"] == 500
        assert result["total_params"] == 1500
        assert abs(result["trainable_percentage"] - 66.6667) < 0.01


class TestBaseModelLoader:
    def test_resolve_compute_dtype(self) -> None:
        import torch
        from src.models.base_model import BaseModelLoader

        assert BaseModelLoader._resolve_compute_dtype("bfloat16") == torch.bfloat16
        assert BaseModelLoader._resolve_compute_dtype("float16") == torch.float16
        assert BaseModelLoader._resolve_compute_dtype("float32") == torch.float32
        assert BaseModelLoader._resolve_compute_dtype("unknown") == torch.bfloat16

    @patch("src.models.base_model.AutoModelForCausalLM")
    def test_load_no_quantization(self, mock_auto: MagicMock) -> None:
        from src.models.base_model import BaseModelLoader

        config = ModelConfig(
            name_or_path="test/model",
            quantization=QuantizationConfig(enabled=False),
        )
        loader = BaseModelLoader(config)
        mock_model = MagicMock()
        mock_model.num_parameters.return_value = 1000
        mock_auto.from_pretrained.return_value = mock_model

        model = loader.load(device_map="cpu")
        assert model is mock_model
        call_kwargs = mock_auto.from_pretrained.call_args[1]
        assert "quantization_config" not in call_kwargs

    @patch("src.models.base_model.AutoModelForCausalLM")
    def test_load_with_quantization(self, mock_auto: MagicMock) -> None:
        from src.models.base_model import BaseModelLoader

        config = ModelConfig(
            name_or_path="test/model",
            quantization=QuantizationConfig(enabled=True, load_in_4bit=True),
        )
        loader = BaseModelLoader(config)
        mock_model = MagicMock()
        mock_model.num_parameters.return_value = 1000
        mock_auto.from_pretrained.return_value = mock_model

        loader.load(device_map="cpu")
        call_kwargs = mock_auto.from_pretrained.call_args[1]
        assert "quantization_config" in call_kwargs


class TestTokenizerLoader:
    @patch("src.models.tokenizer.AutoTokenizer")
    def test_load(self, mock_auto: MagicMock) -> None:
        from src.models.tokenizer import TokenizerLoader

        config = ModelConfig(name_or_path="test/model")
        loader = TokenizerLoader(config)

        mock_tok = MagicMock()
        mock_tok.pad_token = None
        mock_tok.eos_token = "eos"
        mock_tok.eos_token_id = 0
        mock_tok.model_max_length = 512
        mock_auto.from_pretrained.return_value = mock_tok

        tok = loader.load()
        assert tok is mock_tok
        assert tok.pad_token == "eos"

    @patch("src.models.tokenizer.AutoTokenizer")
    def test_load_with_existing_pad(self, mock_auto: MagicMock) -> None:
        from src.models.tokenizer import TokenizerLoader

        config = ModelConfig(name_or_path="test/model")
        loader = TokenizerLoader(config)

        mock_tok = MagicMock()
        mock_tok.pad_token = "PAD"
        mock_tok.pad_token_id = 1
        mock_tok.model_max_length = 2048
        mock_auto.from_pretrained.return_value = mock_tok

        tok = loader.load()
        assert tok.pad_token == "PAD"
