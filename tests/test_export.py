"""Tests for export modules (adapter and merge)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.export.adapter import AdapterExporter, export_adapter


class TestAdapterExporter:
    def test_init(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exporter = AdapterExporter(output_dir=tmp)
            assert Path(tmp).exists()

    def test_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exporter = AdapterExporter(output_dir=tmp)

            mock_model = MagicMock()
            mock_model.save_pretrained = MagicMock()
            mock_model.tokenizer = MagicMock()
            mock_model.tokenizer.save_pretrained = MagicMock()

            path = exporter.export(mock_model, adapter_name="test_adapter")
            assert Path(path).exists()
            assert "test_adapter" in path
            mock_model.save_pretrained.assert_called_once()

    def test_export_no_tokenizer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exporter = AdapterExporter(output_dir=tmp)

            mock_model = MagicMock()
            mock_model.save_pretrained = MagicMock()
            mock_model.tokenizer = None

            path = exporter.export(mock_model, adapter_name="no_tok", save_tokenizer=True)
            assert Path(path).exists()

    def test_get_adapter_info(self) -> None:
        mock_model = MagicMock()
        mock_config = MagicMock()
        mock_config.r = 8
        mock_config.lora_alpha = 16
        mock_config.lora_dropout = 0.05
        mock_config.target_modules = ["q_proj", "v_proj"]
        mock_model.peft_config = {"default": mock_config}
        mock_model.parameters.return_value = iter([MagicMock(numel=lambda: 1000, requires_grad=True)])

        info = AdapterExporter.get_adapter_info(mock_model)
        assert info["r"] == 8
        assert info["lora_alpha"] == 16
        assert info["trainable_params"] == 1000

    def test_export_adapter_convenience(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mock_model = MagicMock()
            mock_model.save_pretrained = MagicMock()
            mock_model.tokenizer = None

            path = export_adapter(mock_model, output_dir=tmp)
            assert Path(path).exists()


class TestPushToHub:
    def test_push_success(self) -> None:
        from src.export.adapter import push_to_hub
        mock_model = MagicMock()
        push_to_hub(mock_model, "test/repo")
        mock_model.push_to_hub.assert_called_once_with("test/repo", use_auth_token=None)

    def test_push_failure(self) -> None:
        from src.export.adapter import push_to_hub
        mock_model = MagicMock()
        mock_model.push_to_hub.side_effect = Exception("auth error")
        push_to_hub(mock_model, "test/repo")
