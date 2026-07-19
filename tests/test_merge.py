"""Tests for model merging."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.export.merge import ModelMerger


class TestModelMerger:
    def test_init(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            merger = ModelMerger(output_dir=tmp)
            assert Path(tmp).exists()

    def test_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            merger = ModelMerger(output_dir=tmp)

            mock_base = MagicMock()
            mock_peft_model = MagicMock()
            mock_merged = MagicMock()
            mock_merged.save_pretrained = MagicMock()
            mock_merged.to.return_value = mock_merged  # chain .to() back to self

            with patch("src.export.merge.PeftModel") as mock_peft:
                mock_peft.from_pretrained.return_value = mock_peft_model
                mock_peft_model.merge_and_unload.return_value = mock_merged

                path = merger.merge(mock_base, "fake_adapter", model_name="test_model")
                assert "test_model" in path
                mock_merged.save_pretrained.assert_called_once()
