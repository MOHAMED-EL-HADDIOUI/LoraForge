"""Additional tests for io utilities."""

from __future__ import annotations

import tempfile
from pathlib import Path

from src.utils.io import gpu_info, git_commit_hash


class TestGpuInfo:
    def test_returns_dict(self) -> None:
        info = gpu_info()
        assert isinstance(info, dict)
        assert "platform" in info
        assert "python" in info
        assert "cuda_available" in info


class TestGitCommitHash:
    def test_returns_string(self) -> None:
        result = git_commit_hash()
        assert isinstance(result, str)

    def test_nonexistent_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = git_commit_hash(tmp)
            assert result == "unknown"
