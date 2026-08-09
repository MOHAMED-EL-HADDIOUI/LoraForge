"""Filesystem and environment I/O helpers."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Any, cast

import yaml


def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (and parents) if missing and return it."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Any, path: str | Path) -> None:
    """Write ``obj`` to ``path`` as JSON."""
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)


def load_json(path: str | Path) -> Any:
    """Read JSON from ``path``."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_yaml(obj: Any, path: str | Path) -> None:
    """Write ``obj`` to ``path`` as YAML (preserving Pydantic models)."""
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(_to_plain(obj), fh, sort_keys=False, allow_unicode=True)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read YAML config from ``path``."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return cast("dict[str, Any]", yaml.safe_load(fh))


def _to_plain(obj: Any) -> Any:
    """Recursively convert Pydantic / enums to plain structures for YAML."""
    if hasattr(obj, "model_dump"):
        return _to_plain(obj.model_dump())
    if isinstance(obj, dict):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, Enum := __import__("enum").Enum) and isinstance(obj, Enum):
        return obj.value
    return obj


def file_hash(path: str | Path, algo: str = "sha256") -> str:
    """Compute a hash of a file's bytes."""
    h = hashlib.new(algo)
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_hash(texts: list[str], algo: str = "sha256") -> str:
    """Deterministic hash of a list of texts (order-insensitive set hash)."""
    h = hashlib.new(algo)
    for line in sorted(texts):
        h.update(line.encode("utf-8"))
    return h.hexdigest()


def git_commit_hash(repo_root: str | Path = ".") -> str:
    """Return the current git commit hash, or 'unknown' if unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def gpu_info() -> dict[str, Any]:
    """Collect GPU metadata, gracefully degrading when no GPU exists."""
    info: dict[str, Any] = {"platform": platform.platform(), "python": platform.python_version()}
    try:
        import torch

        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda_version"] = torch.version.cuda
            info["device_count"] = torch.cuda.device_count()
            info["devices"] = [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ]
            info["compute_capability"] = [
                torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())
            ]
    except Exception:
        info["cuda_available"] = False
    return info


def environment_metadata() -> dict[str, Any]:
    """Collect pip package versions for reproducibility logs."""
    import importlib.metadata as md

    packages = [
        "torch",
        "transformers",
        "peft",
        "trl",
        "datasets",
        "accelerate",
        "bitsandbytes",
        "evaluate",
        "scikit-learn",
        "pandas",
        "numpy",
        "pydantic",
    ]
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = md.version(pkg)
        except Exception:
            versions[pkg] = "not-installed"
    return versions
