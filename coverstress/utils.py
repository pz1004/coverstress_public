"""Small utilities for deterministic configs, hashes, and JSON output."""

from __future__ import annotations

import hashlib
import importlib
import json
import warnings
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def to_builtin(value: Any) -> Any:
    """Convert dataclasses and numpy values to JSON-safe Python values."""

    if is_dataclass(value):
        return to_builtin(asdict(value))
    if isinstance(value, dict):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def stable_json_dumps(value: Any) -> str:
    return json.dumps(to_builtin(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def stable_hash(value: Any, *, length: int = 16) -> str:
    digest = hashlib.blake2b(stable_json_dumps(value).encode("utf-8"), digest_size=16).hexdigest()
    return digest[:length]


def array_sha256(value: NDArray[Any]) -> str:
    """Hash an array by dtype, shape, and exact C-contiguous bytes."""

    array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(stable_json_dumps(list(array.shape)).encode("utf-8"))
    if array.dtype.kind in {"O", "U", "S"}:
        digest.update(stable_json_dumps(array.tolist()).encode("utf-8"))
    else:
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def scientific_metadata(value: Any) -> Any:
    """Remove operational paths before computing a scientific identity."""

    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            lowered = key.lower()
            if lowered in {"cache_path", "source_cache", "target_cache"}:
                continue
            if lowered.endswith(("_path", "_root", "_dir", "_manifest")):
                continue
            cleaned[key] = scientific_metadata(item)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [scientific_metadata(item) for item in value]
    if isinstance(value, Path):
        raise ValueError("operational paths cannot enter scientific metadata")
    return to_builtin(value)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"YAML file must contain a mapping: {path}")
    return data


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    ensure_dir(target.parent)
    target.write_text(
        json.dumps(to_builtin(value), sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def config_hash(config: dict[str, Any]) -> str:
    """Hash scientific configuration independently of operational locations."""

    return stable_hash(scientific_metadata(config), length=16)


def cell_id(parts: dict[str, Any]) -> str:
    """Identify a scientific cell independently of its workspace location."""

    return stable_hash(scientific_metadata(parts), length=20)


def split_id(role: str, *, seed: int, n: int, dataset: str, rho: float | None = None) -> str:
    return stable_hash(
        {"role": role, "seed": seed, "n": n, "dataset": dataset, "rho": rho}, length=16
    )


def lib_versions(modules: list[str] | None = None) -> dict[str, str]:
    names = modules or [
        "numpy",
        "scipy",
        "sklearn",
        "pandas",
        "yaml",
        "xgboost",
        "mapie",
        "crepes",
        "torch",
        "torchvision",
        "torchcp",
    ]
    versions: dict[str, str] = {}
    for name in names:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                module = importlib.import_module(name)
        except Exception:
            versions[name] = "not-installed"
            continue
        versions[name] = str(getattr(module, "__version__", "unknown"))
    return versions
