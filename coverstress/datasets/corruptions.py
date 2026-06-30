"""Vision corruption dataset path helpers."""

from __future__ import annotations

from pathlib import Path

from coverstress.datasets.vision import VisionCache, load_corruption_cache


def require_corruption_root(path: str | Path) -> Path:
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"corruption dataset root not found: {root}")
    return root


def load_cifar10c_cache(
    root: str | Path,
    *,
    corruption: str,
    severity: int,
) -> VisionCache:
    return load_corruption_cache(
        root,
        dataset="cifar10c",
        corruption=corruption,
        severity=severity,
    )


def load_imagenetc_cache(
    root: str | Path,
    *,
    corruption: str,
    severity: int,
) -> VisionCache:
    return load_corruption_cache(
        root,
        dataset="imagenetc",
        corruption=corruption,
        severity=severity,
    )
