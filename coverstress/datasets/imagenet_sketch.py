"""ImageNet-Sketch path helpers."""

from __future__ import annotations

from pathlib import Path

from coverstress.datasets.vision import VisionCache, load_imagenet_sketch_cache


def require_imagenet_sketch_root(path: str | Path) -> Path:
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"ImageNet-Sketch root not found: {root}")
    return root


def load_sketch_cache(root: str | Path) -> VisionCache:
    return load_imagenet_sketch_cache(root)
