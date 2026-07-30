"""Vision cache loaders and licensed-path guards."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from coverstress.utils import array_sha256, scientific_metadata, stable_hash

VISION_EXTRACTION_POLICY_SCHEMA = "vision_extraction_policy_v1"
_EXTRACTION_POLICY_FIELDS = {
    "schema_version",
    "backend",
    "base_model_id",
    "resolved_weights",
    "weights_sha256",
    "batch_size",
    "device_type",
    "dtype",
    "preprocessing_id",
    "torch_version",
    "torchvision_version",
    "cuda_version",
    "cudnn_version",
    "deterministic_algorithms",
    "cudnn_deterministic",
    "cudnn_benchmark",
    "cuda_matmul_allow_tf32",
    "cudnn_allow_tf32",
}


def validate_vision_extraction_policy(policy: Any) -> dict[str, Any]:
    """Validate and normalize a versioned vision-extraction policy."""

    if not isinstance(policy, dict):
        raise ValueError("missing_extraction_policy")
    missing = sorted(_EXTRACTION_POLICY_FIELDS - set(policy))
    if missing:
        raise ValueError("missing_extraction_policy_fields:" + ",".join(missing))
    unexpected = sorted(set(policy) - _EXTRACTION_POLICY_FIELDS)
    if unexpected:
        if any(
            key.lower().endswith(("_path", "_root", "_dir"))
            or key.lower() in {"cache_path", "source_cache", "target_cache"}
            for key in unexpected
        ):
            raise ValueError("path_bearing_extraction_policy")
        raise ValueError("unexpected_extraction_policy_fields:" + ",".join(unexpected))
    normalized = {key: policy[key] for key in sorted(_EXTRACTION_POLICY_FIELDS)}
    if normalized["schema_version"] != VISION_EXTRACTION_POLICY_SCHEMA:
        raise ValueError("unsupported_extraction_policy_schema")
    if int(normalized["batch_size"]) < 1:
        raise ValueError("invalid_extraction_batch_size")
    if str(normalized["device_type"]) not in {"cpu", "cuda"}:
        raise ValueError("invalid_extraction_device_type")
    if not str(normalized["weights_sha256"]):
        raise ValueError("missing_weights_sha256")
    return normalized


def vision_extraction_policy_fingerprint(policy: Any) -> str:
    normalized = validate_vision_extraction_policy(policy)
    return stable_hash(normalized, length=24)


@dataclass(frozen=True)
class VisionCache:
    """Cached logits/features from a vision backbone."""

    logits: NDArray[np.float64]
    features: NDArray[np.float64]
    y: NDArray[np.int64]
    sample_ids: NDArray[Any]
    groups: dict[str, NDArray[Any]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.y)
        if self.logits.shape[0] != n or self.features.shape[0] != n:
            raise ValueError("logits, features, and y must share the sample axis")
        if len(self.sample_ids) != n:
            raise ValueError("sample_ids must share the sample axis")
        for name, values in self.groups.items():
            if len(values) != n:
                raise ValueError(f"group '{name}' must share the sample axis")

    @property
    def n(self) -> int:
        return int(len(self.y))

    def take(self, indices: NDArray[np.int64]) -> VisionCache:
        idx = np.asarray(indices, dtype=np.int64)
        return VisionCache(
            logits=self.logits[idx],
            features=self.features[idx],
            y=self.y[idx],
            sample_ids=self.sample_ids[idx],
            groups={name: values[idx] for name, values in self.groups.items()},
            metadata=self.metadata,
        )

    def scientific_fingerprint(self) -> str:
        """Return a path-independent identity for the exact cached content."""

        payload = {
            "schema_version": "vision_cache_fingerprint_v1",
            "logits_sha256": array_sha256(self.logits),
            "features_sha256": array_sha256(self.features),
            "labels_sha256": array_sha256(self.y),
            "sample_ids_sha256": array_sha256(self.sample_ids),
            "groups_sha256": {
                name: array_sha256(values) for name, values in sorted(self.groups.items())
            },
            "metadata": scientific_metadata(self.metadata),
        }
        return stable_hash(payload, length=24)


def require_imagenet_val_root(path: str | Path | None) -> Path:
    """Validate user-supplied licensed ImageNet validation root."""

    if path is None or str(path).strip().lower() in {"", "none", "null"}:
        raise ValueError("ImageNet validation root must be supplied by the licensed user")
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"ImageNet validation root not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"ImageNet validation root is not a directory: {root}")
    return root


def load_vision_cache(path: str | Path) -> VisionCache:
    """Load a local `.npz` cache with logits, features, labels, and optional groups."""

    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"vision cache not found: {source}")
    with np.load(source, allow_pickle=False) as data:
        if "logits" not in data or "features" not in data:
            raise ValueError("vision cache requires 'logits' and 'features' arrays")
        label_key = "y" if "y" in data else "labels" if "labels" in data else None
        if label_key is None:
            raise ValueError("vision cache requires 'y' or 'labels' array")
        logits = data["logits"].astype(float)
        features = data["features"].astype(float)
        y = data[label_key].astype(np.int64)
        sample_ids = (
            data["sample_ids"]
            if "sample_ids" in data
            else np.asarray([f"{source.stem}:{idx}" for idx in range(len(y))])
        )
        groups: dict[str, NDArray[Any]] = {}
        for key in data.files:
            if key.startswith("group_"):
                groups[key.removeprefix("group_")] = data[key]
        metadata = json.loads(str(data["metadata_json"].item())) if "metadata_json" in data else {}
    return VisionCache(
        logits=logits,
        features=features,
        y=y,
        sample_ids=sample_ids,
        groups=groups,
        metadata={**metadata, "cache_path": str(source)},
    )


def load_vision_cache_metadata(path: str | Path) -> dict[str, Any]:
    """Load cache metadata without materializing logits/features arrays."""

    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"vision cache not found: {source}")
    with np.load(source, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata_json"].item())) if "metadata_json" in data else {}
    return {**metadata, "cache_path": str(source)}


def save_vision_cache(
    cache: VisionCache,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write a deterministic `.npz` cache for smoke fixtures and generated caches."""

    target = Path(path)
    if target.exists() and not overwrite:
        raise FileExistsError(f"vision cache already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, NDArray[Any]] = {
        "logits": np.asarray(cache.logits, dtype=float),
        "features": np.asarray(cache.features, dtype=float),
        "y": np.asarray(cache.y, dtype=np.int64),
        "sample_ids": np.asarray(cache.sample_ids),
        "metadata_json": np.asarray(json.dumps(cache.metadata, sort_keys=True)),
    }
    payload.update({f"group_{name}": np.asarray(values) for name, values in cache.groups.items()})
    np.savez_compressed(target, **payload)
    return target


def _candidate_cache_paths(root: Path, *parts: str) -> list[Path]:
    joined = "_".join(part for part in parts if part)
    return [
        root / f"{joined}.npz",
        root.joinpath(*parts).with_suffix(".npz") if parts else root,
        root.joinpath(*parts, "cache.npz") if parts else root / "cache.npz",
    ]


def load_corruption_cache(
    root: str | Path,
    *,
    dataset: str,
    corruption: str,
    severity: int,
) -> VisionCache:
    """Load a CIFAR-10-C/ImageNet-C cache for one corruption severity."""

    base = Path(root)
    for path in _candidate_cache_paths(base, str(dataset), str(corruption), str(severity)):
        if path.exists():
            cache = load_vision_cache(path)
            return VisionCache(
                logits=cache.logits,
                features=cache.features,
                y=cache.y,
                sample_ids=cache.sample_ids,
                groups={
                    **cache.groups,
                    "domain": np.asarray(
                        cache.groups.get(
                            "domain",
                            np.full(cache.n, f"{dataset}:{corruption}:{severity}"),
                        )
                    ),
                },
                metadata={
                    **cache.metadata,
                    "dataset": dataset,
                    "corruption": corruption,
                    "severity": int(severity),
                },
            )
    raise FileNotFoundError(
        "corruption cache not found; checked "
        + ", ".join(
            str(path)
            for path in _candidate_cache_paths(
                base,
                str(dataset),
                str(corruption),
                str(severity),
            )
        )
    )


def load_imagenet_sketch_cache(root: str | Path) -> VisionCache:
    """Load a cached ImageNet-Sketch target-domain cache."""

    base = Path(root)
    candidates = [
        base if base.suffix == ".npz" else base / "imagenet_sketch.npz",
        base / "cache.npz",
    ]
    for path in candidates:
        if path.exists():
            cache = load_vision_cache(path)
            return VisionCache(
                logits=cache.logits,
                features=cache.features,
                y=cache.y,
                sample_ids=cache.sample_ids,
                groups={
                    **cache.groups,
                    "domain": np.asarray(
                        cache.groups.get("domain", np.full(cache.n, "sketch"))
                    ),
                },
                metadata={
                    **cache.metadata,
                    "dataset": "imagenet_sketch",
                    "target_domain": "sketch",
                },
            )
    raise FileNotFoundError(
        "ImageNet-Sketch cache not found; checked "
        + ", ".join(str(path) for path in candidates)
    )
