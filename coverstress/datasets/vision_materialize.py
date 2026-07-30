"""Materialize cached vision logits/features and split manifests."""

from __future__ import annotations

import hashlib
import io
import tarfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from coverstress.datasets.splits import (
    SPLIT_ROLES,
    SplitManifest,
    build_random_split_manifest,
    load_split_manifest,
    save_split_manifest,
)
from coverstress.datasets.vision import (
    VISION_EXTRACTION_POLICY_SCHEMA,
    VisionCache,
    load_vision_cache,
    save_vision_cache,
    vision_extraction_policy_fingerprint,
)
from coverstress.utils import array_sha256

CIFAR10C_ARRAY_DIR = "CIFAR-10-C"
CIFAR10C_CORRUPTIONS = (
    "brightness",
    "contrast",
    "defocus_blur",
    "elastic_transform",
    "fog",
    "frost",
    "gaussian_blur",
    "gaussian_noise",
    "glass_blur",
    "impulse_noise",
    "jpeg_compression",
    "motion_blur",
    "pixelate",
    "saturate",
    "shot_noise",
    "snow",
    "spatter",
    "speckle_noise",
    "zoom_blur",
)
_CIFAR10_TEST_N = 10_000
_CIFAR10_TRAIN_N = 50_000


@dataclass(frozen=True)
class MaterializedVisionBundle:
    """Paths and counts produced by a cache materialization run."""

    source_cache: Path
    target_cache: Path
    source_split_manifest: Path
    target_split_manifest: Path
    source_n: int
    target_n: int
    base_model_id: str
    backend: str
    severity: int


@dataclass(frozen=True)
class MaterializedVisionSource:
    """Paths and counts from a source-only feature-cache materialization."""

    source_cache: Path
    source_split_manifest: Path
    source_n: int
    base_model_id: str
    backend: str


def _scope_metadata(
    *,
    actual_n: int,
    expected_n: int,
    cache_complete: bool,
    plan_cache_complete: bool,
    scope_reason: str,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "actual_n": int(actual_n),
        "expected_full_n": int(expected_n),
        "cache_complete": bool(cache_complete),
        "plan_cache_complete": bool(plan_cache_complete),
        "cache_scope": "full" if cache_complete else "subset",
        "plan_cache_scope": "full" if plan_cache_complete else "subset",
        "cache_scope_reason": str(scope_reason),
        **extra,
    }


def _load_npy_from_tar(archive: str | Path, member_name: str) -> NDArray[Any]:
    with tarfile.open(archive, "r") as tar:
        try:
            member = tar.getmember(member_name)
        except KeyError as exc:
            raise FileNotFoundError(f"archive member not found: {member_name}") from exc
        extracted = tar.extractfile(member)
        if extracted is None:
            raise FileNotFoundError(f"archive member is not a file: {member_name}")
        return np.load(io.BytesIO(extracted.read()), allow_pickle=False)


def load_cifar10c_labels(archive: str | Path) -> NDArray[np.int64]:
    """Load CIFAR-10-C labels from the official tar archive."""

    labels = _load_npy_from_tar(archive, f"{CIFAR10C_ARRAY_DIR}/labels.npy")
    return np.asarray(labels, dtype=np.int64)


def load_cifar10c_corruption(
    archive: str | Path,
    *,
    corruption: str,
    severity: int,
    max_samples: int | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    """Load one corruption/severity slice from CIFAR-10-C.

    CIFAR-10-C stores severities 1..5 contiguously, 10,000 examples each.
    """

    if severity not in {1, 2, 3, 4, 5}:
        raise ValueError("CIFAR-10-C corruption severities must be in {1,2,3,4,5}")
    if corruption not in CIFAR10C_CORRUPTIONS:
        raise ValueError(f"unknown CIFAR-10-C corruption: {corruption}")
    images = _load_npy_from_tar(archive, f"{CIFAR10C_ARRAY_DIR}/{corruption}.npy")
    labels = load_cifar10c_labels(archive)
    if len(images) % 5 != 0:
        raise ValueError("CIFAR-10-C corruption array length must be divisible by 5")
    per_severity_n = len(images) // 5
    start = (int(severity) - 1) * per_severity_n
    stop = int(severity) * per_severity_n
    selected_images = np.asarray(images[start:stop], dtype=np.uint8)
    if len(labels) == per_severity_n:
        selected_labels = labels.copy()
    elif len(labels) == len(images):
        selected_labels = labels[start:stop].copy()
    else:
        raise ValueError(
            "CIFAR-10-C labels length must match one severity slice or the full corruption array"
        )
    if max_samples is not None:
        limit = int(max_samples)
        if limit < 1:
            raise ValueError("max_samples must be positive")
        selected_images = selected_images[:limit]
        selected_labels = selected_labels[:limit]
    return selected_images, selected_labels


def load_clean_cifar10_npz(path: str | Path) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    """Load clean CIFAR-10 source images from a local NPZ fixture/cache."""

    with np.load(path, allow_pickle=False) as data:
        image_key = "images" if "images" in data else "x" if "x" in data else None
        label_key = "labels" if "labels" in data else "y" if "y" in data else None
        if image_key is None or label_key is None:
            raise ValueError("clean CIFAR-10 NPZ requires images/x and labels/y arrays")
        images = np.asarray(data[image_key], dtype=np.uint8)
        labels = np.asarray(data[label_key], dtype=np.int64)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError("clean CIFAR-10 images must have shape (n,h,w,3)")
    if len(images) != len(labels):
        raise ValueError("clean CIFAR-10 images and labels must share the sample axis")
    return images, labels


def load_clean_cifar10_torchvision(
    *,
    root: str | Path,
    download: bool,
    train: bool = False,
) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    """Load a clean CIFAR-10 split through TorchVision."""

    from torchvision.datasets import CIFAR10

    dataset = CIFAR10(root=str(root), train=bool(train), download=download)
    images = np.asarray(dataset.data, dtype=np.uint8)
    labels = np.asarray(dataset.targets, dtype=np.int64)
    return images, labels


def _default_source_counts(n: int) -> dict[str, int]:
    source_train = int(n * 0.5)
    source_tune = int(n * 0.15)
    source_cal = int(n * 0.2)
    c2st_pool = n - source_train - source_tune - source_cal
    return {
        "source_train": source_train,
        "source_tune": source_tune,
        "source_cal": source_cal,
        "target_adapt_unlabeled": 0,
        "c2st_pool": c2st_pool,
        "target_test": 0,
    }


def _default_target_counts(n: int) -> dict[str, int]:
    target_adapt = int(n * 0.2)
    c2st_pool = int(n * 0.2)
    target_test = n - target_adapt - c2st_pool
    return {
        "source_train": 0,
        "source_tune": 0,
        "source_cal": 0,
        "target_adapt_unlabeled": target_adapt,
        "c2st_pool": c2st_pool,
        "target_test": target_test,
    }


def _validate_counts(counts: dict[str, int], *, n: int, label: str) -> dict[str, int]:
    missing = [role for role in SPLIT_ROLES if role not in counts]
    if missing:
        raise ValueError(f"{label} counts missing roles: {missing}")
    normalized = {role: int(counts[role]) for role in SPLIT_ROLES}
    if any(value < 0 for value in normalized.values()):
        raise ValueError(f"{label} counts must be non-negative")
    total = sum(normalized.values())
    if total > n:
        raise ValueError(f"{label} counts sum to {total}, exceeding n={n}")
    return normalized


def _load_existing_split_manifest(
    path: Path,
    *,
    expected_dataset: str,
    n_total: int,
) -> SplitManifest:
    manifest = load_split_manifest(path)
    if manifest.dataset != expected_dataset:
        raise ValueError(f"existing split has unexpected dataset={manifest.dataset}")
    all_indices = np.concatenate([manifest.role(role) for role in SPLIT_ROLES])
    if len(all_indices) and (int(all_indices.min()) < 0 or int(all_indices.max()) >= n_total):
        raise ValueError(
            f"existing split indices are outside [0, {n_total}) for {expected_dataset}"
        )
    return manifest


def _pixel_stats_backend(
    images: NDArray[np.uint8],
    *,
    base_model_id: str,
    batch_size: int = 256,
    device: str = "cpu",
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any]]:
    if int(batch_size) < 1:
        raise ValueError("vision extraction batch_size must be positive")
    if str(device).split(":", 1)[0] != "cpu":
        raise ValueError("pixel_stats extraction requires a CPU device")
    values = np.asarray(images, dtype=np.float64) / 255.0
    mean = values.mean(axis=(1, 2))
    std = values.std(axis=(1, 2))
    minimum = values.min(axis=(1, 2))
    maximum = values.max(axis=(1, 2))
    features = np.concatenate([mean, std, minimum, maximum], axis=1)
    projection_seed = 11 if base_model_id == "vision_resnet50" else 17
    rng = np.random.default_rng(projection_seed)
    weights = rng.normal(scale=0.2, size=(features.shape[1], 10))
    logits = features @ weights
    policy = {
        "schema_version": VISION_EXTRACTION_POLICY_SCHEMA,
        "backend": "pixel_stats",
        "base_model_id": base_model_id,
        "resolved_weights": f"pixel_stats_projection_seed_{projection_seed}",
        "weights_sha256": array_sha256(weights),
        "batch_size": int(batch_size),
        "device_type": "cpu",
        "dtype": "float64",
        "preprocessing_id": "pixel_stats_rgb_unit_scale_v1",
        "torch_version": "not_applicable",
        "torchvision_version": "not_applicable",
        "cuda_version": "not_applicable",
        "cudnn_version": "not_applicable",
        "deterministic_algorithms": True,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "cuda_matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
    }
    return logits.astype(float), features.astype(float), {
        "backend": "pixel_stats",
        "base_model_id": base_model_id,
        "feature_dim": int(features.shape[1]),
        "logit_dim": 10,
        "extraction_policy": policy,
        "extraction_policy_fingerprint": vision_extraction_policy_fingerprint(policy),
    }


def _state_dict_sha256(state_dict: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state_dict.items()):
        digest.update(name.encode("utf-8"))
        digest.update(array_sha256(tensor.detach().cpu().numpy()).encode("ascii"))
    return digest.hexdigest()


def _resolve_torchvision_weights(
    base_model_id: str,
    weights: str,
    *,
    resnet_weights: Any,
    vit_weights: Any,
) -> tuple[Any, str]:
    requested = str(weights)
    if requested.lower() == "none":
        return None, "none"
    enum = resnet_weights if base_model_id == "vision_resnet50" else vit_weights
    if requested.lower() == "default":
        selected = enum.DEFAULT
    else:
        key = requested.split(".")[-1]
        try:
            selected = enum[key]
        except KeyError as exc:
            raise ValueError(
                f"unsupported weights={weights!r} for base_model_id={base_model_id}"
            ) from exc
    return selected, f"{enum.__name__}.{selected.name}"


def _torchvision_backend(
    images: NDArray[np.uint8],
    *,
    base_model_id: str,
    batch_size: int = 128,
    device: str = "cpu",
    weights: str = "default",
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any]]:
    import torch
    import torch.nn.functional as functional
    import torchvision
    from torchvision.models import ResNet50_Weights, ViT_B_16_Weights, resnet50, vit_b_16

    if int(batch_size) < 1:
        raise ValueError("vision extraction batch_size must be positive")
    resolved_device = torch.device(device)
    if resolved_device.type not in {"cpu", "cuda"}:
        raise ValueError("vision extraction device must be CPU or CUDA")
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA extraction was requested but CUDA is unavailable")
    torch.manual_seed(0)
    if resolved_device.type == "cuda":
        torch.cuda.manual_seed_all(0)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    selected_weights, resolved_weights = _resolve_torchvision_weights(
        base_model_id,
        weights,
        resnet_weights=ResNet50_Weights,
        vit_weights=ViT_B_16_Weights,
    )
    if base_model_id == "vision_resnet50":
        model = resnet50(weights=selected_weights)
        feature_dim = int(model.fc.in_features)
    elif base_model_id == "vision_vit_b16":
        model = vit_b_16(weights=selected_weights)
        feature_dim = int(model.hidden_dim)
    else:
        raise ValueError(f"unsupported vision base_model_id: {base_model_id}")

    model.eval()
    weights_sha256 = _state_dict_sha256(model.state_dict())
    model.to(resolved_device)
    mean = torch.tensor(
        [0.485, 0.456, 0.406], dtype=torch.float32, device=resolved_device
    )
    std = torch.tensor(
        [0.229, 0.224, 0.225], dtype=torch.float32, device=resolved_device
    )
    logits_parts: list[NDArray[np.float64]] = []
    feature_parts: list[NDArray[np.float64]] = []

    with torch.inference_mode():
        for start in range(0, len(images), int(batch_size)):
            batch = np.asarray(images[start : start + int(batch_size)], dtype=np.float32)
            tensor = (
                torch.from_numpy(batch).permute(0, 3, 1, 2).to(resolved_device) / 255.0
            )
            tensor = functional.interpolate(
                tensor,
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
            )
            tensor = (tensor - mean[None, :, None, None]) / std[None, :, None, None]
            if base_model_id == "vision_resnet50":
                x = model.conv1(tensor)
                x = model.bn1(x)
                x = model.relu(x)
                x = model.maxpool(x)
                x = model.layer1(x)
                x = model.layer2(x)
                x = model.layer3(x)
                x = model.layer4(x)
                features = torch.flatten(model.avgpool(x), 1)
                logits = model.fc(features)
            else:
                x = model._process_input(tensor)
                class_token = model.class_token.expand(x.shape[0], -1, -1)
                x = torch.cat([class_token, x], dim=1)
                x = model.encoder(x)
                features = x[:, 0]
                logits = model.heads(features)
            logits_parts.append(logits.cpu().numpy().astype(float))
            feature_parts.append(features.cpu().numpy().astype(float))

    policy = {
        "schema_version": VISION_EXTRACTION_POLICY_SCHEMA,
        "backend": "torchvision",
        "base_model_id": base_model_id,
        "resolved_weights": resolved_weights,
        "weights_sha256": weights_sha256,
        "batch_size": int(batch_size),
        "device_type": resolved_device.type,
        "dtype": "float32",
        "preprocessing_id": "torchvision_imagenet_rgb_resize224_bilinear_v1",
        "torch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "cuda_version": str(torch.version.cuda or "none"),
        "cudnn_version": str(torch.backends.cudnn.version() or "none"),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
    }
    return np.vstack(logits_parts), np.vstack(feature_parts), {
        "backend": "torchvision",
        "weights": resolved_weights,
        "base_model_id": base_model_id,
        "feature_dim": feature_dim,
        "logit_dim": 1000,
        "extraction_policy": policy,
        "extraction_policy_fingerprint": vision_extraction_policy_fingerprint(policy),
    }


def extract_vision_features(
    images: NDArray[np.uint8],
    *,
    base_model_id: str,
    backend: str,
    batch_size: int,
    device: str,
    weights: str = "default",
) -> tuple[NDArray[np.float64], NDArray[np.float64], dict[str, Any]]:
    if backend == "pixel_stats":
        return _pixel_stats_backend(
            images,
            base_model_id=base_model_id,
            batch_size=batch_size,
            device=device,
        )
    if backend == "torchvision":
        return _torchvision_backend(
            images,
            base_model_id=base_model_id,
            batch_size=batch_size,
            device=device,
            weights=weights,
        )
    raise ValueError("backend must be 'torchvision' or 'pixel_stats'")


def materialize_cifar10_training_source(
    *,
    clean_torchvision_root: str | Path,
    download_clean: bool,
    base_model_id: str,
    output_root: str | Path,
    split_dir: str | Path,
    backend: str = "torchvision",
    weights: str = "default",
    batch_size: int = 128,
    device: str = "cpu",
    seed: int = 0,
    source_counts: dict[str, int] | None = None,
    max_source_samples: int | None = None,
    overwrite: bool = False,
) -> MaterializedVisionSource:
    """Materialize the CIFAR-10 training split for fitting and calibration roles."""

    images, labels = load_clean_cifar10_torchvision(
        root=clean_torchvision_root,
        download=download_clean,
        train=True,
    )
    if max_source_samples is not None:
        limit = int(max_source_samples)
        if limit < 1:
            raise ValueError("max_source_samples must be positive")
        images = images[:limit]
        labels = labels[:limit]
    source_complete = max_source_samples is None and len(labels) == _CIFAR10_TRAIN_N
    cache_path = Path(output_root) / "cifar10c" / base_model_id / "train.npz"
    split_path = Path(split_dir) / f"cifar10c_source_train_{base_model_id}.npz"
    if cache_path.exists() and split_path.exists() and not overwrite:
        cache = load_vision_cache(cache_path)
        _load_existing_split_manifest(
            split_path,
            expected_dataset=f"cifar10c_source_train_{base_model_id}",
            n_total=cache.n,
        )
        return MaterializedVisionSource(
            source_cache=cache_path,
            source_split_manifest=split_path,
            source_n=cache.n,
            base_model_id=base_model_id,
            backend=str(cache.metadata.get("backend", backend)),
        )

    logits, features, source_meta = extract_vision_features(
        images,
        base_model_id=base_model_id,
        backend=backend,
        weights=weights,
        batch_size=batch_size,
        device=device,
    )
    cache = VisionCache(
        logits=logits,
        features=features,
        y=labels,
        sample_ids=np.asarray([f"cifar10:train:{idx}" for idx in range(len(labels))]),
        groups={"domain": np.full(len(labels), "clean_train")},
        metadata={
            **source_meta,
            "dataset": "cifar10",
            "source_domain": "clean_train",
            "cache_role": "source_train_pool",
            "task_class_count": 10,
            "head_policy": "linear_probe",
            **_scope_metadata(
                actual_n=len(labels),
                expected_n=_CIFAR10_TRAIN_N,
                cache_complete=source_complete,
                plan_cache_complete=source_complete,
                scope_reason=(
                    "full_cifar10_training_split"
                    if source_complete
                    else "cifar10_training_sample_limited"
                ),
                max_source_samples=max_source_samples,
            ),
        },
    )
    save_vision_cache(cache, cache_path, overwrite=overwrite)
    manifest = build_random_split_manifest(
        dataset=f"cifar10c_source_train_{base_model_id}",
        n_total=cache.n,
        counts=_validate_counts(
            source_counts or _default_source_counts(cache.n),
            n=cache.n,
            label="source",
        ),
        seed=int(seed),
        metadata={
            "source_cache_fingerprint": cache.scientific_fingerprint(),
            "base_model_id": base_model_id,
            "backend": backend,
            "fit_roles_fixed_across_scientific_seeds": True,
        },
    )
    save_split_manifest(manifest, split_path, overwrite=overwrite)
    return MaterializedVisionSource(
        source_cache=cache_path,
        source_split_manifest=split_path,
        source_n=cache.n,
        base_model_id=base_model_id,
        backend=backend,
    )

def _target_images_for_severity(
    *,
    archive: str | Path,
    clean_images: NDArray[np.uint8],
    clean_labels: NDArray[np.int64],
    severity: int,
    corruptions: Iterable[str],
    max_target_samples_per_corruption: int | None,
) -> tuple[NDArray[np.uint8], NDArray[np.int64], NDArray[str], NDArray[str]]:
    if severity == 0:
        images = clean_images
        labels = clean_labels
        domains = np.full(len(labels), "clean")
        sample_ids = np.asarray([f"cifar10:clean:{idx}" for idx in range(len(labels))])
        return images, labels, domains, sample_ids

    image_parts = []
    label_parts = []
    domain_parts = []
    sample_id_parts = []
    for corruption in corruptions:
        images, labels = load_cifar10c_corruption(
            archive,
            corruption=corruption,
            severity=severity,
            max_samples=max_target_samples_per_corruption,
        )
        image_parts.append(images)
        label_parts.append(labels)
        domain_parts.append(np.full(len(labels), corruption))
        sample_id_parts.append(
            np.asarray(
                [
                    f"cifar10c:{corruption}:severity_{severity}:{idx}"
                    for idx in range(len(labels))
                ]
            )
        )
    return (
        np.concatenate(image_parts, axis=0),
        np.concatenate(label_parts, axis=0),
        np.concatenate(domain_parts, axis=0),
        np.concatenate(sample_id_parts, axis=0),
    )


def materialize_cifar10c_bundle(
    *,
    archive: str | Path,
    clean_source_npz: str | Path | None,
    clean_torchvision_root: str | Path | None,
    download_clean: bool,
    base_model_id: str,
    severity: int,
    output_root: str | Path,
    split_dir: str | Path,
    corruptions: Iterable[str] = CIFAR10C_CORRUPTIONS,
    backend: str = "torchvision",
    weights: str = "default",
    batch_size: int = 128,
    device: str = "cpu",
    seed: int = 0,
    source_counts: dict[str, int] | None = None,
    target_counts: dict[str, int] | None = None,
    max_source_samples: int | None = None,
    max_target_samples_per_corruption: int | None = None,
    overwrite: bool = False,
) -> MaterializedVisionBundle:
    """Materialize source/target CIFAR-10-C caches and split manifests."""

    selected_corruptions = tuple(corruptions)
    if clean_source_npz is not None:
        clean_images, clean_labels = load_clean_cifar10_npz(clean_source_npz)
    elif clean_torchvision_root is not None:
        clean_images, clean_labels = load_clean_cifar10_torchvision(
            root=clean_torchvision_root,
            download=download_clean,
        )
    else:
        raise ValueError("clean_source_npz or clean_torchvision_root is required")

    if max_source_samples is not None:
        limit = int(max_source_samples)
        if limit < 1:
            raise ValueError("max_source_samples must be positive")
        clean_images = clean_images[:limit]
        clean_labels = clean_labels[:limit]
    source_complete = max_source_samples is None and len(clean_labels) == _CIFAR10_TEST_N

    output_root = Path(output_root)
    split_dir = Path(split_dir)
    intensity_label = f"severity_{int(severity)}"
    source_cache_path = output_root / "cifar10c" / base_model_id / "clean.npz"
    target_cache_path = output_root / "cifar10c" / base_model_id / f"{intensity_label}.npz"
    source_split_path = split_dir / "cifar10c_source.npz"
    target_split_path = split_dir / f"cifar10c_{intensity_label}.npz"

    if source_cache_path.exists() and source_split_path.exists() and not overwrite:
        source_cache = load_vision_cache(source_cache_path)
        source_manifest = _load_existing_split_manifest(
            source_split_path,
            expected_dataset="cifar10c_source",
            n_total=source_cache.n,
        )
    else:
        source_logits, source_features, source_meta = extract_vision_features(
            clean_images,
            base_model_id=base_model_id,
            backend=backend,
            weights=weights,
            batch_size=batch_size,
            device=device,
        )
        source_cache = VisionCache(
            logits=source_logits,
            features=source_features,
            y=clean_labels,
            sample_ids=np.asarray([f"cifar10:clean:{idx}" for idx in range(len(clean_labels))]),
            groups={"domain": np.full(len(clean_labels), "clean")},
            metadata={
                **source_meta,
                "dataset": "cifar10",
                "source_domain": "clean",
                "cache_role": "source",
                **_scope_metadata(
                    actual_n=len(clean_labels),
                    expected_n=_CIFAR10_TEST_N,
                    cache_complete=source_complete,
                    plan_cache_complete=source_complete,
                    scope_reason=(
                        "full_cifar10_test"
                        if source_complete
                        else "cifar10_source_sample_limited_or_nonstandard"
                    ),
                    max_source_samples=max_source_samples,
                ),
            },
        )
        save_vision_cache(source_cache, source_cache_path, overwrite=overwrite)
        source_manifest = build_random_split_manifest(
            dataset="cifar10c_source",
            n_total=len(source_cache.y),
            counts=_validate_counts(
                source_counts or _default_source_counts(len(source_cache.y)),
                n=len(source_cache.y),
                label="source",
            ),
            seed=seed,
            metadata={
                "source_cache_fingerprint": source_cache.scientific_fingerprint(),
                "base_model_id": base_model_id,
                "backend": backend,
            },
        )
        if source_split_path.exists() and not overwrite:
            source_manifest = _load_existing_split_manifest(
                source_split_path,
                expected_dataset="cifar10c_source",
                n_total=source_cache.n,
            )
        else:
            save_split_manifest(source_manifest, source_split_path, overwrite=overwrite)

    target_images, target_labels, target_domains, target_sample_ids = _target_images_for_severity(
        archive=archive,
        clean_images=clean_images,
        clean_labels=clean_labels,
        severity=int(severity),
        corruptions=selected_corruptions,
        max_target_samples_per_corruption=max_target_samples_per_corruption,
    )
    if int(severity) == 0:
        expected_target_n = _CIFAR10_TEST_N
        target_complete = source_complete
        target_plan_complete = source_complete
        target_scope_reason = (
            "full_clean_cifar10_test"
            if target_plan_complete
            else "clean_cifar10_target_sample_limited_or_nonstandard"
        )
    else:
        expected_target_n = len(selected_corruptions) * _CIFAR10_TEST_N
        all_corruptions = set(selected_corruptions) == set(CIFAR10C_CORRUPTIONS)
        target_complete = (
            max_target_samples_per_corruption is None
            and len(target_labels) == expected_target_n
        )
        target_plan_complete = target_complete and all_corruptions
        target_scope_reason = (
            "full_cifar10c_all_corruptions"
            if target_plan_complete
            else "cifar10c_target_sample_limited_or_corruption_subset"
        )
    target_logits, target_features, target_meta = extract_vision_features(
        target_images,
        base_model_id=base_model_id,
        backend=backend,
        weights=weights,
        batch_size=batch_size,
        device=device,
    )
    target_cache = VisionCache(
        logits=target_logits,
        features=target_features,
        y=target_labels,
        sample_ids=target_sample_ids,
        groups={"domain": target_domains},
        metadata={
            **target_meta,
            "dataset": "cifar10c",
            "severity": int(severity),
            "corruptions": list(selected_corruptions),
            "cache_role": "target",
            **_scope_metadata(
                actual_n=len(target_labels),
                expected_n=expected_target_n,
                cache_complete=target_complete,
                plan_cache_complete=target_plan_complete,
                scope_reason=target_scope_reason,
                max_target_samples_per_corruption=max_target_samples_per_corruption,
                expected_corruption_count=len(CIFAR10C_CORRUPTIONS),
                observed_corruption_count=len(selected_corruptions),
            ),
        },
    )
    save_vision_cache(target_cache, target_cache_path, overwrite=overwrite)

    if target_split_path.exists() and not overwrite:
        target_manifest = _load_existing_split_manifest(
            target_split_path,
            expected_dataset=f"cifar10c_{intensity_label}",
            n_total=target_cache.n,
        )
    else:
        target_manifest = build_random_split_manifest(
            dataset=f"cifar10c_{intensity_label}",
            n_total=len(target_cache.y),
            counts=_validate_counts(
                target_counts or _default_target_counts(len(target_cache.y)),
                n=len(target_cache.y),
                label="target",
            ),
            seed=seed,
            metadata={
                "target_cache_fingerprint": target_cache.scientific_fingerprint(),
                "base_model_id": base_model_id,
                "backend": backend,
                "severity": int(severity),
            },
        )
        save_split_manifest(target_manifest, target_split_path, overwrite=overwrite)
    return MaterializedVisionBundle(
        source_cache=source_cache_path,
        target_cache=target_cache_path,
        source_split_manifest=source_split_path,
        target_split_manifest=target_split_path,
        source_n=len(source_cache.y),
        target_n=len(target_cache.y),
        base_model_id=base_model_id,
        backend=backend,
        severity=int(severity),
    )
