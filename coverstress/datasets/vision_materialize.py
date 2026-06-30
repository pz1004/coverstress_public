"""Materialize cached vision logits/features and split manifests."""

from __future__ import annotations

import io
import json
import re
import tarfile
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from coverstress.datasets.splits import (
    SPLIT_ROLES,
    SplitManifest,
    build_random_split_manifest,
    load_split_manifest,
    save_split_manifest,
)
from coverstress.datasets.vision import VisionCache, load_vision_cache, save_vision_cache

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
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPEG", ".JPG", ".PNG"}
_CIFAR10_TEST_N = 10_000
_IMAGENET_CLASS_COUNT = 1_000
_IMAGENET_VAL_PER_CLASS = 50
_IMAGENET_SKETCH_PER_CLASS = 50
_IMAGENET_VAL_NAME_RE = re.compile(r"^ILSVRC2012_val_(\d{8})\.JPEG$", re.IGNORECASE)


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
class PreparedImageNetValRoot:
    """Summary for an ImageNet validation folder preparation run."""

    output_root: Path
    class_count: int
    image_count: int
    written_image_count: int
    skipped_existing_count: int
    max_images_per_class: int | None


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


def load_imagenet_class_index(path: str | Path) -> dict[str, int]:
    """Load a WNID-to-logit-index mapping.

    Accepted JSON formats:
    - Keras/Torch-compatible ``{"0": ["n01440764", "tench"], ...}``
    - direct ``{"n01440764": 0, ...}``
    """

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    mapping: dict[str, int] = {}
    for key, value in payload.items():
        if isinstance(value, (list, tuple)) and value:
            mapping[str(value[0])] = int(key)
        elif isinstance(value, int):
            mapping[str(key)] = int(value)
        else:
            raise ValueError("class-index JSON must map WNIDs to class indices")
    if not mapping:
        raise ValueError("class-index mapping must not be empty")
    return mapping


def _imagenet_class_index_payload(wnids: Iterable[str]) -> dict[str, list[str]]:
    unique = sorted({str(wnid) for wnid in wnids if str(wnid).startswith("n")})
    return {str(idx): [wnid, wnid] for idx, wnid in enumerate(unique)}


def write_imagenet_class_index(
    output: str | Path,
    *,
    wnids: Iterable[str],
    expected_class_count: int = _IMAGENET_CLASS_COUNT,
    allow_partial: bool = False,
) -> Path:
    """Write a Keras/Torch-compatible ImageNet WNID class-index JSON file."""

    payload = _imagenet_class_index_payload(wnids)
    if not allow_partial and len(payload) != int(expected_class_count):
        raise ValueError(
            f"ImageNet class index requires {expected_class_count} WNIDs, "
            f"observed {len(payload)}; use allow_partial only for fixtures"
        )
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def collect_imagenet_wnids_from_folder(root: str | Path) -> set[str]:
    """Collect WNID directory names from an ImageNet-style source root."""

    base = Path(root)
    if not base.exists():
        raise FileNotFoundError(f"ImageNet source root not found: {base}")
    return {path.name for path in base.iterdir() if path.is_dir() and path.name.startswith("n")}


def collect_imagenet_wnids_from_imagenetc_tar(archive: str | Path) -> set[str]:
    """Collect WNIDs from an ImageNet-C archive without extracting images."""

    wnids: set[str] = set()
    with tarfile.open(archive, "r") as tar:
        for member in tar:
            if not member.isfile() or not _is_image_path(member.name):
                continue
            parts = Path(member.name).parts
            if len(parts) >= 4 and parts[2].startswith("n"):
                wnids.add(parts[2])
    return wnids


def collect_imagenet_wnids_from_sketch_zip(archive: str | Path) -> set[str]:
    """Collect WNIDs from an ImageNet-Sketch zip without decoding images."""

    wnids: set[str] = set()
    with zipfile.ZipFile(archive) as zip_file:
        for info in zip_file.infolist():
            if info.is_dir() or not _is_image_path(info.filename):
                continue
            parts = Path(info.filename).parts
            if len(parts) < 2:
                continue
            wnid = parts[1] if parts[0] == "sketch" else parts[0]
            if wnid.startswith("n"):
                wnids.add(wnid)
    return wnids


def write_imagenet_class_index_from_sources(
    output: str | Path,
    *,
    source_roots: Iterable[str | Path] = (),
    imagenetc_archives: Iterable[str | Path] = (),
    sketch_archives: Iterable[str | Path] = (),
    expected_class_count: int = _IMAGENET_CLASS_COUNT,
    allow_partial: bool = False,
) -> Path:
    """Write an ImageNet class-index JSON from WNIDs seen in local data sources."""

    wnids: set[str] = set()
    for root in source_roots:
        wnids.update(collect_imagenet_wnids_from_folder(root))
    for archive in imagenetc_archives:
        wnids.update(collect_imagenet_wnids_from_imagenetc_tar(archive))
    for archive in sketch_archives:
        wnids.update(collect_imagenet_wnids_from_sketch_zip(archive))
    if not wnids:
        raise ValueError("no ImageNet WNIDs found in the provided sources")
    return write_imagenet_class_index(
        output,
        wnids=wnids,
        expected_class_count=expected_class_count,
        allow_partial=allow_partial,
    )


def _read_tar_member_bytes(archive: tarfile.TarFile, suffix: str) -> bytes:
    matches = [
        member
        for member in archive.getmembers()
        if member.isfile() and member.name.endswith(suffix)
    ]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected exactly one devkit member ending with {suffix!r}, "
            f"observed {len(matches)}"
        )
    extracted = archive.extractfile(matches[0])
    if extracted is None:
        raise FileNotFoundError(f"devkit member is not extractable: {matches[0].name}")
    return extracted.read()


def _mat_scalar(value: Any) -> Any:
    array = np.asarray(value)
    while isinstance(array, np.ndarray) and array.shape == (1,):
        array = array[0]
    if isinstance(array, np.ndarray) and array.shape == ():
        return array.item()
    return value


def _synset_field(synset: Any, field: str) -> Any:
    if hasattr(synset, field):
        return _mat_scalar(getattr(synset, field))
    if isinstance(synset, np.void) and synset.dtype.names and field in synset.dtype.names:
        return _mat_scalar(synset[field])
    if isinstance(synset, dict) and field in synset:
        return _mat_scalar(synset[field])
    raise ValueError(f"ImageNet devkit synset is missing field {field!r}")


def load_imagenet_devkit_ground_truth(
    devkit_archive: str | Path,
) -> tuple[list[int], dict[int, str]]:
    """Load ImageNet validation labels and ILSVRC class-id to WNID mapping.

    The official validation archive is flat, so the devkit ground-truth file maps
    each ``ILSVRC2012_val_XXXXXXXX.JPEG`` index to a 1-based ILSVRC class id.
    ``meta.mat`` maps those class ids to WNIDs.
    """

    from scipy.io import loadmat

    with tarfile.open(devkit_archive, "r:*") as tar:
        label_text = _read_tar_member_bytes(
            tar, "data/ILSVRC2012_validation_ground_truth.txt"
        ).decode("utf-8")
        meta_payload = _read_tar_member_bytes(tar, "data/meta.mat")
    labels = [
        int(line.strip())
        for line in label_text.splitlines()
        if line.strip()
    ]
    if not labels:
        raise ValueError("ImageNet validation ground-truth file is empty")
    mat = loadmat(io.BytesIO(meta_payload), squeeze_me=True, struct_as_record=False)
    if "synsets" not in mat:
        raise ValueError("ImageNet devkit meta.mat is missing the synsets array")
    class_to_wnid: dict[int, str] = {}
    for synset in np.ravel(mat["synsets"]):
        class_id = int(_synset_field(synset, "ILSVRC2012_ID"))
        wnid = str(_synset_field(synset, "WNID"))
        if class_id >= 1 and wnid.startswith("n"):
            class_to_wnid[class_id] = wnid
    missing = sorted(set(labels) - set(class_to_wnid))
    if missing:
        preview = ", ".join(str(item) for item in missing[:5])
        raise ValueError(f"ImageNet devkit is missing WNIDs for class IDs: {preview}")
    return labels, class_to_wnid


def _imagenet_val_index_from_name(path: str) -> int | None:
    match = _IMAGENET_VAL_NAME_RE.match(Path(path).name)
    if match is None:
        return None
    return int(match.group(1))


def prepare_imagenet_val_from_tar(
    image_archive: str | Path,
    devkit_archive: str | Path,
    output_root: str | Path,
    *,
    max_images_per_class: int | None = None,
    overwrite: bool = False,
) -> PreparedImageNetValRoot:
    """Prepare a WNID-folder ImageNet validation root from official archives."""

    if max_images_per_class is not None and int(max_images_per_class) < 1:
        raise ValueError("max_images_per_class must be positive")
    labels, class_to_wnid = load_imagenet_devkit_ground_truth(devkit_archive)
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    per_class_counts: dict[str, int] = {}
    written = 0
    skipped_existing = 0
    with tarfile.open(image_archive, "r:*") as tar:
        members = [
            member
            for member in tar.getmembers()
            if member.isfile() and _imagenet_val_index_from_name(member.name) is not None
        ]
        sorted_members = sorted(
            members,
            key=lambda item: _imagenet_val_index_from_name(item.name) or 0,
        )
        for member in sorted_members:
            image_idx = _imagenet_val_index_from_name(member.name)
            if image_idx is None or image_idx < 1 or image_idx > len(labels):
                continue
            class_id = labels[image_idx - 1]
            wnid = class_to_wnid[class_id]
            count = per_class_counts.get(wnid, 0)
            if max_images_per_class is not None and count >= int(max_images_per_class):
                continue
            target = root / wnid / Path(member.name).name
            target.parent.mkdir(parents=True, exist_ok=True)
            per_class_counts[wnid] = count + 1
            if target.exists() and not overwrite:
                skipped_existing += 1
                continue
            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            target.write_bytes(extracted.read())
            written += 1
    image_count = sum(1 for _ in root.glob("n*/ILSVRC2012_val_*.JPEG"))
    return PreparedImageNetValRoot(
        output_root=root,
        class_count=len(collect_imagenet_wnids_from_folder(root)),
        image_count=image_count,
        written_image_count=written,
        skipped_existing_count=skipped_existing,
        max_images_per_class=max_images_per_class,
    )


def _is_image_path(path: str) -> bool:
    return Path(path).suffix in IMAGE_EXTENSIONS


def _decode_image_bytes(payload: bytes, *, image_size: int) -> NDArray[np.uint8]:
    with Image.open(io.BytesIO(payload)) as image:
        rgb = image.convert("RGB")
        if image_size > 0:
            rgb = rgb.resize((int(image_size), int(image_size)))
        return np.asarray(rgb, dtype=np.uint8)


def load_imagenet_folder_images(
    root: str | Path,
    *,
    class_to_idx: dict[str, int],
    image_size: int = 224,
    max_samples_per_class: int | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.int64], NDArray[str], NDArray[str]]:
    """Load an ImageNet-style folder tree with WNID class directories."""

    base = Path(root)
    if not base.exists():
        raise FileNotFoundError(f"ImageNet source root not found: {base}")
    image_parts: list[NDArray[np.uint8]] = []
    labels: list[int] = []
    domains: list[str] = []
    sample_ids: list[str] = []
    class_dirs = [path for path in sorted(base.iterdir()) if path.is_dir()]
    if not class_dirs:
        raise ValueError(f"ImageNet source root has no WNID class directories: {base}")
    for class_dir in class_dirs:
        wnid = class_dir.name
        if wnid not in class_to_idx:
            continue
        files = [path for path in sorted(class_dir.iterdir()) if _is_image_path(path.name)]
        if max_samples_per_class is not None:
            files = files[: int(max_samples_per_class)]
        for path in files:
            image_parts.append(
                _decode_image_bytes(path.read_bytes(), image_size=image_size)
            )
            labels.append(int(class_to_idx[wnid]))
            domains.append("imagenet_val")
            sample_ids.append(str(path.relative_to(base)))
    if not image_parts:
        raise ValueError(f"no source images matched the class-index mapping under {base}")
    return (
        np.stack(image_parts, axis=0),
        np.asarray(labels, dtype=np.int64),
        np.asarray(domains),
        np.asarray(sample_ids),
    )


def load_imagenetc_tar_images(
    archive: str | Path,
    *,
    class_to_idx: dict[str, int],
    severity: int,
    corruptions: Iterable[str] | None = None,
    image_size: int = 224,
    max_samples_per_class: int | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.int64], NDArray[str], NDArray[str], list[str]]:
    """Load selected ImageNet-C images from a corruption-category tar archive."""

    if int(severity) not in {1, 2, 3, 4, 5}:
        raise ValueError("ImageNet-C severity must be in {1,2,3,4,5}")
    selected_corruptions = None if corruptions is None else {str(item) for item in corruptions}
    per_class_counts: dict[tuple[str, str], int] = {}
    image_parts: list[NDArray[np.uint8]] = []
    labels: list[int] = []
    domains: list[str] = []
    sample_ids: list[str] = []
    observed_corruptions: set[str] = set()
    with tarfile.open(archive, "r") as tar:
        for member in tar:
            if not member.isfile() or not _is_image_path(member.name):
                continue
            parts = Path(member.name).parts
            if len(parts) < 4:
                continue
            corruption, raw_severity, wnid = parts[0], parts[1], parts[2]
            if raw_severity != str(int(severity)):
                continue
            if selected_corruptions is not None and corruption not in selected_corruptions:
                continue
            if wnid not in class_to_idx:
                continue
            key = (corruption, wnid)
            count = per_class_counts.get(key, 0)
            if max_samples_per_class is not None and count >= int(max_samples_per_class):
                continue
            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            image_parts.append(
                _decode_image_bytes(extracted.read(), image_size=image_size)
            )
            labels.append(int(class_to_idx[wnid]))
            domains.append(corruption)
            sample_ids.append(member.name)
            per_class_counts[key] = count + 1
            observed_corruptions.add(corruption)
    if not image_parts:
        raise ValueError("no ImageNet-C images matched the requested archive/severity/classes")
    return (
        np.stack(image_parts, axis=0),
        np.asarray(labels, dtype=np.int64),
        np.asarray(domains),
        np.asarray(sample_ids),
        sorted(observed_corruptions),
    )


def load_imagenet_sketch_zip_images(
    archive: str | Path,
    *,
    class_to_idx: dict[str, int],
    image_size: int = 224,
    max_samples_per_class: int | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.int64], NDArray[str], NDArray[str]]:
    """Load ImageNet-Sketch images from the official zip archive."""

    per_class_counts: dict[str, int] = {}
    image_parts: list[NDArray[np.uint8]] = []
    labels: list[int] = []
    domains: list[str] = []
    sample_ids: list[str] = []
    with zipfile.ZipFile(archive) as zip_file:
        for info in sorted(zip_file.infolist(), key=lambda item: item.filename):
            if info.is_dir() or not _is_image_path(info.filename):
                continue
            parts = Path(info.filename).parts
            if len(parts) < 3:
                continue
            wnid = parts[1] if parts[0] == "sketch" else parts[0]
            if wnid not in class_to_idx:
                continue
            count = per_class_counts.get(wnid, 0)
            if max_samples_per_class is not None and count >= int(max_samples_per_class):
                continue
            image_parts.append(
                _decode_image_bytes(zip_file.read(info), image_size=image_size)
            )
            labels.append(int(class_to_idx[wnid]))
            domains.append("sketch")
            sample_ids.append(info.filename)
            per_class_counts[wnid] = count + 1
    if not image_parts:
        raise ValueError("no ImageNet-Sketch images matched the class-index mapping")
    return (
        np.stack(image_parts, axis=0),
        np.asarray(labels, dtype=np.int64),
        np.asarray(domains),
        np.asarray(sample_ids),
    )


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
) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    """Load the clean CIFAR-10 test split through TorchVision."""

    from torchvision.datasets import CIFAR10

    dataset = CIFAR10(root=str(root), train=False, download=download)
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
    del batch_size, device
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
    return logits.astype(float), features.astype(float), {
        "backend": "pixel_stats",
        "base_model_id": base_model_id,
        "feature_dim": int(features.shape[1]),
        "logit_dim": 10,
    }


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
    from torchvision.models import ResNet50_Weights, ViT_B_16_Weights, resnet50, vit_b_16

    if base_model_id == "vision_resnet50":
        selected_weights = None if weights == "none" else ResNet50_Weights.DEFAULT
        model = resnet50(weights=selected_weights)
        feature_dim = int(model.fc.in_features)
    elif base_model_id == "vision_vit_b16":
        selected_weights = None if weights == "none" else ViT_B_16_Weights.DEFAULT
        model = vit_b_16(weights=selected_weights)
        feature_dim = int(model.hidden_dim)
    else:
        raise ValueError(f"unsupported vision base_model_id: {base_model_id}")

    model.eval()
    model.to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device)
    logits_parts: list[NDArray[np.float64]] = []
    feature_parts: list[NDArray[np.float64]] = []

    with torch.inference_mode():
        for start in range(0, len(images), int(batch_size)):
            batch = np.asarray(images[start : start + int(batch_size)], dtype=np.float32)
            tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).to(device) / 255.0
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

    return np.vstack(logits_parts), np.vstack(feature_parts), {
        "backend": "torchvision",
        "weights": weights,
        "base_model_id": base_model_id,
        "feature_dim": feature_dim,
        "logit_dim": 1000,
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
                "source_cache": str(source_cache_path),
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
                "target_cache": str(target_cache_path),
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


def _materialize_imagenet_source(
    *,
    source_root: str | Path,
    class_to_idx: dict[str, int],
    base_model_id: str,
    output_root: str | Path,
    split_dir: str | Path,
    backend: str,
    weights: str,
    batch_size: int,
    device: str,
    seed: int,
    source_counts: dict[str, int] | None,
    image_size: int,
    max_source_samples_per_class: int | None,
    overwrite: bool,
) -> tuple[Path, Path, int]:
    output_root = Path(output_root)
    split_dir = Path(split_dir)
    source_cache_path = output_root / "imagenet_val" / base_model_id / "clean.npz"
    source_split_path = split_dir / "imagenet_val_source.npz"

    if source_cache_path.exists() and not overwrite:
        source_cache = load_vision_cache(source_cache_path)
    else:
        images, labels, domains, sample_ids = load_imagenet_folder_images(
            source_root,
            class_to_idx=class_to_idx,
            image_size=image_size,
            max_samples_per_class=max_source_samples_per_class,
        )
        class_count = len(class_to_idx)
        expected_selected_n = class_count * _IMAGENET_VAL_PER_CLASS
        expected_plan_n = _IMAGENET_CLASS_COUNT * _IMAGENET_VAL_PER_CLASS
        cache_complete = (
            max_source_samples_per_class is None
            and len(labels) == expected_selected_n
        )
        plan_cache_complete = (
            cache_complete
            and class_count == _IMAGENET_CLASS_COUNT
            and len(labels) == expected_plan_n
        )
        logits, features, metadata = extract_vision_features(
            images,
            base_model_id=base_model_id,
            backend=backend,
            weights=weights,
            batch_size=batch_size,
            device=device,
        )
        source_cache = VisionCache(
            logits=logits,
            features=features,
            y=labels,
            sample_ids=sample_ids,
            groups={"domain": domains},
            metadata={
                **metadata,
                "dataset": "imagenet_val",
                "source_domain": "imagenet_val",
                "cache_role": "source",
                "source_root": str(source_root),
                "image_size": int(image_size),
                **_scope_metadata(
                    actual_n=len(labels),
                    expected_n=expected_plan_n,
                    cache_complete=cache_complete,
                    plan_cache_complete=plan_cache_complete,
                    scope_reason=(
                        "full_imagenet_val"
                        if plan_cache_complete
                        else "imagenet_val_class_or_sample_subset"
                    ),
                    class_count=class_count,
                    expected_plan_class_count=_IMAGENET_CLASS_COUNT,
                    max_source_samples_per_class=max_source_samples_per_class,
                ),
            },
        )
        save_vision_cache(source_cache, source_cache_path, overwrite=overwrite)

    if source_split_path.exists() and not overwrite:
        source_manifest = load_split_manifest(source_split_path)
        if source_manifest.dataset != "imagenet_val_source":
            raise ValueError(
                f"existing ImageNet source split has unexpected dataset={source_manifest.dataset}"
            )
    else:
        source_manifest = build_random_split_manifest(
            dataset="imagenet_val_source",
            n_total=len(source_cache.y),
            counts=_validate_counts(
                source_counts or _default_source_counts(len(source_cache.y)),
                n=len(source_cache.y),
                label="source",
            ),
            seed=seed,
            metadata={
                "source_cache": str(source_cache_path),
                "source_root": str(source_root),
                "backend": backend,
            },
        )
        save_split_manifest(source_manifest, source_split_path, overwrite=overwrite)
    return source_cache_path, source_split_path, len(source_cache.y)


def materialize_imagenetc_bundle(
    *,
    archive: str | Path,
    source_root: str | Path,
    class_index_json: str | Path,
    base_model_id: str,
    severity: int,
    output_root: str | Path,
    split_dir: str | Path,
    archive_id: str | None = None,
    corruptions: Iterable[str] | None = None,
    backend: str = "torchvision",
    weights: str = "default",
    batch_size: int = 128,
    device: str = "cpu",
    seed: int = 0,
    source_counts: dict[str, int] | None = None,
    target_counts: dict[str, int] | None = None,
    image_size: int = 224,
    max_source_samples_per_class: int | None = None,
    max_target_samples_per_class: int | None = None,
    overwrite: bool = False,
) -> MaterializedVisionBundle:
    """Materialize ImageNet-C target caches from a corruption-category tar archive."""

    class_to_idx = load_imagenet_class_index(class_index_json)
    archive_id = archive_id or Path(archive).stem
    intensity_label = f"{archive_id}_severity_{int(severity)}"
    source_cache_path, source_split_path, source_n = _materialize_imagenet_source(
        source_root=source_root,
        class_to_idx=class_to_idx,
        base_model_id=base_model_id,
        output_root=output_root,
        split_dir=split_dir,
        backend=backend,
        weights=weights,
        batch_size=batch_size,
        device=device,
        seed=seed,
        source_counts=source_counts,
        image_size=image_size,
        max_source_samples_per_class=max_source_samples_per_class,
        overwrite=overwrite,
    )
    output_root = Path(output_root)
    split_dir = Path(split_dir)
    target_cache_path = output_root / "imagenetc" / base_model_id / f"{intensity_label}.npz"
    target_split_path = split_dir / f"imagenetc_{intensity_label}.npz"
    if int(severity) == 0:
        source_cache = load_vision_cache(source_cache_path)
        expected_plan_n = _IMAGENET_CLASS_COUNT * _IMAGENET_VAL_PER_CLASS
        cache_complete = bool(source_cache.metadata.get("cache_complete", False))
        plan_cache_complete = bool(source_cache.metadata.get("plan_cache_complete", False))
        target_cache = VisionCache(
            logits=source_cache.logits,
            features=source_cache.features,
            y=source_cache.y,
            sample_ids=np.asarray(
                [
                    f"imagenetc:{archive_id}:severity_0:{idx}"
                    for idx in range(source_cache.n)
                ]
            ),
            groups={"domain": np.full(source_cache.n, "clean")},
            metadata={
                "backend": source_cache.metadata.get("backend", backend),
                "weights": source_cache.metadata.get("weights", weights),
                "base_model_id": base_model_id,
                "feature_dim": source_cache.metadata.get("feature_dim"),
                "logit_dim": source_cache.metadata.get("logit_dim"),
                "dataset": "imagenetc",
                "archive_id": archive_id,
                "severity": 0,
                "corruptions": ["clean"],
                "cache_role": "target",
                "source_cache": str(source_cache_path),
                "image_size": int(image_size),
                **_scope_metadata(
                    actual_n=source_cache.n,
                    expected_n=expected_plan_n,
                    cache_complete=cache_complete,
                    plan_cache_complete=plan_cache_complete,
                    scope_reason=(
                        "full_clean_imagenet_val_as_imagenetc_target"
                        if plan_cache_complete
                        else "clean_imagenet_val_target_class_or_sample_subset"
                    ),
                    class_count=len(class_to_idx),
                    expected_plan_class_count=_IMAGENET_CLASS_COUNT,
                    max_target_samples_per_class=max_source_samples_per_class,
                ),
            },
        )
        save_vision_cache(target_cache, target_cache_path, overwrite=overwrite)
        if target_split_path.exists() and not overwrite:
            target_manifest = _load_existing_split_manifest(
                target_split_path,
                expected_dataset=f"imagenetc_{intensity_label}",
                n_total=target_cache.n,
            )
        else:
            target_manifest = build_random_split_manifest(
                dataset=f"imagenetc_{intensity_label}",
                n_total=len(target_cache.y),
                counts=_validate_counts(
                    target_counts or _default_target_counts(len(target_cache.y)),
                    n=len(target_cache.y),
                    label="target",
                ),
                seed=seed,
                metadata={
                    "target_cache": str(target_cache_path),
                    "archive_id": archive_id,
                    "severity": int(severity),
                    "backend": backend,
                },
            )
            save_split_manifest(target_manifest, target_split_path, overwrite=overwrite)
        return MaterializedVisionBundle(
            source_cache=source_cache_path,
            target_cache=target_cache_path,
            source_split_manifest=source_split_path,
            target_split_manifest=target_split_path,
            source_n=source_n,
            target_n=len(target_cache.y),
            base_model_id=base_model_id,
            backend=backend,
            severity=int(severity),
        )
    images, labels, domains, sample_ids, observed_corruptions = load_imagenetc_tar_images(
        archive,
        class_to_idx=class_to_idx,
        severity=severity,
        corruptions=corruptions,
        image_size=image_size,
        max_samples_per_class=max_target_samples_per_class,
    )
    class_count = len(class_to_idx)
    expected_selected_n = (
        len(observed_corruptions) * class_count * _IMAGENET_VAL_PER_CLASS
    )
    expected_plan_n = (
        len(observed_corruptions) * _IMAGENET_CLASS_COUNT * _IMAGENET_VAL_PER_CLASS
    )
    cache_complete = (
        bool(observed_corruptions)
        and max_target_samples_per_class is None
        and len(labels) == expected_selected_n
    )
    plan_cache_complete = (
        cache_complete
        and corruptions is None
        and class_count == _IMAGENET_CLASS_COUNT
        and len(labels) == expected_plan_n
    )
    logits, features, metadata = extract_vision_features(
        images,
        base_model_id=base_model_id,
        backend=backend,
        weights=weights,
        batch_size=batch_size,
        device=device,
    )
    target_cache = VisionCache(
        logits=logits,
        features=features,
        y=labels,
        sample_ids=sample_ids,
        groups={"domain": domains},
        metadata={
            **metadata,
            "dataset": "imagenetc",
            "archive_id": archive_id,
            "severity": int(severity),
            "corruptions": observed_corruptions,
            "cache_role": "target",
            "image_size": int(image_size),
            **_scope_metadata(
                actual_n=len(labels),
                expected_n=expected_plan_n,
                cache_complete=cache_complete,
                plan_cache_complete=plan_cache_complete,
                scope_reason=(
                    "full_imagenetc_archive"
                    if plan_cache_complete
                    else "imagenetc_class_sample_or_corruption_subset"
                ),
                class_count=class_count,
                expected_plan_class_count=_IMAGENET_CLASS_COUNT,
                observed_corruption_count=len(observed_corruptions),
                explicit_corruption_subset=corruptions is not None,
                max_target_samples_per_class=max_target_samples_per_class,
            ),
        },
    )
    save_vision_cache(target_cache, target_cache_path, overwrite=overwrite)
    if target_split_path.exists() and not overwrite:
        target_manifest = _load_existing_split_manifest(
            target_split_path,
            expected_dataset=f"imagenetc_{intensity_label}",
            n_total=target_cache.n,
        )
    else:
        target_manifest = build_random_split_manifest(
            dataset=f"imagenetc_{intensity_label}",
            n_total=len(target_cache.y),
            counts=_validate_counts(
                target_counts or _default_target_counts(len(target_cache.y)),
                n=len(target_cache.y),
                label="target",
            ),
            seed=seed,
            metadata={
                "target_cache": str(target_cache_path),
                "archive_id": archive_id,
                "severity": int(severity),
                "backend": backend,
            },
        )
        save_split_manifest(target_manifest, target_split_path, overwrite=overwrite)
    return MaterializedVisionBundle(
        source_cache=source_cache_path,
        target_cache=target_cache_path,
        source_split_manifest=source_split_path,
        target_split_manifest=target_split_path,
        source_n=source_n,
        target_n=len(target_cache.y),
        base_model_id=base_model_id,
        backend=backend,
        severity=int(severity),
    )


def materialize_imagenet_sketch_bundle(
    *,
    archive: str | Path,
    source_root: str | Path,
    class_index_json: str | Path,
    base_model_id: str,
    output_root: str | Path,
    split_dir: str | Path,
    backend: str = "torchvision",
    weights: str = "default",
    batch_size: int = 128,
    device: str = "cpu",
    seed: int = 0,
    source_counts: dict[str, int] | None = None,
    target_counts: dict[str, int] | None = None,
    image_size: int = 224,
    max_source_samples_per_class: int | None = None,
    max_target_samples_per_class: int | None = None,
    overwrite: bool = False,
) -> MaterializedVisionBundle:
    """Materialize ImageNet-Sketch target cache from the official zip archive."""

    class_to_idx = load_imagenet_class_index(class_index_json)
    source_cache_path, source_split_path, source_n = _materialize_imagenet_source(
        source_root=source_root,
        class_to_idx=class_to_idx,
        base_model_id=base_model_id,
        output_root=output_root,
        split_dir=split_dir,
        backend=backend,
        weights=weights,
        batch_size=batch_size,
        device=device,
        seed=seed,
        source_counts=source_counts,
        image_size=image_size,
        max_source_samples_per_class=max_source_samples_per_class,
        overwrite=overwrite,
    )
    images, labels, domains, sample_ids = load_imagenet_sketch_zip_images(
        archive,
        class_to_idx=class_to_idx,
        image_size=image_size,
        max_samples_per_class=max_target_samples_per_class,
    )
    class_count = len(class_to_idx)
    observed_target_class_count = int(len(np.unique(labels)))
    expected_plan_n = _IMAGENET_CLASS_COUNT * _IMAGENET_SKETCH_PER_CLASS
    cache_complete = (
        max_target_samples_per_class is None
        and observed_target_class_count == class_count
        and len(labels) >= class_count
    )
    plan_cache_complete = (
        cache_complete
        and class_count == _IMAGENET_CLASS_COUNT
        and observed_target_class_count == _IMAGENET_CLASS_COUNT
    )
    logits, features, metadata = extract_vision_features(
        images,
        base_model_id=base_model_id,
        backend=backend,
        weights=weights,
        batch_size=batch_size,
        device=device,
    )
    output_root = Path(output_root)
    split_dir = Path(split_dir)
    target_cache_path = output_root / "imagenet_sketch" / base_model_id / "sketch.npz"
    target_split_path = split_dir / "imagenet_sketch_target.npz"
    target_cache = VisionCache(
        logits=logits,
        features=features,
        y=labels,
        sample_ids=sample_ids,
        groups={"domain": domains},
        metadata={
            **metadata,
            "dataset": "imagenet_sketch",
            "target_domain": "sketch",
            "cache_role": "target",
            "image_size": int(image_size),
            **_scope_metadata(
                actual_n=len(labels),
                expected_n=expected_plan_n,
                cache_complete=cache_complete,
                plan_cache_complete=plan_cache_complete,
                scope_reason=(
                    "full_imagenet_sketch"
                    if plan_cache_complete
                    else "imagenet_sketch_class_or_sample_subset"
                ),
                class_count=class_count,
                observed_target_class_count=observed_target_class_count,
                expected_plan_class_count=_IMAGENET_CLASS_COUNT,
                expected_min_samples_per_class=_IMAGENET_SKETCH_PER_CLASS,
                max_target_samples_per_class=max_target_samples_per_class,
            ),
        },
    )
    save_vision_cache(target_cache, target_cache_path, overwrite=overwrite)
    if target_split_path.exists() and not overwrite:
        target_manifest = _load_existing_split_manifest(
            target_split_path,
            expected_dataset="imagenet_sketch_target",
            n_total=target_cache.n,
        )
    else:
        target_manifest = build_random_split_manifest(
            dataset="imagenet_sketch_target",
            n_total=len(target_cache.y),
            counts=_validate_counts(
                target_counts or _default_target_counts(len(target_cache.y)),
                n=len(target_cache.y),
                label="target",
            ),
            seed=seed,
            metadata={
                "target_cache": str(target_cache_path),
                "target_domain": "sketch",
                "backend": backend,
            },
        )
        save_split_manifest(target_manifest, target_split_path, overwrite=overwrite)
    return MaterializedVisionBundle(
        source_cache=source_cache_path,
        target_cache=target_cache_path,
        source_split_manifest=source_split_path,
        target_split_manifest=target_split_path,
        source_n=source_n,
        target_n=len(target_cache.y),
        base_model_id=base_model_id,
        backend=backend,
        severity=1,
    )
