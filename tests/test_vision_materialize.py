from __future__ import annotations

import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from coverstress.cli import main
from coverstress.datasets.splits import load_split_manifest
from coverstress.datasets.vision import load_vision_cache
from coverstress.datasets.vision_materialize import (
    load_cifar10c_corruption,
    materialize_cifar10c_bundle,
)
from coverstress.harness.run_vision_plan import run_vision_plan


def _npy_bytes(array: np.ndarray) -> bytes:
    handle = io.BytesIO()
    np.save(handle, array)
    return handle.getvalue()


def _add_npy(tar: tarfile.TarFile, name: str, array: np.ndarray) -> None:
    payload = _npy_bytes(array)
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    tar.addfile(info, io.BytesIO(payload))


def _tiny_cifar10c_tar(path: Path) -> Path:
    labels = np.asarray([0, 1, 2, 3, 4, 5], dtype=np.int64)
    base = np.arange(5 * len(labels) * 4 * 4 * 3, dtype=np.uint8).reshape(
        5 * len(labels),
        4,
        4,
        3,
    )
    with tarfile.open(path, "w") as tar:
        _add_npy(tar, "CIFAR-10-C/labels.npy", labels)
        _add_npy(tar, "CIFAR-10-C/brightness.npy", base)
        _add_npy(tar, "CIFAR-10-C/fog.npy", base + np.uint8(3))
    return path


def _tiny_cifar10c_tar_with_full_labels(path: Path) -> Path:
    per_severity_labels = np.asarray([0, 1, 2, 3, 4, 5], dtype=np.int64)
    labels = np.tile(per_severity_labels, 5)
    base = np.arange(len(labels) * 4 * 4 * 3, dtype=np.uint8).reshape(
        len(labels),
        4,
        4,
        3,
    )
    with tarfile.open(path, "w") as tar:
        _add_npy(tar, "CIFAR-10-C/labels.npy", labels)
        _add_npy(tar, "CIFAR-10-C/brightness.npy", base)
    return path


def _clean_source_npz(path: Path) -> Path:
    images = np.arange(10 * 4 * 4 * 3, dtype=np.uint8).reshape(10, 4, 4, 3)
    labels = np.asarray([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int64)
    np.savez_compressed(path, images=images, labels=labels)
    return path


def _source_counts() -> dict[str, int]:
    return {
        "source_train": 3,
        "source_tune": 2,
        "source_cal": 3,
        "target_adapt_unlabeled": 0,
        "c2st_pool": 2,
        "target_test": 0,
    }


def _target_counts() -> dict[str, int]:
    return {
        "source_train": 0,
        "source_tune": 0,
        "source_cal": 0,
        "target_adapt_unlabeled": 2,
        "c2st_pool": 2,
        "target_test": 4,
    }


def _plan_row(config_path: Path) -> dict:
    return {
        "experiment_id": "rq1b",
        "output_artifact": "table2",
        "method": "split",
        "dataset": "cifar10c",
        "tier": "vision",
        "task_family": "classification",
        "shift": "covariate",
        "native_intensity": 1.0,
        "intensity_label": "severity_1",
        "intensity_source": "corruption_severity",
        "seed": "*",
        "seed_start": 0,
        "seed_stop": 0,
        "seed_count": 1,
        "n_cal": 3,
        "base_model_id": "vision_resnet50",
        "horizon": "",
        "cell_count": 1,
        "status": "planned_not_run",
        "requires_external_data": True,
        "domain_detail": "cifar10c_all_corruptions",
        "source_config": str(config_path),
        "cell_plan_id": "vision_materialized_fixture",
    }


def test_load_cifar10c_corruption_reads_severity_slice(tmp_path: Path) -> None:
    archive = _tiny_cifar10c_tar(tmp_path / "CIFAR-10-C.tar")

    images, labels = load_cifar10c_corruption(
        archive,
        corruption="brightness",
        severity=2,
        max_samples=2,
    )

    assert images.shape == (2, 4, 4, 3)
    assert labels.tolist() == [0, 1]
    assert int(images[0, 0, 0, 0]) == int((6 * 4 * 4 * 3) % 256)


def test_load_cifar10c_corruption_handles_full_length_labels(tmp_path: Path) -> None:
    archive = _tiny_cifar10c_tar_with_full_labels(tmp_path / "CIFAR-10-C.tar")

    images, labels = load_cifar10c_corruption(
        archive,
        corruption="brightness",
        severity=2,
    )

    assert images.shape == (6, 4, 4, 3)
    assert labels.tolist() == [0, 1, 2, 3, 4, 5]
    assert int(images[0, 0, 0, 0]) == int((6 * 4 * 4 * 3) % 256)


def test_materialize_cifar10c_bundle_and_run_vision_plan(tmp_path: Path) -> None:
    bundle = materialize_cifar10c_bundle(
        archive=_tiny_cifar10c_tar(tmp_path / "CIFAR-10-C.tar"),
        clean_source_npz=_clean_source_npz(tmp_path / "clean.npz"),
        clean_torchvision_root=None,
        download_clean=False,
        base_model_id="vision_resnet50",
        severity=1,
        output_root=tmp_path / "processed",
        split_dir=tmp_path / "splits",
        corruptions=("brightness", "fog"),
        backend="pixel_stats",
        source_counts=_source_counts(),
        target_counts=_target_counts(),
        max_target_samples_per_corruption=4,
    )
    source_cache = load_vision_cache(bundle.source_cache)
    target_cache = load_vision_cache(bundle.target_cache)
    source_split = load_split_manifest(bundle.source_split_manifest)
    target_split = load_split_manifest(bundle.target_split_manifest)

    assert bundle.source_n == 10
    assert bundle.target_n == 8
    assert source_cache.metadata["backend"] == "pixel_stats"
    assert target_cache.groups["domain"].tolist() == ["brightness"] * 4 + ["fog"] * 4
    assert len(source_split.role("source_cal")) == 3
    assert len(target_split.role("target_test")) == 4

    config_path = tmp_path / "cifar10c.yaml"
    config = {
        "source_cache": str(bundle.source_cache),
        "target_cache": str(bundle.target_cache),
        "source_split_manifest": str(bundle.source_split_manifest),
        "target_split_manifest": str(bundle.target_split_manifest),
        "min_slice_n": 1,
        "c2st_sample_n": 8,
        "allow_fixture_vision_backend": True,
        "allow_incomplete_vision_cache": True,
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    records, report = run_vision_plan(
        pd.DataFrame([_plan_row(config_path)]),
        output=tmp_path / "records",
    )

    assert len(records) == 1
    assert records[0].n_cal == 3
    assert records[0].domain_detail == "cifar10c_all_corruptions"
    assert report["status"].tolist() == ["ran"]


def test_materialize_cifar10c_reuses_existing_splits_for_new_base_model(
    tmp_path: Path,
) -> None:
    archive = _tiny_cifar10c_tar(tmp_path / "CIFAR-10-C.tar")
    clean = _clean_source_npz(tmp_path / "clean.npz")
    output_root = tmp_path / "processed"
    split_dir = tmp_path / "splits"

    first = materialize_cifar10c_bundle(
        archive=archive,
        clean_source_npz=clean,
        clean_torchvision_root=None,
        download_clean=False,
        base_model_id="vision_resnet50",
        severity=1,
        output_root=output_root,
        split_dir=split_dir,
        corruptions=("brightness", "fog"),
        backend="pixel_stats",
        source_counts=_source_counts(),
        target_counts=_target_counts(),
        max_target_samples_per_corruption=4,
    )
    source_fingerprint = load_split_manifest(first.source_split_manifest).fingerprint()
    target_fingerprint = load_split_manifest(first.target_split_manifest).fingerprint()

    second = materialize_cifar10c_bundle(
        archive=archive,
        clean_source_npz=clean,
        clean_torchvision_root=None,
        download_clean=False,
        base_model_id="vision_vit_b16",
        severity=1,
        output_root=output_root,
        split_dir=split_dir,
        corruptions=("brightness", "fog"),
        backend="pixel_stats",
        source_counts=_source_counts(),
        target_counts=_target_counts(),
        max_target_samples_per_corruption=4,
    )

    assert second.source_cache.name == "clean.npz"
    assert "vision_vit_b16" in second.source_cache.parts
    assert "vision_vit_b16" in second.target_cache.parts
    assert load_split_manifest(second.source_split_manifest).fingerprint() == source_fingerprint
    assert load_split_manifest(second.target_split_manifest).fingerprint() == target_fingerprint


def test_run_vision_plan_rejects_pixel_stats_without_explicit_opt_in(tmp_path: Path) -> None:
    bundle = materialize_cifar10c_bundle(
        archive=_tiny_cifar10c_tar(tmp_path / "CIFAR-10-C.tar"),
        clean_source_npz=_clean_source_npz(tmp_path / "clean.npz"),
        clean_torchvision_root=None,
        download_clean=False,
        base_model_id="vision_resnet50",
        severity=1,
        output_root=tmp_path / "processed",
        split_dir=tmp_path / "splits",
        corruptions=("brightness", "fog"),
        backend="pixel_stats",
        source_counts=_source_counts(),
        target_counts=_target_counts(),
        max_target_samples_per_corruption=4,
    )
    config_path = tmp_path / "cifar10c.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "source_cache": str(bundle.source_cache),
                "target_cache": str(bundle.target_cache),
                "source_split_manifest": str(bundle.source_split_manifest),
                "target_split_manifest": str(bundle.target_split_manifest),
                "min_slice_n": 1,
                "c2st_sample_n": 8,
            }
        ),
        encoding="utf-8",
    )

    records, report = run_vision_plan(
        pd.DataFrame([_plan_row(config_path)]),
        output=tmp_path / "records",
    )

    assert records == []
    assert report["status"].tolist() == ["skipped"]
    assert report["reason"].tolist() == ["fixture_backend_not_allowed"]


def test_materialize_cifar10c_cli_writes_fixture_paths(tmp_path: Path) -> None:
    archive = _tiny_cifar10c_tar(tmp_path / "CIFAR-10-C.tar")
    clean = _clean_source_npz(tmp_path / "clean.npz")
    source_count_args = [f"{role}={count}" for role, count in _source_counts().items()]
    target_count_args = [f"{role}={count}" for role, count in _target_counts().items()]
    argv = [
        "materialize-cifar10c",
        "--archive",
        str(archive),
        "--clean-source-npz",
        str(clean),
        "--base-model",
        "vision_resnet50",
        "--severity",
        "1",
        "--output-root",
        str(tmp_path / "processed"),
        "--split-dir",
        str(tmp_path / "splits"),
        "--corruption",
        "brightness",
        "--corruption",
        "fog",
        "--backend",
        "pixel_stats",
        "--max-target-samples-per-corruption",
        "4",
    ]
    for entry in source_count_args:
        argv.extend(["--source-count", entry])
    for entry in target_count_args:
        argv.extend(["--target-count", entry])

    assert main(argv) == 0
    assert (tmp_path / "processed" / "cifar10c" / "vision_resnet50" / "clean.npz").exists()
    assert (
        tmp_path / "processed" / "cifar10c" / "vision_resnet50" / "severity_1.npz"
    ).exists()
    assert (tmp_path / "splits" / "cifar10c_source.npz").exists()
    assert (tmp_path / "splits" / "cifar10c_severity_1.npz").exists()


def test_materialize_reuses_existing_source_cache_across_severities(tmp_path: Path) -> None:
    archive = _tiny_cifar10c_tar(tmp_path / "CIFAR-10-C.tar")
    clean = _clean_source_npz(tmp_path / "clean.npz")
    first = materialize_cifar10c_bundle(
        archive=archive,
        clean_source_npz=clean,
        clean_torchvision_root=None,
        download_clean=False,
        base_model_id="vision_resnet50",
        severity=1,
        output_root=tmp_path / "processed",
        split_dir=tmp_path / "splits",
        corruptions=("brightness",),
        backend="pixel_stats",
        source_counts=_source_counts(),
        target_counts={
            **_target_counts(),
            "target_adapt_unlabeled": 1,
            "c2st_pool": 1,
            "target_test": 2,
        },
        max_target_samples_per_corruption=4,
    )
    second = materialize_cifar10c_bundle(
        archive=archive,
        clean_source_npz=clean,
        clean_torchvision_root=None,
        download_clean=False,
        base_model_id="vision_resnet50",
        severity=2,
        output_root=tmp_path / "processed",
        split_dir=tmp_path / "splits",
        corruptions=("brightness",),
        backend="pixel_stats",
        target_counts={
            **_target_counts(),
            "target_adapt_unlabeled": 1,
            "c2st_pool": 1,
            "target_test": 2,
        },
        max_target_samples_per_corruption=4,
    )

    assert second.source_cache == first.source_cache
    assert second.source_split_manifest == first.source_split_manifest
    assert second.target_cache.name == "severity_2.npz"
