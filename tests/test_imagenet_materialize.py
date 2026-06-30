from __future__ import annotations

import io
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from coverstress.cli import main
from coverstress.datasets.splits import load_split_manifest
from coverstress.datasets.vision import load_vision_cache
from coverstress.datasets.vision_materialize import (
    collect_imagenet_wnids_from_folder,
    load_imagenet_class_index,
    load_imagenet_sketch_zip_images,
    load_imagenetc_tar_images,
    materialize_imagenet_sketch_bundle,
    materialize_imagenetc_bundle,
    prepare_imagenet_val_from_tar,
    write_imagenet_class_index_from_sources,
)
from coverstress.harness.run_vision_plan import run_vision_plan

WNIDS = ("n00000001", "n00000002")


def _jpeg_bytes(seed: int, *, size: int = 12) -> bytes:
    rng = np.random.default_rng(seed)
    image = Image.fromarray(rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8))
    handle = io.BytesIO()
    image.save(handle, format="JPEG")
    return handle.getvalue()


def _source_root(path: Path) -> Path:
    for class_idx, wnid in enumerate(WNIDS):
        class_dir = path / wnid
        class_dir.mkdir(parents=True, exist_ok=True)
        for sample_idx in range(4):
            (class_dir / f"source_{sample_idx}.JPEG").write_bytes(
                _jpeg_bytes(class_idx * 10 + sample_idx)
            )
    return path


def _class_index(path: Path) -> Path:
    payload = {str(idx): [wnid, f"class_{idx}"] for idx, wnid in enumerate(WNIDS)}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _imagenetc_tar(path: Path) -> Path:
    with tarfile.open(path, "w") as tar:
        for wnid_idx, wnid in enumerate(WNIDS):
            for sample_idx in range(4):
                name = f"defocus_blur/1/{wnid}/target_{sample_idx}.JPEG"
                payload = _jpeg_bytes(100 + wnid_idx * 10 + sample_idx)
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
    return path


def _imagenet_val_tar(path: Path) -> Path:
    with tarfile.open(path, "w") as tar:
        for sample_idx in range(1, 5):
            name = f"ILSVRC2012_val_{sample_idx:08d}.JPEG"
            payload = _jpeg_bytes(300 + sample_idx)
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return path


def _imagenet_devkit_tar(path: Path) -> Path:
    from scipy.io import savemat

    meta = io.BytesIO()
    synsets = np.empty(
        (len(WNIDS),),
        dtype=[("ILSVRC2012_ID", "O"), ("WNID", "O"), ("words", "O")],
    )
    for class_id, wnid in enumerate(WNIDS, start=1):
        synsets[class_id - 1] = (
            np.array([[class_id]]),
            np.array([[wnid]], dtype=object),
            np.array([[f"class_{class_id}"]], dtype=object),
        )
    savemat(meta, {"synsets": synsets})
    labels = b"1\n2\n1\n2\n"
    with tarfile.open(path, "w:gz") as tar:
        for name, payload in (
            ("ILSVRC2012_devkit_t12/data/meta.mat", meta.getvalue()),
            (
                "ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt",
                labels,
            ),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return path


def _sketch_zip(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for wnid_idx, wnid in enumerate(WNIDS):
            for sample_idx in range(4):
                archive.writestr(
                    f"sketch/{wnid}/sketch_{sample_idx}.JPEG",
                    _jpeg_bytes(200 + wnid_idx * 10 + sample_idx),
                )
    return path


def _source_counts() -> dict[str, int]:
    return {
        "source_train": 2,
        "source_tune": 2,
        "source_cal": 2,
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


def _imagenetc_plan_row(config_path: Path) -> dict:
    return {
        "experiment_id": "rq1b",
        "output_artifact": "table2",
        "method": "split",
        "dataset": "imagenetc",
        "tier": "vision",
        "task_family": "classification",
        "shift": "covariate",
        "native_intensity": 1.0,
        "intensity_label": "blur_severity_1",
        "intensity_source": "corruption_archive_severity",
        "seed": "*",
        "seed_start": 0,
        "seed_stop": 0,
        "seed_count": 1,
        "n_cal": 2,
        "base_model_id": "vision_resnet50",
        "horizon": "",
        "cell_count": 1,
        "status": "planned_not_run",
        "requires_external_data": True,
        "domain_detail": "blur",
        "source_config": str(config_path),
        "cell_plan_id": "imagenetc_fixture",
    }


def test_imagenet_class_index_and_archive_loaders(tmp_path: Path) -> None:
    class_index = load_imagenet_class_index(_class_index(tmp_path / "class_index.json"))
    images, labels, domains, sample_ids, corruptions = load_imagenetc_tar_images(
        _imagenetc_tar(tmp_path / "blur.tar"),
        class_to_idx=class_index,
        severity=1,
        corruptions=("defocus_blur",),
        image_size=8,
    )
    sketch_images, sketch_labels, sketch_domains, _ = load_imagenet_sketch_zip_images(
        _sketch_zip(tmp_path / "sketch.zip"),
        class_to_idx=class_index,
        image_size=8,
    )

    assert images.shape == (8, 8, 8, 3)
    assert labels.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert domains.tolist() == ["defocus_blur"] * 8
    assert sample_ids[0].startswith("defocus_blur/1/")
    assert corruptions == ["defocus_blur"]
    assert sketch_images.shape == (8, 8, 8, 3)
    assert sketch_labels.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert sketch_domains.tolist() == ["sketch"] * 8


def test_write_imagenet_class_index_from_sketch_zip_fixture(tmp_path: Path) -> None:
    output = write_imagenet_class_index_from_sources(
        tmp_path / "generated_class_index.json",
        sketch_archives=(_sketch_zip(tmp_path / "sketch.zip"),),
        allow_partial=True,
    )
    class_index = load_imagenet_class_index(output)
    assert class_index == {"n00000001": 0, "n00000002": 1}


def test_write_imagenet_class_index_rejects_partial_without_opt_in(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires 1000 WNIDs"):
        write_imagenet_class_index_from_sources(
            tmp_path / "generated_class_index.json",
            sketch_archives=(_sketch_zip(tmp_path / "sketch.zip"),),
        )


def test_imagenet_class_index_cli_writes_loadable_mapping(tmp_path: Path) -> None:
    output = tmp_path / "generated_class_index.json"
    exit_code = main(
        [
            "imagenet-class-index",
            "--sketch-archive",
            str(_sketch_zip(tmp_path / "sketch.zip")),
            "--output",
            str(output),
            "--allow-partial",
        ]
    )
    assert exit_code == 0
    assert load_imagenet_class_index(output) == {"n00000001": 0, "n00000002": 1}


def test_prepare_imagenet_val_from_tar_writes_wnid_tree(tmp_path: Path) -> None:
    output_root = tmp_path / "imagenet_val"
    prepared = prepare_imagenet_val_from_tar(
        _imagenet_val_tar(tmp_path / "ILSVRC2012_img_val.tar"),
        _imagenet_devkit_tar(tmp_path / "ILSVRC2012_devkit_t12.tar.gz"),
        output_root,
        max_images_per_class=1,
    )
    rerun = prepare_imagenet_val_from_tar(
        _imagenet_val_tar(tmp_path / "ILSVRC2012_img_val_again.tar"),
        _imagenet_devkit_tar(tmp_path / "ILSVRC2012_devkit_t12_again.tar.gz"),
        output_root,
        max_images_per_class=1,
    )

    assert prepared.output_root == output_root
    assert prepared.class_count == 2
    assert prepared.image_count == 2
    assert prepared.written_image_count == 2
    assert prepared.skipped_existing_count == 0
    assert rerun.written_image_count == 0
    assert rerun.skipped_existing_count == 2
    assert collect_imagenet_wnids_from_folder(output_root) == set(WNIDS)
    assert (output_root / "n00000001" / "ILSVRC2012_val_00000001.JPEG").exists()
    assert (output_root / "n00000002" / "ILSVRC2012_val_00000002.JPEG").exists()


def test_prepare_imagenet_val_cli_writes_wnid_tree(tmp_path: Path) -> None:
    output_root = tmp_path / "imagenet_val"
    exit_code = main(
        [
            "prepare-imagenet-val",
            "--image-archive",
            str(_imagenet_val_tar(tmp_path / "ILSVRC2012_img_val.tar")),
            "--devkit-archive",
            str(_imagenet_devkit_tar(tmp_path / "ILSVRC2012_devkit_t12.tar.gz")),
            "--output-root",
            str(output_root),
            "--max-images-per-class",
            "1",
        ]
    )

    assert exit_code == 0
    assert collect_imagenet_wnids_from_folder(output_root) == set(WNIDS)


def test_materialize_imagenetc_bundle_and_run_vision_plan(tmp_path: Path) -> None:
    bundle = materialize_imagenetc_bundle(
        archive=_imagenetc_tar(tmp_path / "blur.tar"),
        source_root=_source_root(tmp_path / "imagenet_val"),
        class_index_json=_class_index(tmp_path / "class_index.json"),
        base_model_id="vision_resnet50",
        severity=1,
        output_root=tmp_path / "processed",
        split_dir=tmp_path / "splits",
        archive_id="blur",
        corruptions=("defocus_blur",),
        backend="pixel_stats",
        source_counts=_source_counts(),
        target_counts=_target_counts(),
        image_size=8,
    )

    source_cache = load_vision_cache(bundle.source_cache)
    target_cache = load_vision_cache(bundle.target_cache)
    source_split = load_split_manifest(bundle.source_split_manifest)
    target_split = load_split_manifest(bundle.target_split_manifest)
    assert source_cache.y.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert target_cache.metadata["archive_id"] == "blur"
    assert target_cache.metadata["corruptions"] == ["defocus_blur"]
    assert source_split.dataset == "imagenet_val_source"
    assert target_split.dataset == "imagenetc_blur_severity_1"

    config_path = tmp_path / "imagenetc.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "source_cache": str(bundle.source_cache),
                "target_cache": str(bundle.target_cache),
                "source_split_manifest": str(bundle.source_split_manifest),
                "target_split_manifest": str(bundle.target_split_manifest),
                "min_slice_n": 1,
                "c2st_sample_n": 4,
                "allow_fixture_vision_backend": True,
                "allow_incomplete_vision_cache": True,
            }
        ),
        encoding="utf-8",
    )
    records, report = run_vision_plan(
        pd.DataFrame([_imagenetc_plan_row(config_path)]),
        output=tmp_path / "records",
    )
    assert len(records) == 1
    assert records[0].dataset == "imagenetc"
    assert report["status"].tolist() == ["ran"]


def test_materialize_imagenetc_severity_zero_uses_clean_target(
    tmp_path: Path,
) -> None:
    bundle = materialize_imagenetc_bundle(
        archive=_imagenetc_tar(tmp_path / "blur.tar"),
        source_root=_source_root(tmp_path / "imagenet_val"),
        class_index_json=_class_index(tmp_path / "class_index.json"),
        base_model_id="vision_resnet50",
        severity=0,
        output_root=tmp_path / "processed",
        split_dir=tmp_path / "splits",
        archive_id="blur",
        backend="pixel_stats",
        source_counts=_source_counts(),
        target_counts=_target_counts(),
        image_size=8,
    )
    target_cache = load_vision_cache(bundle.target_cache)
    target_split = load_split_manifest(bundle.target_split_manifest)

    assert bundle.target_cache.name == "blur_severity_0.npz"
    assert bundle.target_n == bundle.source_n
    assert target_cache.metadata["severity"] == 0
    assert target_cache.metadata["corruptions"] == ["clean"]
    assert target_cache.metadata["plan_cache_complete"] is False
    assert target_cache.groups["domain"].tolist() == ["clean"] * bundle.target_n
    assert target_split.dataset == "imagenetc_blur_severity_0"

    config_path = tmp_path / "imagenetc.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "source_cache": str(bundle.source_cache),
                "target_cache": str(bundle.target_cache),
                "source_split_manifest": str(bundle.source_split_manifest),
                "target_split_manifest": str(bundle.target_split_manifest),
                "min_slice_n": 1,
                "c2st_sample_n": 4,
                "allow_fixture_vision_backend": True,
                "allow_incomplete_vision_cache": True,
            }
        ),
        encoding="utf-8",
    )
    row = {
        **_imagenetc_plan_row(config_path),
        "native_intensity": 0.0,
        "intensity_label": "blur_severity_0",
        "cell_plan_id": "imagenetc_clean_fixture",
    }
    records, report = run_vision_plan(
        pd.DataFrame([row]),
        output=tmp_path / "records",
    )
    assert len(records) == 1
    assert records[0].native_intensity == 0.0
    assert report["status"].tolist() == ["ran"]


def test_materialize_imagenetc_reuses_existing_target_split(tmp_path: Path) -> None:
    archive = _imagenetc_tar(tmp_path / "blur.tar")
    source_root = _source_root(tmp_path / "imagenet_val")
    class_index = _class_index(tmp_path / "class_index.json")
    kwargs = {
        "archive": archive,
        "source_root": source_root,
        "class_index_json": class_index,
        "severity": 1,
        "output_root": tmp_path / "processed",
        "split_dir": tmp_path / "splits",
        "archive_id": "blur",
        "corruptions": ("defocus_blur",),
        "backend": "pixel_stats",
        "source_counts": _source_counts(),
        "target_counts": _target_counts(),
        "image_size": 8,
    }

    first = materialize_imagenetc_bundle(
        base_model_id="vision_resnet50",
        **kwargs,
    )
    first_target_fingerprint = load_split_manifest(first.target_split_manifest).fingerprint()

    second = materialize_imagenetc_bundle(
        base_model_id="vision_vit_b16",
        **kwargs,
    )

    assert second.target_split_manifest == first.target_split_manifest
    assert (
        load_split_manifest(second.target_split_manifest).fingerprint()
        == first_target_fingerprint
    )
    assert second.target_cache.name == "blur_severity_1.npz"
    assert second.target_cache.exists()


def test_materialize_imagenet_sketch_cli_writes_paths(tmp_path: Path) -> None:
    argv = [
        "materialize-imagenet-sketch",
        "--archive",
        str(_sketch_zip(tmp_path / "sketch.zip")),
        "--source-root",
        str(_source_root(tmp_path / "imagenet_val")),
        "--class-index-json",
        str(_class_index(tmp_path / "class_index.json")),
        "--base-model",
        "vision_resnet50",
        "--output-root",
        str(tmp_path / "processed"),
        "--split-dir",
        str(tmp_path / "splits"),
        "--backend",
        "pixel_stats",
        "--image-size",
        "8",
    ]
    for role, count in _source_counts().items():
        argv.extend(["--source-count", f"{role}={count}"])
    for role, count in _target_counts().items():
        argv.extend(["--target-count", f"{role}={count}"])

    assert main(argv) == 0
    assert (
        tmp_path / "processed" / "imagenet_sketch" / "vision_resnet50" / "sketch.npz"
    ).exists()
    assert (tmp_path / "splits" / "imagenet_sketch_target.npz").exists()
    target_cache = load_vision_cache(
        tmp_path / "processed" / "imagenet_sketch" / "vision_resnet50" / "sketch.npz"
    )
    assert target_cache.metadata["cache_complete"] is True
    assert target_cache.metadata["plan_cache_complete"] is False
    assert target_cache.metadata["observed_target_class_count"] == 2


def test_materialize_imagenet_sketch_reuses_existing_target_split(tmp_path: Path) -> None:
    archive = _sketch_zip(tmp_path / "sketch.zip")
    source_root = _source_root(tmp_path / "imagenet_val")
    class_index = _class_index(tmp_path / "class_index.json")
    kwargs = {
        "archive": archive,
        "source_root": source_root,
        "class_index_json": class_index,
        "output_root": tmp_path / "processed",
        "split_dir": tmp_path / "splits",
        "backend": "pixel_stats",
        "image_size": 8,
        "source_counts": _source_counts(),
        "target_counts": _target_counts(),
    }

    first = materialize_imagenet_sketch_bundle(
        base_model_id="vision_resnet50",
        **kwargs,
    )
    first_target_fingerprint = load_split_manifest(first.target_split_manifest).fingerprint()

    second = materialize_imagenet_sketch_bundle(
        base_model_id="vision_vit_b16",
        **kwargs,
    )

    assert second.target_split_manifest == first.target_split_manifest
    assert (
        load_split_manifest(second.target_split_manifest).fingerprint()
        == first_target_fingerprint
    )
    assert (
        tmp_path / "processed" / "imagenet_sketch" / "vision_vit_b16" / "sketch.npz"
    ).exists()


def test_materialize_imagenetc_cli_writes_paths(tmp_path: Path) -> None:
    argv = [
        "materialize-imagenetc",
        "--archive",
        str(_imagenetc_tar(tmp_path / "blur.tar")),
        "--source-root",
        str(_source_root(tmp_path / "imagenet_val")),
        "--class-index-json",
        str(_class_index(tmp_path / "class_index.json")),
        "--base-model",
        "vision_resnet50",
        "--severity",
        "1",
        "--archive-id",
        "blur",
        "--corruption",
        "defocus_blur",
        "--output-root",
        str(tmp_path / "processed"),
        "--split-dir",
        str(tmp_path / "splits"),
        "--backend",
        "pixel_stats",
        "--image-size",
        "8",
    ]
    for role, count in _source_counts().items():
        argv.extend(["--source-count", f"{role}={count}"])
    for role, count in _target_counts().items():
        argv.extend(["--target-count", f"{role}={count}"])

    assert main(argv) == 0
    assert (
        tmp_path / "processed" / "imagenetc" / "vision_resnet50" / "blur_severity_1.npz"
    ).exists()
    assert (tmp_path / "splits" / "imagenetc_blur_severity_1.npz").exists()


def test_materialize_imagenetc_cli_accepts_severity_zero(tmp_path: Path) -> None:
    argv = [
        "materialize-imagenetc",
        "--archive",
        str(_imagenetc_tar(tmp_path / "blur.tar")),
        "--source-root",
        str(_source_root(tmp_path / "imagenet_val")),
        "--class-index-json",
        str(_class_index(tmp_path / "class_index.json")),
        "--base-model",
        "vision_resnet50",
        "--severity",
        "0",
        "--archive-id",
        "blur",
        "--output-root",
        str(tmp_path / "processed"),
        "--split-dir",
        str(tmp_path / "splits"),
        "--backend",
        "pixel_stats",
        "--image-size",
        "8",
    ]
    for role, count in _source_counts().items():
        argv.extend(["--source-count", f"{role}={count}"])
    for role, count in _target_counts().items():
        argv.extend(["--target-count", f"{role}={count}"])

    assert main(argv) == 0
    assert (
        tmp_path / "processed" / "imagenetc" / "vision_resnet50" / "blur_severity_0.npz"
    ).exists()
    assert (tmp_path / "splits" / "imagenetc_blur_severity_0.npz").exists()
