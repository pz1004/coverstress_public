from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from coverstress.basemodels.registry import (
    get_base_model,
    list_base_models,
    register_base_model,
)
from coverstress.datasets.vision import (
    VisionCache,
    load_corruption_cache,
    load_imagenet_sketch_cache,
    load_vision_cache,
    load_vision_cache_metadata,
    require_imagenet_val_root,
    save_vision_cache,
)
from coverstress.datasets.vision_materialize import (
    _load_npy_from_tar,
    _validate_counts,
    extract_vision_features,
    load_cifar10c_corruption,
    load_clean_cifar10_npz,
    materialize_cifar10c_bundle,
)
from coverstress.generators import build_generator
from coverstress.methods.registry import get_method, list_methods, register_method
from coverstress.metrics.coverage import empirical_coverage, worst_slice_coverage
from coverstress.metrics.divergence import c2st_auc
from coverstress.metrics.violation import violation_rate, wilson_interval
from coverstress.slices.structural import StructuralSlicer
from coverstress.utils import lib_versions, load_yaml, to_builtin


def test_registries_and_generator_dispatch_guards() -> None:
    assert list_base_models()
    assert list_methods()
    with pytest.raises(KeyError, match="unknown base_model_id"):
        get_base_model("not-registered")
    with pytest.raises(KeyError, match="unknown method"):
        get_method("not-registered")
    with pytest.raises(ValueError, match="already registered"):
        register_base_model(list_base_models()[0], architecture_family="fixture")(object)
    with pytest.raises(ValueError, match="already registered"):
        register_method(list_methods()[0])(object)

    assert build_generator({"type": "label"}).name
    assert build_generator({"type": "temporal", "allow_covariate_diagnostic": True}).name
    with pytest.raises(ValueError, match="unknown generator"):
        build_generator({"type": "unknown"})


def test_metric_failure_boundaries() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        empirical_coverage(np.asarray([], dtype=bool))
    with pytest.raises(ValueError, match="match"):
        worst_slice_coverage(
            np.asarray([True]),
            StructuralSlicer(
                name="group",
                kind="class",
                values=np.asarray(["a", "b"]),
            ),
        )
    no_eligible = worst_slice_coverage(
        np.asarray([True, False]),
        StructuralSlicer(
            name="group",
            kind="class",
            values=np.asarray(["a", "b"]),
        ),
        min_slice_n=2,
    )
    assert no_eligible["worst_slice_cov"] is None
    with pytest.raises(ValueError, match="heldout_fraction"):
        c2st_auc(
            np.zeros((4, 2)),
            np.ones((4, 2)),
            seed=0,
            heldout_fraction=1.0,
        )
    with pytest.raises(ValueError, match="positive"):
        wilson_interval(0, 0)
    with pytest.raises(ValueError, match=r"\[0, n\]"):
        wilson_interval(2, 1)
    with pytest.raises(ValueError, match="alpha"):
        violation_rate(np.asarray([0.9]), alpha=0.0)


def _cache() -> VisionCache:
    return VisionCache(
        logits=np.zeros((3, 2)),
        features=np.ones((3, 4)),
        y=np.asarray([0, 1, 0]),
        sample_ids=np.asarray(["a", "b", "c"]),
        groups={"source": np.asarray(["x", "x", "y"])},
        metadata={"fixture": True},
    )


def test_vision_cache_round_trip_and_candidate_paths(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sample axis"):
        VisionCache(
            logits=np.zeros((2, 2)),
            features=np.zeros((3, 2)),
            y=np.zeros(3, dtype=int),
            sample_ids=np.arange(3),
        )
    with pytest.raises(ValueError, match="sample_ids"):
        VisionCache(
            logits=np.zeros((3, 2)),
            features=np.zeros((3, 2)),
            y=np.zeros(3, dtype=int),
            sample_ids=np.arange(2),
        )
    with pytest.raises(ValueError, match="group"):
        VisionCache(
            logits=np.zeros((3, 2)),
            features=np.zeros((3, 2)),
            y=np.zeros(3, dtype=int),
            sample_ids=np.arange(3),
            groups={"bad": np.arange(2)},
        )
    cache = _cache()
    path = save_vision_cache(cache, tmp_path / "cache.npz")
    loaded = load_vision_cache(path)
    assert loaded.n == 3
    assert loaded.take(np.asarray([0, 2])).n == 2
    assert load_vision_cache_metadata(path)["fixture"] is True
    with pytest.raises(FileExistsError):
        save_vision_cache(cache, path)
    save_vision_cache(cache, path, overwrite=True)

    corruption_path = tmp_path / "cifar10c_fog_5.npz"
    save_vision_cache(cache, corruption_path)
    corruption = load_corruption_cache(
        tmp_path,
        dataset="cifar10c",
        corruption="fog",
        severity=5,
    )
    assert set(corruption.groups["domain"]) == {"cifar10c:fog:5"}
    with pytest.raises(FileNotFoundError, match="corruption cache"):
        load_corruption_cache(tmp_path, dataset="cifar10c", corruption="snow", severity=5)

    sketch_path = tmp_path / "imagenet_sketch.npz"
    save_vision_cache(cache, sketch_path)
    sketch = load_imagenet_sketch_cache(tmp_path)
    assert set(sketch.groups["domain"]) == {"sketch"}
    with pytest.raises(FileNotFoundError, match="ImageNet-Sketch"):
        load_imagenet_sketch_cache(tmp_path / "absent")


def test_vision_cache_and_utility_input_failures(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_vision_cache(tmp_path / "missing.npz")
    with pytest.raises(FileNotFoundError):
        load_vision_cache_metadata(tmp_path / "missing-metadata.npz")
    incomplete = tmp_path / "incomplete.npz"
    np.savez_compressed(incomplete, logits=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="logits.*features"):
        load_vision_cache(incomplete)
    missing_labels = tmp_path / "missing-labels.npz"
    np.savez_compressed(
        missing_labels,
        logits=np.zeros((2, 2)),
        features=np.zeros((2, 2)),
    )
    with pytest.raises(ValueError, match="labels"):
        load_vision_cache(missing_labels)

    with pytest.raises(ValueError, match="licensed"):
        require_imagenet_val_root(None)
    with pytest.raises(FileNotFoundError):
        require_imagenet_val_root(tmp_path / "absent")
    file_path = tmp_path / "file"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        require_imagenet_val_root(file_path)
    assert require_imagenet_val_root(tmp_path) == tmp_path

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- not\n- a mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_yaml(bad_yaml)
    assert lib_versions(["definitely_missing_coverstress_dependency"]) == {
        "definitely_missing_coverstress_dependency": "not-installed"
    }

    @dataclass
    class _Fixture:
        value: np.ndarray

    assert to_builtin(_Fixture(np.asarray([1, 2]))) == {"value": [1, 2]}
    assert to_builtin(np.int64(3)) == 3
    assert to_builtin(tmp_path) == str(tmp_path)


def test_cifar_materialization_input_guards(tmp_path: Path) -> None:
    import tarfile

    archive = tmp_path / "empty.tar"
    with tarfile.open(archive, "w"):
        pass
    with pytest.raises(FileNotFoundError, match="archive member"):
        _load_npy_from_tar(archive, "CIFAR-10-C/missing.npy")
    with pytest.raises(ValueError, match="severities"):
        load_cifar10c_corruption(archive, corruption="fog", severity=0)
    with pytest.raises(ValueError, match="unknown"):
        load_cifar10c_corruption(archive, corruption="unknown", severity=1)

    incomplete = tmp_path / "clean-incomplete.npz"
    np.savez_compressed(incomplete, images=np.zeros((2, 2, 2, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="images/x"):
        load_clean_cifar10_npz(incomplete)
    bad_shape = tmp_path / "clean-shape.npz"
    np.savez_compressed(
        bad_shape,
        images=np.zeros((2, 2, 2), dtype=np.uint8),
        labels=np.zeros(2, dtype=int),
    )
    with pytest.raises(ValueError, match="shape"):
        load_clean_cifar10_npz(bad_shape)
    bad_axis = tmp_path / "clean-axis.npz"
    np.savez_compressed(
        bad_axis,
        images=np.zeros((2, 2, 2, 3), dtype=np.uint8),
        labels=np.zeros(1, dtype=int),
    )
    with pytest.raises(ValueError, match="sample axis"):
        load_clean_cifar10_npz(bad_axis)

    with pytest.raises(ValueError, match="missing roles"):
        _validate_counts({"source_train": 1}, n=2, label="source")
    negative = {
        "source_train": -1,
        "source_tune": 0,
        "source_cal": 0,
        "target_adapt_unlabeled": 0,
        "c2st_pool": 0,
        "target_test": 0,
    }
    with pytest.raises(ValueError, match="non-negative"):
        _validate_counts(negative, n=2, label="source")
    excessive = dict(negative, source_train=3)
    with pytest.raises(ValueError, match="exceeding"):
        _validate_counts(excessive, n=2, label="source")

    with pytest.raises(ValueError, match="backend"):
        extract_vision_features(
            np.zeros((1, 2, 2, 3), dtype=np.uint8),
            base_model_id="vision_resnet50",
            backend="unknown",
            batch_size=1,
            device="cpu",
        )
    with pytest.raises(ValueError, match="at least one"):
        valid_clean = tmp_path / "clean-valid.npz"
        np.savez_compressed(
            valid_clean,
            images=np.zeros((2, 2, 2, 3), dtype=np.uint8),
            labels=np.zeros(2, dtype=int),
        )
        materialize_cifar10c_bundle(
            archive=archive,
            clean_source_npz=valid_clean,
            clean_torchvision_root=None,
            download_clean=False,
            base_model_id="vision_resnet50",
            severity=1,
            output_root=tmp_path / "out",
            split_dir=tmp_path / "splits",
            corruptions=[],
        )
    with pytest.raises(ValueError, match="required"):
        materialize_cifar10c_bundle(
            archive=archive,
            clean_source_npz=None,
            clean_torchvision_root=None,
            download_clean=False,
            base_model_id="vision_resnet50",
            severity=1,
            output_root=tmp_path / "out",
            split_dir=tmp_path / "splits",
            corruptions=["fog"],
        )
