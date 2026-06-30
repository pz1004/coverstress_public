from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from coverstress.basemodels import get_base_model, list_base_models
from coverstress.datasets.splits import build_ordered_split_manifest, save_split_manifest
from coverstress.datasets.vision import (
    VisionCache,
    load_vision_cache,
    require_imagenet_val_root,
    save_vision_cache,
)
from coverstress.harness.run_group import run_group


def _cache(path: Path, *, seed: int, domain: str, loc: float = 0.0) -> Path:
    rng = np.random.default_rng(seed)
    n = 120
    n_features = 300
    n_classes = 4
    labels = np.tile(np.arange(n_classes, dtype=np.int64), n // n_classes)
    rng.shuffle(labels)
    features = rng.normal(loc=loc, scale=1.0, size=(n, n_features))
    weights = rng.normal(scale=0.08, size=(n_features, n_classes))
    logits = features @ weights
    logits[np.arange(n), labels] += 2.0
    cache = VisionCache(
        logits=logits,
        features=features,
        y=labels,
        sample_ids=np.asarray([f"{domain}-{idx}" for idx in range(n)]),
        groups={"domain": np.full(n, domain)},
        metadata={"fixture": True, "domain": domain},
    )
    return save_vision_cache(cache, path)


def _source_split(path: Path) -> Path:
    manifest = build_ordered_split_manifest(
        dataset="vision_source_fixture",
        n_total=120,
        counts={
            "source_train": 30,
            "source_tune": 20,
            "source_cal": 30,
            "target_adapt_unlabeled": 10,
            "c2st_pool": 20,
            "target_test": 10,
        },
        metadata={"fixture": "vision_source"},
    )
    return save_split_manifest(manifest, path)


def _target_split(path: Path) -> Path:
    manifest = build_ordered_split_manifest(
        dataset="vision_target_fixture",
        n_total=120,
        counts={
            "source_train": 10,
            "source_tune": 10,
            "source_cal": 10,
            "target_adapt_unlabeled": 20,
            "c2st_pool": 30,
            "target_test": 40,
        },
        metadata={"fixture": "vision_target"},
    )
    return save_split_manifest(manifest, path)


def test_vision_cache_loader_and_imagenet_val_guard(tmp_path: Path) -> None:
    cache_path = _cache(tmp_path / "source.npz", seed=1, domain="clean")
    cache = load_vision_cache(cache_path)
    assert cache.logits.shape == (120, 4)
    assert cache.features.shape == (120, 300)
    assert cache.groups["domain"][0] == "clean"

    with pytest.raises(ValueError, match="licensed user"):
        require_imagenet_val_root(None)
    assert require_imagenet_val_root(tmp_path) == tmp_path


def test_cached_vision_base_models_registered_and_predict() -> None:
    assert {"vision_resnet50", "vision_vit_b16"}.issubset(set(list_base_models()))
    logits = np.array([[3.0, 1.0], [0.5, 2.0], [2.0, 0.2]])
    y = np.array([0, 1, 0], dtype=np.int64)
    model = get_base_model("vision_resnet50", random_state=2).fit(
        logits,
        y,
        train_indices=np.arange(len(y), dtype=np.int64),
    )
    proba = model.predict_proba(logits)
    assert proba.shape == logits.shape
    np.testing.assert_allclose(proba.sum(axis=1), np.ones(len(y)))
    assert model.fingerprint() == model.provenance().fingerprint()


def test_vision_smoke_run_group_writes_split_and_lrqr_records(tmp_path: Path) -> None:
    config = {
        "experiment_id": "fixture_vision",
        "experiment_type": "vision_smoke",
        "dataset": "cifar10c_fixture",
        "shift": "covariate",
        "rho": 1.0,
        "alpha": 0.1,
        "seeds": [0],
        "methods": ["split", "lr_qr"],
        "base_model_ids": ["vision_resnet50", "vision_vit_b16"],
        "source_cache": str(_cache(tmp_path / "source.npz", seed=1, domain="clean")),
        "target_cache": str(_cache(tmp_path / "target.npz", seed=2, domain="corrupt", loc=0.2)),
        "source_split_manifest": str(_source_split(tmp_path / "source_split.npz")),
        "target_split_manifest": str(_target_split(tmp_path / "target_split.npz")),
        "min_slice_n": 5,
        "c2st_sample_n": 60,
        "method_params": {"lr_qr": {"lambda_reg": 0.01, "max_iter": 10}},
    }
    config_path = tmp_path / "vision.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    records = run_group(config_path, output=tmp_path / "records")
    assert len(records) == 4
    assert sorted({record.method for record in records}) == ["lr_qr", "split"]
    assert sorted({record.base_model_id for record in records}) == [
        "vision_resnet50",
        "vision_vit_b16",
    ]
    assert all(record.base_model_fingerprint for record in records)
    assert len(list((tmp_path / "records").glob("*.json"))) == 4


def test_vision_smoke_cell_id_includes_domain_detail(tmp_path: Path) -> None:
    shared = {
        "experiment_id": "fixture_vision",
        "experiment_type": "vision_smoke",
        "dataset": "imagenetc",
        "shift": "covariate",
        "rho": 0.0,
        "alpha": 0.1,
        "seeds": [0],
        "methods": ["split"],
        "base_model_ids": ["vision_resnet50"],
        "source_cache": str(_cache(tmp_path / "source.npz", seed=1, domain="clean")),
        "target_cache": str(_cache(tmp_path / "target.npz", seed=2, domain="clean", loc=0.2)),
        "source_split_manifest": str(_source_split(tmp_path / "source_split.npz")),
        "target_split_manifest": str(_target_split(tmp_path / "target_split.npz")),
        "min_slice_n": 5,
        "c2st_sample_n": 60,
    }
    first_path = tmp_path / "first.yaml"
    second_path = tmp_path / "second.yaml"
    first_path.write_text(
        yaml.safe_dump({**shared, "domain_detail": "blur"}),
        encoding="utf-8",
    )
    second_path.write_text(
        yaml.safe_dump({**shared, "domain_detail": "digital"}),
        encoding="utf-8",
    )

    first = run_group(first_path, output=tmp_path / "records")
    second = run_group(second_path, output=tmp_path / "records")

    assert first[0].cell_id != second[0].cell_id
    assert {first[0].domain_detail, second[0].domain_detail} == {"blur", "digital"}
    assert len(list((tmp_path / "records").glob("*.json"))) == 2


def test_vision_smoke_rejects_logistic_density_ratio_method(tmp_path: Path) -> None:
    config = {
        "experiment_type": "vision_smoke",
        "methods": ["weighted_estimated_logistic"],
        "source_cache": str(_cache(tmp_path / "source.npz", seed=1, domain="clean")),
        "target_cache": str(_cache(tmp_path / "target.npz", seed=2, domain="corrupt")),
        "source_split_manifest": str(_source_split(tmp_path / "source_split.npz")),
        "target_split_manifest": str(_target_split(tmp_path / "target_split.npz")),
    }
    config_path = tmp_path / "bad_vision.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="forbids"):
        run_group(config_path, output=tmp_path / "records")
