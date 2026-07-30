from pathlib import Path

import pytest
import yaml

from coverstress.datasets import (
    SPLIT_ROLES,
    SplitManifest,
    assert_c2st_pool_disjoint,
    build_ordered_split_manifest,
    build_random_split_manifest,
    load_split_manifest,
    save_split_manifest,
)

REQUIRED_CONFIGS = [
    "configs/datasets/synthetic.yaml",
    "configs/datasets/folktables.yaml",
    "configs/datasets/openml_temporal.yaml",
    "configs/datasets/cifar10c.yaml",
    "configs/datasets/imagenetc.yaml",
    "configs/datasets/imagenet_sketch.yaml",
    "configs/datasets/ts_stream.yaml",
    "configs/datasets/electricity_load.yaml",
    "configs/basemodels/tabular_mlp.yaml",
    "configs/basemodels/tabular_xgboost.yaml",
    "configs/basemodels/vision_resnet50.yaml",
    "configs/basemodels/vision_vit_b16.yaml",
    "configs/basemodels/ts_autoarima.yaml",
    "configs/basemodels/ts_xgboost_direct.yaml",
    "configs/methods/agaci.yaml",
    "configs/methods/enbpi.yaml",
    "configs/methods/aci.yaml",
    "configs/methods/cptc.yaml",
    "configs/methods/mscp.yaml",
    "configs/methods/lr_qr.yaml",
    "configs/experiments/rq1.yaml",
    "configs/experiments/rq1b.yaml",
    "configs/experiments/rq2.yaml",
    "configs/experiments/rq3.yaml",
    "configs/experiments/rq4.yaml",
    "configs/experiments/rq5.yaml",
]
PUBLIC_ROOT = Path(__file__).resolve().parents[1]


def test_required_guide_configs_exist_and_parse() -> None:
    for item in REQUIRED_CONFIGS:
        path = PUBLIC_ROOT / item
        assert path.exists(), item
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict), item


def test_random_split_manifest_roles_are_disjoint_and_round_trip(tmp_path: Path) -> None:
    manifest = build_random_split_manifest(
        dataset="fixture",
        n_total=100,
        counts={
            "source_train": 20,
            "source_tune": 10,
            "source_cal": 10,
            "target_adapt_unlabeled": 10,
            "c2st_pool": 10,
            "target_test": 10,
        },
        seed=3,
    )
    assert set(manifest.splits) == set(SPLIT_ROLES)
    assert_c2st_pool_disjoint(manifest)

    path = tmp_path / "fixture_splits.npz"
    save_split_manifest(manifest, path)
    loaded = load_split_manifest(path)
    assert loaded.fingerprint() == manifest.fingerprint()


def test_ordered_split_manifest_is_deterministic() -> None:
    counts = {
        "source_train": 2,
        "source_tune": 2,
        "source_cal": 2,
        "target_adapt_unlabeled": 2,
        "c2st_pool": 2,
        "target_test": 2,
    }
    left = build_ordered_split_manifest(dataset="ordered", n_total=12, counts=counts)
    right = build_ordered_split_manifest(dataset="ordered", n_total=12, counts=counts)
    assert left.fingerprint() == right.fingerprint()
    assert left.role("source_train").tolist() == [0, 1]
    assert left.role("target_test").tolist() == [10, 11]


def test_split_manifest_rejects_overlap() -> None:
    splits = {
        "source_train": [0, 1],
        "source_tune": [2, 3],
        "source_cal": [4, 5],
        "target_adapt_unlabeled": [6, 7],
        "c2st_pool": [8, 9],
        "target_test": [9, 10],
    }
    with pytest.raises(ValueError, match="appears in both"):
        SplitManifest(dataset="bad", split_manifest_id="bad", splits=splits)


def test_c2st_guard_rejects_source_cal_or_target_test_overlap() -> None:
    manifest = SplitManifest(
        dataset="manual",
        split_manifest_id="manual",
        splits={
            "source_train": [0],
            "source_tune": [1],
            "source_cal": [2],
            "target_adapt_unlabeled": [3],
            "c2st_pool": [4],
            "target_test": [5],
        },
    )
    assert_c2st_pool_disjoint(manifest)
    manifest.splits["c2st_pool"] = manifest.splits["source_cal"].copy()
    with pytest.raises(ValueError, match="c2st_pool overlaps source_cal"):
        assert_c2st_pool_disjoint(manifest)
