from __future__ import annotations

import hashlib
import json
import shutil
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import coverstress.basemodels.vision as vision_models
from coverstress.analysis.claim_map import assert_claim_evidence_map_pass
from coverstress.analysis.evaluation import (
    calibration_size_contrasts,
    configured_and_dataset_macro_summaries,
    evaluate_gate,
    pairwise_rank_reversal_support,
    temporal_paired_effects_vs_mscp,
)
from coverstress.analysis.evidence_manifest import (
    _payload_sha256,
    build_evidence_manifest,
    load_frozen_evidence_manifest,
)
from coverstress.basemodels import get_base_model
from coverstress.datasets.splits import (
    build_ordered_split_manifest,
)
from coverstress.datasets.vision import (
    VISION_EXTRACTION_POLICY_SCHEMA,
    VisionCache,
    load_vision_cache,
    save_vision_cache,
    validate_vision_extraction_policy,
    vision_extraction_policy_fingerprint,
)
from coverstress.datasets.vision_splits import (
    assert_source_target_identity_disjoint,
    build_identity_aware_target_manifest,
    build_seeded_source_manifest,
    cache_identities,
)
from coverstress.methods import get_method
from coverstress.methods.external import (
    _select_raps_candidate,
    assert_raps_distinct_from_aps,
)
from coverstress.utils import cell_id, config_hash


def _source_cache() -> VisionCache:
    rng = np.random.default_rng(4)
    labels = np.tile(np.arange(3, dtype=np.int64), 20)
    features = rng.normal(size=(60, 12))
    return VisionCache(
        logits=rng.normal(size=(60, 1000)),
        features=features,
        y=labels,
        sample_ids=np.asarray([f"cifar10:train:{idx}" for idx in range(60)]),
        groups={"domain": np.full(60, "clean_train")},
    )


def _target_cache() -> VisionCache:
    rng = np.random.default_rng(7)
    identities = 30
    corruptions = ("fog", "noise", "blur")
    labels = np.tile(np.arange(3, dtype=np.int64), 10)
    return VisionCache(
        logits=rng.normal(size=(identities * len(corruptions), 1000)),
        features=rng.normal(size=(identities * len(corruptions), 12)),
        y=np.concatenate([labels for _ in corruptions]),
        sample_ids=np.asarray(
            [
                f"cifar10c:{corruption}:severity_5:{idx}"
                for corruption in corruptions
                for idx in range(identities)
            ]
        ),
        groups={
            "domain": np.concatenate(
                [np.full(identities, corruption) for corruption in corruptions]
            )
        },
    )


def _source_manifest():
    return build_ordered_split_manifest(
        dataset="cifar10_train",
        n_total=60,
        counts={
            "source_train": 24,
            "source_tune": 12,
            "source_cal": 12,
            "target_adapt_unlabeled": 0,
            "c2st_pool": 12,
            "target_test": 0,
        },
    )


def test_identity_aware_splits_fix_fit_roles_and_reseed_evaluation_roles() -> None:
    source = _source_cache()
    target = _target_cache()
    template = _source_manifest()
    source_seed0 = build_seeded_source_manifest(template, seed=0)
    source_seed1 = build_seeded_source_manifest(template, seed=1)
    np.testing.assert_array_equal(
        source_seed0.role("source_train"), source_seed1.role("source_train")
    )
    np.testing.assert_array_equal(
        source_seed0.role("source_tune"), source_seed1.role("source_tune")
    )
    assert source_seed0.fingerprint() != source_seed1.fingerprint()

    counts = {
        "source_train": 0,
        "source_tune": 0,
        "source_cal": 0,
        "target_adapt_unlabeled": 6,
        "c2st_pool": 6,
        "target_test": 18,
    }
    target_seed0 = build_identity_aware_target_manifest(
        target,
        dataset="cifar10c",
        seed=0,
        counts=counts,
    )
    target_seed1 = build_identity_aware_target_manifest(
        target,
        dataset="cifar10c",
        seed=1,
        counts=counts,
    )
    target_seed0_repeat = build_identity_aware_target_manifest(
        target,
        dataset="cifar10c",
        seed=0,
        counts=counts,
    )
    assert target_seed0.fingerprint() == target_seed0_repeat.fingerprint()
    assert target_seed0.fingerprint() != target_seed1.fingerprint()
    selected = np.concatenate(list(target_seed0.splits.values()))
    identities = cache_identities(target, dataset="cifar10c")[selected]
    assert len(np.unique(identities)) == len(identities) == 30
    domain_counts = target_seed0.metadata["selected_domain_counts"]
    assert max(domain_counts.values()) - min(domain_counts.values()) <= 1
    assert_source_target_identity_disjoint(
        source,
        source_seed0,
        target,
        target_seed0,
        source_dataset="cifar10",
        target_dataset="cifar10c",
    )


def test_cifar_linear_probe_has_ten_class_task_head_and_fixed_fingerprint() -> None:
    rng = np.random.default_rng(2)
    labels = np.tile(np.arange(10, dtype=np.int64), 20)
    features = rng.normal(size=(200, 24))
    features[np.arange(200), labels] += 2.0
    model = get_base_model(
        "vision_resnet50",
        head_policy="linear_probe",
        class_count=10,
        random_state=0,
        regularization_grid=(1e-4, 1e-3),
        max_iter=500,
    ).fit(
        features[:150],
        labels[:150],
        train_indices=np.arange(150),
        X_tune=features[150:],
        y_tune=labels[150:],
    )
    probabilities = model.predict_proba(features[150:])
    assert probabilities.shape == (50, 10)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert model.selected_regularization in {1e-4, 1e-3}
    assert model.task_head_identifier != "unfit"
    assert model.fingerprint() == model.provenance().fingerprint()


def _extraction_policy(*, batch_size: int = 128) -> dict:
    return {
        "schema_version": VISION_EXTRACTION_POLICY_SCHEMA,
        "backend": "torchvision",
        "base_model_id": "vision_resnet50",
        "resolved_weights": "ResNet50_Weights.IMAGENET1K_V2",
        "weights_sha256": "a" * 64,
        "batch_size": batch_size,
        "device_type": "cuda",
        "dtype": "float32",
        "preprocessing_id": "torchvision_imagenet_rgb_resize224_bilinear_v1",
        "torch_version": "fixture",
        "torchvision_version": "fixture",
        "cuda_version": "fixture",
        "cudnn_version": "fixture",
        "deterministic_algorithms": True,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "cuda_matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
    }


def test_vision_cache_and_split_fingerprints_ignore_workspace_paths(
    tmp_path: Path,
) -> None:
    cache = _source_cache()
    policy = _extraction_policy()
    cache = VisionCache(
        logits=cache.logits,
        features=cache.features,
        y=cache.y,
        sample_ids=cache.sample_ids,
        groups=cache.groups,
        metadata={
            "dataset": "cifar10",
            "extraction_policy": policy,
            "extraction_policy_fingerprint": vision_extraction_policy_fingerprint(policy),
        },
    )
    left_path = tmp_path / "left" / "cache.npz"
    right_path = tmp_path / "right" / "cache.npz"
    save_vision_cache(cache, left_path)
    save_vision_cache(cache, right_path)
    left = load_vision_cache(left_path)
    right = load_vision_cache(right_path)
    assert left.metadata["cache_path"] != right.metadata["cache_path"]
    assert left.scientific_fingerprint() == right.scientific_fingerprint()

    manifest = build_ordered_split_manifest(
        dataset="fixture",
        n_total=60,
        counts={
            "source_train": 24,
            "source_tune": 12,
            "source_cal": 12,
            "target_adapt_unlabeled": 0,
            "c2st_pool": 12,
            "target_test": 0,
        },
        metadata={"source_cache": str(left_path), "cache_identity": "content-v1"},
    )
    relocated = build_ordered_split_manifest(
        dataset="fixture",
        n_total=60,
        counts={role: len(manifest.role(role)) for role in manifest.splits},
        metadata={"source_cache": str(right_path), "cache_identity": "content-v1"},
    )
    assert manifest.fingerprint() == relocated.fingerprint()


def test_config_and_cell_hashes_ignore_operational_paths() -> None:
    first = {
        "dataset": "cifar10c",
        "rho": 5.0,
        "source_cache": "/workspace-a/cache.npz",
        "target_split_manifest": "/workspace-a/split.npz",
    }
    second = {
        **first,
        "source_cache": "/workspace-b/cache.npz",
        "target_split_manifest": "/workspace-b/split.npz",
    }
    assert config_hash(first) == config_hash(second)
    assert cell_id(first) == cell_id(second)


def test_extraction_policy_is_complete_path_free_and_sensitive_to_policy_drift() -> None:
    policy = _extraction_policy()
    assert validate_vision_extraction_policy(policy) == {
        key: policy[key] for key in sorted(policy)
    }
    assert vision_extraction_policy_fingerprint(policy) != (
        vision_extraction_policy_fingerprint(_extraction_policy(batch_size=64))
    )
    with pytest.raises(ValueError, match="path_bearing_extraction_policy"):
        validate_vision_extraction_policy({**policy, "cache_path": "/tmp/cache.npz"})


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"backend": None}, "missing_extraction_policy_fields"),
        ({"unexpected": "value"}, "unexpected_extraction_policy_fields"),
        ({"schema_version": "old"}, "unsupported_extraction_policy_schema"),
        ({"batch_size": 0}, "invalid_extraction_batch_size"),
        ({"device_type": "tpu"}, "invalid_extraction_device_type"),
        ({"weights_sha256": ""}, "missing_weights_sha256"),
    ],
)
def test_extraction_policy_rejects_each_contract_defect(
    mutation: dict,
    message: str,
) -> None:
    policy = _extraction_policy()
    if mutation == {"backend": None}:
        policy.pop("backend")
    else:
        policy.update(mutation)
    with pytest.raises(ValueError, match=message):
        validate_vision_extraction_policy(policy)


def test_cached_vision_model_rejects_invalid_fit_contracts(tmp_path: Path) -> None:
    model = get_base_model("vision_resnet50", class_count=3)
    with pytest.raises(ValueError, match="requires logits/y or feature_cache_path"):
        model.fit(None, None)
    with pytest.raises(ValueError, match="2D array"):
        model.fit(np.ones(3), np.arange(3))
    with pytest.raises(ValueError, match="share the sample axis"):
        model.fit(np.ones((3, 3)), np.arange(2))
    with pytest.raises(ValueError, match="non-negative"):
        model.fit(np.ones((2, 3)), np.asarray([-1, 0]))
    with pytest.raises(ValueError, match="declared class space"):
        model.fit(np.ones((2, 3)), np.asarray([0, 3]))

    cache = VisionCache(
        logits=np.asarray([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]]),
        features=np.ones((2, 2)),
        y=np.asarray([0, 2]),
        sample_ids=np.asarray(["a", "b"]),
    )
    cache_path = tmp_path / "cache.npz"
    save_vision_cache(cache, cache_path)
    cached = get_base_model(
        "vision_resnet50",
        feature_cache_path=cache_path,
        class_count=3,
    ).fit(None, None)
    assert cached.predict(np.asarray([[3.0, 2.0, 1.0]])).tolist() == [0]


def test_linear_probe_rejects_invalid_tuning_contracts() -> None:
    X = np.arange(24, dtype=float).reshape(8, 3)
    y = np.asarray([0, 1, 0, 1, 0, 1, 0, 1])
    base = {
        "head_policy": "linear_probe",
        "class_count": 2,
        "regularization_grid": (0.1,),
    }
    with pytest.raises(ValueError, match="requires X_tune"):
        get_base_model("vision_resnet50", **base).fit(X, y)
    with pytest.raises(ValueError, match="share feature width"):
        get_base_model("vision_resnet50", **base).fit(
            X,
            y,
            X_tune=np.ones((2, 4)),
            y_tune=np.asarray([0, 1]),
        )
    with pytest.raises(ValueError, match="share sample axis"):
        get_base_model("vision_resnet50", **base).fit(
            X,
            y,
            X_tune=np.ones((2, 3)),
            y_tune=np.asarray([0]),
        )
    with pytest.raises(ValueError, match="tune labels exceed"):
        get_base_model("vision_resnet50", **base).fit(
            X,
            y,
            X_tune=np.ones((2, 3)),
            y_tune=np.asarray([0, 2]),
        )
    with pytest.raises(ValueError, match="regularization values must be positive"):
        get_base_model(
            "vision_resnet50",
            **{**base, "regularization_grid": (0.0,)},
        ).fit(
            X,
            y,
            X_tune=np.ones((2, 3)),
            y_tune=np.asarray([0, 1]),
        )


def test_vision_head_rejects_invalid_policy_and_prediction_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X = np.asarray([[3.0, 2.0, 1.0], [1.0, 2.0, 3.0]])
    y = np.asarray([0, 1])
    with pytest.raises(ValueError, match="native head width"):
        get_base_model("vision_resnet50", class_count=2).fit(X, y)
    with pytest.raises(ValueError, match="head_policy must"):
        get_base_model(
            "vision_resnet50",
            head_policy="unknown",
            class_count=3,
        ).fit(X, np.asarray([0, 2]))

    unfit = get_base_model("vision_resnet50", class_count=3)
    with pytest.raises(RuntimeError, match="model is not fit"):
        unfit.predict_proba(X)
    with pytest.raises(RuntimeError, match="model is not fit"):
        _ = unfit.task_head_identifier
    with pytest.raises(RuntimeError, match="model is not fit"):
        unfit.provenance()

    fitted = get_base_model("vision_resnet50", class_count=3).fit(
        X,
        np.asarray([0, 2]),
    )
    with pytest.raises(ValueError, match="2D array"):
        fitted.predict_proba(np.ones(3))
    monkeypatch.setattr(
        vision_models,
        "_softmax",
        lambda values: np.full((len(values), 3), np.nan),
    )
    with pytest.raises(ValueError, match="invalid probabilities"):
        fitted.predict_proba(X)


def test_linear_probe_prediction_requires_fitted_probe() -> None:
    model = get_base_model(
        "vision_resnet50",
        head_policy="linear_probe",
        class_count=2,
    )
    model.classes_ = np.arange(2)
    with pytest.raises(RuntimeError, match="linear probe is not fit"):
        model.predict_proba(np.ones((2, 3)))


def test_linear_probe_fit_rejects_invalid_candidate_probabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X = np.arange(24, dtype=float).reshape(8, 3)
    y = np.asarray([0, 1, 0, 1, 0, 1, 0, 1])
    monkeypatch.setattr(
        vision_models,
        "_softmax",
        lambda values: np.full((len(values), 2), np.nan),
    )
    with pytest.raises(ValueError, match="candidate produced invalid probabilities"):
        get_base_model(
            "vision_resnet50",
            head_policy="linear_probe",
            class_count=2,
            regularization_grid=(0.1,),
        ).fit(
            X,
            y,
            X_tune=X[:2],
            y_tune=y[:2],
        )


def test_vision_prediction_rejects_wrong_probability_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X = np.asarray([[3.0, 2.0, 1.0], [1.0, 2.0, 3.0]])
    y = np.asarray([0, 2])
    model = get_base_model("vision_resnet50", class_count=3).fit(X, y)
    monkeypatch.setattr(
        vision_models,
        "_softmax",
        lambda values: np.full((len(values), 2), 0.5),
    )
    with pytest.raises(ValueError, match="probability width"):
        model.predict_proba(X)


def test_linear_probe_parameters_and_probabilities_repeat_exactly() -> None:
    rng = np.random.default_rng(21)
    labels = np.tile(np.arange(10, dtype=np.int64), 30)
    features = rng.normal(size=(300, 18))
    features[np.arange(300), labels] += 1.5

    def fit():
        return get_base_model(
            "vision_resnet50",
            head_policy="linear_probe",
            class_count=10,
            random_state=0,
            regularization_grid=(1e-4, 1e-3),
            max_iter=1000,
        ).fit(
            features[:240],
            labels[:240],
            train_indices=np.arange(240),
            X_tune=features[240:],
            y_tune=labels[240:],
        )

    left = fit()
    right = fit()
    assert left.task_head_identifier == right.task_head_identifier
    assert left.fingerprint() == right.fingerprint()
    np.testing.assert_array_equal(
        left.predict_proba(features[240:]),
        right.predict_proba(features[240:]),
    )


def test_portable_evidence_manifest_survives_bundle_relocation(tmp_path: Path) -> None:
    original = tmp_path / "original"
    result_root = original / "results"
    result_root.mkdir(parents=True)
    record = _record()
    (result_root / "record.json").write_text(json.dumps(record), encoding="utf-8")
    expected = original / "expected.csv"
    pd.DataFrame([record]).to_csv(expected, index=False)
    source = original / "config.yaml"
    source.write_text("schema_version: 1\n", encoding="utf-8")
    manifest_path = original / "audit" / "manifest.json"
    manifest = build_evidence_manifest(
        result_roots=[result_root],
        expected_cells=expected,
        source_paths=[source],
        output=manifest_path,
        universe="diagnostic",
        bundle_root=original,
    )
    assert manifest["schema_version"] == 2
    assert manifest["path_mode"] == "bundle_relative"
    assert all(not Path(path).is_absolute() for path in manifest["record_hashes"])

    relocated = tmp_path / "relocated"
    shutil.copytree(original, relocated)
    loaded, records = load_frozen_evidence_manifest(
        relocated / "audit" / "manifest.json"
    )
    assert loaded["manifest_checksum"] == manifest["manifest_checksum"]
    assert len(records) == 1


def test_portable_manifest_rejects_paths_outside_bundle(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    result_root = tmp_path / "outside"
    result_root.mkdir()
    record = _record()
    (result_root / "record.json").write_text(json.dumps(record), encoding="utf-8")
    expected = bundle / "expected.csv"
    pd.DataFrame([record]).to_csv(expected, index=False)
    source = bundle / "config.yaml"
    source.write_text("schema_version: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="record path escapes bundle_root"):
        build_evidence_manifest(
            result_roots=[result_root],
            expected_cells=expected,
            source_paths=[source],
            output=bundle / "manifest.json",
            universe="diagnostic",
            bundle_root=bundle,
        )


def _rewrite_manifest(path: Path, **updates) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("manifest_checksum", None)
    payload.update(updates)
    payload["manifest_checksum"] = _payload_sha256(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_portable_manifest_rejects_absolute_record_path(tmp_path: Path) -> None:
    original = tmp_path / "bundle"
    result_root = original / "results"
    result_root.mkdir(parents=True)
    record = _record()
    record_path = result_root / "record.json"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    expected = original / "expected.csv"
    pd.DataFrame([record]).to_csv(expected, index=False)
    source = original / "config.yaml"
    source.write_text("schema_version: 1\n", encoding="utf-8")
    manifest_path = original / "manifest.json"
    build_evidence_manifest(
        result_roots=[result_root],
        expected_cells=expected,
        source_paths=[source],
        output=manifest_path,
        universe="diagnostic",
        bundle_root=original,
    )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    record_hash = next(iter(payload["record_hashes"].values()))
    _rewrite_manifest(
        manifest_path,
        record_hashes={str(record_path.resolve()): record_hash},
        combined_record_checksum=_payload_sha256(
            {str(record_path.resolve()): record_hash}
        ),
    )
    with pytest.raises(ValueError, match="absolute record path is forbidden"):
        load_frozen_evidence_manifest(manifest_path)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"schema_version": 3}, "unsupported evidence manifest"),
        ({"path_mode": "absolute"}, "requires path_mode=bundle_relative"),
        ({"bundle_root_from_manifest": ""}, "missing bundle_root_from_manifest"),
        (
            {"bundle_root_from_manifest": "missing-directory"},
            "bundle root is unavailable",
        ),
    ],
)
def test_portable_manifest_loader_rejects_invalid_schema_contract(
    tmp_path: Path,
    updates: dict,
    message: str,
) -> None:
    original = tmp_path / "bundle"
    result_root = original / "results"
    result_root.mkdir(parents=True)
    record = _record()
    (result_root / "record.json").write_text(json.dumps(record), encoding="utf-8")
    expected = original / "expected.csv"
    pd.DataFrame([record]).to_csv(expected, index=False)
    source = original / "config.yaml"
    source.write_text("schema_version: 1\n", encoding="utf-8")
    manifest_path = original / "manifest.json"
    build_evidence_manifest(
        result_roots=[result_root],
        expected_cells=expected,
        source_paths=[source],
        output=manifest_path,
        universe="diagnostic",
        bundle_root=original,
    )
    _rewrite_manifest(manifest_path, **updates)
    with pytest.raises(ValueError, match=message):
        load_frozen_evidence_manifest(manifest_path)


def test_manifest_records_extraction_and_model_provenance_defects(
    tmp_path: Path,
) -> None:
    root = tmp_path / "records"
    root.mkdir()
    policy = _extraction_policy()
    policy_fingerprint = vision_extraction_policy_fingerprint(policy)
    first = _record()
    first.update(
        {
            "cell_id": "first",
            "dataset": "fixture-a",
            "vision_extraction_policy": policy,
            "vision_extraction_policy_fingerprint": "wrong",
            "source_cache_fingerprint": "",
            "target_cache_fingerprint": "target",
            "base_model_fingerprint": "model-a",
        }
    )
    second = _record()
    second.update(
        {
            "cell_id": "second",
            "dataset": "fixture-a",
            "method": "aps",
            "vision_extraction_policy": policy,
            "vision_extraction_policy_fingerprint": policy_fingerprint,
            "source_cache_fingerprint": "source",
            "target_cache_fingerprint": "target",
            "base_model_fingerprint": "model-b",
        }
    )
    for index, record in enumerate((first, second)):
        (root / f"{index}.json").write_text(json.dumps(record), encoding="utf-8")
    expected = tmp_path / "expected.csv"
    pd.DataFrame([first, second]).to_csv(expected, index=False)
    source = tmp_path / "source.yaml"
    source.write_text("schema_version: 1\n", encoding="utf-8")
    manifest = build_evidence_manifest(
        result_roots=[root],
        expected_cells=expected,
        source_paths=[source],
        output=tmp_path / "manifest.json",
        universe="diagnostic",
    )
    reasons = manifest["exclusion_reasons"]
    assert any(reason.startswith("extraction_policy_fingerprint_mismatch") for reason in reasons)
    assert any(reason.startswith("missing_cache_fingerprint") for reason in reasons)
    assert any(reason.startswith("mixed_base_model_fingerprint:") for reason in reasons)


def test_manifest_rejects_nonexistent_bundle_root(tmp_path: Path) -> None:
    root = tmp_path / "records"
    root.mkdir()
    record = _record()
    (root / "record.json").write_text(json.dumps(record), encoding="utf-8")
    expected = tmp_path / "expected.csv"
    pd.DataFrame([record]).to_csv(expected, index=False)
    source = tmp_path / "source.yaml"
    source.write_text("schema_version: 1\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="bundle_root is not an existing"):
        build_evidence_manifest(
            result_roots=[root],
            expected_cells=expected,
            source_paths=[source],
            output=tmp_path / "manifest.json",
            universe="diagnostic",
            bundle_root=tmp_path / "missing",
        )


def test_raps_selector_uses_efficiency_inside_coverage_tolerance_and_positive_lambda() -> None:
    selected = _select_raps_candidate(
        [
            {
                "penalty": 0.001,
                "k_reg": 1,
                "coverage": 0.90,
                "mean_set_size": 2.1,
                "absolute_coverage_gap": 0.0,
            },
            {
                "penalty": 0.01,
                "k_reg": 3,
                "coverage": 0.885,
                "mean_set_size": 1.8,
                "absolute_coverage_gap": 0.015,
            },
        ],
        coverage_tolerance=0.02,
    )
    assert selected["penalty"] == 0.01
    with pytest.raises(ValueError, match="positive regularization"):
        get_method("raps", penalty=0.0)
    if find_spec("torchcp") is None:
        return

    rng = np.random.default_rng(8)
    raw = rng.gamma(2.0, 1.0, size=(300, 6))
    probabilities = raw / raw.sum(axis=1, keepdims=True)
    labels = np.asarray(
        [rng.choice(6, p=probability) for probability in probabilities],
        dtype=np.int64,
    )
    aps = get_method("aps").run(
        probabilities[:200],
        labels[:200],
        probabilities[200:],
        labels[200:],
        alpha=0.1,
    )
    raps = get_method("raps", penalty=0.5, k_reg=1).run(
        probabilities[:200],
        labels[:200],
        probabilities[200:],
        labels[200:],
        alpha=0.1,
    )
    assert_raps_distinct_from_aps(aps, raps)


def _record(method: str = "split", *, horizon: int | None = None) -> dict:
    return {
        "cell_id": f"{method}-{horizon}",
        "config_hash": "cfg",
        "method": method,
        "dataset": "fixture",
        "domain_detail": "",
        "shift": "covariate" if horizon is None else "temporal",
        "rho": 1.0,
        "native_intensity": 1.0,
        "seed": 0,
        "n_cal": 500,
        "alpha": 0.1,
        "base_model_id": "model",
        "horizon": horizon,
        "signed_gap": -0.1,
        "mean_set_size": 2.0 if horizon is None else None,
        "class_count": 4 if horizon is None else None,
        "normalized_set_size": 0.5 if horizon is None else None,
        "mean_interval_length": 1.0 if horizon is not None else None,
        "source_target_identity_overlap_count": 0,
        "probability_width": 4 if horizon is None else None,
        "label_min": 0 if horizon is None else None,
        "label_max": 3 if horizon is None else None,
    }


def test_evidence_manifest_includes_exact_universe_and_rejects_temporal_alias(
    tmp_path: Path,
) -> None:
    result_root = tmp_path / "scientific"
    result_root.mkdir()
    record_path = result_root / "record.json"
    record_path.write_text(json.dumps(_record()), encoding="utf-8")
    expected = pd.DataFrame([_record()]).drop(
        columns=["cell_id", "signed_gap", "mean_set_size", "class_count", "normalized_set_size"]
    )
    expected_path = tmp_path / "expected.csv"
    expected.to_csv(expected_path, index=False)
    source_path = tmp_path / "config.yaml"
    source_path.write_text("alpha: 0.1\n", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest = build_evidence_manifest(
        result_roots=[result_root],
        expected_cells=expected_path,
        source_paths=[source_path],
        output=manifest_path,
        universe="diagnostic",
    )
    assert manifest["inclusion_status"] == "included"
    _, records = load_frozen_evidence_manifest(manifest_path)
    assert len(records) == 1

    alias_root = tmp_path / "alias"
    alias_root.mkdir()
    alias_record = _record("split", horizon=1)
    (alias_root / "alias.json").write_text(json.dumps(alias_record), encoding="utf-8")
    alias_expected = tmp_path / "alias_expected.csv"
    pd.DataFrame([alias_record]).to_csv(alias_expected, index=False)
    alias_manifest = build_evidence_manifest(
        result_roots=[alias_root],
        expected_cells=alias_expected,
        source_paths=[source_path],
        output=tmp_path / "alias_manifest.json",
        universe="diagnostic",
    )
    assert alias_manifest["inclusion_status"] == "excluded"
    assert any(
        reason.startswith("temporal_split_alias")
        for reason in alias_manifest["exclusion_reasons"]
    )


def _rank_fixture(*, reverse: bool) -> pd.DataFrame:
    rows = []
    for seed in range(30):
        jitter = (seed - 14.5) * 0.0001
        for rho in (0.0, 1.0):
            a_value = 0.10 + jitter
            b_value = 0.0
            if rho == 1.0 and reverse:
                a_value, b_value = 0.0, 0.10 - jitter
            rows.extend(
                [
                    {
                        "dataset": "fixture",
                        "method": "split",
                        "n_cal": 500,
                        "alpha": 0.1,
                        "horizon": "",
                        "rho": rho,
                        "seed": seed,
                        "base_model_id": "a",
                        "signed_gap": a_value,
                    },
                    {
                        "dataset": "fixture",
                        "method": "split",
                        "n_cal": 500,
                        "alpha": 0.1,
                        "horizon": "",
                        "rho": rho,
                        "seed": seed,
                        "base_model_id": "b",
                        "signed_gap": b_value,
                    },
                ]
            )
    return pd.DataFrame(rows)


def test_rank_reversal_support_has_known_true_and_false_fixtures() -> None:
    true_result = pairwise_rank_reversal_support(_rank_fixture(reverse=True))
    assert true_result["rank_reversal_supported"].tolist() == [True]
    false_result = pairwise_rank_reversal_support(_rank_fixture(reverse=False))
    assert false_result["rank_reversal_supported"].tolist() == [False]


def test_analysis_outputs_keep_schemas_when_no_contrast_is_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "coverstress.analysis.evaluation.hierarchical_bootstrap_mean_ci",
        lambda *_args, **_kwargs: (0.0, 0.0),
    )
    fixture = _rank_fixture(reverse=False)
    fixture["normalized_set_size"] = 0.5
    fixture["mean_interval_length"] = np.nan
    summaries = configured_and_dataset_macro_summaries(fixture)
    assert "configured_cell_weighted_mean" in summaries
    assert list(calibration_size_contrasts(fixture).columns)
    assert list(temporal_paired_effects_vs_mscp(fixture).columns)


def _write_manifest_fixture(
    tmp_path: Path,
    records: list[dict],
    *,
    universe: str = "diagnostic",
    root_name: str = "scientific",
    expected_records: list[dict] | None = None,
) -> tuple[dict, Path, Path, Path]:
    result_root = tmp_path / root_name
    result_root.mkdir(parents=True)
    for index, record in enumerate(records):
        (result_root / f"record_{index}.json").write_text(
            json.dumps(record),
            encoding="utf-8",
        )
    expected_path = tmp_path / f"{root_name}_expected.csv"
    pd.DataFrame(records if expected_records is None else expected_records).to_csv(
        expected_path,
        index=False,
    )
    source_path = tmp_path / f"{root_name}_source.yaml"
    source_path.write_text("alpha: 0.1\n", encoding="utf-8")
    manifest_path = tmp_path / f"{root_name}_manifest.json"
    manifest = build_evidence_manifest(
        result_roots=[result_root],
        expected_cells=expected_path,
        source_paths=[source_path],
        output=manifest_path,
        universe=universe,
    )
    return manifest, manifest_path, source_path, result_root


@pytest.mark.parametrize(
    ("mutation", "reason_prefix"),
    [
        (
            {"source_target_identity_overlap_count": 1},
            "source_target_identity_overlap:",
        ),
        ({"probability_width": 5}, "invalid_probability_width:"),
        ({"label_max": 4}, "invalid_label_space:"),
    ],
)
def test_fault_injection_rejects_record_invariants(
    tmp_path: Path,
    mutation: dict,
    reason_prefix: str,
) -> None:
    record = {**_record(), **mutation}
    manifest, _, _, _ = _write_manifest_fixture(tmp_path, [record])
    assert manifest["inclusion_status"] == "excluded"
    assert any(
        reason.startswith(reason_prefix) for reason in manifest["exclusion_reasons"]
    )


def test_fault_injection_rejects_duplicate_missing_and_unexpected_cells(
    tmp_path: Path,
) -> None:
    duplicate_a = _record()
    duplicate_b = {**_record(), "cell_id": "duplicate"}
    duplicate_manifest, _, _, _ = _write_manifest_fixture(
        tmp_path / "duplicate",
        [duplicate_a, duplicate_b],
    )
    assert "duplicate_observed_scientific_cells:1" in duplicate_manifest[
        "exclusion_reasons"
    ]

    expected = [_record(), {**_record(), "cell_id": "missing", "seed": 1}]
    missing_manifest, _, _, _ = _write_manifest_fixture(
        tmp_path / "missing",
        [_record()],
        expected_records=expected,
    )
    assert "missing_scientific_cells:1" in missing_manifest["exclusion_reasons"]

    observed = [_record(), {**_record(), "cell_id": "unexpected", "seed": 2}]
    unexpected_manifest, _, _, _ = _write_manifest_fixture(
        tmp_path / "unexpected",
        observed,
        expected_records=[_record()],
    )
    assert "unexpected_scientific_cells:1" in unexpected_manifest[
        "exclusion_reasons"
    ]


def test_fault_injection_rejects_hash_changes_and_pilots_in_confirmatory_evidence(
    tmp_path: Path,
) -> None:
    _, manifest_path, source_path, result_root = _write_manifest_fixture(
        tmp_path / "hashes",
        [_record()],
    )
    source_path.write_text("alpha: 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source hash mismatch"):
        load_frozen_evidence_manifest(manifest_path)

    _, record_manifest_path, _, record_root = _write_manifest_fixture(
        tmp_path / "record_hash",
        [_record()],
    )
    (record_root / "record_0.json").write_text(
        json.dumps({**_record(), "signed_gap": -0.2}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="record hash mismatch"):
        load_frozen_evidence_manifest(record_manifest_path)

    pilot_manifest, _, _, _ = _write_manifest_fixture(
        tmp_path / "confirmatory",
        [_record()],
        universe="confirmatory",
        root_name="pilot_records",
    )
    assert pilot_manifest["inclusion_status"] == "excluded"
    assert any(
        reason.startswith("forbidden_result_root:")
        for reason in pilot_manifest["exclusion_reasons"]
    )
    assert result_root.exists()


@pytest.mark.parametrize(
    ("record", "reason_prefix"),
    [
        (
            {
                **_record("raps"),
                "method_selection_provenance": {
                    "selector": "stratified_source_tune_50_50",
                    "selected": {"penalty": 0.0},
                },
            },
            "raps_without_positive_selection:",
        ),
        (
            {
                **_record("raps"),
                "method_selection_provenance": {
                    "selector": "stratified_source_tune_50_50",
                    "selected": {"penalty": 0.1},
                },
                "raps_aps_identical": True,
            },
            "raps_identical_to_aps:",
        ),
    ],
)
def test_fault_injection_rejects_invalid_raps_identity(
    tmp_path: Path,
    record: dict,
    reason_prefix: str,
) -> None:
    manifest, _, _, _ = _write_manifest_fixture(tmp_path, [record])
    assert any(
        reason.startswith(reason_prefix) for reason in manifest["exclusion_reasons"]
    )


def test_fault_injection_rejects_mixed_method_selection_provenance(
    tmp_path: Path,
) -> None:
    first = {
        **_record("raps"),
        "method_selection_provenance": {
            "selector": "stratified_source_tune_50_50",
            "selected": {"penalty": 0.1},
        },
    }
    second = {
        **first,
        "cell_id": "raps-seed-1",
        "seed": 1,
        "method_selection_provenance": {
            "selector": "unregistered_selector",
            "selected": {"penalty": 0.1},
        },
    }
    manifest, _, _, _ = _write_manifest_fixture(tmp_path, [first, second])
    assert "mixed_method_selection_provenance:raps" in manifest["exclusion_reasons"]


def test_valid_fixture_is_included_and_gate_spec_controls_decision(
    tmp_path: Path,
) -> None:
    manifest, manifest_path, source_path, result_root = _write_manifest_fixture(
        tmp_path,
        [_record()],
    )
    assert manifest["inclusion_status"] == "included"
    repeated_manifest = build_evidence_manifest(
        result_roots=[result_root],
        expected_cells=tmp_path / "scientific_expected.csv",
        source_paths=[source_path],
        output=tmp_path / "repeated_manifest.json",
        universe="diagnostic",
    )
    assert (
        manifest["combined_record_checksum"]
        == repeated_manifest["combined_record_checksum"]
    )
    assert manifest["source_hashes"] == repeated_manifest["source_hashes"]

    gate_spec = {
        "schema_version": 1,
        "gate_id": "fixture_gate",
        "universe": "diagnostic",
        "conditions": {
            "static_degradation": {
                "baseline_by_task": {"classification": "split", "forecasting": "mscp"},
                "mean_signed_gap_max": -0.05,
                "per_seed_signed_gap_max": -0.02,
                "minimum_passing_seeds": 1,
                "minimum_passing_datasets": 1,
            },
            "predictor_interaction": {
                "minimum_absolute_difference": 0.05,
                "minimum_direction_agreement": 1,
                "minimum_passing_comparisons": 0,
            },
            "non_oracle_signal": {
                "minimum_mean_absolute_gap_improvement": 0.01,
                "minimum_improvement_fraction": 0.8,
                "minimum_relative_efficiency_reduction": 0.05,
                "maximum_allowed_gap_worsening": 0.01,
                "minimum_passing_comparisons": 0,
            },
            "traceability": {
                "required_coverage": 1.0,
                "require_included": True,
                "require_no_exclusions": True,
            },
        },
        "decision": {
            "pass": "authorize_confirmatory_run",
            "fail": "stop_before_confirmatory_run",
        },
    }
    output = tmp_path / "gate.json"
    gate = evaluate_gate(
        manifest_path,
        gate_spec=gate_spec,
        fidelity_verified_methods=[],
        output=output,
    )
    assert gate["all_gates_pass"]
    assert gate["decision"] == "authorize_confirmatory_run"
    assert output.exists()

    claims = tmp_path / "claims.csv"
    pd.DataFrame(
        [
            {
                "claim_id": "C1",
                "manuscript_location": "Results",
                "claim": "The fixture gate passed.",
                "evidence_artifact": str(output),
                "selector": "$.all_gates_pass",
                "statistic": "boolean",
                "observed_value": "true",
                "expected_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            }
        ]
    ).to_csv(claims, index=False)
    claim_report = assert_claim_evidence_map_pass(
        claims,
        evidence_manifest=manifest_path,
        output=tmp_path / "claim_map.csv",
    )
    assert claim_report["status"].tolist() == ["pass"]
