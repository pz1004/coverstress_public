from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from coverstress.analysis import evaluation
from coverstress.analysis.evaluation import (
    build_analysis_bundle,
    calibration_size_contrasts,
    exact_paired_method_effects,
    hierarchical_bootstrap_mean_ci,
    temporal_paired_effects_vs_mscp,
)
from coverstress.analysis.evidence_manifest import (
    _load_expected_cells,
    _load_records,
    _normalise_scalar,
    _payload_sha256,
    _record_files,
    _scientific_key,
    build_evidence_manifest,
    load_frozen_evidence_manifest,
)
from coverstress.analysis.fault_injection import (
    _execute_fault,
    _matching_reason,
    _run_valid_control,
    infrastructure_validation_passed,
    validate_infrastructure,
)
from coverstress.analysis.method_fidelity import (
    evaluate_method_fidelity,
    fidelity_verified_methods,
)
from coverstress.datasets.splits import SPLIT_ROLES, SplitManifest
from coverstress.datasets.vision import VisionCache
from coverstress.datasets.vision_splits import (
    _balanced_identity_indices,
    assert_source_target_identity_disjoint,
    build_identity_aware_target_manifest,
    build_joint_imagenet_identity_manifests,
    build_seeded_source_manifest,
    underlying_vision_identity,
)


def _classification_record(
    *,
    cell_id: str = "cell-0",
    method: str = "split",
    seed: int = 0,
    rho: float = 1.0,
    predictor: str = "a",
    n_cal: int = 500,
    signed_gap: float = -0.1,
) -> dict:
    return {
        "cell_id": cell_id,
        "config_hash": "cfg",
        "method": method,
        "dataset": "fixture",
        "domain_detail": "",
        "shift": "covariate",
        "rho": rho,
        "native_intensity": rho,
        "seed": seed,
        "n_cal": n_cal,
        "alpha": 0.1,
        "base_model_id": predictor,
        "horizon": None,
        "signed_gap": signed_gap,
        "mean_set_size": 2.0,
        "class_count": 4,
        "normalized_set_size": 0.5,
        "mean_interval_length": None,
        "source_target_identity_overlap_count": 0,
        "probability_width": 4,
        "label_min": 0,
        "label_max": 3,
    }


def _included_manifest(tmp_path: Path, records: list[dict]) -> Path:
    root = tmp_path / "results"
    root.mkdir(parents=True)
    for index, record in enumerate(records):
        (root / f"{index}.json").write_text(json.dumps(record), encoding="utf-8")
    expected = tmp_path / "expected.csv"
    pd.DataFrame(records).to_csv(expected, index=False)
    source = tmp_path / "source.yaml"
    source.write_text("schema_version: 1\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    payload = build_evidence_manifest(
        result_roots=[root],
        expected_cells=expected,
        source_paths=[source],
        output=manifest,
        universe="diagnostic",
    )
    assert payload["inclusion_status"] == "included"
    return manifest


def test_hierarchical_bootstrap_and_exact_effect_paths() -> None:
    normalized = evaluation._normalise_columns(
        pd.DataFrame({"native_intensity": [0.5]})
    )
    assert normalized["rho"].tolist() == [0.5]
    with pytest.raises(KeyError):
        hierarchical_bootstrap_mean_ci(
            pd.DataFrame({"dataset": [], "seed": []}),
            value_column="value",
            n_boot=8,
        )
    empty = pd.DataFrame(columns=["dataset", "seed", "value"])
    low, high = hierarchical_bootstrap_mean_ci(empty, value_column="value", n_boot=8)
    assert np.isnan(low) and np.isnan(high)

    rows = []
    for dataset, horizon, baseline in (
        ("classification", None, "split"),
        ("forecasting", 1, "mscp"),
    ):
        for method, gap, size, length in (
            (baseline, -0.10, 0.50, 2.0),
            ("candidate", -0.05, 0.40, 1.5),
            ("unpaired", -0.04, 0.30, 1.2),
        ):
            rows.append(
                {
                    "dataset": dataset,
                    "domain_detail": "",
                    "shift": "temporal" if horizon else "covariate",
                    "rho": 1.0,
                    "base_model_id": "model",
                    "alpha": 0.1,
                    "n_cal": 500 if method != "unpaired" else 50,
                    "horizon": horizon,
                    "seed": 0,
                    "method": method,
                    "signed_gap": gap,
                    "normalized_set_size": size if horizon is None else np.nan,
                    "mean_interval_length": length if horizon is not None else np.nan,
                }
            )
    frame = pd.DataFrame(rows)
    paired = exact_paired_method_effects(frame)
    assert set(paired["method"]) == {"candidate"}
    assert paired["mean_relative_normalized_set_size_reduction"].notna().any()
    assert paired["mean_relative_mean_interval_length_reduction"].notna().any()
    temporal = temporal_paired_effects_vs_mscp(frame)
    assert temporal["baseline"].tolist() == ["mscp"]


def test_calibration_contrasts_cover_both_registered_comparisons() -> None:
    rows = []
    for n_cal, gap in ((50, -0.20), (500, -0.10), (1000, -0.08)):
        rows.append(
            {
                "method": "split",
                "dataset": "fixture",
                "domain_detail": "",
                "shift": "covariate",
                "rho": 1.0,
                "base_model_id": "model",
                "alpha": 0.1,
                "horizon": None,
                "seed": 0,
                "n_cal": n_cal,
                "signed_gap": gap,
            }
        )
    contrasts = calibration_size_contrasts(pd.DataFrame(rows))
    assert contrasts["contrast"].tolist() == ["50_vs_500", "500_vs_max"]


def test_rank_reversal_guard_and_wilcoxon_error_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    incomplete = pd.DataFrame(
        [
            {
                "dataset": "d",
                "method": "split",
                "n_cal": 500,
                "alpha": 0.1,
                "horizon": "",
                "rho": 0.0,
                "seed": 0,
                "base_model_id": "a",
                "signed_gap": 0.1,
            }
        ]
    )
    assert evaluation.pairwise_rank_reversal_support(incomplete).empty

    rows = []
    for seed in range(3):
        for rho, a, b in ((0.0, 0.2, 0.0), (1.0, -0.2, 0.0)):
            for predictor, value in (("a", a), ("b", b)):
                rows.append(
                    {
                        "dataset": "d",
                        "method": "split",
                        "n_cal": 500,
                        "alpha": 0.1,
                        "horizon": "",
                        "rho": rho,
                        "seed": seed,
                        "base_model_id": predictor,
                        "signed_gap": value,
                    }
                )

    def _raise(_values):
        raise ValueError("degenerate fixture")

    monkeypatch.setattr(evaluation, "wilcoxon", _raise)
    result = evaluation.pairwise_rank_reversal_support(
        pd.DataFrame(rows), minimum_seeds=3
    )
    assert result["low_p_value"].tolist() == [1.0]
    assert result["high_p_value"].tolist() == [1.0]

    one_sided = pd.DataFrame(
        [
            {
                "dataset": "partial",
                "method": "split",
                "n_cal": 500,
                "alpha": 0.1,
                "horizon": "",
                "rho": rho,
                "seed": seed,
                "base_model_id": predictor,
                "signed_gap": value,
            }
            for rho, seed, predictor, value in (
                (0.0, 0, "a", 0.2),
                (0.0, 0, "b", 0.0),
                (1.0, 1, "a", -0.2),
            )
        ]
    )
    assert evaluation.pairwise_rank_reversal_support(one_sided).empty
    no_common_seed = pd.DataFrame(
        [
            {
                "dataset": "no-common",
                "method": "split",
                "n_cal": 500,
                "alpha": 0.1,
                "horizon": "",
                "rho": rho,
                "seed": seed,
                "base_model_id": predictor,
                "signed_gap": value,
            }
            for rho, seed, predictor, value in (
                (0.0, 0, "a", 0.2),
                (0.0, 0, "b", 0.0),
                (1.0, 1, "a", -0.2),
                (1.0, 1, "b", 0.0),
            )
        ]
    )
    assert evaluation.pairwise_rank_reversal_support(no_common_seed).empty


def test_gate_spec_validation_and_analysis_bundle(tmp_path: Path) -> None:
    for specification, message in (
        ({"schema_version": 2}, "schema_version"),
        (
            {"schema_version": 1, "conditions": {}, "decision": {"pass": "yes", "fail": "no"}},
            "define exactly",
        ),
        (
            {
                "schema_version": 1,
                "conditions": {
                    name: {}
                    for name in (
                        "static_degradation",
                        "predictor_interaction",
                        "non_oracle_signal",
                        "traceability",
                    )
                },
                "decision": {},
            },
            "decision",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            evaluation._load_gate_spec(specification)

    manifest = _included_manifest(tmp_path, [_classification_record()])
    artifacts = build_analysis_bundle(manifest, output_dir=tmp_path / "analysis")
    assert all(path.exists() for path in artifacts.values())

    yaml_spec = tmp_path / "invalid-gate.yaml"
    yaml_spec.write_text("schema_version: 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        evaluation._load_gate_spec(yaml_spec)


def test_gate_exercises_predictor_and_verified_method_signals(tmp_path: Path) -> None:
    records = []
    for seed in (0, 1):
        for predictor in ("a", "b"):
            for rho in (0.0, 1.0):
                baseline_gap = -0.01
                if rho == 1.0:
                    baseline_gap = -0.10 if predictor == "a" else -0.03
                records.append(
                    _classification_record(
                        cell_id=f"split-{seed}-{predictor}-{rho}",
                        seed=seed,
                        rho=rho,
                        predictor=predictor,
                        signed_gap=baseline_gap,
                    )
                )
                candidate = _classification_record(
                    cell_id=f"candidate-{seed}-{predictor}-{rho}",
                    method="candidate",
                    seed=seed,
                    rho=rho,
                    predictor=predictor,
                    signed_gap=baseline_gap / 2,
                )
                candidate["mean_set_size"] = 1.6
                candidate["normalized_set_size"] = 0.4
                records.append(candidate)
                if seed == 0 and predictor == "a" and rho == 0.0:
                    unverified = dict(candidate)
                    unverified["cell_id"] = "unverified"
                    unverified["method"] = "unverified"
                    records.append(unverified)
    records.append(
        _classification_record(
            cell_id="no-baseline",
            method="candidate",
            predictor="single",
            signed_gap=-0.02,
        )
        | {"dataset": "candidate_only"}
    )
    records.extend(
        [
            _classification_record(
                cell_id="partial-a-low",
                method="split",
                rho=0.0,
                predictor="a",
            )
            | {"dataset": "partial_interaction"},
            _classification_record(
                cell_id="partial-a-high",
                method="split",
                rho=1.0,
                predictor="a",
            )
            | {"dataset": "partial_interaction"},
            _classification_record(
                cell_id="partial-b-low",
                method="split",
                rho=0.0,
                predictor="b",
            )
            | {"dataset": "partial_interaction"},
        ]
    )
    manifest = _included_manifest(tmp_path, records)
    specification = {
        "schema_version": 1,
        "gate_id": "complete-branch-fixture",
        "universe": "diagnostic",
        "conditions": {
            "static_degradation": {
                "baseline_by_task": {"classification": "split", "forecasting": "mscp"},
                "mean_signed_gap_max": -0.02,
                "per_seed_signed_gap_max": -0.02,
                "minimum_passing_seeds": 1,
                "minimum_passing_datasets": 1,
            },
            "predictor_interaction": {
                "minimum_absolute_difference": 0.01,
                "minimum_direction_agreement": 1,
                "minimum_passing_comparisons": 1,
            },
            "non_oracle_signal": {
                "minimum_mean_absolute_gap_improvement": 0.001,
                "minimum_improvement_fraction": 0.0,
                "minimum_relative_efficiency_reduction": 0.05,
                "maximum_allowed_gap_worsening": 0.01,
                "minimum_passing_comparisons": 1,
            },
            "traceability": {
                "required_coverage": 1.0,
                "require_included": True,
                "require_no_exclusions": True,
            },
        },
        "decision": {"pass": "continue", "fail": "stop"},
    }
    gate = evaluation.evaluate_gate(
        manifest,
        gate_spec=specification,
        fidelity_verified_methods=["candidate"],
        output=tmp_path / "gate.json",
    )
    assert gate["predictor_interaction"]["cells"]
    assert gate["non_oracle_signal"]["cells"]
    mismatch = dict(specification, universe="release")
    with pytest.raises(ValueError, match="universe"):
        evaluation.evaluate_gate(
            manifest,
            gate_spec=mismatch,
            fidelity_verified_methods=[],
            output=tmp_path / "mismatch.json",
        )


def test_expected_cell_and_record_input_guards(tmp_path: Path) -> None:
    assert _normalise_scalar(True) is True
    assert _scientific_key({"rho": 1.0})[4] == 1.0
    with pytest.raises(FileNotFoundError):
        _load_expected_cells(tmp_path / "missing.csv")
    unsupported = tmp_path / "expected.txt"
    unsupported.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="CSV or JSON"):
        _load_expected_cells(unsupported)
    empty_json = tmp_path / "empty.json"
    empty_json.write_text(json.dumps({"cells": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="at least one"):
        _load_expected_cells(empty_json)
    expected_json = tmp_path / "expected.json"
    expected_json.write_text(
        json.dumps({"cells": [_classification_record()]}), encoding="utf-8"
    )
    assert len(_load_expected_cells(expected_json)) == 1

    with pytest.raises(FileNotFoundError):
        _record_files([tmp_path / "missing-results"])
    empty_root = tmp_path / "empty-results"
    empty_root.mkdir()
    with pytest.raises(ValueError, match="no JSON"):
        _record_files([empty_root])
    invalid = tmp_path / "invalid.json"
    invalid.write_text("[]", encoding="utf-8")
    records, reasons = _load_records([invalid])
    assert not records and reasons[0].startswith("not_result_record:")


def test_manifest_alias_duplicate_and_frozen_integrity_guards(tmp_path: Path) -> None:
    record = _classification_record()
    root = tmp_path / "results"
    root.mkdir()
    (root / "record.json").write_text(json.dumps(record), encoding="utf-8")
    expected = tmp_path / "expected.csv"
    pd.DataFrame([record, record]).to_csv(expected, index=False)
    source = tmp_path / "source.yaml"
    source.write_text("schema_version: 1\n", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    with pytest.warns(DeprecationWarning):
        manifest = build_evidence_manifest(
            result_roots=[root],
            expected_cells=expected,
            source_paths=[source],
            output=manifest_path,
            universe="full",
        )
    assert manifest["universe"] == "confirmatory"
    assert "duplicate_expected_scientific_cells:1" in manifest["exclusion_reasons"]
    with pytest.raises(ValueError, match="must be"):
        build_evidence_manifest(
            result_roots=[root],
            expected_cells=expected,
            source_paths=[source],
            output=tmp_path / "bad.json",
            universe="unknown",
        )
    with pytest.raises(ValueError, match="excluded"):
        load_frozen_evidence_manifest(manifest_path)

    included = _included_manifest(tmp_path / "included", [record])
    payload = json.loads(included.read_text(encoding="utf-8"))
    payload["combined_record_checksum"] = "0" * 64
    checksum_payload = dict(payload)
    checksum_payload.pop("manifest_checksum")
    payload["manifest_checksum"] = _payload_sha256(checksum_payload)
    included.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="combined record checksum"):
        load_frozen_evidence_manifest(included)


def test_manifest_negative_labels_provenance_presence_and_unreadable_freeze(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = _classification_record(cell_id="first", seed=0)
    first["label_min"] = -1
    first["method_selection_provenance"] = {"selector": "fixed"}
    second = _classification_record(cell_id="second", seed=1)
    root = tmp_path / "results"
    root.mkdir()
    for index, record in enumerate((first, second)):
        (root / f"{index}.json").write_text(json.dumps(record), encoding="utf-8")
    expected = tmp_path / "expected.csv"
    pd.DataFrame([first, second]).to_csv(expected, index=False)
    source = tmp_path / "source.yaml"
    source.write_text("schema_version: 1\n", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    payload = build_evidence_manifest(
        result_roots=[root],
        expected_cells=expected,
        source_paths=[source],
        output=manifest_path,
        universe="diagnostic",
    )
    assert any(reason.startswith("invalid_label_space:") for reason in payload["exclusion_reasons"])
    assert "mixed_method_selection_provenance_presence:split" in payload["exclusion_reasons"]

    included = _included_manifest(tmp_path / "included", [_classification_record()])
    monkeypatch.setattr(
        "coverstress.analysis.evidence_manifest._load_records",
        lambda _paths: ([], ["unreadable_record:fixture:JSONDecodeError"]),
    )
    with pytest.raises(ValueError, match="unreadable records"):
        load_frozen_evidence_manifest(included)


def _vision_cache(sample_ids: list[str], *, domains: list[str] | None = None) -> VisionCache:
    n = len(sample_ids)
    return VisionCache(
        logits=np.zeros((n, 3)),
        features=np.zeros((n, 2)),
        y=np.arange(n) % 3,
        sample_ids=np.asarray(sample_ids),
        groups={} if domains is None else {"domain": np.asarray(domains)},
    )


def _empty_manifest(dataset: str, splits: dict[str, np.ndarray]) -> SplitManifest:
    return SplitManifest(
        dataset=dataset,
        split_manifest_id=f"{dataset}-fixture",
        splits=splits,
        metadata={},
    )


def test_vision_identity_parsing_and_manifest_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert underlying_vision_identity("cifar10:train:7", dataset="cifar10") == "cifar10:train:7"
    assert (
        underlying_vision_identity("cifar10c:fog:severity_5:7", dataset="cifar10c")
        == "cifar10:test:7"
    )
    assert (
        underlying_vision_identity("/x/ILSVRC.JPEG", dataset="imagenet")
        == "imagenet_val:ilsvrc.jpeg"
    )
    with pytest.raises(ValueError, match="cannot parse CIFAR"):
        underlying_vision_identity("bad", dataset="cifar10")
    with pytest.raises(ValueError, match="unsupported"):
        underlying_vision_identity("x", dataset="other")
    with pytest.raises(ValueError, match="cannot parse ImageNet"):
        underlying_vision_identity("", dataset="imagenet")

    splits = {role: np.asarray([], dtype=np.int64) for role in SPLIT_ROLES}
    template = _empty_manifest("fixture", splits)
    with pytest.raises(ValueError, match="unknown fixed"):
        build_seeded_source_manifest(template, seed=0, fixed_roles=("bad",))

    class _InvalidTemplate:
        dataset = "invalid"
        metadata: dict = {}

        @staticmethod
        def role(role: str) -> np.ndarray:
            return (
                np.asarray([0], dtype=np.int64)
                if role in {"source_train", "source_tune"}
                else np.asarray([], dtype=np.int64)
            )

        @staticmethod
        def fingerprint() -> str:
            return "invalid"

    with pytest.raises(ValueError, match="only 1 remain"):
        build_seeded_source_manifest(
            _InvalidTemplate(),  # type: ignore[arg-type]
            seed=0,
            fixed_roles=(),
        )

    target = _vision_cache(["cifar10c:fog:severity_5:0"], domains=["fog"])
    counts = {role: 0 for role in SPLIT_ROLES}
    counts["source_train"] = 1
    with pytest.raises(ValueError, match="cannot allocate source"):
        build_identity_aware_target_manifest(target, dataset="cifar10c", seed=0, counts=counts)
    with pytest.raises(ValueError, match="missing roles"):
        build_identity_aware_target_manifest(
            target, dataset="cifar10c", seed=0, counts={"source_train": 0}
        )
    counts = {role: 0 for role in SPLIT_ROLES}
    counts["target_test"] = 2
    with pytest.raises(ValueError, match="only 1"):
        _balanced_identity_indices(
            target,
            dataset="cifar10c",
            count=2,
            seed=0,
            excluded_identities=set(),
        )

    monkeypatch.setattr(
        "coverstress.datasets.vision_splits._balanced_identity_indices",
        lambda *_args, **_kwargs: np.asarray([0, 0], dtype=np.int64),
    )
    counts["target_test"] = 2
    with pytest.raises(ValueError, match="more than one corruption"):
        build_identity_aware_target_manifest(target, dataset="cifar10c", seed=0, counts=counts)


def test_vision_overlap_and_joint_imagenet_manifests() -> None:
    source_ids = [f"/clean/ILSVRC2012_val_{index:08d}.JPEG" for index in range(12)]
    target_ids = [
        f"/{domain}/ILSVRC2012_val_{index:08d}.JPEG"
        for domain in ("fog", "snow")
        for index in range(12)
    ]
    source = _vision_cache(source_ids)
    target = _vision_cache(
        target_ids,
        domains=[domain for domain in ("fog", "snow") for _ in range(12)],
    )
    source_counts = {
        "source_train": 1,
        "source_tune": 1,
        "source_cal": 2,
        "target_adapt_unlabeled": 0,
        "c2st_pool": 2,
        "target_test": 0,
    }
    target_counts = {role: 0 for role in SPLIT_ROLES}
    target_counts["target_adapt_unlabeled"] = 2
    target_counts["c2st_pool"] = 2
    target_counts["target_test"] = 2
    source_manifest, target_manifest = build_joint_imagenet_identity_manifests(
        source,
        target,
        seed=1,
        source_counts=source_counts,
        target_counts=target_counts,
    )
    assert source_manifest.fingerprint()
    assert target_manifest.fingerprint()

    excessive = dict(target_counts)
    excessive["target_test"] = 20
    with pytest.raises(ValueError, match="exceed"):
        build_joint_imagenet_identity_manifests(
            source,
            target,
            seed=1,
            source_counts=source_counts,
            target_counts=excessive,
        )

    source_splits = {role: np.asarray([], dtype=np.int64) for role in SPLIT_ROLES}
    target_splits = {role: np.asarray([], dtype=np.int64) for role in SPLIT_ROLES}
    source_splits["source_train"] = np.asarray([0])
    target_splits["target_test"] = np.asarray([0])
    with pytest.raises(ValueError, match="identities overlap"):
        assert_source_target_identity_disjoint(
            source,
            _empty_manifest("source", source_splits),
            target,
            _empty_manifest("target", target_splits),
            source_dataset="imagenet",
            target_dataset="imagenetc",
        )


def test_method_fidelity_all_metric_paths(tmp_path: Path) -> None:
    evidence = tmp_path / "fidelity.csv"
    pd.DataFrame(
        [
            {
                "method": "mscp",
                "headline_metric": "coverage",
                "reference_coverage": 0.90,
                "reproduced_coverage": 0.91,
            },
            {
                "method": "enbpi",
                "headline_metric": "coverage",
                "reference_coverage": 0.90,
                "reproduced_coverage": 0.80,
            },
            {
                "method": "agaci",
                "headline_metric": "efficiency",
                "reference_efficiency": 2.0,
                "reproduced_efficiency": 2.1,
            },
            {
                "method": "cptc",
                "headline_metric": "efficiency",
                "reference_efficiency": 2.0,
                "reproduced_efficiency": 3.0,
            },
            {
                "method": "lr_qr",
                "headline_metric": "other",
                "reference_coverage": 0.90,
                "reproduced_coverage": 0.91,
            },
        ]
    ).to_csv(evidence, index=False)
    output = tmp_path / "report.csv"
    report = evaluate_method_fidelity(evidence, output=output)
    assert report["primary_comparison_eligible"].tolist() == [
        True,
        False,
        True,
        False,
        True,
    ]
    assert fidelity_verified_methods(output) == ("agaci", "lr_qr", "mscp")

    missing = tmp_path / "missing.csv"
    with pytest.raises(FileNotFoundError):
        evaluate_method_fidelity(missing, output=output)
    empty = tmp_path / "empty.csv"
    pd.DataFrame(columns=["method"]).to_csv(empty, index=False)
    missing_report = evaluate_method_fidelity(empty, output=output)
    assert not missing_report["primary_comparison_eligible"].any()


def test_fault_injection_failure_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _matching_reason("expected", []) == ""
    with pytest.raises(ValueError, match="unknown"):
        _execute_fault(tmp_path / "unknown", "not_registered")

    for payload, message in (
        ({"schema_version": 2, "faults": [{}]}, "schema_version"),
        ({"schema_version": 1, "faults": []}, "at least one"),
        ({"schema_version": 1, "faults": ["bad"]}, "non-empty fault_id"),
        (
            {
                "schema_version": 1,
                "faults": [{"fault_id": "source_target_identity_overlap"}],
            },
            "detection_layer",
        ),
    ):
        spec = tmp_path / f"spec-{len(list(tmp_path.glob('spec-*')))}.yaml"
        import yaml

        spec.write_text(yaml.safe_dump(payload), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            validate_infrastructure(spec, output=tmp_path / "report.csv")

    malformed = pd.DataFrame({"fault_id": ["x"]})
    with pytest.raises(ValueError, match="missing columns"):
        infrastructure_validation_passed(malformed)

    monkeypatch.setattr(
        "coverstress.analysis.fault_injection.load_frozen_evidence_manifest",
        lambda *_args, **_kwargs: ({}, pd.DataFrame()),
    )
    assert _execute_fault(tmp_path / "postbuild", "changed_source_hash") == []

    def _fail_control(*_args, **_kwargs):
        raise ValueError("controlled rejection")

    monkeypatch.setattr(
        "coverstress.analysis.fault_injection.load_frozen_evidence_manifest",
        _fail_control,
    )
    ok, reason = _run_valid_control(tmp_path / "control")
    assert not ok and reason == "controlled rejection"
