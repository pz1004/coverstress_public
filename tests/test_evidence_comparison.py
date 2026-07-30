from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from coverstress.analysis.comparison import (
    _maximum_absolute_difference,
    _maximum_temporal_relative_difference,
    _normalized,
    _payload_sha256,
    _record_map,
    _table_comparison,
    compare_evidence_bundles,
    verify_bundle_index,
)
from coverstress.analysis.evidence_manifest import build_evidence_manifest
from coverstress.datasets.vision import (
    VISION_EXTRACTION_POLICY_SCHEMA,
    vision_extraction_policy_fingerprint,
)
from coverstress.utils import write_json
from coverstress.workflows.case_study import _write_bundle_index


def _record(*, coverage: float = 0.9) -> dict:
    policy = {
        "schema_version": VISION_EXTRACTION_POLICY_SCHEMA,
        "backend": "fixture",
        "base_model_id": "fixture-model",
        "resolved_weights": "fixture-v1",
        "weights_sha256": "a" * 64,
        "batch_size": 8,
        "device_type": "cpu",
        "dtype": "float32",
        "preprocessing_id": "fixture-v1",
        "torch_version": "fixture",
        "torchvision_version": "fixture",
        "cuda_version": "none",
        "cudnn_version": "none",
        "deterministic_algorithms": True,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "cuda_matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
    }
    return {
        "cell_id": "fixture-cell",
        "config_hash": "fixture-config",
        "method": "aps",
        "dataset": "fixture",
        "domain_detail": "",
        "shift": "covariate",
        "native_intensity": 1.0,
        "seed": 0,
        "n_cal": 500,
        "alpha": 0.1,
        "base_model_id": "fixture-model",
        "horizon": None,
        "cov": coverage,
        "normalized_set_size": 0.5,
        "realized_c2st_auc": 0.75,
        "mean_interval_length": None,
        "method_selection_provenance": {"selected": {"penalty": 0.1}},
        "split_fingerprint": "split-v1",
        "task_head_identifier": "head-v1",
        "base_model_fingerprint": "model-v1",
        "vision_extraction_policy": policy,
        "vision_extraction_policy_fingerprint": (
            vision_extraction_policy_fingerprint(policy)
        ),
        "source_cache_fingerprint": "source-v1",
        "target_cache_fingerprint": "target-v1",
    }


def _bundle(root: Path, *, coverage: float = 0.9) -> Path:
    records = root / "records"
    records.mkdir(parents=True)
    record = _record(coverage=coverage)
    (records / "record.json").write_text(json.dumps(record), encoding="utf-8")
    expected = root / "expected_cells.csv"
    pd.DataFrame([record]).to_csv(expected, index=False)
    source = root / "provenance/source.yaml"
    source.parent.mkdir(parents=True)
    source.write_text("schema_version: 1\n", encoding="utf-8")
    build_evidence_manifest(
        result_roots=[records],
        expected_cells=expected,
        source_paths=[source],
        output=root / "evidence_manifest.json",
        universe="diagnostic",
        bundle_root=root,
    )
    analysis = root / "analysis"
    analysis.mkdir()
    pd.DataFrame(
        [
            {
                "metric": "signed_gap",
                "configured_cell_weighted_mean": coverage - 0.9,
                "equal_dataset_macro_mean": coverage - 0.9,
                "hierarchical_bootstrap_ci_low": coverage - 0.91,
                "hierarchical_bootstrap_ci_high": coverage - 0.89,
                "cell_count": 1,
                "dataset_count": 1,
                "seed_count": 1,
            }
        ]
    ).to_csv(analysis / "configured_and_dataset_macro_summaries.csv", index=False)
    pd.DataFrame(
        [
            {
                "dataset": "fixture",
                "method": "aps",
                "baseline": "split",
                "paired_seed_cell_count": 1,
                "mean_absolute_gap_improvement": 0.0,
                "improvement_fraction": 0.0,
                "mean_relative_normalized_set_size_reduction": 0.0,
                "mean_relative_mean_interval_length_reduction": None,
            }
        ]
    ).to_csv(analysis / "exact_paired_method_effects.csv", index=False)
    gate = {
        key: {"passes": key != "non_oracle_signal"}
        for key in (
            "static_degradation",
            "predictor_interaction",
            "non_oracle_signal",
            "traceability",
        )
    }
    gate["decision"] = "stop_before_confirmatory_run"
    write_json(analysis / "diagnostic_gate.json", gate)
    _write_bundle_index(root)
    return root


def test_keyed_bundle_comparison_passes_after_relocation(tmp_path: Path) -> None:
    reference = _bundle(tmp_path / "reference")
    candidate = tmp_path / "candidate"
    shutil.copytree(reference, candidate)
    report = compare_evidence_bundles(
        reference,
        candidate,
        output=tmp_path / "comparison.json",
    )
    assert report["passes"]
    assert report["reference_observed_cell_count"] == 1
    assert report["metric_differences"]["cov"]["maximum_absolute_difference"] == 0.0


def test_keyed_bundle_comparison_rejects_metric_drift(tmp_path: Path) -> None:
    reference = _bundle(tmp_path / "reference", coverage=0.9)
    candidate = _bundle(tmp_path / "candidate", coverage=0.92)
    report = compare_evidence_bundles(
        reference,
        candidate,
        output=tmp_path / "comparison.json",
    )
    assert not report["passes"]
    assert report["metric_differences"]["cov"]["maximum_absolute_difference"] == pytest.approx(
        0.02
    )


def test_bundle_index_rejects_changed_file(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path / "bundle")
    (bundle / "provenance/source.yaml").write_text(
        "schema_version: altered\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="bundle file hash mismatch"):
        verify_bundle_index(bundle)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"schema_version": 2}, "unsupported bundle index schema"),
        ({"path_mode": "absolute"}, "bundle index must use bundle_relative"),
        ({"file_hashes": {}}, "bundle index contains no file hashes"),
        ({"combined_checksum": "altered"}, "combined checksum mismatch"),
    ],
)
def test_bundle_index_rejects_invalid_contract_fields(
    tmp_path: Path,
    mutation: dict,
    message: str,
) -> None:
    bundle = _bundle(tmp_path / "bundle")
    index = bundle / "bundle_index.json"
    payload = json.loads(index.read_text(encoding="utf-8"))
    payload.update(mutation)
    index.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        verify_bundle_index(bundle)


def test_bundle_index_rejects_path_traversal(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path / "bundle")
    index = bundle / "bundle_index.json"
    payload = json.loads(index.read_text(encoding="utf-8"))
    payload["file_hashes"] = {"../outside": "a" * 64}
    payload["combined_checksum"] = _payload_sha256(payload["file_hashes"])
    index.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="path traversal"):
        verify_bundle_index(bundle)


def test_bundle_index_rejects_symlink_escape(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path / "bundle")
    outside = tmp_path / "outside"
    outside.write_text("outside", encoding="utf-8")
    (bundle / "escape").symlink_to(outside)
    index = bundle / "bundle_index.json"
    payload = json.loads(index.read_text(encoding="utf-8"))
    payload["file_hashes"] = {"escape": "a" * 64}
    payload["combined_checksum"] = _payload_sha256(payload["file_hashes"])
    index.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="path escapes root"):
        verify_bundle_index(bundle)


def test_record_and_metric_helpers_cover_missingness_and_duplicates() -> None:
    assert _normalized(float("nan")) == ""
    record = _record()
    duplicate = pd.DataFrame([record, record])
    with pytest.raises(ValueError, match="duplicate scientific record key"):
        _record_map(duplicate)

    key = ("fixture",)
    both_missing = ({key: {"cov": None}}, {key: {"cov": float("nan")}})
    assert _maximum_absolute_difference(*both_missing, [key], "cov") == (0.0, 0)
    one_missing = ({key: {"cov": None}}, {key: {"cov": 0.9}})
    maximum, count = _maximum_absolute_difference(*one_missing, [key], "cov")
    assert maximum == float("inf")
    assert count == 0

    temporal_missing = (
        {key: {"mean_interval_length": None}},
        {key: {"mean_interval_length": 1.0}},
    )
    maximum, count = _maximum_temporal_relative_difference(
        *temporal_missing,
        [key],
    )
    assert maximum == float("inf")
    assert count == 0
    temporal = (
        {key: {"mean_interval_length": 2.0}},
        {key: {"mean_interval_length": 2.01}},
    )
    maximum, count = _maximum_temporal_relative_difference(*temporal, [key])
    assert maximum == pytest.approx(0.005)
    assert count == 1


@pytest.mark.parametrize(
    ("reference", "candidate", "keys", "reason"),
    [
        (
            pd.DataFrame([{"key": "a", "value": 1.0}]),
            pd.DataFrame([{"key": "a", "other": 1.0}]),
            ("key",),
            "column_mismatch",
        ),
        (
            pd.DataFrame([{"key": "a", "value": 1.0}]),
            pd.DataFrame([{"key": "a", "value": 1.0}]),
            ("missing",),
            "declared_key_missing",
        ),
        (
            pd.DataFrame(
                [{"key": "a", "value": 1.0}, {"key": "a", "value": 2.0}]
            ),
            pd.DataFrame(
                [{"key": "a", "value": 1.0}, {"key": "a", "value": 2.0}]
            ),
            ("key",),
            "duplicate_declared_key",
        ),
        (
            pd.DataFrame([{"key": "a", "value": 1.0}]),
            pd.DataFrame([{"key": "b", "value": 1.0}]),
            ("key",),
            "declared_key_mismatch",
        ),
        (
            pd.DataFrame([{"key": "a", "value": None}]),
            pd.DataFrame([{"key": "a", "value": 1.0}]),
            ("key",),
            "numeric_missingness_mismatch",
        ),
    ],
)
def test_table_comparison_rejects_contract_mismatches(
    tmp_path: Path,
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    keys: tuple[str, ...],
    reason: str,
) -> None:
    reference_path = tmp_path / "reference.csv"
    candidate_path = tmp_path / "candidate.csv"
    reference.to_csv(reference_path, index=False)
    candidate.to_csv(candidate_path, index=False)
    report = _table_comparison(reference_path, candidate_path, keys=keys)
    assert report["reason"] == reason
    assert not report["passes"]


def test_table_comparison_reports_exact_string_mismatch(tmp_path: Path) -> None:
    reference = pd.DataFrame([{"key": "a", "label": "left", "value": 1.0}])
    candidate = pd.DataFrame([{"key": "a", "label": "right", "value": 1.0}])
    reference_path = tmp_path / "reference.csv"
    candidate_path = tmp_path / "candidate.csv"
    reference.to_csv(reference_path, index=False)
    candidate.to_csv(candidate_path, index=False)
    report = _table_comparison(reference_path, candidate_path, keys=("key",))
    assert report["exact_mismatch_columns"] == ["label"]
    assert not report["passes"]
