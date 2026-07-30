"""Executable fault injection for the fail-closed evidence lifecycle."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coverstress.analysis.evidence_manifest import (
    build_evidence_manifest,
    load_frozen_evidence_manifest,
)
from coverstress.basemodels import get_base_model
from coverstress.datasets.vision import (
    VISION_EXTRACTION_POLICY_SCHEMA,
    validate_vision_extraction_policy,
    vision_extraction_policy_fingerprint,
)
from coverstress.utils import ensure_dir, load_yaml

FAULT_REPORT_COLUMNS = [
    "case_type",
    "fault_id",
    "detection_layer",
    "expected_reason",
    "observed_reason",
    "detection_status",
    "valid_control_status",
    "runtime_seconds",
]


def _extraction_policy(*, batch_size: int = 64) -> dict[str, Any]:
    return {
        "schema_version": VISION_EXTRACTION_POLICY_SCHEMA,
        "backend": "fault_fixture",
        "base_model_id": "fixture_model",
        "resolved_weights": "fixture_weights_v1",
        "weights_sha256": "1" * 64,
        "batch_size": batch_size,
        "device_type": "cpu",
        "dtype": "float32",
        "preprocessing_id": "fault_fixture_preprocessing_v1",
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


def _base_record(
    *,
    cell_id: str = "control-seed-0",
    method: str = "aps",
    seed: int = 0,
    horizon: int | None = None,
) -> dict[str, Any]:
    classification = horizon is None
    record: dict[str, Any] = {
        "cell_id": cell_id,
        "config_hash": "fixture-config-v1",
        "method": method,
        "dataset": "fault_fixture",
        "domain_detail": "",
        "shift": "covariate" if classification else "temporal",
        "rho": 1.0,
        "native_intensity": 1.0,
        "seed": seed,
        "n_cal": 500,
        "alpha": 0.1,
        "base_model_id": "fixture_model",
        "horizon": horizon,
        "signed_gap": -0.05,
        "mean_set_size": 2.0 if classification else None,
        "class_count": 4 if classification else None,
        "normalized_set_size": 0.5 if classification else None,
        "mean_interval_length": None if classification else 1.0,
        "source_target_identity_overlap_count": 0,
        "probability_width": 4 if classification else None,
        "label_min": 0 if classification else None,
        "label_max": 3 if classification else None,
    }
    if classification:
        policy = _extraction_policy()
        record.update(
            {
                "vision_extraction_policy": policy,
                "vision_extraction_policy_fingerprint": (
                    vision_extraction_policy_fingerprint(policy)
                ),
                "source_cache_fingerprint": "source-cache-v1",
                "target_cache_fingerprint": "target-cache-v1",
                "task_head_identifier": "task-head-v1",
                "base_model_fingerprint": "base-model-v1",
                "probability_all_finite": True,
                "probability_min": 0.05,
                "probability_max": 0.7,
                "probability_row_sum_max_error": 0.0,
            }
        )
    if method == "raps":
        record["method_selection_provenance"] = {
            "selector": "stratified_source_tune_v1",
            "selected": {"penalty": 0.01, "k_reg": 1},
        }
        record["raps_aps_identical"] = False
    return record


def _write_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_expected(path: Path, records: list[dict[str, Any]]) -> None:
    pd.DataFrame(records).to_csv(path, index=False)


def _matching_reason(expected: str, observed: list[str]) -> str:
    for reason in observed:
        if reason == expected or reason.startswith(f"{expected}:"):
            return expected
    return observed[0] if observed else ""


def _build_case(
    case_root: Path,
    *,
    records: list[dict[str, Any]],
    expected: list[dict[str, Any]] | None = None,
    universe: str = "diagnostic",
    result_directory_name: str = "results",
    missing_source: bool = False,
    malformed_record: bool = False,
    portable: bool = False,
) -> tuple[dict[str, Any], Path, Path, Path]:
    result_root = case_root / result_directory_name
    ensure_dir(result_root)
    if malformed_record:
        (result_root / "record-0.json").write_text("{not-json", encoding="utf-8")
    else:
        for index, record in enumerate(records):
            _write_json(result_root / f"record-{index}.json", record)
    expected_path = case_root / "expected.csv"
    _write_expected(expected_path, expected if expected is not None else records)
    source_path = case_root / ("missing-source.yaml" if missing_source else "source.yaml")
    if not missing_source:
        source_path.write_text("schema_version: 1\n", encoding="utf-8")
    manifest_path = case_root / "manifest.json"
    manifest = build_evidence_manifest(
        result_roots=[result_root],
        expected_cells=expected_path,
        source_paths=[source_path],
        output=manifest_path,
        universe=universe,
        bundle_root=case_root if portable else None,
    )
    return manifest, manifest_path, source_path, result_root


def _execute_fault(case_root: Path, fault_id: str) -> list[str]:
    record = _base_record()
    expected: list[dict[str, Any]] | None = None
    records = [record]
    universe = "diagnostic"
    result_directory_name = "results"
    missing_source = False
    malformed_record = False
    post_build = ""

    if fault_id == "source_target_identity_overlap":
        record["source_target_identity_overlap_count"] = 1
    elif fault_id == "invalid_label_range":
        record["label_max"] = 4
    elif fault_id == "probability_width_mismatch":
        record["probability_width"] = 5
    elif fault_id == "invalid_prediction_set_size":
        record["mean_set_size"] = 5.0
        record["normalized_set_size"] = 1.25
    elif fault_id == "invalid_normalized_set_size":
        record["normalized_set_size"] = 0.75
    elif fault_id == "duplicate_observed_cell":
        records = [record, dict(record, cell_id="duplicate-file")]
    elif fault_id == "missing_cell":
        expected = [record, _base_record(cell_id="expected-seed-1", seed=1)]
    elif fault_id == "unexpected_cell":
        records = [record, _base_record(cell_id="unexpected-seed-1", seed=1)]
        expected = [record]
    elif fault_id == "configuration_hash_mismatch":
        expected = [dict(record)]
        record["config_hash"] = "altered-config"
    elif fault_id == "changed_source_hash":
        post_build = "source"
    elif fault_id == "changed_record_hash":
        post_build = "record"
    elif fault_id == "missing_source_path":
        missing_source = True
    elif fault_id == "malformed_result_record":
        malformed_record = True
    elif fault_id == "pilot_in_confirmatory_evidence":
        universe = "confirmatory"
        result_directory_name = "pilot_results"
    elif fault_id == "temporal_split_alias":
        record = _base_record(method="split", horizon=1)
        records = [record]
    elif fault_id == "zero_regularization_raps":
        record = _base_record(method="raps")
        record["method_selection_provenance"]["selected"]["penalty"] = 0.0
        records = [record]
    elif fault_id == "aps_identical_raps":
        record = _base_record(method="raps")
        record["raps_aps_identical"] = True
        records = [record]
    elif fault_id == "mixed_selection_provenance":
        first = _base_record(cell_id="aps-seed-0", seed=0)
        second = _base_record(cell_id="aps-seed-1", seed=1)
        first["method_selection_provenance"] = {"selector": "selector_a"}
        second["method_selection_provenance"] = {"selector": "selector_b"}
        records = [first, second]
    elif fault_id == "path_bearing_scientific_metadata":
        record["vision_extraction_policy"]["cache_path"] = "/tmp/not-scientific.npz"
    elif fault_id == "missing_extraction_policy":
        record.pop("vision_extraction_policy")
    elif fault_id == "extraction_policy_mismatch":
        first = _base_record(cell_id="vision-seed-0", seed=0)
        second = _base_record(cell_id="vision-seed-1", seed=1)
        second_policy = _extraction_policy(batch_size=128)
        second["vision_extraction_policy"] = second_policy
        second["vision_extraction_policy_fingerprint"] = (
            vision_extraction_policy_fingerprint(second_policy)
        )
        records = [first, second]
    elif fault_id == "altered_task_head_parameters":
        first = _base_record(cell_id="vision-split", seed=0, method="split")
        second = _base_record(cell_id="vision-aps", seed=0, method="aps")
        second["task_head_identifier"] = "task-head-altered"
        records = [first, second]
    elif fault_id == "invalid_probability_values":
        record["probability_all_finite"] = False
        record["probability_max"] = 1.2
    elif fault_id == "altered_manifest_checksum":
        post_build = "manifest"
    else:
        raise ValueError(f"unknown registered fault: {fault_id}")

    manifest, manifest_path, source_path, result_root = _build_case(
        case_root,
        records=records,
        expected=expected,
        universe=universe,
        result_directory_name=result_directory_name,
        missing_source=missing_source,
        malformed_record=malformed_record,
    )
    if post_build == "source":
        source_path.write_text("schema_version: altered\n", encoding="utf-8")
    elif post_build == "record":
        record_path = sorted(result_root.glob("*.json"))[0]
        record_path.write_text(
            record_path.read_text(encoding="utf-8") + " ",
            encoding="utf-8",
        )
    elif post_build == "manifest":
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload["manifest_checksum"] = "0" * 64
        _write_json(manifest_path, payload)

    if post_build:
        try:
            load_frozen_evidence_manifest(manifest_path, require_included=True)
        except (FileNotFoundError, OSError, ValueError) as exc:
            return [str(exc)]
        return []
    return [str(reason) for reason in manifest.get("exclusion_reasons", [])]


def _run_valid_control(case_root: Path) -> tuple[bool, str]:
    manifest, manifest_path, _, _ = _build_case(
        case_root,
        records=[_base_record()],
    )
    try:
        load_frozen_evidence_manifest(manifest_path, require_included=True)
    except (FileNotFoundError, OSError, ValueError) as exc:
        return False, str(exc)
    status = str(manifest.get("inclusion_status", ""))
    return status == "included", status


def _run_relocated_bundle_control(case_root: Path) -> tuple[bool, str]:
    origin = case_root / "origin"
    _, manifest_path, _, _ = _build_case(
        origin,
        records=[_base_record()],
        portable=True,
    )
    relocated = case_root / "relocated"
    shutil.copytree(origin, relocated)
    relocated_manifest = relocated / manifest_path.relative_to(origin)
    try:
        payload, records = load_frozen_evidence_manifest(
            relocated_manifest,
            require_included=True,
        )
    except (FileNotFoundError, OSError, ValueError) as exc:
        return False, str(exc)
    status = str(payload.get("inclusion_status", ""))
    return status == "included" and len(records) == 1, status


def _run_repeated_head_control(_: Path) -> tuple[bool, str]:
    rng = np.random.default_rng(91)
    X = rng.normal(size=(48, 5))
    y = np.repeat(np.arange(4), 12)
    X_tune = rng.normal(size=(24, 5))
    y_tune = np.repeat(np.arange(4), 6)
    kwargs = {
        "head_policy": "linear_probe",
        "class_count": 4,
        "regularization_grid": (1e-2, 1e-1),
        "random_state": 7,
    }
    first = get_base_model("vision_resnet50", **kwargs).fit(
        X,
        y,
        X_tune=X_tune,
        y_tune=y_tune,
    )
    second = get_base_model("vision_resnet50", **kwargs).fit(
        X.copy(),
        y.copy(),
        X_tune=X_tune.copy(),
        y_tune=y_tune.copy(),
    )
    matched = (
        first.task_head_identifier == second.task_head_identifier
        and first.fingerprint() == second.fingerprint()
        and np.array_equal(first.predict_proba(X_tune), second.predict_proba(X_tune))
    )
    return matched, "included" if matched else "deterministic_fit_mismatch"


def _run_matching_policy_control(_: Path) -> tuple[bool, str]:
    first = validate_vision_extraction_policy(_extraction_policy())
    second = validate_vision_extraction_policy(dict(_extraction_policy()))
    matched = (
        vision_extraction_policy_fingerprint(first)
        == vision_extraction_policy_fingerprint(second)
    )
    return matched, "included" if matched else "extraction_policy_mismatch"


def _valid_controls() -> list[tuple[str, str, Any]]:
    return [
        ("valid_manifest", "evidence_manifest", _run_valid_control),
        (
            "relocated_portable_bundle",
            "portable_bundle_reload",
            _run_relocated_bundle_control,
        ),
        (
            "repeated_deterministic_head",
            "task_head_provenance",
            _run_repeated_head_control,
        ),
        (
            "matching_extraction_policy",
            "vision_extraction_policy",
            _run_matching_policy_control,
        ),
    ]


def validate_infrastructure(
    fault_spec: str | Path,
    *,
    output: str | Path,
) -> pd.DataFrame:
    """Execute a versioned valid-control and fault-injection specification."""

    specification = load_yaml(fault_spec)
    if int(specification.get("schema_version", 0)) != 1:
        raise ValueError("fault specification schema_version must be 1")
    faults = specification.get("faults")
    if not isinstance(faults, list) or not faults:
        raise ValueError("fault specification must declare at least one fault")
    fault_ids = [str(row.get("fault_id", "")) for row in faults if isinstance(row, dict)]
    if len(fault_ids) != len(faults) or any(not fault_id for fault_id in fault_ids):
        raise ValueError("every fault row must declare a non-empty fault_id")
    if len(set(fault_ids)) != len(fault_ids):
        raise ValueError("fault specification contains duplicate fault_id values")

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="coverstress-fault-injection-") as temporary:
        workspace = Path(temporary)
        control_results: list[bool] = []
        for control_id, detection_layer, runner in _valid_controls():
            control_start = time.perf_counter()
            control_ok, control_reason = runner(workspace / control_id)
            control_results.append(control_ok)
            rows.append(
                {
                    "case_type": "control",
                    "fault_id": control_id,
                    "detection_layer": detection_layer,
                    "expected_reason": "included",
                    "observed_reason": control_reason,
                    "detection_status": control_ok,
                    "valid_control_status": control_ok,
                    "runtime_seconds": time.perf_counter() - control_start,
                }
            )
        all_controls_ok = all(control_results)
        for row in rows:
            row["valid_control_status"] = all_controls_ok
        for fault in faults:
            fault_id = str(fault["fault_id"])
            expected_reason = str(fault.get("expected_reason", ""))
            detection_layer = str(fault.get("detection_layer", ""))
            if not expected_reason or not detection_layer:
                raise ValueError(
                    f"fault {fault_id!r} must declare detection_layer and expected_reason"
                )
            started = time.perf_counter()
            observed = _execute_fault(workspace / fault_id, fault_id)
            matched = _matching_reason(expected_reason, observed)
            rows.append(
                {
                    "case_type": "fault",
                    "fault_id": fault_id,
                    "detection_layer": detection_layer,
                    "expected_reason": expected_reason,
                    "observed_reason": matched,
                    "detection_status": bool(
                        matched == expected_reason
                        or matched.startswith(f"{expected_reason}:")
                    ),
                    "valid_control_status": all_controls_ok,
                    "runtime_seconds": time.perf_counter() - started,
                }
            )
    report = pd.DataFrame(rows, columns=FAULT_REPORT_COLUMNS)
    target = Path(output)
    ensure_dir(target.parent)
    report.to_csv(target, index=False)
    return report


def infrastructure_validation_passed(report: pd.DataFrame) -> bool:
    required = set(FAULT_REPORT_COLUMNS)
    missing = sorted(required - set(report.columns))
    if missing:
        raise ValueError(f"fault report is missing columns: {missing}")
    return bool(
        report["detection_status"].astype(bool).all()
        and report["valid_control_status"].astype(bool).all()
    )
