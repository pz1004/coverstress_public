"""Scientific-key comparison of portable CoverStress evidence bundles."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.analysis.evidence_manifest import (
    SCIENTIFIC_KEY_FIELDS,
    load_frozen_evidence_manifest,
)
from coverstress.utils import ensure_dir, write_json

EXACT_RECORD_FIELDS = (
    "method_selection_provenance",
    "split_fingerprint",
    "task_head_identifier",
    "base_model_fingerprint",
    "vision_extraction_policy_fingerprint",
    "source_cache_fingerprint",
    "target_cache_fingerprint",
)
ABSOLUTE_METRIC_THRESHOLDS = {
    "cov": 0.01,
    "normalized_set_size": 0.01,
    "realized_c2st_auc": 0.01,
}
TEMPORAL_EFFICIENCY_FIELD = "mean_interval_length"
TEMPORAL_RELATIVE_THRESHOLD = 0.01
GATE_KEYS = (
    "static_degradation",
    "predictor_interaction",
    "non_oracle_signal",
    "traceability",
)
TABLE_KEYS = {
    "configured_and_dataset_macro_summaries.csv": ("metric",),
    "exact_paired_method_effects.csv": ("dataset", "method", "baseline"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _payload_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def verify_bundle_index(bundle_root: str | Path) -> dict[str, Any]:
    """Verify every path and checksum registered in a portable bundle index."""

    root = Path(bundle_root).expanduser().resolve()
    index_path = root / "bundle_index.json"
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    if int(payload.get("schema_version", 0)) != 1:
        raise ValueError("unsupported bundle index schema")
    if payload.get("path_mode") != "bundle_relative":
        raise ValueError("bundle index must use bundle_relative paths")
    hashes = payload.get("file_hashes")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("bundle index contains no file hashes")
    if payload.get("combined_checksum") != _payload_sha256(hashes):
        raise ValueError("bundle index combined checksum mismatch")
    for stored, expected in hashes.items():
        relative = Path(stored)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"bundle index path traversal is forbidden: {stored}")
        resolved = (root / relative).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"bundle index path escapes root: {stored}")
        if not resolved.is_file() or _sha256(resolved) != expected:
            raise ValueError(f"bundle file hash mismatch: {stored}")
    return payload


def _normalized(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    return value


def _scientific_key(record: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(_normalized(record.get(field)) for field in SCIENTIFIC_KEY_FIELDS)


def _record_map(frame: pd.DataFrame) -> dict[tuple[Any, ...], dict[str, Any]]:
    records: dict[tuple[Any, ...], dict[str, Any]] = {}
    for record in frame.to_dict(orient="records"):
        key = _scientific_key(record)
        if key in records:
            raise ValueError(f"duplicate scientific record key: {key}")
        records[key] = record
    return records


def _maximum_absolute_difference(
    reference: dict[tuple[Any, ...], dict[str, Any]],
    candidate: dict[tuple[Any, ...], dict[str, Any]],
    keys: list[tuple[Any, ...]],
    field: str,
) -> tuple[float, int]:
    maximum = 0.0
    compared = 0
    for key in keys:
        left = reference[key].get(field)
        right = candidate[key].get(field)
        left_missing = left is None or (
            isinstance(left, float) and math.isnan(left)
        )
        right_missing = right is None or (
            isinstance(right, float) and math.isnan(right)
        )
        if left_missing and right_missing:
            continue
        if left_missing != right_missing:
            return float("inf"), compared
        maximum = max(maximum, abs(float(left) - float(right)))
        compared += 1
    return maximum, compared


def _maximum_temporal_relative_difference(
    reference: dict[tuple[Any, ...], dict[str, Any]],
    candidate: dict[tuple[Any, ...], dict[str, Any]],
    keys: list[tuple[Any, ...]],
) -> tuple[float, int]:
    maximum = 0.0
    compared = 0
    for key in keys:
        left = reference[key].get(TEMPORAL_EFFICIENCY_FIELD)
        right = candidate[key].get(TEMPORAL_EFFICIENCY_FIELD)
        left_missing = left is None or (
            isinstance(left, float) and math.isnan(left)
        )
        right_missing = right is None or (
            isinstance(right, float) and math.isnan(right)
        )
        if left_missing and right_missing:
            continue
        if left_missing != right_missing:
            return float("inf"), compared
        denominator = max(abs(float(left)), 1e-12)
        maximum = max(maximum, abs(float(left) - float(right)) / denominator)
        compared += 1
    return maximum, compared


def _table_comparison(
    reference_path: Path,
    candidate_path: Path,
    *,
    keys: tuple[str, ...],
) -> dict[str, Any]:
    reference = pd.read_csv(reference_path)
    candidate = pd.read_csv(candidate_path)
    if list(reference.columns) != list(candidate.columns):
        return {"passes": False, "reason": "column_mismatch"}
    if any(key not in reference.columns for key in keys):
        return {"passes": False, "reason": "declared_key_missing"}
    if reference.duplicated(list(keys)).any() or candidate.duplicated(list(keys)).any():
        return {"passes": False, "reason": "duplicate_declared_key"}
    left_keys = {
        tuple(_normalized(value) for value in row)
        for row in reference.loc[:, list(keys)].itertuples(index=False, name=None)
    }
    right_keys = {
        tuple(_normalized(value) for value in row)
        for row in candidate.loc[:, list(keys)].itertuples(index=False, name=None)
    }
    if left_keys != right_keys:
        return {
            "passes": False,
            "reason": "declared_key_mismatch",
            "missing_key_count": len(left_keys - right_keys),
            "unexpected_key_count": len(right_keys - left_keys),
        }
    left = reference.set_index(list(keys)).sort_index()
    right = candidate.set_index(list(keys)).sort_index()
    maximum = 0.0
    exact_mismatches: list[str] = []
    for column in left.columns:
        if pd.api.types.is_numeric_dtype(left[column]) and pd.api.types.is_numeric_dtype(
            right[column]
        ):
            left_values = left[column].astype(float)
            right_values = right[column].astype(float)
            if (left_values.isna() ^ right_values.isna()).any():
                return {
                    "passes": False,
                    "reason": "numeric_missingness_mismatch",
                    "column": column,
                }
            differences = (left_values - right_values).abs().dropna()
            if len(differences):
                maximum = max(maximum, float(differences.max()))
        elif not left[column].fillna("").equals(right[column].fillna("")):
            exact_mismatches.append(column)
    return {
        "passes": maximum <= 0.01 and not exact_mismatches,
        "row_count": len(reference),
        "maximum_absolute_numeric_difference": maximum,
        "threshold": 0.01,
        "exact_mismatch_columns": exact_mismatches,
    }


def _bundle_contents(bundle_root: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    verify_bundle_index(bundle_root)
    return load_frozen_evidence_manifest(
        bundle_root / "evidence_manifest.json",
        require_included=True,
    )


def compare_evidence_bundles(
    reference_bundle: str | Path,
    candidate_bundle: str | Path,
    *,
    output: str | Path,
) -> dict[str, Any]:
    """Compare two included bundles by declared keys and estimands."""

    reference_root = Path(reference_bundle).expanduser().resolve()
    candidate_root = Path(candidate_bundle).expanduser().resolve()
    reference_manifest, reference_frame = _bundle_contents(reference_root)
    candidate_manifest, candidate_frame = _bundle_contents(candidate_root)
    reference = _record_map(reference_frame)
    candidate = _record_map(candidate_frame)
    reference_keys = set(reference)
    candidate_keys = set(candidate)
    common = sorted(reference_keys & candidate_keys, key=str)

    exact_mismatches = {
        field: [
            list(key)
            for key in common
            if _normalized(reference[key].get(field))
            != _normalized(candidate[key].get(field))
        ]
        for field in EXACT_RECORD_FIELDS
    }
    metric_results: dict[str, dict[str, Any]] = {}
    for field, threshold in ABSOLUTE_METRIC_THRESHOLDS.items():
        maximum, count = _maximum_absolute_difference(
            reference,
            candidate,
            common,
            field,
        )
        metric_results[field] = {
            "comparison_count": count,
            "maximum_absolute_difference": maximum,
            "threshold": threshold,
            "passes": maximum <= threshold,
        }
    temporal_maximum, temporal_count = _maximum_temporal_relative_difference(
        reference,
        candidate,
        common,
    )
    metric_results[TEMPORAL_EFFICIENCY_FIELD] = {
        "comparison_count": temporal_count,
        "maximum_relative_difference": temporal_maximum,
        "threshold": TEMPORAL_RELATIVE_THRESHOLD,
        "passes": temporal_maximum <= TEMPORAL_RELATIVE_THRESHOLD,
    }

    reference_gate = json.loads(
        (reference_root / "analysis/diagnostic_gate.json").read_text(encoding="utf-8")
    )
    candidate_gate = json.loads(
        (candidate_root / "analysis/diagnostic_gate.json").read_text(encoding="utf-8")
    )
    gate_decisions = {
        key: {
            "reference": bool(reference_gate[key]["passes"]),
            "candidate": bool(candidate_gate[key]["passes"]),
            "matches": bool(reference_gate[key]["passes"])
            == bool(candidate_gate[key]["passes"]),
        }
        for key in GATE_KEYS
    }
    gate_decisions["overall"] = {
        "reference": str(reference_gate["decision"]),
        "candidate": str(candidate_gate["decision"]),
        "matches": str(reference_gate["decision"])
        == str(candidate_gate["decision"]),
    }

    tables = {
        name: _table_comparison(
            reference_root / "analysis" / name,
            candidate_root / "analysis" / name,
            keys=keys,
        )
        for name, keys in TABLE_KEYS.items()
    }
    report: dict[str, Any] = {
        "schema_version": 2,
        "comparison_policy": {
            "scientific_key_fields": list(SCIENTIFIC_KEY_FIELDS),
            "exact_record_fields": list(EXACT_RECORD_FIELDS),
            "absolute_metric_thresholds": ABSOLUTE_METRIC_THRESHOLDS,
            "temporal_relative_threshold": TEMPORAL_RELATIVE_THRESHOLD,
            "summary_threshold": 0.01,
        },
        "reference_expected_cell_count": int(
            reference_manifest["expected_cell_count"]
        ),
        "candidate_expected_cell_count": int(
            candidate_manifest["expected_cell_count"]
        ),
        "reference_observed_cell_count": len(reference),
        "candidate_observed_cell_count": len(candidate),
        "missing_scientific_keys": [
            list(key) for key in sorted(reference_keys - candidate_keys, key=str)
        ],
        "unexpected_scientific_keys": [
            list(key) for key in sorted(candidate_keys - reference_keys, key=str)
        ],
        "exact_record_mismatches": exact_mismatches,
        "metric_differences": metric_results,
        "gate_decisions": gate_decisions,
        "analysis_tables": tables,
    }
    report["passes"] = bool(
        reference_manifest["expected_cell_count"]
        == candidate_manifest["expected_cell_count"]
        == len(reference)
        == len(candidate)
        and not report["missing_scientific_keys"]
        and not report["unexpected_scientific_keys"]
        and all(not rows for rows in exact_mismatches.values())
        and all(row["passes"] for row in metric_results.values())
        and all(row["matches"] for row in gate_decisions.values())
        and all(row["passes"] for row in tables.values())
    )
    target = Path(output)
    ensure_dir(target.parent)
    write_json(target, report)
    return report
