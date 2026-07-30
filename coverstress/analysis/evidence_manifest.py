"""Fail-closed evidence manifests for venue-neutral scientific analysis."""

from __future__ import annotations

import hashlib
import json
import os
import warnings
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.datasets.vision import (
    validate_vision_extraction_policy,
    vision_extraction_policy_fingerprint,
)
from coverstress.utils import ensure_dir

SCIENTIFIC_KEY_FIELDS = (
    "method",
    "dataset",
    "domain_detail",
    "shift",
    "native_intensity",
    "seed",
    "n_cal",
    "alpha",
    "base_model_id",
    "horizon",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _payload_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _normalise_scalar(value: Any) -> Any:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return round(float(value), 12)
    text = str(value)
    if text.strip() == "" or text.lower() == "nan":
        return None
    return text


def _scientific_key(row: dict[str, Any]) -> tuple[Any, ...]:
    normalized = dict(row)
    if "native_intensity" not in normalized and "rho" in normalized:
        normalized["native_intensity"] = normalized["rho"]
    return tuple(_normalise_scalar(normalized.get(field)) for field in SCIENTIFIC_KEY_FIELDS)


def _load_expected_cells(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"expected-cell declaration not found: {source}")
    if source.suffix.lower() == ".csv":
        rows = pd.read_csv(source).to_dict(orient="records")
    elif source.suffix.lower() == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        rows = payload["cells"] if isinstance(payload, dict) else payload
    else:
        raise ValueError("expected cells must be declared in CSV or JSON")
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected-cell declaration must contain at least one cell")
    return [dict(row) for row in rows]


def _record_files(result_roots: Sequence[str | Path]) -> list[Path]:
    files: list[Path] = []
    for root_value in result_roots:
        root = Path(root_value)
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"explicit result root is not a directory: {root}")
        files.extend(sorted(root.glob("*.json")))
    if not files:
        raise ValueError("explicit result roots contain no JSON records")
    return files


def _inside_bundle(path: Path, bundle_root: Path, *, label: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(bundle_root):
        raise ValueError(f"{label} escapes bundle_root: {path}")
    return resolved


def _stored_path(path: Path, bundle_root: Path | None, *, label: str) -> str:
    if bundle_root is None:
        return str(path)
    return _inside_bundle(path, bundle_root, label=label).relative_to(bundle_root).as_posix()


def _resolve_stored_path(
    stored: str,
    *,
    bundle_root: Path | None,
    label: str,
) -> Path:
    path = Path(stored)
    if bundle_root is None:
        return path
    if path.is_absolute():
        raise ValueError(f"absolute {label} is forbidden in a portable manifest: {stored}")
    return _inside_bundle(bundle_root / path, bundle_root, label=label)


def _load_records(files: Iterable[Path]) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    reasons: list[str] = []
    for path in files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            reasons.append(f"unreadable_record:{path}:{exc.__class__.__name__}")
            continue
        if not isinstance(payload, dict) or "cell_id" not in payload:
            reasons.append(f"not_result_record:{path}")
            continue
        payload["_record_path"] = str(path)
        records.append(payload)
    return records, reasons


def _method_identity_reasons(records: Sequence[dict[str, Any]]) -> list[str]:
    reasons: list[str] = []
    provenance_selectors: dict[str, set[str]] = {}
    provenance_presence: dict[str, set[bool]] = {}
    task_heads: dict[tuple[Any, ...], set[str]] = {}
    model_fingerprints: dict[tuple[Any, ...], set[str]] = {}
    extraction_policies: dict[str, set[str]] = {}
    for record in records:
        method = str(record.get("method", ""))
        base_model_id = str(record.get("base_model_id", ""))
        fit_context = (
            record.get("dataset"),
            record.get("domain_detail"),
            record.get("shift"),
            record.get("native_intensity", record.get("rho")),
            record.get("seed"),
            base_model_id,
        )
        horizon = record.get("horizon")
        if method == "split" and horizon not in (None, "", "nan"):
            reasons.append(f"temporal_split_alias:{record.get('cell_id', '')}")
        if method == "raps":
            provenance = record.get("method_selection_provenance")
            selected = provenance.get("selected", {}) if isinstance(provenance, dict) else {}
            penalty = selected.get("penalty")
            if penalty is None or float(penalty) <= 0:
                reasons.append(f"raps_without_positive_selection:{record.get('cell_id', '')}")
            if record.get("raps_aps_identical") is True:
                reasons.append(f"raps_identical_to_aps:{record.get('cell_id', '')}")
        provenance = record.get("method_selection_provenance")
        provenance_presence.setdefault(method, set()).add(provenance is not None)
        if isinstance(provenance, dict):
            selector = provenance.get("selector")
            if selector is not None:
                provenance_selectors.setdefault(method, set()).add(str(selector))
        class_count = record.get("class_count")
        mean_set_size = record.get("mean_set_size")
        normalized = record.get("normalized_set_size")
        probability_width = record.get("probability_width")
        label_min = record.get("label_min")
        label_max = record.get("label_max")
        identity_overlap = record.get("source_target_identity_overlap_count")
        if identity_overlap is not None and int(identity_overlap) != 0:
            reasons.append(f"source_target_identity_overlap:{record.get('cell_id', '')}")
        if class_count is not None and mean_set_size is not None:
            class_count_value = int(class_count)
            size_value = float(mean_set_size)
            if class_count_value < 1 or not 1.0 <= size_value <= class_count_value:
                reasons.append(f"invalid_prediction_set_size:{record.get('cell_id', '')}")
            expected_normalized = size_value / class_count_value
            if normalized is None or abs(float(normalized) - expected_normalized) > 1e-9:
                reasons.append(f"invalid_normalized_set_size:{record.get('cell_id', '')}")
        if class_count is not None:
            class_count_value = int(class_count)
            if probability_width is not None and int(probability_width) != class_count_value:
                reasons.append(f"invalid_probability_width:{record.get('cell_id', '')}")
            if label_min is not None and int(label_min) < 0:
                reasons.append(f"invalid_label_space:{record.get('cell_id', '')}")
            if label_max is not None and int(label_max) >= class_count_value:
                reasons.append(f"invalid_label_space:{record.get('cell_id', '')}")
        probability_all_finite = record.get("probability_all_finite")
        probability_min = record.get("probability_min")
        probability_max = record.get("probability_max")
        probability_row_error = record.get("probability_row_sum_max_error")
        probability_fields = (
            probability_all_finite,
            probability_min,
            probability_max,
            probability_row_error,
        )
        if any(value is not None for value in probability_fields):
            if (
                not all(value is not None for value in probability_fields)
                or probability_all_finite is not True
                or float(probability_min) < 0.0
                or float(probability_max) > 1.0
                or float(probability_row_error) > 1e-12
            ):
                reasons.append(f"invalid_probability_values:{record.get('cell_id', '')}")
        policy = record.get("vision_extraction_policy")
        policy_fingerprint = record.get("vision_extraction_policy_fingerprint")
        if policy is not None or policy_fingerprint is not None:
            try:
                normalized_policy = validate_vision_extraction_policy(policy)
                calculated_policy_fingerprint = vision_extraction_policy_fingerprint(
                    normalized_policy
                )
            except ValueError as exc:
                reasons.append(f"{exc}:{record.get('cell_id', '')}")
            else:
                if calculated_policy_fingerprint != policy_fingerprint:
                    reasons.append(
                        f"extraction_policy_fingerprint_mismatch:{record.get('cell_id', '')}"
                    )
                extraction_policies.setdefault(base_model_id, set()).add(
                    calculated_policy_fingerprint
                )
                if not record.get("source_cache_fingerprint") or not record.get(
                    "target_cache_fingerprint"
                ):
                    reasons.append(
                        f"missing_cache_fingerprint:{record.get('cell_id', '')}"
                    )
        task_head = record.get("task_head_identifier")
        if task_head is not None:
            task_heads.setdefault(fit_context, set()).add(str(task_head))
        model_fingerprint = record.get("base_model_fingerprint")
        if model_fingerprint is not None:
            model_fingerprints.setdefault(fit_context, set()).add(
                str(model_fingerprint)
            )
    for method, selectors in sorted(provenance_selectors.items()):
        if len(selectors) > 1:
            reasons.append(f"mixed_method_selection_provenance:{method}")
    for method, presence in sorted(provenance_presence.items()):
        if len(presence) > 1:
            reasons.append(f"mixed_method_selection_provenance_presence:{method}")
    for fit_context, values in sorted(task_heads.items(), key=lambda item: str(item[0])):
        if len(values) > 1:
            reasons.append(f"mixed_task_head_identifier:{fit_context}")
    for fit_context, values in sorted(
        model_fingerprints.items(),
        key=lambda item: str(item[0]),
    ):
        if len(values) > 1:
            reasons.append(f"mixed_base_model_fingerprint:{fit_context}")
    for base_model_id, values in sorted(extraction_policies.items()):
        if len(values) > 1:
            reasons.append(f"extraction_policy_mismatch:{base_model_id}")
    return reasons


def build_evidence_manifest(
    *,
    result_roots: Sequence[str | Path],
    expected_cells: str | Path,
    source_paths: Sequence[str | Path],
    output: str | Path,
    universe: str,
    bundle_root: str | Path | None = None,
) -> dict[str, Any]:
    """Freeze one explicit scientific evidence universe and fail closed."""

    if universe == "full":
        warnings.warn(
            "evidence universe 'full' is deprecated; use 'confirmatory'",
            DeprecationWarning,
            stacklevel=2,
        )
        universe = "confirmatory"
    if universe not in {"diagnostic", "confirmatory", "release"}:
        raise ValueError(
            "universe must be 'diagnostic', 'confirmatory', or 'release'"
        )
    target = Path(output)
    resolved_bundle_root = None if bundle_root is None else Path(bundle_root).resolve()
    if resolved_bundle_root is not None:
        if not resolved_bundle_root.exists() or not resolved_bundle_root.is_dir():
            raise FileNotFoundError(
                f"bundle_root is not an existing directory: {resolved_bundle_root}"
            )
        _inside_bundle(target, resolved_bundle_root, label="manifest output")
    roots = [Path(root) for root in result_roots]
    expected_path = Path(expected_cells)
    expected = _load_expected_cells(expected_path)
    files = _record_files(roots)
    records, reasons = _load_records(files)

    forbidden_tokens = {"pilot", "smoke"}
    if universe in {"confirmatory", "release"}:
        forbidden_tokens.add("diagnostic")
    for root in roots:
        lowered_parts = {part.lower() for part in root.parts}
        matched = sorted(
            token
            for token in forbidden_tokens
            if any(token in part for part in lowered_parts)
        )
        if matched:
            reasons.append(f"forbidden_result_root:{root}:{','.join(matched)}")

    expected_keys = [_scientific_key(row) for row in expected]
    observed_keys = [_scientific_key(row) for row in records]
    duplicate_expected = [key for key, count in Counter(expected_keys).items() if count > 1]
    duplicate_observed = [key for key, count in Counter(observed_keys).items() if count > 1]
    if duplicate_expected:
        reasons.append(f"duplicate_expected_scientific_cells:{len(duplicate_expected)}")
    if duplicate_observed:
        reasons.append(f"duplicate_observed_scientific_cells:{len(duplicate_observed)}")

    expected_set = set(expected_keys)
    observed_set = set(observed_keys)
    missing = sorted(expected_set - observed_set, key=str)
    unexpected = sorted(observed_set - expected_set, key=str)
    if missing:
        reasons.append(f"missing_scientific_cells:{len(missing)}")
    if unexpected:
        reasons.append(f"unexpected_scientific_cells:{len(unexpected)}")

    expected_by_key = {_scientific_key(row): row for row in expected}
    for record in records:
        expected_row = expected_by_key.get(_scientific_key(record))
        expected_hash = None if expected_row is None else expected_row.get("config_hash")
        if expected_hash not in (None, "", "nan") and str(record.get("config_hash")) != str(
            expected_hash
        ):
            reasons.append(f"config_hash_mismatch:{record.get('cell_id', '')}")
    reasons.extend(_method_identity_reasons(records))

    source_hashes: dict[str, str] = {}
    for source_value in source_paths:
        source = Path(source_value)
        if not source.exists() or not source.is_file():
            reasons.append(f"missing_source_path:{source}")
            continue
        source_hashes[
            _stored_path(source, resolved_bundle_root, label="source path")
        ] = _sha256(source)
    record_hashes = {
        _stored_path(path, resolved_bundle_root, label="record path"): _sha256(path)
        for path in files
    }
    combined_record_checksum = _payload_sha256(record_hashes)
    coverage = (
        float(len(observed_set.intersection(expected_set)) / len(expected_set))
        if expected_set
        else 0.0
    )
    payload: dict[str, Any] = {
        "schema_version": 2 if resolved_bundle_root is not None else 1,
        "path_mode": (
            "bundle_relative" if resolved_bundle_root is not None else "as_provided"
        ),
        "universe": universe,
        "result_roots": [
            _stored_path(path, resolved_bundle_root, label="result root")
            for path in roots
        ],
        "expected_cells_path": _stored_path(
            expected_path,
            resolved_bundle_root,
            label="expected cells",
        ),
        "expected_cells_checksum": _sha256(expected_path),
        "expected_cell_count": len(expected_set),
        "observed_cell_count": len(observed_set),
        "planned_to_observed_coverage": coverage,
        "source_hashes": source_hashes,
        "record_hashes": record_hashes,
        "combined_record_checksum": combined_record_checksum,
        "scientific_key_fields": list(SCIENTIFIC_KEY_FIELDS),
        "missing_scientific_keys": [list(key) for key in missing],
        "unexpected_scientific_keys": [list(key) for key in unexpected],
        "exclusion_reasons": sorted(set(reasons)),
        "inclusion_status": "included" if not reasons and coverage == 1.0 else "excluded",
    }
    if resolved_bundle_root is not None:
        payload["bundle_root_from_manifest"] = os.path.relpath(
            resolved_bundle_root,
            target.resolve().parent,
        )
    payload["manifest_checksum"] = _payload_sha256(payload)
    ensure_dir(target.parent)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def load_frozen_evidence_manifest(
    path: str | Path,
    *,
    require_included: bool = True,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Validate a frozen manifest and return its exact record universe."""

    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    manifest_checksum = payload.pop("manifest_checksum", None)
    if manifest_checksum != _payload_sha256(payload):
        raise ValueError("evidence manifest checksum mismatch")
    payload["manifest_checksum"] = manifest_checksum
    if require_included and payload.get("inclusion_status") != "included":
        reasons = ", ".join(payload.get("exclusion_reasons", []))
        raise ValueError(f"evidence manifest is excluded: {reasons}")
    schema_version = int(payload.get("schema_version", 1))
    if schema_version not in {1, 2}:
        raise ValueError(f"unsupported evidence manifest schema_version={schema_version}")
    bundle_root: Path | None = None
    if schema_version == 2:
        if payload.get("path_mode") != "bundle_relative":
            raise ValueError("portable manifest requires path_mode=bundle_relative")
        anchor = payload.get("bundle_root_from_manifest")
        if not isinstance(anchor, str) or not anchor:
            raise ValueError("portable manifest is missing bundle_root_from_manifest")
        bundle_root = (source.resolve().parent / anchor).resolve()
        if not bundle_root.exists() or not bundle_root.is_dir():
            raise ValueError(f"portable manifest bundle root is unavailable: {bundle_root}")
    record_hashes = payload.get("record_hashes", {})
    for record_path, expected_hash in record_hashes.items():
        path_obj = _resolve_stored_path(
            record_path,
            bundle_root=bundle_root,
            label="record path",
        )
        if not path_obj.exists() or _sha256(path_obj) != expected_hash:
            raise ValueError(f"record hash mismatch: {record_path}")
    if _payload_sha256(record_hashes) != payload.get("combined_record_checksum"):
        raise ValueError("combined record checksum mismatch")
    for source_path, expected_hash in payload.get("source_hashes", {}).items():
        path_obj = _resolve_stored_path(
            source_path,
            bundle_root=bundle_root,
            label="source path",
        )
        if not path_obj.exists() or _sha256(path_obj) != expected_hash:
            raise ValueError(f"source hash mismatch: {source_path}")
    records, reasons = _load_records(
        _resolve_stored_path(path, bundle_root=bundle_root, label="record path")
        for path in record_hashes
    )
    if reasons:
        raise ValueError("frozen evidence contains unreadable records: " + ", ".join(reasons))
    return payload, pd.DataFrame(records)
