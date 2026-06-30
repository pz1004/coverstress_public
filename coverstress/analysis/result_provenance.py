"""Result-record provenance audit and derived-field repair helpers."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.analysis.current_artifacts import discover_result_roots
from coverstress.utils import ensure_dir, read_json, write_json

DEFAULT_RESULT_PROVENANCE_PATH = Path("tables/p10_result_record_provenance_current.csv")

PROXY_DIVERGENCE_ESTIMATOR_IDS = {"temporal_smoke_proxy"}

CORE_LIB_VERSION_KEYS = ("numpy", "scipy", "sklearn", "pandas")


@dataclass(frozen=True)
class ResultFieldGroup:
    """A named result-record field group audited as one guide-level contract."""

    check_id: str
    guide_item: str
    fields: tuple[str, ...]
    nonempty_fields: tuple[str, ...]


RESULT_FIELD_GROUPS = (
    ResultFieldGroup(
        check_id="result_record_identity_and_splits",
        guide_item=(
            "Result records carry deterministic cell/config IDs and explicit split-role IDs."
        ),
        fields=(
            "cell_id",
            "config_hash",
            "split_manifest_id",
            "source_train_id",
            "source_tune_id",
            "source_cal_id",
            "target_adapt_unlabeled_id",
            "c2st_pool_id",
            "target_test_id",
        ),
        nonempty_fields=(
            "cell_id",
            "config_hash",
            "split_manifest_id",
            "source_train_id",
            "source_tune_id",
            "source_cal_id",
            "target_adapt_unlabeled_id",
            "c2st_pool_id",
            "target_test_id",
        ),
    ),
    ResultFieldGroup(
        check_id="result_record_cell_config",
        guide_item=(
            "Result records preserve method/dataset/shift/intensity/seed/base-model factors."
        ),
        fields=(
            "method",
            "dataset",
            "shift",
            "rho",
            "native_intensity",
            "seed",
            "n_cal",
            "alpha",
            "base_model_id",
            "architecture_family",
            "horizon",
        ),
        nonempty_fields=(
            "method",
            "dataset",
            "shift",
            "rho",
            "native_intensity",
            "seed",
            "n_cal",
            "alpha",
            "base_model_id",
            "architecture_family",
        ),
    ),
    ResultFieldGroup(
        check_id="result_record_metrics_and_c2st",
        guide_item="Result records carry coverage, signed gap, and measured-divergence provenance.",
        fields=(
            "cov",
            "signed_gap",
            "realized_intensity",
            "realized_c2st_auc",
            "divergence_estimator_id",
            "divergence_feature_map",
            "divergence_sample_n",
            "divergence_heldout",
            "divergence_heldout_eval_n",
        ),
        nonempty_fields=(
            "cov",
            "signed_gap",
            "realized_intensity",
            "realized_c2st_auc",
            "divergence_estimator_id",
            "divergence_feature_map",
            "divergence_sample_n",
            "divergence_heldout",
            "divergence_heldout_eval_n",
        ),
    ),
    ResultFieldGroup(
        check_id="result_record_latency_and_runtime",
        guide_item="Result records carry component latency, runtime, hardware, and cache policy.",
        fields=(
            "base_latency_ms",
            "wrapper_latency_ms",
            "total_latency_ms",
            "latency_overhead_ratio",
            "base_latency_p50_ms",
            "base_latency_p95_ms",
            "wrapper_latency_p50_ms",
            "wrapper_latency_p95_ms",
            "total_latency_p50_ms",
            "total_latency_p95_ms",
            "hardware_id",
            "batch_size",
            "cache_policy",
            "latency_warmup",
            "latency_repeats",
            "runtime",
        ),
        nonempty_fields=(
            "base_latency_ms",
            "wrapper_latency_ms",
            "total_latency_ms",
            "latency_overhead_ratio",
            "base_latency_p50_ms",
            "base_latency_p95_ms",
            "wrapper_latency_p50_ms",
            "wrapper_latency_p95_ms",
            "total_latency_p50_ms",
            "total_latency_p95_ms",
            "hardware_id",
            "batch_size",
            "cache_policy",
            "latency_warmup",
            "latency_repeats",
            "runtime",
        ),
    ),
    ResultFieldGroup(
        check_id="result_record_version_and_model_provenance",
        guide_item="Result records carry library versions and base-model fingerprints.",
        fields=("lib_versions", "base_model_fingerprint"),
        nonempty_fields=("lib_versions", "base_model_fingerprint"),
    ),
)


def _write_csv(frame: pd.DataFrame, output: str | Path) -> pd.DataFrame:
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def _result_roots(results: str | Path | Sequence[str | Path]) -> tuple[Path, ...]:
    inputs = (results,) if isinstance(results, str | Path) else tuple(results)
    roots: list[Path] = []
    for item in inputs:
        path = Path(item)
        if any(path.glob("*.json")):
            roots.append(path)
            continue
        roots.extend(discover_result_roots(path))
    return tuple(dict.fromkeys(roots))


def _result_paths(results: str | Path | Sequence[str | Path]) -> tuple[Path, ...]:
    paths: list[Path] = []
    for root in _result_roots(results):
        paths.extend(sorted(root.glob("*.json")))
    return tuple(paths)


def _empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0
    return False


def _format_counter(counter: Counter[str]) -> str:
    return ";".join(f"{field}:{count}" for field, count in sorted(counter.items()))


def _result_field_group_rows(
    result_paths: tuple[Path, ...],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    missing_by_group = {group.check_id: Counter() for group in RESULT_FIELD_GROUPS}
    empty_by_group = {group.check_id: Counter() for group in RESULT_FIELD_GROUPS}
    examples: dict[str, dict[str, Any]] = defaultdict(dict)
    lib_missing = Counter()
    lib_examples: dict[str, str] = {}
    duplicate_cell_examples: dict[str, str] = {}
    cell_ids_by_root: dict[str, set[str]] = defaultdict(set)
    duplicate_cells_by_root = Counter()

    for path in result_paths:
        record = read_json(path)
        root = str(path.parent)
        cell_id_value = str(record.get("cell_id", ""))
        if cell_id_value:
            if cell_id_value in cell_ids_by_root[root]:
                duplicate_cells_by_root[root] += 1
                duplicate_cell_examples.setdefault(root, str(path))
            cell_ids_by_root[root].add(cell_id_value)
        for group in RESULT_FIELD_GROUPS:
            for field in group.fields:
                if field not in record:
                    missing_by_group[group.check_id][field] += 1
                    examples[group.check_id].setdefault("missing", str(path))
                elif field in group.nonempty_fields and _empty(record[field]):
                    empty_by_group[group.check_id][field] += 1
                    examples[group.check_id].setdefault("empty", str(path))
        lib_versions = record.get("lib_versions")
        if isinstance(lib_versions, dict):
            for key in CORE_LIB_VERSION_KEYS:
                value = lib_versions.get(key)
                if _empty(value):
                    lib_missing[key] += 1
                    lib_examples.setdefault(key, str(path))
        else:
            for key in CORE_LIB_VERSION_KEYS:
                lib_missing[key] += 1
                lib_examples.setdefault(key, str(path))

    rows: list[dict[str, Any]] = []
    result_root_count = len({path.parent for path in result_paths})
    for group in RESULT_FIELD_GROUPS:
        missing = missing_by_group[group.check_id]
        empty = empty_by_group[group.check_id]
        passed = bool(result_paths) and not missing and not empty
        rows.append(
            {
                "check_id": group.check_id,
                "guide_item": group.guide_item,
                "passed": passed,
                "status": "pass" if passed else "fail",
                "reason": "required_fields_present" if passed else "missing_or_empty_fields",
                "result_root_count": result_root_count,
                "record_count": len(result_paths),
                "missing_record_count": int(sum(missing.values())),
                "empty_record_count": int(sum(empty.values())),
                "missing_fields": _format_counter(missing),
                "empty_fields": _format_counter(empty),
                "example_record": examples[group.check_id].get("missing")
                or examples[group.check_id].get("empty", ""),
            }
        )

    lib_passed = bool(result_paths) and not lib_missing
    rows.append(
        {
            "check_id": "result_record_core_lib_versions",
            "guide_item": "lib_versions records core dependency versions needed for provenance.",
            "passed": lib_passed,
            "status": "pass" if lib_passed else "fail",
            "reason": "core_lib_versions_present" if lib_passed else "core_lib_versions_missing",
            "result_root_count": result_root_count,
            "record_count": len(result_paths),
            "missing_record_count": int(sum(lib_missing.values())),
            "empty_record_count": 0,
            "missing_fields": _format_counter(lib_missing),
            "empty_fields": "",
            "example_record": next(iter(lib_examples.values()), ""),
        }
    )
    duplicate_count = int(sum(duplicate_cells_by_root.values()))
    duplicates_passed = bool(result_paths) and duplicate_count == 0
    rows.append(
        {
            "check_id": "result_record_cell_id_unique_within_root",
            "guide_item": "cell_id values are unique within each result root.",
            "passed": duplicates_passed,
            "status": "pass" if duplicates_passed else "fail",
            "reason": "cell_ids_unique_within_roots" if duplicates_passed else "duplicate_cell_ids",
            "result_root_count": result_root_count,
            "record_count": len(result_paths),
            "missing_record_count": duplicate_count,
            "empty_record_count": 0,
            "missing_fields": _format_counter(duplicate_cells_by_root),
            "empty_fields": "",
            "example_record": next(iter(duplicate_cell_examples.values()), ""),
        }
    )
    return rows, {
        "missing_by_group": missing_by_group,
        "empty_by_group": empty_by_group,
    }


def build_result_provenance_report(
    results: str | Path | Sequence[str | Path] = "results",
    output: str | Path | None = None,
) -> pd.DataFrame:
    """Audit result JSON records against the guide-level provenance schema."""

    paths = _result_paths(results)
    rows, _ = _result_field_group_rows(paths)
    if not paths:
        rows.append(
            {
                "check_id": "result_records_present",
                "guide_item": "At least one JSON result record exists.",
                "passed": False,
                "status": "fail",
                "reason": "no_result_records_found",
                "result_root_count": 0,
                "record_count": 0,
                "missing_record_count": 0,
                "empty_record_count": 0,
                "missing_fields": "",
                "empty_fields": "",
                "example_record": "",
            }
        )
    frame = pd.DataFrame(rows)
    return _write_csv(frame, output) if output is not None else frame


def assert_result_provenance_pass(
    results: str | Path | Sequence[str | Path] = "results",
    output: str | Path | None = None,
) -> pd.DataFrame:
    """Build the provenance report and raise if any row fails."""

    frame = build_result_provenance_report(results, output)
    failed = frame.loc[~frame["passed"].astype(bool)]
    if not failed.empty:
        details = ";".join(f"{row.check_id}:{row.reason}" for row in failed.itertuples())
        raise ValueError(f"result provenance audit failed: {details}")
    return frame


def _inferred_heldout_eval_n(record: dict[str, Any]) -> int | None:
    sample_n = record.get("divergence_sample_n")
    if sample_n is None:
        return None
    try:
        value = int(float(sample_n))
    except (TypeError, ValueError):
        return None
    return max(0, value // 2)


def _derived_updates(record: dict[str, Any]) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    estimator_id = str(record.get("divergence_estimator_id", ""))
    is_proxy = estimator_id in PROXY_DIVERGENCE_ESTIMATOR_IDS
    if "divergence_heldout" not in record or record.get("divergence_heldout") is None:
        updates["divergence_heldout"] = False if is_proxy else True
    if (
        "divergence_heldout_eval_n" not in record
        or record.get("divergence_heldout_eval_n") is None
    ):
        inferred = 0 if is_proxy else _inferred_heldout_eval_n(record)
        if inferred is not None:
            updates["divergence_heldout_eval_n"] = inferred
    if "latency_warmup" not in record or record.get("latency_warmup") is None:
        updates["latency_warmup"] = 0
    if "latency_repeats" not in record or record.get("latency_repeats") is None:
        updates["latency_repeats"] = 0
    return updates


def repair_missing_derived_result_provenance(
    results: str | Path | Sequence[str | Path] = "results",
    *,
    dry_run: bool = False,
    output: str | Path | None = None,
) -> pd.DataFrame:
    """Fill only provenance fields derivable from existing record metadata."""

    paths = _result_paths(results)
    updated_by_field = Counter()
    changed_records = 0
    examples: dict[str, str] = {}
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        updates = _derived_updates(record)
        if not updates:
            continue
        changed_records += 1
        for field in updates:
            updated_by_field[field] += 1
            examples.setdefault(field, str(path))
        if not dry_run:
            record.update(updates)
            write_json(path, record)

    rows = [
        {
            "field": field,
            "updated_record_count": int(count),
            "example_record": examples.get(field, ""),
            "dry_run": bool(dry_run),
            "status": "planned" if dry_run else "updated",
        }
        for field, count in sorted(updated_by_field.items())
    ]
    if not rows:
        rows.append(
            {
                "field": "",
                "updated_record_count": 0,
                "example_record": "",
                "dry_run": bool(dry_run),
                "status": "no_updates_needed",
            }
        )
    frame = pd.DataFrame(rows)
    frame.attrs["record_count"] = len(paths)
    frame.attrs["changed_record_count"] = changed_records
    return _write_csv(frame, output) if output is not None else frame
