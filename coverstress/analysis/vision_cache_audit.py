"""Audit cached-vision artifacts required by planned vision cells."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.datasets.splits import SPLIT_ROLES, load_split_manifest
from coverstress.datasets.vision import load_vision_cache_metadata
from coverstress.harness.run_vision_plan import (
    FIXTURE_ONLY_BACKENDS,
    REQUIRED_PATH_KEYS,
    UNTRAINED_WEIGHT_VALUES,
    _apply_filters,
    _dataset_config,
    _is_supported,
    _normalise_horizon,
    _path_from_config,
)
from coverstress.utils import ensure_dir


def _write_csv(frame: pd.DataFrame, output: str | Path) -> pd.DataFrame:
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def _template_paths(row: pd.Series, config: dict[str, Any]) -> dict[str, Path | None]:
    return {key: _path_from_config(config, key, row=row) for key in REQUIRED_PATH_KEYS}


def _path_text(path: Path | None) -> str:
    return "" if path is None else str(path)


def _metadata(path: Path | None) -> tuple[dict[str, Any], str]:
    if path is None:
        return {}, "missing_declared_path"
    if not path.exists():
        return {}, "missing_path"
    try:
        return load_vision_cache_metadata(path), "ok"
    except Exception as exc:  # pragma: no cover - defensive audit diagnostics
        return {}, f"metadata_error:{exc.__class__.__name__}:{exc}"


def _split_counts(path: Path | None) -> tuple[dict[str, int], str]:
    if path is None:
        return {}, "missing_declared_path"
    if not path.exists():
        return {}, "missing_path"
    try:
        manifest = load_split_manifest(path)
    except Exception as exc:  # pragma: no cover - defensive audit diagnostics
        return {}, f"split_error:{exc.__class__.__name__}:{exc}"
    return {role: int(len(manifest.role(role))) for role in SPLIT_ROLES}, "ok"


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "pass", "full"}


def _plan_cache_ready(metadata: dict[str, Any]) -> bool:
    return _truthy(metadata.get("plan_cache_complete", False))


def _cache_reason(
    prefix: str,
    metadata: dict[str, Any],
    status: str,
    *,
    allow_untrained: bool,
) -> str | None:
    if status != "ok":
        return f"{prefix}_{status}"
    backend = str(metadata.get("backend", ""))
    if backend in FIXTURE_ONLY_BACKENDS:
        return f"{prefix}_fixture_backend:{backend}"
    if not _plan_cache_ready(metadata):
        reason = str(metadata.get("cache_scope_reason", "missing_plan_cache_complete"))
        return f"{prefix}_incomplete:{reason}"
    weights = str(metadata.get("weights", "")).strip().lower()
    if not allow_untrained and backend == "torchvision" and weights in UNTRAINED_WEIGHT_VALUES:
        return f"{prefix}_untrained_weights:{weights}"
    return None


def _split_reason(prefix: str, counts: dict[str, int], status: str, *, n_cal: int) -> str | None:
    if status != "ok":
        return f"{prefix}_{status}"
    missing = [role for role in SPLIT_ROLES if role not in counts]
    if missing:
        return f"{prefix}_missing_roles:{';'.join(missing)}"
    if prefix == "source_split" and counts["source_cal"] < n_cal:
        return f"{prefix}_source_cal_below_n_cal:{counts['source_cal']}<{n_cal}"
    if prefix == "target_split" and counts["target_test"] <= 0:
        return f"{prefix}_empty_target_test"
    return None


def _audit_row(row: pd.Series) -> dict[str, Any]:
    config = _dataset_config(row)
    paths = _template_paths(row, config)
    supported, support_reason = _is_supported(row)
    n_cal = int(row.get("n_cal"))
    allow_untrained = bool(config.get("allow_untrained_vision_weights", False))

    source_meta, source_meta_status = _metadata(paths["source_cache"])
    target_meta, target_meta_status = _metadata(paths["target_cache"])
    source_counts, source_split_status = _split_counts(paths["source_split_manifest"])
    target_counts, target_split_status = _split_counts(paths["target_split_manifest"])

    reasons: list[str] = []
    if not supported:
        reasons.append(support_reason)
    for reason in (
        _cache_reason(
            "source_cache",
            source_meta,
            source_meta_status,
            allow_untrained=allow_untrained,
        ),
        _cache_reason(
            "target_cache",
            target_meta,
            target_meta_status,
            allow_untrained=allow_untrained,
        ),
        _split_reason("source_split", source_counts, source_split_status, n_cal=n_cal),
        _split_reason("target_split", target_counts, target_split_status, n_cal=n_cal),
    ):
        if reason is not None:
            reasons.append(reason)

    passed = not reasons
    return {
        "cell_plan_id": row.get("cell_plan_id", ""),
        "experiment_id": row.get("experiment_id", ""),
        "method": row.get("method", ""),
        "dataset": row.get("dataset", ""),
        "domain_detail": row.get("domain_detail", ""),
        "shift": row.get("shift", ""),
        "native_intensity": row.get("native_intensity", ""),
        "intensity_label": row.get("intensity_label", ""),
        "base_model_id": row.get("base_model_id", ""),
        "horizon": _normalise_horizon(row.get("horizon")),
        "n_cal": n_cal,
        "seed_count": int(row.get("seed_count", 0)),
        "cell_count": int(row.get("cell_count", 0)),
        "supported": bool(supported),
        "passed": bool(passed),
        "status": "pass" if passed else "fail",
        "reason": "ok" if passed else ";".join(reasons),
        "source_cache": _path_text(paths["source_cache"]),
        "target_cache": _path_text(paths["target_cache"]),
        "source_split_manifest": _path_text(paths["source_split_manifest"]),
        "target_split_manifest": _path_text(paths["target_split_manifest"]),
        "source_cache_exists": bool(paths["source_cache"] and paths["source_cache"].exists()),
        "target_cache_exists": bool(paths["target_cache"] and paths["target_cache"].exists()),
        "source_split_exists": bool(
            paths["source_split_manifest"] and paths["source_split_manifest"].exists()
        ),
        "target_split_exists": bool(
            paths["target_split_manifest"] and paths["target_split_manifest"].exists()
        ),
        "source_backend": source_meta.get("backend", ""),
        "target_backend": target_meta.get("backend", ""),
        "source_weights": source_meta.get("weights", ""),
        "target_weights": target_meta.get("weights", ""),
        "source_plan_cache_complete": _plan_cache_ready(source_meta),
        "target_plan_cache_complete": _plan_cache_ready(target_meta),
        "source_cache_scope_reason": source_meta.get("cache_scope_reason", ""),
        "target_cache_scope_reason": target_meta.get("cache_scope_reason", ""),
        "source_actual_n": source_meta.get("actual_n", ""),
        "target_actual_n": target_meta.get("actual_n", ""),
        "source_expected_full_n": source_meta.get("expected_full_n", ""),
        "target_expected_full_n": target_meta.get("expected_full_n", ""),
        "source_cal_n": source_counts.get("source_cal", ""),
        "target_test_n": target_counts.get("target_test", ""),
    }


def vision_cache_audit_report(
    plan: pd.DataFrame | str | Path,
    output: str | Path | None = None,
    *,
    experiments: list[str] | tuple[str, ...] | None = None,
    datasets: list[str] | tuple[str, ...] | None = None,
    domain_details: list[str] | tuple[str, ...] | None = None,
    methods: list[str] | tuple[str, ...] | None = None,
    intensities: list[float] | tuple[float, ...] | None = None,
    base_models: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Audit whether planned vision cells have complete, non-fixture caches."""

    frame = pd.read_csv(plan) if isinstance(plan, str | Path) else plan.copy()
    frame = _apply_filters(
        frame,
        experiments=experiments,
        datasets=datasets,
        domain_details=domain_details,
        methods=methods,
        intensities=intensities,
        base_models=base_models,
    )
    frame = frame.loc[frame["tier"].astype(str).eq("vision")].reset_index(drop=True)
    report = pd.DataFrame([_audit_row(row) for _, row in frame.iterrows()])
    if output is not None:
        _write_csv(report, output)
    return report


def assert_vision_cache_audit_pass(
    plan: pd.DataFrame | str | Path,
    output: str | Path | None = None,
    *,
    experiments: list[str] | tuple[str, ...] | None = None,
    datasets: list[str] | tuple[str, ...] | None = None,
    domain_details: list[str] | tuple[str, ...] | None = None,
    methods: list[str] | tuple[str, ...] | None = None,
    intensities: list[float] | tuple[float, ...] | None = None,
    base_models: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    report = vision_cache_audit_report(
        plan,
        output=output,
        experiments=experiments,
        datasets=datasets,
        domain_details=domain_details,
        methods=methods,
        intensities=intensities,
        base_models=base_models,
    )
    if report.empty:
        raise ValueError("vision cache audit failed: no vision rows were checked")
    if not report["passed"].map(_truthy).all():
        failed = report.loc[~report["passed"].map(_truthy), "reason"].head(5).tolist()
        raise ValueError("vision cache audit failed: " + "; ".join(str(item) for item in failed))
    return report
