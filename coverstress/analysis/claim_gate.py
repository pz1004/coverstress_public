"""Claim gates for manuscript/submission readiness."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.analysis.release_artifacts import (
    PILOT_COMPUTE_REQUIRED_TIERS,
    REQUIRED_POSITIVE_CONTROL_CHECK_IDS,
    assert_release_bundle_archive_ready,
)

FULL_SUBMISSION_REQUIRED_ARTIFACTS = (
    "table1",
    "table2",
    "table3",
    "table_s1",
    "table_a1",
    "figure2",
    "figure4",
    "figure5",
    "current_artifacts_manifest",
    "positive_controls",
    "adapter_parity",
    "method_source_audit",
    "method_headline_audit",
    "implementation_checklist",
    "manifest_audit",
    "split_audit",
    "execution_coverage",
    "base_model_reuse",
    "vision_cache_audit",
    "environment_audit",
    "result_provenance",
    "pilot_compute",
    "related_work",
    "reproducibility_statement",
    "manuscript_claim_audit",
    "manuscript_summary",
    "release_bundle",
    "clean_machine_source_manifest",
    "clean_rebuild",
)

DEFAULT_CLAIM_GATE_ARTIFACTS = {
    "table1": Path("tables/p10_table1_current.csv"),
    "table2": Path("tables/p10_table2_current.csv"),
    "table3": Path("tables/p10_table3_current.csv"),
    "table_s1": Path("tables/p10_table_s1_current.csv"),
    "table_a1": Path("tables/p10_table_a1_current.csv"),
    "figure2": Path("figures/p10_figure2_current.csv"),
    "figure4": Path("figures/p10_figure4_current.csv"),
    "figure5": Path("figures/p10_figure5_current.csv"),
    "current_artifacts_manifest": Path("tables/p10_current_artifacts_manifest.csv"),
    "positive_controls": Path("tables/p10_positive_controls_smoke.csv"),
    "adapter_parity": Path("tables/p10_adapter_parity_smoke.csv"),
    "method_source_audit": Path("tables/p10_method_source_audit_current.csv"),
    "method_headline_audit": Path("tables/p10_method_headline_reproduction_current.csv"),
    "implementation_checklist": Path("tables/p10_implementation_checklist_current.csv"),
    "manifest_audit": Path("tables/p10_manifest_audit_smoke.csv"),
    "split_audit": Path("tables/p10_split_audit_smoke.csv"),
    "execution_coverage": Path("tables/p10_execution_coverage_pilot.csv"),
    "base_model_reuse": Path("tables/p10_base_model_reuse.csv"),
    "vision_cache_audit": Path("tables/p10_vision_cache_audit_smoke.csv"),
    "environment_audit": Path("tables/p10_environment_audit_current.csv"),
    "result_provenance": Path("tables/p10_result_record_provenance_current.csv"),
    "pilot_compute": Path("tables/p10_pilot_compute_smoke.csv"),
    "related_work": Path("related_work.md"),
    "reproducibility_statement": Path("reproducibility_statement.md"),
    "manuscript_claim_audit": Path("tables/p10_manuscript_claim_audit_current.csv"),
    "manuscript_summary": Path("manuscript_summary.md"),
    "release_bundle": Path("tables/p10_release_bundle_manifest.csv"),
    "clean_machine_source_manifest": Path("tables/p10_clean_machine_source_manifest.csv"),
    "clean_rebuild": Path("clean_rebuild.md"),
}

CURRENT_ARTIFACT_MANIFEST_KEYS = (
    "table1",
    "table2",
    "table3",
    "table_s1",
    "table_a1",
    "figure2",
    "figure4",
    "figure5",
)


@dataclass(frozen=True)
class ClaimGateReport:
    allowed: bool
    checked_keys: tuple[str, ...]
    missing_keys: tuple[str, ...]
    missing_paths: tuple[str, ...]
    empty_artifacts: tuple[str, ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "checked_keys": list(self.checked_keys),
            "missing_keys": list(self.missing_keys),
            "missing_paths": list(self.missing_paths),
            "empty_artifacts": list(self.empty_artifacts),
            "reasons": list(self.reasons),
        }


def _artifact_has_content(path: Path, *, min_rows: int) -> bool:
    if not path.exists() or not path.is_file():
        return False
    if path.stat().st_size <= 0:
        return False
    if path.suffix.lower() == ".csv":
        try:
            frame = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return False
        return len(frame) >= min_rows
    return bool(path.read_text(encoding="utf-8").strip())


def _truthy_series(series: pd.Series) -> pd.Series:
    return series.map(lambda value: str(value).strip().lower() in {"true", "1", "yes", "pass"})


def _status_series(series: pd.Series) -> pd.Series:
    return series.map(lambda value: str(value).strip().lower())


def _split_values(value: Any) -> list[str]:
    if pd.isna(value):
        return []
    return [
        item.strip()
        for raw_item in str(value).replace(",", ";").split(";")
        for item in [raw_item.strip()]
        if item
    ]


def _positive_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0.0) > 0.0


def _pilot_compute_reason(path: Path) -> str | None:
    frame = pd.read_csv(path)
    required_columns = {
        "runtime_total_s",
        "runtime_max_s",
        "runtime_measured_record_count",
        "hardware_ids",
        "cache_policies",
        "latency_measured_record_count",
        "latency_warmup_min",
        "latency_repeats_min",
        "peak_memory_mb_max",
        "peak_memory_measured_record_count",
        "cache_size_mb_total",
        "cache_size_measured_record_count",
        "tiers",
        "missing_required_tiers",
    }
    missing_columns = sorted(required_columns.difference(frame.columns))
    if missing_columns:
        return f"pilot_compute:missing_columns:{','.join(missing_columns)}"

    failures: list[str] = []
    missing_tiers = sorted(
        {
            tier
            for value in frame["missing_required_tiers"]
            for tier in _split_values(value)
            if tier
        }
    )
    if missing_tiers:
        failures.append(f"missing_tiers={'|'.join(missing_tiers)}")
    elif "tiers" in frame.columns:
        observed_tiers = {
            tier
            for value in frame["tiers"]
            for tier in _split_values(value)
            if tier
        }
        absent_tiers = [
            tier for tier in PILOT_COMPUTE_REQUIRED_TIERS if tier not in observed_tiers
        ]
        if absent_tiers:
            failures.append(f"missing_tiers={'|'.join(absent_tiers)}")

    runtime_columns = ["runtime_total_s", "runtime_max_s", "runtime_measured_record_count"]
    if any(not _positive_numeric(frame[column]).all() for column in runtime_columns):
        failures.append("wall_clock")

    unknown_hardware = {"", "unknown", "local-unknown", "not_measured", "nan"}
    hardware_values = [
        value.lower()
        for item in frame["hardware_ids"]
        for value in _split_values(item)
    ]
    if not hardware_values or any(value in unknown_hardware for value in hardware_values):
        failures.append("hardware")

    latency_columns = ["latency_measured_record_count", "latency_warmup_min", "latency_repeats_min"]
    if any(not _positive_numeric(frame[column]).all() for column in latency_columns):
        failures.append("latency")

    memory_columns = ["peak_memory_mb_max", "peak_memory_measured_record_count"]
    if any(not _positive_numeric(frame[column]).all() for column in memory_columns):
        failures.append("peak_memory")

    cache_columns = ["cache_size_mb_total", "cache_size_measured_record_count"]
    if any(not _positive_numeric(frame[column]).all() for column in cache_columns):
        failures.append("cache_size")

    if failures:
        return f"pilot_compute:failed_checks:{','.join(failures)}"
    return None


def _current_artifacts_manifest_reason(path: Path) -> str | None:
    frame = pd.read_csv(path)
    required_columns = {"artifact_key", "path", "row_count", "result_root_count", "status"}
    missing_columns = sorted(required_columns.difference(frame.columns))
    if missing_columns:
        return f"current_artifacts_manifest:missing_columns:{','.join(missing_columns)}"

    observed_keys = set(frame["artifact_key"].astype(str))
    missing_keys = [key for key in CURRENT_ARTIFACT_MANIFEST_KEYS if key not in observed_keys]
    if missing_keys:
        return f"current_artifacts_manifest:missing_artifacts:{','.join(missing_keys)}"

    status = _status_series(frame["status"])
    if not status.eq("pass").all():
        return "current_artifacts_manifest:nonpass_status"

    row_counts = pd.to_numeric(frame["row_count"], errors="coerce")
    root_counts = pd.to_numeric(frame["result_root_count"], errors="coerce")
    if row_counts.isna().any() or root_counts.isna().any():
        return "current_artifacts_manifest:non_numeric_counts"
    if (row_counts <= 0).any():
        return "current_artifacts_manifest:empty_artifacts"
    if (root_counts <= 0).any():
        return "current_artifacts_manifest:missing_result_roots"

    mismatched: list[str] = []
    for row in frame.itertuples(index=False):
        artifact_path = Path(str(row.path))
        if not artifact_path.exists():
            mismatched.append(str(row.artifact_key))
            continue
        try:
            actual_rows = len(pd.read_csv(artifact_path))
        except (pd.errors.EmptyDataError, OSError):
            mismatched.append(str(row.artifact_key))
            continue
        if actual_rows != int(row.row_count):
            mismatched.append(str(row.artifact_key))
    if mismatched:
        return f"current_artifacts_manifest:row_count_mismatch:{','.join(mismatched)}"
    return None


def _clean_machine_source_manifest_reason(path: Path) -> str | None:
    frame = pd.read_csv(path)
    required_columns = {"path", "clone_ready", "status", "reason"}
    missing_columns = sorted(required_columns.difference(frame.columns))
    if missing_columns:
        return f"clean_machine_source_manifest:missing_columns:{','.join(missing_columns)}"
    if frame.empty:
        return "clean_machine_source_manifest:empty"
    clone_ready = frame["clone_ready"].map(
        lambda value: str(value).strip().lower() in {"true", "1", "yes"}
    )
    readiness_column = "clone_ready"
    if "handoff_ready" in frame.columns:
        clone_ready = frame["handoff_ready"].map(
            lambda value: str(value).strip().lower() in {"true", "1", "yes"}
        )
        readiness_column = "handoff_ready"
    status = _status_series(frame["status"])
    if not clone_ready.all():
        if readiness_column == "handoff_ready":
            return "clean_machine_source_manifest:not_handoff_ready"
        return "clean_machine_source_manifest:not_clone_ready"
    if not status.eq("pass").all():
        if readiness_column == "handoff_ready":
            return None
        return "clean_machine_source_manifest:nonpass_status"
    return None


def _release_bundle_reason(path: Path) -> str | None:
    try:
        assert_release_bundle_archive_ready(path)
    except (AssertionError, OSError, pd.errors.EmptyDataError, KeyError):
        return "release_bundle:archive_not_ready"
    return None


def _special_artifact_reason(key: str, path: Path) -> str | None:
    suffix = path.suffix.lower()
    if key == "release_bundle" and suffix == ".csv":
        return _release_bundle_reason(path)
    if (
        key
        in {
            "positive_controls",
            "adapter_parity",
            "method_source_audit",
            "method_headline_audit",
            "implementation_checklist",
            "manifest_audit",
            "split_audit",
            "base_model_reuse",
                "vision_cache_audit",
                "environment_audit",
                "result_provenance",
                "manuscript_claim_audit",
            }
        and suffix == ".csv"
    ):
        frame = pd.read_csv(path)
        if "passed" not in frame.columns:
            return f"{key}:missing_passed_column"
        if "status" not in frame.columns:
            return f"{key}:missing_status_column"
        if key == "positive_controls":
            if "check_id" not in frame.columns:
                return f"{key}:missing_check_id_column"
            observed_ids = set(frame["check_id"].astype(str))
            missing_ids = [
                check_id
                for check_id in REQUIRED_POSITIVE_CONTROL_CHECK_IDS
                if check_id not in observed_ids
            ]
            if missing_ids:
                return f"{key}:missing_checks:{','.join(missing_ids)}"
        if "passed" in frame.columns and not _truthy_series(frame["passed"]).all():
            return f"{key}:failed_rows"
        if "status" in frame.columns and not _status_series(frame["status"]).eq("pass").all():
            return f"{key}:nonpass_status"
    if key == "execution_coverage" and suffix == ".csv":
        frame = pd.read_csv(path)
        required_columns = {"cell_count", "observed_cell_count", "execution_status"}
        missing_columns = sorted(required_columns.difference(frame.columns))
        if missing_columns:
            return f"{key}:missing_columns:{','.join(missing_columns)}"
        planned = pd.to_numeric(frame["cell_count"], errors="coerce")
        observed = pd.to_numeric(frame["observed_cell_count"], errors="coerce")
        if planned.isna().any() or observed.isna().any():
            return f"{key}:non_numeric_counts"
        status = _status_series(frame["execution_status"])
        incomplete = int(((observed < planned) | ~status.eq("complete")).sum())
        if incomplete:
            return f"{key}:incomplete_rows:{incomplete}"
    if key == "pilot_compute" and suffix == ".csv":
        return _pilot_compute_reason(path)
    if key == "current_artifacts_manifest" and suffix == ".csv":
        return _current_artifacts_manifest_reason(path)
    if key == "clean_machine_source_manifest" and suffix == ".csv":
        return _clean_machine_source_manifest_reason(path)
    if key == "related_work":
        text = path.read_text(encoding="utf-8")
        if "Status: current" not in text or "Sweep date:" not in text:
            return f"{key}:missing_current_sweep_status"
    if key == "manuscript_summary":
        text = path.read_text(encoding="utf-8")
        required_markers = (
            "Submission claim status:",
            "Current Artifact Counts",
            "Conservative Empirical Readback",
            "Claim Boundary",
        )
        missing_markers = [marker for marker in required_markers if marker not in text]
        if missing_markers:
            return f"{key}:missing_sections:{'|'.join(missing_markers)}"
    if key == "reproducibility_statement":
        text = path.read_text(encoding="utf-8")
        required_markers = (
            "Reproducibility Status:",
            "## Environment",
            "## Data And Splits",
            "## Regeneration Commands",
            "## Current Gate",
            "## Boundary",
        )
        missing_markers = [marker for marker in required_markers if marker not in text]
        if missing_markers:
            return f"{key}:missing_sections:{'|'.join(missing_markers)}"
    if key == "clean_rebuild":
        text = path.read_text(encoding="utf-8")
        if "Status: pass" not in text:
            return f"{key}:missing_pass_status"
        if "Clean machine verified: true" not in text:
            return f"{key}:not_clean_machine_verified"
        required_markers = (
            "## Run Metadata",
            "Verification scope: `clean-machine`",
            "Host fingerprint:",
        )
        missing_markers = [marker for marker in required_markers if marker not in text]
        if missing_markers:
            return f"{key}:missing_run_metadata:{'|'.join(missing_markers)}"
    return None


def evaluate_claim_gate(
    artifacts: Mapping[str, str | Path],
    *,
    required_keys: tuple[str, ...] = FULL_SUBMISSION_REQUIRED_ARTIFACTS,
    min_rows: int = 1,
) -> ClaimGateReport:
    if min_rows < 0:
        raise ValueError("min_rows must be non-negative")
    missing_keys: list[str] = []
    missing_paths: list[str] = []
    empty_artifacts: list[str] = []
    reasons: list[str] = []
    for key in required_keys:
        raw_path = artifacts.get(key)
        if raw_path is None:
            missing_keys.append(key)
            reasons.append(f"{key}:missing_key")
            continue
        path = Path(raw_path)
        if not path.exists():
            missing_paths.append(str(path))
            reasons.append(f"{key}:missing_path")
            continue
        if not _artifact_has_content(path, min_rows=min_rows):
            empty_artifacts.append(str(path))
            reasons.append(f"{key}:empty_or_below_min_rows")
            continue
        special_reason = _special_artifact_reason(key, path)
        if special_reason is not None:
            empty_artifacts.append(str(path))
            reasons.append(special_reason)
    return ClaimGateReport(
        allowed=not (missing_keys or missing_paths or empty_artifacts),
        checked_keys=tuple(required_keys),
        missing_keys=tuple(missing_keys),
        missing_paths=tuple(missing_paths),
        empty_artifacts=tuple(empty_artifacts),
        reasons=tuple(reasons),
    )


def build_claim_gate_report(
    artifacts: Mapping[str, str | Path],
    output: str | Path | None = None,
    *,
    required_keys: tuple[str, ...] = FULL_SUBMISSION_REQUIRED_ARTIFACTS,
    min_rows: int = 1,
) -> pd.DataFrame:
    """Build a per-artifact claim-gate report without hiding failed gates."""

    if min_rows < 0:
        raise ValueError("min_rows must be non-negative")
    rows: list[dict[str, Any]] = []
    for key in required_keys:
        raw_path = artifacts.get(key)
        if raw_path is None:
            rows.append(
                {
                    "artifact_key": key,
                    "path": "",
                    "exists": False,
                    "has_content": False,
                    "passed": False,
                    "status": "fail",
                    "reason": "missing_key",
                }
            )
            continue
        path = Path(raw_path)
        exists = path.exists()
        has_content = _artifact_has_content(path, min_rows=min_rows) if exists else False
        reason = "ok"
        if not exists:
            reason = "missing_path"
        elif not has_content:
            reason = "empty_or_below_min_rows"
        else:
            reason = _special_artifact_reason(key, path) or "ok"
        passed = reason == "ok"
        rows.append(
            {
                "artifact_key": key,
                "path": str(path),
                "exists": exists,
                "has_content": has_content,
                "passed": passed,
                "status": "pass" if passed else "fail",
                "reason": reason,
            }
        )
    frame = pd.DataFrame(rows)
    if output is not None:
        target = Path(output)
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(target, index=False)
    return frame


def assert_claim_gate_passes(
    artifacts: Mapping[str, str | Path],
    *,
    required_keys: tuple[str, ...] = FULL_SUBMISSION_REQUIRED_ARTIFACTS,
    min_rows: int = 1,
) -> ClaimGateReport:
    report = evaluate_claim_gate(artifacts, required_keys=required_keys, min_rows=min_rows)
    if not report.allowed:
        raise ValueError(
            "full-submission claim gate failed; required artifacts are missing or empty: "
            + "; ".join(report.reasons)
        )
    return report
