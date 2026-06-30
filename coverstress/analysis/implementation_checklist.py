"""Implementation-guide deliverables checklist audit."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from coverstress.analysis.release_artifacts import assert_release_bundle_archive_ready
from coverstress.utils import ensure_dir

DEFAULT_IMPLEMENTATION_CHECKLIST_PATH = Path("tables/p10_implementation_checklist_current.csv")

DEFAULT_CHECKLIST_ARTIFACTS: dict[str, Path] = {
    "adapter_parity": Path("tables/p10_adapter_parity_smoke.csv"),
    "base_model_reuse": Path("tables/p10_base_model_reuse.csv"),
    "claim_gate": Path("tables/p10_claim_gate_current.csv"),
    "clean_environment_rebuild": Path("clean_environment_rebuild.md"),
    "clean_machine_source_manifest": Path("tables/p10_clean_machine_source_manifest.csv"),
    "clean_rebuild": Path("clean_rebuild.md"),
    "current_artifacts_manifest": Path("tables/p10_current_artifacts_manifest.csv"),
    "environment_audit": Path("tables/p10_environment_audit_current.csv"),
    "execution_coverage": Path("tables/p10_execution_coverage_pilot.csv"),
    "manifest_audit": Path("tables/p10_manifest_audit_smoke.csv"),
    "manuscript_claim_audit": Path("tables/p10_manuscript_claim_audit_current.csv"),
    "method_headline_audit": Path("tables/p10_method_headline_reproduction_current.csv"),
    "method_source_audit": Path("tables/p10_method_source_audit_current.csv"),
    "package_build": Path("package_build_report.md"),
    "pilot_compute": Path("tables/p10_pilot_compute_smoke.csv"),
    "positive_controls": Path("tables/p10_positive_controls_smoke.csv"),
    "related_work": Path("related_work.md"),
    "release_bundle": Path("tables/p10_release_bundle_manifest.csv"),
    "reproducibility_statement": Path("reproducibility_statement.md"),
    "result_provenance": Path("tables/p10_result_record_provenance_current.csv"),
    "split_audit": Path("tables/p10_split_audit_smoke.csv"),
    "table1": Path("tables/p10_table1_current.csv"),
    "table2": Path("tables/p10_table2_current.csv"),
    "table3": Path("tables/p10_table3_current.csv"),
    "table_a1": Path("tables/p10_table_a1_current.csv"),
    "table_s1": Path("tables/p10_table_s1_current.csv"),
    "figure2": Path("figures/p10_figure2_current.csv"),
    "figure4": Path("figures/p10_figure4_current.csv"),
    "figure5": Path("figures/p10_figure5_current.csv"),
    "vision_cache_audit": Path("tables/p10_vision_cache_audit_smoke.csv"),
}


def _write_csv(frame: pd.DataFrame, output: str | Path) -> pd.DataFrame:
    target = Path(output)
    ensure_dir(target.parent)
    frame.to_csv(target, index=False)
    return frame


def _path(value: str | Path) -> Path:
    return Path(value)


def _exists(paths: list[str | Path]) -> bool:
    return all(_path(path).exists() for path in paths)


def _file_contains(path: str | Path, markers: tuple[str, ...]) -> bool:
    target = _path(path)
    if not target.exists():
        return False
    text = target.read_text(encoding="utf-8")
    return all(marker in text for marker in markers)


def _csv_has_columns(path: str | Path, columns: set[str]) -> bool:
    target = _path(path)
    if not target.exists():
        return False
    try:
        frame = pd.read_csv(target, nrows=1)
    except (pd.errors.EmptyDataError, OSError):
        return False
    return columns.issubset(frame.columns)


def _csv_has_any_column_set(path: str | Path, column_sets: tuple[set[str], ...]) -> bool:
    target = _path(path)
    if not target.exists():
        return False
    try:
        frame = pd.read_csv(target, nrows=1)
    except (pd.errors.EmptyDataError, OSError):
        return False
    columns = set(frame.columns)
    return any(required.issubset(columns) for required in column_sets)


def _csv_nonempty(path: str | Path) -> bool:
    target = _path(path)
    if not target.exists():
        return False
    try:
        return len(pd.read_csv(target)) > 0
    except (pd.errors.EmptyDataError, OSError):
        return False


def _csv_all_pass(path: str | Path) -> bool:
    target = _path(path)
    if not target.exists():
        return False
    try:
        frame = pd.read_csv(target)
    except (pd.errors.EmptyDataError, OSError):
        return False
    if frame.empty or "passed" not in frame.columns or "status" not in frame.columns:
        return False
    passed = frame["passed"].map(lambda value: str(value).strip().lower() in {"true", "1", "yes"})
    status = frame["status"].astype(str).str.strip().str.lower().eq("pass")
    return bool(passed.all() and status.all())


def _execution_coverage_complete(path: str | Path) -> bool:
    target = _path(path)
    if not target.exists():
        return False
    try:
        frame = pd.read_csv(target)
    except (pd.errors.EmptyDataError, OSError):
        return False
    required_columns = {"cell_count", "observed_cell_count", "execution_status"}
    if frame.empty or not required_columns.issubset(frame.columns):
        return False
    planned = pd.to_numeric(frame["cell_count"], errors="coerce")
    observed = pd.to_numeric(frame["observed_cell_count"], errors="coerce")
    if planned.isna().any() or observed.isna().any():
        return False
    status_complete = frame["execution_status"].astype(str).str.strip().str.lower().eq("complete")
    return bool((observed >= planned).all() and status_complete.all())


def _current_artifacts_manifest_complete(path: str | Path) -> bool:
    target = _path(path)
    if not target.exists():
        return False
    try:
        frame = pd.read_csv(target)
    except (pd.errors.EmptyDataError, OSError):
        return False
    required_columns = {"artifact_key", "path", "row_count", "result_root_count", "status"}
    expected_keys = {
        "table1",
        "table2",
        "table3",
        "table_s1",
        "table_a1",
        "figure2",
        "figure4",
        "figure5",
    }
    if frame.empty or not required_columns.issubset(frame.columns):
        return False
    if not expected_keys.issubset(set(frame["artifact_key"].astype(str))):
        return False
    row_counts = pd.to_numeric(frame["row_count"], errors="coerce")
    root_counts = pd.to_numeric(frame["result_root_count"], errors="coerce")
    status = frame["status"].astype(str).str.strip().str.lower().eq("pass")
    return bool(
        row_counts.notna().all()
        and root_counts.notna().all()
        and (row_counts > 0).all()
        and (root_counts > 0).all()
        and status.all()
    )


def _claim_gate_has_key(path: str | Path, key: str) -> bool:
    target = _path(path)
    if not target.exists():
        return False
    try:
        frame = pd.read_csv(target)
    except (pd.errors.EmptyDataError, OSError):
        return False
    return "artifact_key" in frame.columns and key in set(frame["artifact_key"].astype(str))


def _clean_rebuild_passed(path: str | Path) -> bool:
    target = _path(path)
    if not target.exists():
        return False
    text = target.read_text(encoding="utf-8")
    return all(
        marker in text
        for marker in (
            "Status: pass",
            "Clean machine verified: true",
            "## Run Metadata",
            "Verification scope: `clean-machine`",
            "Host fingerprint:",
        )
    )


def _clean_environment_rebuild_passed(path: str | Path) -> bool:
    target = _path(path)
    if not target.exists():
        return False
    text = target.read_text(encoding="utf-8")
    return all(
        marker in text
        for marker in (
            "# Clean Environment Rebuild Report",
            "Status: pass",
            "Clean machine verified: false",
            "does not certify a clean-machine rebuild",
        )
    )


def _clean_machine_source_manifest_passed(path: str | Path) -> bool:
    target = _path(path)
    if not target.exists():
        return False
    try:
        frame = pd.read_csv(target)
    except (pd.errors.EmptyDataError, OSError):
        return False
    required_columns = {"path", "clone_ready", "status", "reason"}
    if frame.empty or not required_columns.issubset(frame.columns):
        return False
    clone_ready = frame["clone_ready"].map(
        lambda value: str(value).strip().lower() in {"true", "1", "yes"}
    )
    status = frame["status"].astype(str).str.strip().str.lower().eq("pass")
    if "handoff_ready" not in frame.columns:
        return bool(clone_ready.all() and status.all())
    handoff_ready = frame["handoff_ready"].map(
        lambda value: str(value).strip().lower() in {"true", "1", "yes"}
    )
    return bool(handoff_ready.all())


def _clean_machine_source_manifest_reason(path: str | Path, *, passed: bool) -> str:
    if passed:
        return "clean_machine_source_manifest_handoff_ready"
    target = _path(path)
    if not target.exists():
        return "clean_machine_source_manifest_missing_or_malformed"
    try:
        frame = pd.read_csv(target, nrows=1)
    except (pd.errors.EmptyDataError, OSError):
        return "clean_machine_source_manifest_missing_or_malformed"
    if "handoff_ready" in frame.columns:
        return "clean_machine_source_manifest_not_handoff_ready"
    return "clean_machine_source_manifest_not_clone_ready"


def _package_build_passed(path: str | Path) -> bool:
    target = _path(path)
    if not target.exists():
        return False
    text = target.read_text(encoding="utf-8")
    return all(
        marker in text
        for marker in (
            "# Package Build Report",
            "Status: pass",
            "Wheel artifact:",
            "Metadata name: `coverstress`",
            "Requires-Python: `>=3.12`",
            "Contains package: true",
            "Contains CLI: true",
            "does not certify a clean-machine rebuild",
        )
    )


def _release_bundle_archive_passed(path: str | Path) -> bool:
    try:
        assert_release_bundle_archive_ready(path)
    except (AssertionError, OSError, pd.errors.EmptyDataError, KeyError):
        return False
    return True


def _markdown_has_markers(path: str | Path, markers: tuple[str, ...]) -> bool:
    target = _path(path)
    if not target.exists():
        return False
    text = target.read_text(encoding="utf-8")
    return all(marker in text for marker in markers)


def _row(
    *,
    check_id: str,
    guide_item: str,
    passed: bool,
    evidence: str,
    reason: str,
    artifact: str,
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "guide_item": guide_item,
        "passed": bool(passed),
        "status": "pass" if passed else "fail",
        "reason": reason,
        "evidence": evidence,
        "artifact": artifact,
    }


def build_implementation_checklist_report(
    output: str | Path | None = None,
    *,
    artifacts: Mapping[str, str | Path] | None = None,
) -> pd.DataFrame:
    """Build a machine-readable audit of implementation-plan §12 deliverables."""

    paths = {**DEFAULT_CHECKLIST_ARTIFACTS, **dict(artifacts or {})}
    table_paths = [
        paths[key] for key in ("table1", "table2", "table3", "table_s1", "table_a1")
    ]
    figure_paths = [paths[key] for key in ("figure2", "figure4", "figure5")]
    execution_coverage_complete = _execution_coverage_complete(paths["execution_coverage"])
    current_manifest_complete = _current_artifacts_manifest_complete(
        paths["current_artifacts_manifest"]
    )
    clean_environment_rebuild_passed = _clean_environment_rebuild_passed(
        paths["clean_environment_rebuild"]
    )
    clean_machine_source_manifest_passed = _clean_machine_source_manifest_passed(
        paths["clean_machine_source_manifest"]
    )
    package_build_passed = _package_build_passed(paths["package_build"])
    environment_audit_passed = _csv_all_pass(paths["environment_audit"])
    result_provenance_passed = _csv_all_pass(paths["result_provenance"])
    release_bundle_archive_passed = _release_bundle_archive_passed(paths["release_bundle"])
    rows = [
        _row(
            check_id="seeded_shift_generators",
            guide_item=(
                "Seeded covariate, label, and temporal generators with covariate "
                "oracle weights."
            ),
            passed=_exists(
                [
                    "coverstress/generators/covariate.py",
                    "coverstress/generators/label.py",
                    "coverstress/generators/temporal.py",
                    "tests/test_generators.py",
                ]
            ),
            evidence="coverstress/generators/* and tests/test_generators.py",
            reason="source_and_tests_present",
            artifact="coverstress/generators",
        ),
        _row(
            check_id="heldout_c2st_divergence",
            guide_item="Shared realized_c2st_auc metric with provenance and held-out evaluation.",
            passed=_exists(["coverstress/metrics/divergence.py", "configs/metrics/c2st.yaml"])
            and _file_contains(
                "coverstress/metrics/divergence.py",
                ("heldout_eval_n", "heldout"),
            )
            and _file_contains(
                "coverstress/types.py",
                ("divergence_heldout", "divergence_heldout_eval_n"),
            )
            and _file_contains(
                "tests/test_harness.py",
                ("divergence_heldout", "divergence_heldout_eval_n"),
            )
            and _csv_nonempty(paths["execution_coverage"]),
            evidence=(
                "coverstress/metrics/divergence.py; coverstress/types.py; "
                "tests/test_harness.py; configs/metrics/c2st.yaml"
            ),
            reason="heldout_divergence_module_schema_and_smoke_records_present",
            artifact="coverstress/metrics/divergence.py",
        ),
        _row(
            check_id="split_manifest_disjointness",
            guide_item="Split manifests with mutually disjoint source/target roles.",
            passed=_csv_all_pass(paths["split_audit"]),
            evidence=str(paths["split_audit"]),
            reason=(
                "split_audit_passes"
                if _csv_all_pass(paths["split_audit"])
                else "split_audit_not_passing"
            ),
            artifact=str(paths["split_audit"]),
        ),
        _row(
            check_id="c2st_pool_guard",
            guide_item="C2ST pool indices shipped and disjoint from source_cal and target_test.",
            passed=_csv_all_pass(paths["split_audit"]),
            evidence=str(paths["split_audit"]),
            reason="split_audit_covers_c2st_isolation",
            artifact=str(paths["split_audit"]),
        ),
        _row(
            check_id="temporal_concept_drift",
            guide_item=(
                "Temporal concept-drift generator with explicit t_star and secondary "
                "covariate diagnostic."
            ),
            passed=_exists(["coverstress/generators/temporal.py"])
            and "t_star" in Path("coverstress/generators/temporal.py").read_text(encoding="utf-8"),
            evidence="coverstress/generators/temporal.py",
            reason="temporal_generator_declares_change_point",
            artifact="coverstress/generators/temporal.py",
        ),
        _row(
            check_id="dataset_downloader",
            guide_item=(
                "Dataset acquisition script with --list and public/large/licensed "
                "route notes."
            ),
            passed=_exists(["scripts/download_datasets.py", "tests/test_download_datasets.py"]),
            evidence="scripts/download_datasets.py; tests/test_download_datasets.py",
            reason="downloader_and_tests_present",
            artifact="scripts/download_datasets.py",
        ),
        _row(
            check_id="installable_package_distribution",
            guide_item="Installable package distribution with Python 3.12 metadata.",
            passed=package_build_passed,
            evidence=str(paths["package_build"]),
            reason=(
                "package_build_report_passed"
                if package_build_passed
                else "package_build_report_missing_or_failed"
            ),
            artifact=str(paths["package_build"]),
        ),
        _row(
            check_id="immutable_real_tier_splits",
            guide_item=(
                "Immutable real-tier split index files for tabular, vision, and "
                "time-series tiers."
            ),
            passed=_csv_all_pass(paths["split_audit"]) and _exists(["coverstress/datasets/splits"]),
            evidence=str(paths["split_audit"]),
            reason="split_audit_passes_and_split_dir_present",
            artifact="coverstress/datasets/splits",
        ),
        _row(
            check_id="base_model_registry_and_cache_provenance",
            guide_item=(
                "Base-model configs/registry for tabular, vision, and time-series "
                "strata with fingerprints."
            ),
            passed=_csv_all_pass(paths["base_model_reuse"])
            and _exists(["coverstress/basemodels/registry.py", "configs/basemodels"]),
            evidence=str(paths["base_model_reuse"]),
            reason="base_model_reuse_guard_passes",
            artifact=str(paths["base_model_reuse"]),
        ),
        _row(
            check_id="method_adapters_and_parity",
            guide_item="MAPIE/crepes/TorchCP and shift-aware adapters with parity/source checks.",
            passed=_csv_all_pass(paths["adapter_parity"])
            and _csv_all_pass(paths["method_source_audit"]),
            evidence=f"{paths['adapter_parity']}; {paths['method_source_audit']}",
            reason="adapter_and_source_audits_pass",
            artifact=str(paths["method_source_audit"]),
        ),
        _row(
            check_id="method_headline_reproduction_boundary",
            guide_item=(
                "Source-paper headline reproduction boundaries are explicit and "
                "machine-readable."
            ),
            passed=_csv_all_pass(paths["method_headline_audit"]),
            evidence=str(paths["method_headline_audit"]),
            reason=(
                "method_headline_audit_passes"
                if _csv_all_pass(paths["method_headline_audit"])
                else "method_headline_audit_missing_or_failed"
            ),
            artifact=str(paths["method_headline_audit"]),
        ),
        _row(
            check_id="time_series_tasks_and_horizons",
            guide_item="ts_stream and electricity forecasting tasks with horizons {1,3,6,12}.",
            passed=_exists(
                [
                    "coverstress/datasets/ts_stream.py",
                    "coverstress/datasets/electricity_load.py",
                    "configs/datasets/ts_stream.yaml",
                    "configs/datasets/electricity_load.yaml",
                ]
            ),
            evidence="coverstress/datasets/{ts_stream,electricity_load}.py",
            reason="time_series_loaders_and_configs_present",
            artifact="coverstress/datasets",
        ),
        _row(
            check_id="structural_worst_slice",
            guide_item="Structural slicer wired to worst-slice metric.",
            passed=_exists(["coverstress/slices/structural.py", "coverstress/metrics/coverage.py"]),
            evidence="coverstress/slices/structural.py; coverstress/metrics/coverage.py",
            reason="structural_slicer_and_coverage_metric_present",
            artifact="coverstress/slices/structural.py",
        ),
        _row(
            check_id="table_s1_worst_slice_manifest",
            guide_item=(
                "Table S1 companion with slice_n, eligible_slice_count, min_slice_n, "
                "and Wilson CI fields."
            ),
            passed=_csv_has_any_column_set(
                paths["table_s1"],
                (
                    {
                        "slice_n",
                        "eligible_slice_count",
                        "worst_slice_ci_lo",
                        "worst_slice_ci_hi",
                    },
                    {
                        "slice_n_min",
                        "eligible_slice_count_mean",
                        "worst_slice_ci_lo_mean",
                        "worst_slice_ci_hi_mean",
                    },
                ),
            ),
            evidence=str(paths["table_s1"]),
            reason="table_s1_required_columns_present",
            artifact=str(paths["table_s1"]),
        ),
        _row(
            check_id="table_a1_vr_sensitivity",
            guide_item="Table A1 VR_tau sweep with tau, vr_tau, vr_ci_lo, and vr_ci_hi.",
            passed=_csv_has_any_column_set(
                paths["table_a1"],
                (
                    {"tau", "vr_tau", "vr_ci_lo", "vr_ci_hi"},
                    {
                        "vr_0p01",
                        "vr_0p01_ci_lo",
                        "vr_0p01_ci_hi",
                        "vr_0p02",
                        "vr_0p02_ci_lo",
                        "vr_0p02_ci_hi",
                        "vr_0p05",
                        "vr_0p05_ci_lo",
                        "vr_0p05_ci_hi",
                    },
                ),
            ),
            evidence=str(paths["table_a1"]),
            reason="table_a1_required_columns_present",
            artifact=str(paths["table_a1"]),
        ),
        _row(
            check_id="metric_suite_and_tests",
            guide_item=(
                "Metric suite with Wilson VR, C2ST, latency, recovery, and BBSE "
                "diagnostics."
            ),
            passed=_exists(
                [
                    "coverstress/metrics/coverage.py",
                    "coverstress/metrics/divergence.py",
                    "coverstress/metrics/latency.py",
                    "coverstress/metrics/violation.py",
                    "tests/test_metrics.py",
                ]
            ),
            evidence="coverstress/metrics/*; tests/test_metrics.py",
            reason="metric_modules_and_tests_present",
            artifact="coverstress/metrics",
        ),
        _row(
            check_id="correctness_guards",
            guide_item=(
                "Leakage, scoping, BBSE, C2ST, worst-slice, pooling, cache, latency, "
                "temporal, pilot, and MSCP guards."
            ),
            passed=all(
                _exists([path])
                for path in [
                    "tests/test_split_audit.py",
                    "tests/test_conformal_methods.py",
                    "tests/test_aggregation_guards.py",
                    "tests/test_latency_and_claim_gates.py",
                    "tests/test_temporal_fairness.py",
                    "tests/test_time_series_adapters.py",
                ]
            ),
            evidence="guard tests under tests/",
            reason="guard_tests_present",
            artifact="tests",
        ),
        _row(
            check_id="pilot_compute_manifest",
            guide_item=(
                "Wave-2 pilot compute report with wall-clock, memory, hardware, and "
                "cache size."
            ),
            passed=_csv_nonempty(paths["pilot_compute"]),
            evidence=str(paths["pilot_compute"]),
            reason="pilot_compute_artifact_present",
            artifact=str(paths["pilot_compute"]),
        ),
        _row(
            check_id="positive_controls",
            guide_item="Positive controls for oracle weighted-CP and temporal ACI/EnbPI behavior.",
            passed=_csv_all_pass(paths["positive_controls"]),
            evidence=str(paths["positive_controls"]),
            reason="positive_controls_pass",
            artifact=str(paths["positive_controls"]),
        ),
        _row(
            check_id="experiment_manifests",
            guide_item="RQ1/RQ1b/RQ2/RQ3/RQ4/RQ5 and Table S1 manifests with guide grids.",
            passed=_csv_all_pass(paths["manifest_audit"]),
            evidence=str(paths["manifest_audit"]),
            reason="manifest_audit_passes",
            artifact=str(paths["manifest_audit"]),
        ),
        _row(
            check_id="execution_coverage_complete",
            guide_item="Plan-vs-result execution coverage has no partial or missing rows.",
            passed=execution_coverage_complete,
            evidence=str(paths["execution_coverage"]),
            reason=(
                "execution_coverage_complete"
                if execution_coverage_complete
                else "execution_coverage_incomplete_or_malformed"
            ),
            artifact=str(paths["execution_coverage"]),
        ),
        _row(
            check_id="claim_gate_blocks_unsupported_claims",
            guide_item="Claim gate blocks unsupported manuscript claims.",
            passed=_claim_gate_has_key(paths["claim_gate"], "clean_rebuild")
            and _claim_gate_has_key(paths["claim_gate"], "manuscript_claim_audit"),
            evidence=str(paths["claim_gate"]),
            reason=(
                "claim_gate_report_present_and_checks_prose_audit"
                if _claim_gate_has_key(paths["claim_gate"], "clean_rebuild")
                and _claim_gate_has_key(paths["claim_gate"], "manuscript_claim_audit")
                else "claim_gate_missing_clean_rebuild_or_manuscript_claim_audit"
            ),
            artifact=str(paths["claim_gate"]),
        ),
        _row(
            check_id="clean_machine_rebuild",
            guide_item="One-command reproduction and clean-machine rebuild verification.",
            passed=_clean_rebuild_passed(paths["clean_rebuild"]),
            evidence=str(paths["clean_rebuild"]),
            reason=(
                "clean_rebuild_passed"
                if _clean_rebuild_passed(paths["clean_rebuild"])
                else "clean_rebuild_not_clean_machine_verified"
            ),
            artifact=str(paths["clean_rebuild"]),
        ),
        _row(
            check_id="clean_machine_source_manifest",
            guide_item=(
                "Clean-machine handoff source/artifact paths are present in a "
                "clone-ready checkout."
            ),
            passed=clean_machine_source_manifest_passed,
            evidence=str(paths["clean_machine_source_manifest"]),
            reason=_clean_machine_source_manifest_reason(
                paths["clean_machine_source_manifest"],
                passed=clean_machine_source_manifest_passed,
            ),
            artifact=str(paths["clean_machine_source_manifest"]),
        ),
        _row(
            check_id="release_bundle_archive",
            guide_item="Archive-backed release bundle is present and internally consistent.",
            passed=release_bundle_archive_passed,
            evidence=str(paths["release_bundle"]),
            reason=(
                "release_bundle_archive_ready"
                if release_bundle_archive_passed
                else "release_bundle_archive_missing_or_invalid"
            ),
            artifact=str(paths["release_bundle"]),
        ),
        _row(
            check_id="clean_environment_preflight",
            guide_item="Fresh conda-environment installability preflight from the lock file.",
            passed=clean_environment_rebuild_passed,
            evidence=str(paths["clean_environment_rebuild"]),
            reason=(
                "clean_environment_preflight_passed"
                if clean_environment_rebuild_passed
                else "clean_environment_preflight_missing_or_failed"
            ),
            artifact=str(paths["clean_environment_rebuild"]),
        ),
        _row(
            check_id="related_work_positioning",
            guide_item="related_work.md prior-art positioning note.",
            passed=_markdown_has_markers(paths["related_work"], ("Status: current", "Sweep date:")),
            evidence=str(paths["related_work"]),
            reason="related_work_current_marker_present",
            artifact=str(paths["related_work"]),
        ),
        _row(
            check_id="environment_and_record_provenance",
            guide_item="Pinned environment plus per-record version/commit provenance.",
            passed=environment_audit_passed and result_provenance_passed,
            evidence=f"{paths['environment_audit']};{paths['result_provenance']}",
            reason=(
                "environment_and_result_provenance_pass"
                if environment_audit_passed and result_provenance_passed
                else "environment_audit_not_passing"
                if not environment_audit_passed
                else "result_provenance_not_passing"
            ),
            artifact=str(paths["result_provenance"]),
        ),
        _row(
            check_id="tables_figures_regenerable",
            guide_item="Tables/figures committed and regenerable from raw records.",
            passed=all(_csv_nonempty(path) for path in [*table_paths, *figure_paths]),
            evidence=";".join(str(path) for path in [*table_paths, *figure_paths]),
            reason="current_table_figure_artifacts_nonempty",
            artifact="tables/figures",
        ),
        _row(
            check_id="current_artifacts_manifest",
            guide_item="Current Table/Figure artifacts have a result-root manifest.",
            passed=current_manifest_complete,
            evidence=str(paths["current_artifacts_manifest"]),
            reason=(
                "current_artifacts_manifest_complete"
                if current_manifest_complete
                else "current_artifacts_manifest_missing_or_incomplete"
            ),
            artifact=str(paths["current_artifacts_manifest"]),
        ),
        _row(
            check_id="reproducibility_statement",
            guide_item="Reproducibility statement matching the released harness.",
            passed=_markdown_has_markers(
                paths["reproducibility_statement"],
                ("Reproducibility Status:", "## Regeneration Commands", "## Boundary"),
            ),
            evidence=str(paths["reproducibility_statement"]),
            reason="reproducibility_statement_sections_present",
            artifact=str(paths["reproducibility_statement"]),
        ),
    ]
    frame = pd.DataFrame(rows)
    if output is not None:
        return _write_csv(frame, output)
    return frame


def assert_implementation_checklist_pass(
    output: str | Path | None = None,
    *,
    artifacts: Mapping[str, str | Path] | None = None,
) -> pd.DataFrame:
    """Build the checklist report and raise if any deliverable is incomplete."""

    frame = build_implementation_checklist_report(output, artifacts=artifacts)
    failed = frame.loc[~frame["passed"].astype(bool)]
    if not failed.empty:
        details = ";".join(f"{row.check_id}:{row.reason}" for row in failed.itertuples())
        raise ValueError(f"implementation checklist failed: {details}")
    return frame
