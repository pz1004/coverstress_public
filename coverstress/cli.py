"""Command-line interface for the CoverStress Core MVP."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from coverstress.analysis.adapter_parity import (
    assert_adapter_parity_pass,
    build_adapter_parity_report,
)
from coverstress.analysis.base_model_reuse import (
    assert_base_model_reuse_pass,
    base_model_reuse_report,
)
from coverstress.analysis.cell_plan import build_cell_plan, summarize_cell_plan
from coverstress.analysis.claim_gate import (
    DEFAULT_CLAIM_GATE_ARTIFACTS,
    build_claim_gate_report,
    evaluate_claim_gate,
)
from coverstress.analysis.claim_ledger import assert_claim_ledger_pass, build_claim_ledger
from coverstress.analysis.current_artifacts import build_current_artifact_bundle
from coverstress.analysis.environment_audit import (
    DEFAULT_CORE_DEPS,
    DEFAULT_PLANNED_DEPS,
    assert_environment_audit_pass,
    build_environment_audit_report,
)
from coverstress.analysis.environment_remediation import (
    parse_conda_dry_run_json,
    run_conda_history_export,
    run_conda_python_dry_run,
    write_environment_backup_exports,
    write_environment_remediation_report,
)
from coverstress.analysis.execution_coverage import (
    execution_coverage_report,
    summarize_execution_coverage,
)
from coverstress.analysis.ieie_readiness import (
    assert_ieie_submission_ready,
    build_ieie_submission_readiness,
)
from coverstress.analysis.ieie_support import (
    assert_ieie_statistical_support_pass,
    build_ieie_statistical_support,
)
from coverstress.analysis.implementation_checklist import (
    assert_implementation_checklist_pass,
    build_implementation_checklist_report,
)
from coverstress.analysis.manifest_audit import (
    assert_manifest_audit_pass,
    build_manifest_audit_report,
)
from coverstress.analysis.manuscript_claim_audit import (
    assert_manuscript_claim_audit_pass,
    build_manuscript_claim_audit_report,
)
from coverstress.analysis.manuscript_summary import build_manuscript_summary
from coverstress.analysis.method_headline_audit import (
    assert_method_headline_audit_pass,
    build_method_headline_audit_report,
)
from coverstress.analysis.method_numerical_reproduction import (
    assert_method_numerical_reproduction_pass,
    build_method_numerical_reproduction_report,
)
from coverstress.analysis.method_source_audit import (
    assert_method_source_audit_pass,
    build_method_source_audit_report,
)
from coverstress.analysis.release_artifacts import (
    CLEAN_MACHINE_AVAILABILITY_DEFAULT_COMMANDS,
    PILOT_COMPUTE_REQUIRED_TIERS,
    assert_clean_machine_evidence_pass,
    assert_clean_machine_source_manifest_handoff_ready,
    assert_clean_machine_source_manifest_pass,
    assert_positive_controls_pass,
    assert_release_bundle_manifest_pass,
    build_clean_environment_rebuild_report,
    build_clean_machine_availability_report,
    build_clean_machine_evidence_report,
    build_clean_machine_handoff,
    build_clean_machine_source_manifest,
    build_clean_rebuild_report,
    build_package_build_report,
    build_pilot_compute_report,
    build_positive_control_report,
    build_related_work_note,
    build_release_bundle_manifest,
    build_reproducibility_statement,
    clean_environment_default_commands,
    conda_environment_exists,
    package_build_default_commands,
    run_clean_environment_rebuild_checks,
    run_clean_machine_availability_checks,
    run_clean_rebuild_checks,
    run_package_build_checks,
)
from coverstress.analysis.render_figures import render_all_figures
from coverstress.analysis.result_provenance import (
    DEFAULT_RESULT_PROVENANCE_PATH,
    assert_result_provenance_pass,
    build_result_provenance_report,
    repair_missing_derived_result_provenance,
)
from coverstress.analysis.split_audit import (
    DEFAULT_SPLIT_AUDIT_INPUTS,
    assert_split_manifest_audit_pass,
    split_manifest_audit_report,
)
from coverstress.analysis.temporal_fairness import (
    assert_temporal_fairness_pass,
    temporal_fairness_report,
)
from coverstress.analysis.vision_cache_audit import (
    assert_vision_cache_audit_pass,
    vision_cache_audit_report,
)
from coverstress.basemodels import list_base_models
from coverstress.datasets.split_builders import build_snapshot_split_manifest, parse_split_counts
from coverstress.datasets.vision_materialize import (
    CIFAR10C_CORRUPTIONS,
    materialize_cifar10c_bundle,
    materialize_imagenet_sketch_bundle,
    materialize_imagenetc_bundle,
    prepare_imagenet_val_from_tar,
    write_imagenet_class_index_from_sources,
)
from coverstress.harness.aggregate import aggregate_results
from coverstress.harness.pilot_compute import (
    parse_tier_config_entries,
    run_measured_pilot_compute,
)
from coverstress.harness.run_group import run_group
from coverstress.harness.run_synthetic_plan import run_synthetic_plan
from coverstress.harness.run_tabular_plan import run_tabular_plan
from coverstress.harness.run_temporal_plan import run_temporal_plan
from coverstress.harness.run_vision_plan import run_vision_plan
from coverstress.methods import list_methods

CORE_DEPS = list(DEFAULT_CORE_DEPS)
PLANNED_DEPS = list(DEFAULT_PLANNED_DEPS)


def _parse_artifact_overrides(entries: list[str] | None) -> dict[str, Path]:
    artifacts: dict[str, Path] = {}
    for entry in entries or []:
        if "=" not in entry:
            raise ValueError(f"artifact override must be key=path, got: {entry}")
        key, value = entry.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"artifact override key is empty: {entry}")
        artifacts[key] = Path(value)
    return artifacts


def _dep_status(name: str) -> str:
    try:
        importlib.import_module(name)
    except ImportError as exc:
        return f"broken ({exc.__class__.__name__}: {exc})"
    except Exception as exc:  # pragma: no cover - defensive diagnostic path
        return f"broken ({exc.__class__.__name__}: {exc})"
    return "ok"


def doctor() -> int:
    print("CoverStress doctor")
    print("Core dependencies:")
    core_missing = []
    for name in CORE_DEPS:
        status = _dep_status(name)
        print(f"  {name:12s} {status}")
        if not status.startswith("ok"):
            core_missing.append(name)
    print("Planned/full-stack dependencies:")
    for name in PLANNED_DEPS:
        print(f"  {name:12s} {_dep_status(name)}")
    print("Registered base models:")
    for name in list_base_models():
        print(f"  {name}")
    print("Registered methods:")
    for name in list_methods():
        print(f"  {name}")
    if core_missing:
        print("Core dependency check failed: " + ", ".join(core_missing))
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="coverstress", description="CoverStress Core MVP CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check dependency and registry status.")

    environment_parser = sub.add_parser(
        "environment-audit", help="Audit runtime Python, dependency imports, and declarations."
    )
    environment_parser.add_argument("--output", required=True, type=Path, help="Output CSV path.")
    environment_parser.add_argument(
        "--expected-python",
        default="3.12",
        help="Expected Python major.minor version from the implementation guide.",
    )
    environment_parser.add_argument(
        "--pyproject",
        default=Path("pyproject.toml"),
        type=Path,
        help="pyproject.toml path to audit.",
    )
    environment_parser.add_argument(
        "--lock",
        default=Path("environment.lock.yml"),
        type=Path,
        help="Conda environment lock YAML path to audit.",
    )
    environment_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero if any environment-audit check fails.",
    )
    remediation_parser = sub.add_parser(
        "environment-remediation",
        help="Write a non-mutating Python-version remediation report.",
    )
    remediation_parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output markdown path.",
    )
    remediation_parser.add_argument(
        "--env-name",
        default="des_knn",
        help="Conda environment name to evaluate.",
    )
    remediation_parser.add_argument(
        "--expected-python",
        default="3.12",
        help="Expected Python major.minor version from the implementation guide.",
    )
    remediation_parser.add_argument(
        "--dry-run-json",
        type=Path,
        default=None,
        help="Existing conda dry-run JSON file to parse.",
    )
    remediation_parser.add_argument(
        "--run-conda-dry-run",
        action="store_true",
        help="Run `conda install --dry-run --json` and include the solver evidence.",
    )
    remediation_parser.add_argument(
        "--history-text",
        type=Path,
        default=None,
        help="Existing `conda env export --from-history` text file to parse.",
    )
    remediation_parser.add_argument(
        "--run-conda-history",
        action="store_true",
        help="Run `conda env export --from-history` and include the history pin.",
    )
    remediation_parser.add_argument(
        "--current-python",
        default=None,
        help="Override active Python version in the report, mainly for tests.",
    )
    remediation_parser.add_argument(
        "--conda-executable",
        default="conda",
        help="Conda executable to use for read-only remediation checks.",
    )
    remediation_parser.add_argument(
        "--timeout-s",
        type=int,
        default=600,
        help="Timeout for the conda dry-run command.",
    )
    remediation_parser.add_argument(
        "--backup-dir",
        type=Path,
        default=None,
        help="Directory for read-only pre-mutation conda/pip backup exports.",
    )

    run_parser = sub.add_parser("run-group", help="Run an experiment group manifest.")
    run_parser.add_argument("--config", required=True, type=Path, help="Path to experiment YAML.")
    run_parser.add_argument(
        "--output", required=True, type=Path, help="Output directory for JSON records."
    )

    aggregate_parser = sub.add_parser("aggregate", help="Aggregate JSON records into a CSV.")
    aggregate_parser.add_argument(
        "--results", required=True, type=Path, help="Directory of JSON records."
    )
    aggregate_parser.add_argument("--output", required=True, type=Path, help="Output CSV path.")

    positive_parser = sub.add_parser(
        "positive-controls", help="Build positive-control pass/fail artifact CSV."
    )
    positive_parser.add_argument(
        "--results",
        action="append",
        required=True,
        type=Path,
        help="Directory of JSON records. May be supplied multiple times.",
    )
    positive_parser.add_argument("--output", required=True, type=Path, help="Output CSV path.")
    positive_parser.add_argument(
        "--require-temporal-controls",
        action="store_true",
        help="Emit failing temporal positive-control rows when temporal records are absent.",
    )
    positive_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero if any positive-control check fails.",
    )

    pilot_parser = sub.add_parser("pilot-compute", help="Build pilot compute/provenance CSV.")
    pilot_parser.add_argument(
        "--results", required=True, type=Path, help="Directory of JSON records."
    )
    pilot_parser.add_argument("--output", required=True, type=Path, help="Output CSV path.")
    pilot_parser.add_argument(
        "--required-tier",
        action="append",
        choices=PILOT_COMPUTE_REQUIRED_TIERS,
        help="Required tier for this report. Repeat to override the full guide tier set.",
    )

    pilot_run_parser = sub.add_parser(
        "pilot-compute-run",
        help="Run representative configs and build measured pilot compute/provenance CSV.",
    )
    pilot_run_parser.add_argument(
        "--config",
        action="append",
        required=True,
        help="Representative config as tier=path. Repeat for synthetic/tabular/vision/temporal.",
    )
    pilot_run_parser.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help="Fresh output directory for measured pilot JSON records.",
    )
    pilot_run_parser.add_argument(
        "--report-output",
        required=True,
        type=Path,
        help="Output CSV path for the pilot-compute report.",
    )
    pilot_run_parser.add_argument(
        "--required-tier",
        action="append",
        choices=PILOT_COMPUTE_REQUIRED_TIERS,
        help="Required tier for this measured run. Repeat to override the full guide tier set.",
    )
    pilot_run_parser.add_argument(
        "--allow-existing",
        action="store_true",
        help="Allow writing into an output root that already contains JSON records.",
    )

    temporal_fairness_parser = sub.add_parser(
        "temporal-fairness", help="Build or assert the RQ4 temporal fairness guard report."
    )
    temporal_fairness_parser.add_argument(
        "--results", required=True, type=Path, help="Directory of temporal JSON records."
    )
    temporal_fairness_parser.add_argument(
        "--output", required=True, type=Path, help="Output CSV path."
    )
    temporal_fairness_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero if the temporal fairness guard fails.",
    )

    base_reuse_parser = sub.add_parser(
        "base-model-reuse", help="Build or assert the base-model reuse guard report."
    )
    base_reuse_parser.add_argument(
        "--results",
        action="append",
        required=True,
        type=Path,
        help="Directory of JSON records. Repeat to combine multiple result directories.",
    )
    base_reuse_parser.add_argument("--output", required=True, type=Path, help="Output CSV path.")
    base_reuse_parser.add_argument(
        "--min-methods",
        type=int,
        default=2,
        help="Minimum method count required to prove cross-method reuse.",
    )
    base_reuse_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero if the base-model reuse guard fails.",
    )

    parity_parser = sub.add_parser(
        "adapter-parity", help="Build adapter parity/sanity-check artifact CSV."
    )
    parity_parser.add_argument("--output", required=True, type=Path, help="Output CSV path.")
    parity_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero if any adapter parity check fails.",
    )

    method_source_parser = sub.add_parser(
        "method-source-audit",
        help="Audit source-paper/released-code evidence for shift-aware adapters.",
    )
    method_source_parser.add_argument("--output", required=True, type=Path, help="Output CSV path.")
    method_source_parser.add_argument(
        "--adapter-parity",
        default=Path("tables/p10_adapter_parity_smoke.csv"),
        type=Path,
        help="Adapter-parity CSV used as source-formula/provenance evidence.",
    )
    method_source_parser.add_argument(
        "--numeric-evidence",
        default=Path("tables/p10_method_numerical_reproduction_current.csv"),
        type=Path,
        help="Method numerical reproduction CSV used as source/paper sanity evidence.",
    )
    method_source_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero if any required method-source evidence row fails.",
    )

    method_headline_parser = sub.add_parser(
        "method-headline-audit",
        help="Audit source-paper headline reproduction boundaries for method adapters.",
    )
    method_headline_parser.add_argument(
        "--output", required=True, type=Path, help="Output CSV path."
    )
    method_headline_parser.add_argument(
        "--method-source-audit",
        default=Path("tables/p10_method_source_audit_current.csv"),
        type=Path,
        help="Method-source audit CSV used as supporting adapter sanity evidence.",
    )
    method_headline_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero if any method-headline boundary row fails.",
    )

    checklist_parser = sub.add_parser(
        "implementation-checklist",
        help="Audit implementation-plan section 12 deliverables.",
    )
    checklist_parser.add_argument("--output", required=True, type=Path, help="Output CSV path.")
    checklist_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero if any implementation checklist row fails.",
    )

    result_provenance_parser = sub.add_parser(
        "result-provenance",
        help="Audit result JSON records for guide-level provenance fields.",
    )
    result_provenance_parser.add_argument(
        "--results",
        action="append",
        type=Path,
        default=None,
        help="Result root or directory containing result roots. Repeat for multiple roots.",
    )
    result_provenance_parser.add_argument(
        "--output",
        default=DEFAULT_RESULT_PROVENANCE_PATH,
        type=Path,
        help="Output CSV path.",
    )
    result_provenance_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero if any result-provenance row fails.",
    )
    result_provenance_parser.add_argument(
        "--repair-missing-derived-fields",
        action="store_true",
        help="Fill only missing fields that can be derived from existing result metadata.",
    )
    result_provenance_parser.add_argument(
        "--repair-output",
        type=Path,
        default=None,
        help="Optional CSV path for the derived-field repair summary.",
    )
    result_provenance_parser.add_argument(
        "--dry-run-repair",
        action="store_true",
        help="Report derived-field repair actions without editing JSON records.",
    )

    method_numeric_parser = sub.add_parser(
        "method-numerical-reproduction",
        help="Build deterministic numerical sanity evidence for source-backed adapters.",
    )
    method_numeric_parser.add_argument(
        "--output", required=True, type=Path, help="Output CSV path."
    )
    method_numeric_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero if any numerical reproduction row fails.",
    )

    manifest_parser = sub.add_parser(
        "manifest-audit", help="Audit RQ/table manifest declarations against the guide."
    )
    manifest_parser.add_argument(
        "--config-dir",
        default=Path("configs/experiments"),
        type=Path,
        help="Directory containing RQ/table experiment YAML manifests.",
    )
    manifest_parser.add_argument(
        "--base-config",
        default=Path("configs/base.yaml"),
        type=Path,
        help="Base YAML containing shared thresholds.",
    )
    manifest_parser.add_argument(
        "--shift-config-dir",
        default=Path("configs/shifts"),
        type=Path,
        help="Directory containing synthetic shift YAML configs.",
    )
    manifest_parser.add_argument("--output", required=True, type=Path, help="Output CSV path.")
    manifest_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero if any manifest declaration check fails.",
    )

    split_audit_parser = sub.add_parser(
        "split-audit", help="Audit split manifests for role disjointness and fingerprint drift."
    )
    split_audit_parser.add_argument(
        "--splits",
        action="append",
        default=None,
        type=Path,
        help=(
            "Split .npz path or directory. Repeat to combine inputs. Defaults to "
            "configs/splits and coverstress/datasets/splits."
        ),
    )
    split_audit_parser.add_argument("--output", required=True, type=Path, help="Output CSV path.")
    split_audit_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero if any split manifest audit row fails.",
    )

    vision_cache_audit_parser = sub.add_parser(
        "vision-cache-audit",
        help="Audit planned vision rows for complete non-fixture cache readiness.",
    )
    vision_cache_audit_parser.add_argument(
        "--plan", required=True, type=Path, help="Cell-plan CSV path."
    )
    vision_cache_audit_parser.add_argument(
        "--output", required=True, type=Path, help="Output CSV path."
    )
    vision_cache_audit_parser.add_argument(
        "--experiment",
        action="append",
        dest="experiments",
        help="Experiment ID to include. Repeat for multiple RQs.",
    )
    vision_cache_audit_parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        help="Dataset ID to include. Repeat for multiple datasets.",
    )
    vision_cache_audit_parser.add_argument(
        "--domain-detail",
        action="append",
        dest="domain_details",
        help="Domain/detail value to include. Repeat for multiple domains.",
    )
    vision_cache_audit_parser.add_argument(
        "--method",
        action="append",
        dest="methods",
        help="Method to include. Repeat for multiple methods.",
    )
    vision_cache_audit_parser.add_argument(
        "--intensity",
        action="append",
        type=float,
        dest="intensities",
        help="Native intensity to include. Repeat for multiple values.",
    )
    vision_cache_audit_parser.add_argument(
        "--base-model",
        action="append",
        dest="base_models",
        help="Base-model ID to include. Repeat for multiple base models.",
    )
    vision_cache_audit_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero if any planned vision cache row is not ready.",
    )

    cell_plan_parser = sub.add_parser(
        "cell-plan", help="Build the guide-level pre-execution cell plan."
    )
    cell_plan_parser.add_argument(
        "--config-dir",
        default=Path("configs/experiments"),
        type=Path,
        help="Directory containing RQ experiment YAML manifests.",
    )
    cell_plan_parser.add_argument(
        "--dataset-config-dir",
        default=Path("configs/datasets"),
        type=Path,
        help="Directory containing dataset YAML configs.",
    )
    cell_plan_parser.add_argument(
        "--shift-config-dir",
        default=Path("configs/shifts"),
        type=Path,
        help="Directory containing synthetic shift YAML configs.",
    )
    cell_plan_parser.add_argument(
        "--base-config",
        default=Path("configs/base.yaml"),
        type=Path,
        help="Base YAML containing seeds and calibration grids.",
    )
    cell_plan_parser.add_argument(
        "--experiment",
        action="append",
        dest="experiments",
        help="Experiment ID to include. Repeat for multiple RQs. Defaults to RQ1-RQ5.",
    )
    cell_plan_parser.add_argument(
        "--expand-seeds",
        action="store_true",
        help="Write one row per seed-level cell instead of one row per seed stratum.",
    )
    cell_plan_parser.add_argument("--output", required=True, type=Path, help="Output CSV path.")
    cell_plan_parser.add_argument(
        "--summary-output",
        type=Path,
        default=None,
        help="Optional summary CSV grouped by experiment/artifact.",
    )

    coverage_parser = sub.add_parser(
        "execution-coverage", help="Compare a cell plan against result JSON records."
    )
    coverage_parser.add_argument("--plan", required=True, type=Path, help="Cell-plan CSV path.")
    coverage_parser.add_argument(
        "--results",
        action="append",
        required=True,
        type=Path,
        help="Directory of JSON result records. Repeat to combine directories.",
    )
    coverage_parser.add_argument("--output", required=True, type=Path, help="Output CSV path.")
    coverage_parser.add_argument(
        "--summary-output",
        type=Path,
        default=None,
        help="Optional summary CSV grouped by experiment/artifact.",
    )

    synthetic_plan_parser = sub.add_parser(
        "run-synthetic-plan",
        help="Execute supported synthetic classification cells from a cell-plan CSV.",
    )
    synthetic_plan_parser.add_argument("--plan", required=True, type=Path, help="Cell-plan CSV.")
    synthetic_plan_parser.add_argument(
        "--output", required=True, type=Path, help="Output directory for JSON records."
    )
    synthetic_plan_parser.add_argument(
        "--report-output", type=Path, default=None, help="Optional run report CSV path."
    )
    synthetic_plan_parser.add_argument(
        "--experiment",
        action="append",
        dest="experiments",
        help="Experiment ID to include. Repeat for multiple RQs.",
    )
    synthetic_plan_parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        help="Dataset ID to include. Repeat for multiple datasets.",
    )
    synthetic_plan_parser.add_argument(
        "--method",
        action="append",
        dest="methods",
        help="Method to include. Repeat for multiple methods.",
    )
    synthetic_plan_parser.add_argument(
        "--intensity",
        action="append",
        type=float,
        dest="intensities",
        help="Native intensity to include. Repeat for multiple values.",
    )
    synthetic_plan_parser.add_argument(
        "--seed-limit",
        type=int,
        default=None,
        help="Maximum seeds to execute per seed-compressed plan row.",
    )
    synthetic_plan_parser.add_argument(
        "--seed-start",
        type=int,
        default=None,
        help="Inclusive minimum seed value to execute from each plan row.",
    )
    synthetic_plan_parser.add_argument(
        "--seed-stop",
        type=int,
        default=None,
        help="Inclusive maximum seed value to execute from each plan row.",
    )
    synthetic_plan_parser.add_argument(
        "--max-cells",
        type=int,
        default=None,
        help="Maximum unique scientific cells to execute.",
    )

    tabular_plan_parser = sub.add_parser(
        "run-tabular-plan",
        help="Execute supported tabular classification cells from a cell-plan CSV.",
    )
    tabular_plan_parser.add_argument("--plan", required=True, type=Path, help="Cell-plan CSV.")
    tabular_plan_parser.add_argument(
        "--output", required=True, type=Path, help="Output directory for JSON records."
    )
    tabular_plan_parser.add_argument(
        "--report-output", type=Path, default=None, help="Optional run report CSV path."
    )
    tabular_plan_parser.add_argument(
        "--experiment",
        action="append",
        dest="experiments",
        help="Experiment ID to include. Repeat for multiple RQs.",
    )
    tabular_plan_parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        help="Dataset ID to include. Repeat for multiple datasets.",
    )
    tabular_plan_parser.add_argument(
        "--method",
        action="append",
        dest="methods",
        help="Method to include. Repeat for multiple methods.",
    )
    tabular_plan_parser.add_argument(
        "--intensity",
        action="append",
        type=float,
        dest="intensities",
        help="Native intensity to include. Repeat for multiple values.",
    )
    tabular_plan_parser.add_argument(
        "--base-model",
        action="append",
        dest="base_models",
        help="Base-model ID to include. Repeat for multiple base models.",
    )
    tabular_plan_parser.add_argument(
        "--seed-limit",
        type=int,
        default=None,
        help="Maximum seeds to execute per seed-compressed plan row.",
    )
    tabular_plan_parser.add_argument(
        "--seed-start",
        type=int,
        default=None,
        help="Inclusive minimum seed value to execute from each plan row.",
    )
    tabular_plan_parser.add_argument(
        "--seed-stop",
        type=int,
        default=None,
        help="Inclusive maximum seed value to execute from each plan row.",
    )
    tabular_plan_parser.add_argument(
        "--max-cells",
        type=int,
        default=None,
        help="Maximum unique scientific cells to execute.",
    )

    temporal_plan_parser = sub.add_parser(
        "run-temporal-plan",
        help="Execute supported temporal forecast bundles from a cell-plan CSV.",
    )
    temporal_plan_parser.add_argument("--plan", required=True, type=Path, help="Cell-plan CSV.")
    temporal_plan_parser.add_argument(
        "--output", required=True, type=Path, help="Output directory for JSON records."
    )
    temporal_plan_parser.add_argument(
        "--report-output", type=Path, default=None, help="Optional run report CSV path."
    )
    temporal_plan_parser.add_argument(
        "--experiment",
        action="append",
        dest="experiments",
        help="Experiment ID to include. Repeat for multiple RQs.",
    )
    temporal_plan_parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        help="Dataset ID to include. Repeat for multiple datasets.",
    )
    temporal_plan_parser.add_argument(
        "--method",
        action="append",
        dest="methods",
        help="Method to include. Repeat for multiple methods.",
    )
    temporal_plan_parser.add_argument(
        "--intensity",
        action="append",
        type=float,
        dest="intensities",
        help="Native intensity to include. Repeat for multiple values.",
    )
    temporal_plan_parser.add_argument(
        "--base-model",
        action="append",
        dest="base_models",
        help="Base-model ID to include. Repeat for multiple base models.",
    )
    temporal_plan_parser.add_argument(
        "--seed-limit",
        type=int,
        default=None,
        help="Maximum seeds to execute per seed-compressed plan row.",
    )
    temporal_plan_parser.add_argument(
        "--seed-start",
        type=int,
        default=None,
        help="Inclusive minimum seed value to execute from each plan row.",
    )
    temporal_plan_parser.add_argument(
        "--seed-stop",
        type=int,
        default=None,
        help="Inclusive maximum seed value to execute from each plan row.",
    )
    temporal_plan_parser.add_argument(
        "--max-cells",
        type=int,
        default=None,
        help="Maximum method/dataset/intensity/base-model/seed bundles to execute.",
    )

    vision_plan_parser = sub.add_parser(
        "run-vision-plan",
        help="Execute supported cached-vision classification cells from a cell-plan CSV.",
    )
    vision_plan_parser.add_argument("--plan", required=True, type=Path, help="Cell-plan CSV.")
    vision_plan_parser.add_argument(
        "--output", required=True, type=Path, help="Output directory for JSON records."
    )
    vision_plan_parser.add_argument(
        "--report-output", type=Path, default=None, help="Optional run report CSV path."
    )
    vision_plan_parser.add_argument(
        "--experiment",
        action="append",
        dest="experiments",
        help="Experiment ID to include. Repeat for multiple RQs.",
    )
    vision_plan_parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        help="Dataset ID to include. Repeat for multiple datasets.",
    )
    vision_plan_parser.add_argument(
        "--domain-detail",
        action="append",
        dest="domain_details",
        help="Domain/detail value to include. Repeat for multiple domains.",
    )
    vision_plan_parser.add_argument(
        "--method",
        action="append",
        dest="methods",
        help="Method to include. Repeat for multiple methods.",
    )
    vision_plan_parser.add_argument(
        "--intensity",
        action="append",
        type=float,
        dest="intensities",
        help="Native intensity to include. Repeat for multiple values.",
    )
    vision_plan_parser.add_argument(
        "--base-model",
        action="append",
        dest="base_models",
        help="Base-model ID to include. Repeat for multiple base models.",
    )
    vision_plan_parser.add_argument(
        "--seed-limit",
        type=int,
        default=None,
        help="Maximum seeds to execute per seed-compressed plan row.",
    )
    vision_plan_parser.add_argument(
        "--seed-start",
        type=int,
        default=None,
        help="Inclusive minimum seed value to execute from each plan row.",
    )
    vision_plan_parser.add_argument(
        "--seed-stop",
        type=int,
        default=None,
        help="Inclusive maximum seed value to execute from each plan row.",
    )
    vision_plan_parser.add_argument(
        "--max-cells",
        type=int,
        default=None,
        help="Maximum unique scientific cells to execute.",
    )

    related_parser = sub.add_parser("related-work", help="Build related-work positioning note.")
    related_parser.add_argument("--output", required=True, type=Path, help="Output markdown path.")
    related_parser.add_argument(
        "--sweep-date",
        default=None,
        help="ISO date recorded as the related-work sweep date.",
    )
    related_parser.add_argument(
        "--post-june-2026-sweep-complete",
        action="store_true",
        help="Mark the future post-June-2026 sweep as complete.",
    )

    repro_parser = sub.add_parser(
        "reproducibility-statement",
        help="Build the released-harness reproducibility statement.",
    )
    repro_parser.add_argument(
        "--output",
        default=Path("reproducibility_statement.md"),
        type=Path,
        help="Output markdown path.",
    )
    repro_parser.add_argument(
        "--statement-date",
        default=None,
        help="Optional YYYY-MM-DD statement date.",
    )
    repro_parser.add_argument(
        "--expected-python",
        default="3.12",
        help="Expected Python major.minor version from the implementation guide.",
    )
    repro_parser.add_argument(
        "--active-environment",
        default="des_knn",
        help="Environment name used for local verification.",
    )
    repro_parser.add_argument(
        "--command-prefix",
        default="conda run -n des_knn",
        help="Command prefix shown in regeneration commands.",
    )

    rebuild_parser = sub.add_parser("clean-rebuild", help="Build clean-rebuild report.")
    rebuild_parser.add_argument("--output", required=True, type=Path, help="Output markdown path.")
    rebuild_parser.add_argument(
        "--status",
        default="local-pass",
        choices=["blocked", "local-pass", "pass"],
        help="Reported rebuild status.",
    )
    rebuild_parser.add_argument(
        "--clean-machine-verified",
        action="store_true",
        help="Only use after a real clean-machine rebuild has passed.",
    )
    rebuild_parser.add_argument(
        "--run-local-checks",
        action="store_true",
        help="Run local rebuild commands and include exit-code evidence in the report.",
    )
    rebuild_parser.add_argument(
        "--command",
        action="append",
        dest="rebuild_commands",
        default=None,
        help="Command to record or run. Repeat for multiple commands.",
    )
    rebuild_parser.add_argument(
        "--note",
        action="append",
        default=None,
        help="Additional note to include in the report. Repeat for multiple notes.",
    )
    rebuild_parser.add_argument(
        "--timeout-s",
        type=int,
        default=1800,
        help="Per-command timeout when --run-local-checks is used.",
    )

    availability_parser = sub.add_parser(
        "clean-machine-availability",
        help="Write local clean-machine execution-surface diagnostics.",
    )
    availability_parser.add_argument(
        "--output",
        default=Path("clean_machine_availability.md"),
        type=Path,
        help="Output markdown path.",
    )
    availability_parser.add_argument(
        "--run-checks",
        action="store_true",
        help="Run non-mutating Docker/Podman/sudo probes and include exit-code evidence.",
    )
    availability_parser.add_argument(
        "--command",
        action="append",
        dest="availability_commands",
        default=None,
        help="Availability probe command to record or run. Repeat for multiple commands.",
    )
    availability_parser.add_argument(
        "--timeout-s",
        type=int,
        default=10,
        help="Per-probe timeout when --run-checks is used.",
    )
    availability_parser.add_argument(
        "--note",
        action="append",
        default=None,
        help="Additional note to include in the report. Repeat for multiple notes.",
    )

    handoff_parser = sub.add_parser(
        "clean-machine-handoff",
        help="Write the external clean-machine rebuild handoff contract.",
    )
    handoff_parser.add_argument(
        "--output",
        default=Path("clean_machine_handoff.md"),
        type=Path,
        help="Output markdown path.",
    )
    handoff_parser.add_argument(
        "--handoff-date",
        default=None,
        help="Optional YYYY-MM-DD handoff date.",
    )
    handoff_parser.add_argument(
        "--env-name",
        default="des_knn",
        help="Conda environment name expected on the clean host.",
    )
    handoff_parser.add_argument(
        "--expected-python",
        default="3.12",
        help="Expected Python major.minor runtime.",
    )
    handoff_parser.add_argument(
        "--timeout-s",
        type=int,
        default=1800,
        help="Per-command timeout to show in the clean-machine rebuild command.",
    )

    source_manifest_parser = sub.add_parser(
        "clean-machine-source-manifest",
        help="Write clone-readiness evidence for the clean-machine handoff.",
    )
    source_manifest_parser.add_argument(
        "--output",
        default=Path("tables/p10_clean_machine_source_manifest.csv"),
        type=Path,
        help="Output CSV path.",
    )
    source_manifest_parser.add_argument(
        "--summary-output",
        default=Path("clean_machine_source_manifest.md"),
        type=Path,
        help="Output Markdown summary path.",
    )
    source_manifest_parser.add_argument(
        "--root",
        default=Path("."),
        type=Path,
        help="Repository root to audit.",
    )
    source_manifest_parser.add_argument(
        "--required-path",
        action="append",
        dest="source_required_paths",
        default=None,
        help="Required path to audit. Repeat to override the default path set.",
    )
    source_manifest_parser.add_argument(
        "--max-files-per-path",
        type=int,
        default=10_000,
        help="Maximum files counted per required path before capping the count.",
    )
    source_manifest_parser.add_argument(
        "--release-bundle-manifest",
        default=Path("tables/p10_release_bundle_manifest.csv"),
        type=Path,
        help="Optional release-bundle manifest used for archive-aware handoff readiness.",
    )
    source_manifest_parser.add_argument(
        "--assert-clone-ready",
        action="store_true",
        help="Exit nonzero unless every required path is present and git-tracked.",
    )
    source_manifest_parser.add_argument(
        "--assert-handoff-ready",
        action="store_true",
        help=(
            "Exit nonzero unless source/report paths are git-tracked and release "
            "artifacts are git-tracked or covered by a passing release bundle manifest."
        ),
    )

    evidence_parser = sub.add_parser(
        "clean-machine-evidence",
        help="Validate artifacts returned from an external clean-machine handoff.",
    )
    evidence_parser.add_argument(
        "--root",
        default=Path("."),
        type=Path,
        help="Root containing returned clean-machine artifacts.",
    )
    evidence_parser.add_argument(
        "--output",
        default=Path("clean_machine_evidence.md"),
        type=Path,
        help="Output Markdown report path.",
    )
    evidence_parser.add_argument(
        "--csv-output",
        default=Path("tables/p10_clean_machine_evidence_current.csv"),
        type=Path,
        help="Output CSV report path.",
    )
    evidence_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero unless every clean-machine evidence check passes.",
    )

    release_bundle_parser = sub.add_parser(
        "release-bundle",
        help="Write release bundle packageability evidence and optionally create a tar.gz.",
    )
    release_bundle_parser.add_argument(
        "--manifest-output",
        default=Path("tables/p10_release_bundle_manifest.csv"),
        type=Path,
        help="Output CSV manifest path.",
    )
    release_bundle_parser.add_argument(
        "--summary-output",
        default=Path("release_bundle.md"),
        type=Path,
        help="Output Markdown summary path.",
    )
    release_bundle_parser.add_argument(
        "--archive-output",
        default=Path("build/release/coverstress_release_bundle.tar.gz"),
        type=Path,
        help="Optional tar.gz output path used with --create-archive.",
    )
    release_bundle_parser.add_argument(
        "--root",
        default=Path("."),
        type=Path,
        help="Repository root to inventory.",
    )
    release_bundle_parser.add_argument(
        "--include-path",
        action="append",
        dest="release_bundle_paths",
        default=None,
        help="Path to include. Repeat to override the default release bundle path set.",
    )
    release_bundle_parser.add_argument(
        "--max-files-per-path",
        type=int,
        default=500_000,
        help="Maximum files inventoried per included path before failing the row.",
    )
    release_bundle_parser.add_argument(
        "--create-archive",
        action="store_true",
        help="Create the tar.gz archive after writing a passing manifest.",
    )
    release_bundle_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero unless every included path is packageable.",
    )

    package_build_parser = sub.add_parser(
        "package-build",
        help="Build local wheel-distribution evidence.",
    )
    package_build_parser.add_argument(
        "--output",
        default=Path("package_build_report.md"),
        type=Path,
        help="Output markdown path.",
    )
    package_build_parser.add_argument(
        "--build-dir",
        default=Path("build/package_audit"),
        type=Path,
        help="Directory where wheel artifacts are built.",
    )
    package_build_parser.add_argument(
        "--run-checks",
        action="store_true",
        help="Run the package-build command and include exit-code evidence.",
    )
    package_build_parser.add_argument(
        "--command",
        action="append",
        dest="package_build_commands",
        default=None,
        help="Command to record or run. Repeat for multiple commands.",
    )
    package_build_parser.add_argument(
        "--note",
        action="append",
        default=None,
        help="Additional note to include in the report. Repeat for multiple notes.",
    )
    package_build_parser.add_argument(
        "--timeout-s",
        type=int,
        default=1800,
        help="Per-command timeout when --run-checks is used.",
    )

    clean_env_parser = sub.add_parser(
        "clean-env-rebuild",
        help="Build clean-conda-environment preflight evidence.",
    )
    clean_env_parser.add_argument(
        "--output",
        default=Path("clean_environment_rebuild.md"),
        type=Path,
        help="Output markdown path.",
    )
    clean_env_parser.add_argument(
        "--env-name",
        default="coverstress_py312",
        help="Conda environment name to verify.",
    )
    clean_env_parser.add_argument(
        "--environment-file",
        default=Path("environment.lock.yml"),
        type=Path,
        help="Conda environment file used when --create-env is set.",
    )
    clean_env_parser.add_argument(
        "--create-env",
        action="store_true",
        help="Include `conda env create` as the first preflight command.",
    )
    clean_env_parser.add_argument(
        "--run-checks",
        action="store_true",
        help="Run the preflight commands and include exit-code evidence.",
    )
    clean_env_parser.add_argument(
        "--command",
        action="append",
        dest="clean_env_commands",
        default=None,
        help="Command to record or run. Repeat for multiple commands.",
    )
    clean_env_parser.add_argument(
        "--note",
        action="append",
        default=None,
        help="Additional note to include in the report. Repeat for multiple notes.",
    )
    clean_env_parser.add_argument(
        "--timeout-s",
        type=int,
        default=1800,
        help="Per-command timeout when --run-checks is used.",
    )

    claim_gate_parser = sub.add_parser(
        "claim-gate", help="Evaluate the full-submission artifact claim gate."
    )
    claim_gate_parser.add_argument("--output", required=True, type=Path, help="Output CSV path.")
    claim_gate_parser.add_argument(
        "--artifact",
        action="append",
        default=None,
        help="Override artifact path as key=path. Repeat for multiple artifacts.",
    )
    claim_gate_parser.add_argument(
        "--min-rows",
        type=int,
        default=1,
        help="Minimum rows required for CSV artifacts.",
    )
    claim_gate_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero if any required artifact gate fails.",
    )

    current_artifacts_parser = sub.add_parser(
        "current-artifacts",
        help="Build current full-ledger table and figure-data CSV artifacts.",
    )
    current_artifacts_parser.add_argument(
        "--results",
        default="results",
        type=Path,
        help="Result root containing result subdirectories or JSON records.",
    )
    current_artifacts_parser.add_argument(
        "--manifest-output",
        default=Path("tables/p10_current_artifacts_manifest.csv"),
        type=Path,
        help="Output CSV manifest with row counts for generated artifacts.",
    )

    manuscript_claim_audit_parser = sub.add_parser(
        "manuscript-claim-audit",
        help="Audit manuscript prose for unsupported empirical coverage claims.",
    )
    manuscript_claim_audit_parser.add_argument(
        "--draft",
        default=Path("coverstress_paper_draft.md"),
        type=Path,
        help="Manuscript draft markdown path.",
    )
    manuscript_claim_audit_parser.add_argument(
        "--claim-gate",
        default=Path("tables/p10_claim_gate_current.csv"),
        type=Path,
        help="Claim-gate CSV used to decide whether blocked-draft boundaries are required.",
    )
    manuscript_claim_audit_parser.add_argument(
        "--output",
        default=Path("tables/p10_manuscript_claim_audit_current.csv"),
        type=Path,
        help="Output CSV path.",
    )
    manuscript_claim_audit_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero if unsupported manuscript prose is detected.",
    )

    manuscript_summary_parser = sub.add_parser(
        "manuscript-summary",
        help="Build a conservative Markdown summary from current manuscript artifacts.",
    )
    manuscript_summary_parser.add_argument(
        "--output",
        default=Path("manuscript_summary.md"),
        type=Path,
        help="Output Markdown path.",
    )
    manuscript_summary_parser.add_argument(
        "--claim-gate",
        default=Path("tables/p10_claim_gate_current.csv"),
        type=Path,
        help="Claim-gate CSV path to summarize.",
    )
    manuscript_summary_parser.add_argument(
        "--table1",
        default=Path("tables/p10_table1_current.csv"),
        type=Path,
        help="Table 1 CSV path.",
    )
    manuscript_summary_parser.add_argument(
        "--table2",
        default=Path("tables/p10_table2_current.csv"),
        type=Path,
        help="Table 2 CSV path.",
    )
    manuscript_summary_parser.add_argument(
        "--table3",
        default=Path("tables/p10_table3_current.csv"),
        type=Path,
        help="Table 3 CSV path.",
    )
    manuscript_summary_parser.add_argument(
        "--table-s1",
        default=Path("tables/p10_table_s1_current.csv"),
        type=Path,
        help="Table S1 CSV path.",
    )
    manuscript_summary_parser.add_argument(
        "--table-a1",
        default=Path("tables/p10_table_a1_current.csv"),
        type=Path,
        help="Table A1 CSV path.",
    )
    manuscript_summary_parser.add_argument(
        "--figure2",
        default=Path("figures/p10_figure2_current.csv"),
        type=Path,
        help="Figure 2 data CSV path.",
    )
    manuscript_summary_parser.add_argument(
        "--figure4",
        default=Path("figures/p10_figure4_current.csv"),
        type=Path,
        help="Figure 4 data CSV path.",
    )
    manuscript_summary_parser.add_argument(
        "--figure5",
        default=Path("figures/p10_figure5_current.csv"),
        type=Path,
        help="Figure 5 data CSV path.",
    )
    manuscript_summary_parser.add_argument(
        "--manifest",
        default=Path("tables/p10_current_artifacts_manifest.csv"),
        type=Path,
        help="Current-artifact manifest CSV path. Use only if it matches the table/figure paths.",
    )
    manuscript_summary_parser.add_argument(
        "--no-manifest",
        action="store_true",
        help="Ignore the manifest and count rows directly from table/figure CSVs.",
    )

    claim_ledger_parser = sub.add_parser(
        "claim-ledger",
        help="Build a manuscript claim ledger from current table and figure artifacts.",
    )
    claim_ledger_parser.add_argument(
        "--output",
        default=Path("tables/p10_claim_ledger_current.csv"),
        type=Path,
        help="Output CSV path.",
    )
    claim_ledger_parser.add_argument(
        "--table1",
        default=Path("tables/p10_table1_current.csv"),
        type=Path,
        help="Table 1 CSV path.",
    )
    claim_ledger_parser.add_argument(
        "--table2",
        default=Path("tables/p10_table2_current.csv"),
        type=Path,
        help="Table 2 CSV path.",
    )
    claim_ledger_parser.add_argument(
        "--table3",
        default=Path("tables/p10_table3_current.csv"),
        type=Path,
        help="Table 3 CSV path.",
    )
    claim_ledger_parser.add_argument(
        "--figure2",
        default=Path("figures/p10_figure2_current.csv"),
        type=Path,
        help="Figure 2 data CSV path.",
    )
    claim_ledger_parser.add_argument(
        "--figure4",
        default=Path("figures/p10_figure4_current.csv"),
        type=Path,
        help="Figure 4 data CSV path.",
    )
    claim_ledger_parser.add_argument(
        "--figure5",
        default=Path("figures/p10_figure5_current.csv"),
        type=Path,
        help="Figure 5 data CSV path.",
    )
    claim_ledger_parser.add_argument(
        "--manifest",
        default=Path("tables/p10_current_artifacts_manifest.csv"),
        type=Path,
        help="Current-artifact manifest CSV path.",
    )
    claim_ledger_parser.add_argument(
        "--result-provenance",
        default=Path("tables/p10_result_record_provenance_current.csv"),
        type=Path,
        help="Result-record provenance CSV path.",
    )
    claim_ledger_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero if any claim-ledger row fails.",
    )

    ieie_support_parser = sub.add_parser(
        "ieie-support",
        help="Build IEIE SPC manuscript statistical-support rows.",
    )
    ieie_support_parser.add_argument(
        "--output",
        default=Path("tables/ieie_statistical_support_current.csv"),
        type=Path,
        help="Output CSV path.",
    )
    ieie_support_parser.add_argument(
        "--results",
        default=Path("results"),
        type=Path,
        help="Result root containing result subdirectories or JSON records.",
    )
    ieie_support_parser.add_argument(
        "--table1",
        default=Path("tables/p10_table1_current.csv"),
        type=Path,
        help="Table 1 CSV path.",
    )
    ieie_support_parser.add_argument(
        "--table2",
        default=Path("tables/p10_table2_current.csv"),
        type=Path,
        help="Table 2 CSV path.",
    )
    ieie_support_parser.add_argument(
        "--table3",
        default=Path("tables/p10_table3_current.csv"),
        type=Path,
        help="Table 3 CSV path.",
    )
    ieie_support_parser.add_argument(
        "--figure4",
        default=Path("figures/p10_figure4_current.csv"),
        type=Path,
        help="Figure 4 data CSV path.",
    )
    ieie_support_parser.add_argument(
        "--figure5",
        default=Path("figures/p10_figure5_current.csv"),
        type=Path,
        help="Accepted for backward compatibility; ignored by the IEIE support output.",
    )
    ieie_support_parser.add_argument(
        "--assert-pass",
        action="store_true",
        help="Exit nonzero if any IEIE support row fails.",
    )

    ieie_readiness_parser = sub.add_parser(
        "ieie-readiness",
        help="Build IEIE SPC submission-readiness rows.",
    )
    ieie_readiness_parser.add_argument(
        "--output",
        default=Path("tables/ieie_submission_readiness_current.csv"),
        type=Path,
        help="Output CSV path.",
    )
    ieie_readiness_parser.add_argument(
        "--summary-output",
        default=Path("ieie_submission_readiness.md"),
        type=Path,
        help="Output Markdown summary path.",
    )
    ieie_readiness_parser.add_argument(
        "--tex",
        default=Path("LaTeX/Template_IEIE SPC_Manuscript.tex"),
        type=Path,
        help="IEIE LaTeX source path.",
    )
    ieie_readiness_parser.add_argument(
        "--pdf",
        default=Path("LaTeX/Template_IEIE SPC_Manuscript.pdf"),
        type=Path,
        help="Compiled IEIE PDF path.",
    )
    ieie_readiness_parser.add_argument(
        "--log",
        default=Path("LaTeX/Template_IEIE SPC_Manuscript.log"),
        type=Path,
        help="TeX log path.",
    )
    ieie_readiness_parser.add_argument(
        "--support",
        default=Path("tables/ieie_statistical_support_current.csv"),
        type=Path,
        help="IEIE statistical-support CSV path.",
    )
    ieie_readiness_parser.add_argument(
        "--package-dir",
        default=Path("build/ieie_spc_submission"),
        type=Path,
        help="Submission package directory.",
    )
    ieie_readiness_parser.add_argument(
        "--package-archive",
        default=Path("build/ieie_spc_submission_package.zip"),
        type=Path,
        help="Submission package zip archive.",
    )
    ieie_readiness_parser.add_argument(
        "--orcid-scholarone-confirmed",
        action="store_true",
        help="Mark the external ORCID-linked ScholarOne requirement as satisfied.",
    )
    ieie_readiness_parser.add_argument(
        "--assert-ready",
        action="store_true",
        help="Exit nonzero if any final submission-readiness check fails.",
    )

    split_parser = sub.add_parser(
        "make-splits", help="Build an immutable split manifest from a local table snapshot."
    )
    split_parser.add_argument("--input", required=True, type=Path, help="CSV/Parquet/JSON path.")
    split_parser.add_argument("--dataset", required=True, help="Dataset ID for the manifest.")
    split_parser.add_argument(
        "--count",
        action="append",
        required=True,
        help="Required role=count entry. Repeat for every split role.",
    )
    split_parser.add_argument(
        "--splitter", choices=["random", "ordered"], default="random", help="Split strategy."
    )
    split_parser.add_argument("--seed", type=int, default=0, help="Random seed for random splits.")
    split_parser.add_argument("--output", required=True, type=Path, help="Output .npz path.")
    split_parser.add_argument("--overwrite", action="store_true", help="Overwrite output path.")

    imagenet_index_parser = sub.add_parser(
        "imagenet-class-index",
        help="Build ImageNet WNID-to-logit-index JSON from local WNID sources.",
    )
    imagenet_index_parser.add_argument("--output", required=True, type=Path)
    imagenet_index_parser.add_argument(
        "--source-root",
        action="append",
        default=None,
        type=Path,
        help="ImageNet-style WNID folder root. Repeat to combine sources.",
    )
    imagenet_index_parser.add_argument(
        "--imagenetc-archive",
        action="append",
        default=None,
        type=Path,
        help="ImageNet-C tar archive. Repeat to combine archives.",
    )
    imagenet_index_parser.add_argument(
        "--sketch-archive",
        action="append",
        default=None,
        type=Path,
        help="ImageNet-Sketch zip archive. Repeat to combine archives.",
    )
    imagenet_index_parser.add_argument(
        "--expected-class-count",
        type=int,
        default=1000,
        help="Required WNID count unless --allow-partial is set.",
    )
    imagenet_index_parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow fewer than expected classes. Use only for fixtures or dry pilots.",
    )

    imagenet_val_parser = sub.add_parser(
        "prepare-imagenet-val",
        help="Extract the official ImageNet validation tar into WNID class directories.",
    )
    imagenet_val_parser.add_argument(
        "--image-archive",
        required=True,
        type=Path,
        help="Official flat ILSVRC2012_img_val.tar archive.",
    )
    imagenet_val_parser.add_argument(
        "--devkit-archive",
        required=True,
        type=Path,
        help="Official ILSVRC2012_devkit_t12.tar.gz archive with labels and meta.mat.",
    )
    imagenet_val_parser.add_argument(
        "--output-root",
        required=True,
        type=Path,
        help="Output root that will contain WNID class directories.",
    )
    imagenet_val_parser.add_argument(
        "--max-images-per-class",
        type=int,
        default=None,
        help="Optional per-WNID cap for fixture or dry-pilot source roots.",
    )
    imagenet_val_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rewrite existing output image files.",
    )

    cifar_cache_parser = sub.add_parser(
        "materialize-cifar10c",
        help="Build CIFAR-10-C cached logits/features and split manifests.",
    )
    cifar_cache_parser.add_argument(
        "--archive",
        required=True,
        type=Path,
        help="Path to official CIFAR-10-C.tar archive.",
    )
    cifar_cache_parser.add_argument(
        "--clean-source-npz",
        type=Path,
        default=None,
        help="Local NPZ with clean CIFAR-10 images/labels.",
    )
    cifar_cache_parser.add_argument(
        "--clean-torchvision-root",
        type=Path,
        default=None,
        help="TorchVision CIFAR-10 root used when --clean-source-npz is omitted.",
    )
    cifar_cache_parser.add_argument(
        "--download-clean",
        action="store_true",
        help="Allow TorchVision to download the clean CIFAR-10 source split.",
    )
    cifar_cache_parser.add_argument(
        "--base-model",
        required=True,
        choices=["vision_resnet50", "vision_vit_b16"],
        help="Vision base model/cache stratum.",
    )
    cifar_cache_parser.add_argument(
        "--severity",
        required=True,
        type=int,
        choices=[0, 1, 2, 3, 4, 5],
        help="Target severity. Severity 0 uses clean CIFAR-10 as target.",
    )
    cifar_cache_parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/processed/vision"),
        help="Root for generated vision cache NPZ files.",
    )
    cifar_cache_parser.add_argument(
        "--split-dir",
        type=Path,
        default=Path("coverstress/datasets/splits"),
        help="Directory for generated split manifests.",
    )
    cifar_cache_parser.add_argument(
        "--corruption",
        action="append",
        dest="corruptions",
        choices=list(CIFAR10C_CORRUPTIONS),
        help="Corruption to include. Repeat; omit to include all corruptions.",
    )
    cifar_cache_parser.add_argument(
        "--backend",
        choices=["torchvision", "pixel_stats"],
        default="torchvision",
        help="Feature backend. Use pixel_stats only for fixtures or dry pilots.",
    )
    cifar_cache_parser.add_argument(
        "--weights",
        choices=["default", "none"],
        default="default",
        help="TorchVision weights selection for the torchvision backend.",
    )
    cifar_cache_parser.add_argument("--batch-size", type=int, default=128)
    cifar_cache_parser.add_argument("--device", default="cpu")
    cifar_cache_parser.add_argument("--seed", type=int, default=0)
    cifar_cache_parser.add_argument(
        "--source-count",
        action="append",
        default=None,
        help="Optional source role=count. Repeat for all roles.",
    )
    cifar_cache_parser.add_argument(
        "--target-count",
        action="append",
        default=None,
        help="Optional target role=count. Repeat for all roles.",
    )
    cifar_cache_parser.add_argument("--max-source-samples", type=int, default=None)
    cifar_cache_parser.add_argument(
        "--max-target-samples-per-corruption",
        type=int,
        default=None,
    )
    cifar_cache_parser.add_argument("--overwrite", action="store_true")

    imagenetc_cache_parser = sub.add_parser(
        "materialize-imagenetc",
        help="Build ImageNet-C cached logits/features and split manifests.",
    )
    imagenetc_cache_parser.add_argument("--archive", required=True, type=Path)
    imagenetc_cache_parser.add_argument(
        "--source-root",
        required=True,
        type=Path,
        help="Licensed ImageNet validation root with WNID class directories.",
    )
    imagenetc_cache_parser.add_argument(
        "--class-index-json",
        required=True,
        type=Path,
        help="JSON mapping ImageNet WNIDs to TorchVision logit indices.",
    )
    imagenetc_cache_parser.add_argument(
        "--base-model",
        required=True,
        choices=["vision_resnet50", "vision_vit_b16"],
    )
    imagenetc_cache_parser.add_argument(
        "--severity",
        required=True,
        type=int,
        choices=[0, 1, 2, 3, 4, 5],
    )
    imagenetc_cache_parser.add_argument("--archive-id", default=None)
    imagenetc_cache_parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/processed/vision"),
    )
    imagenetc_cache_parser.add_argument(
        "--split-dir",
        type=Path,
        default=Path("coverstress/datasets/splits"),
    )
    imagenetc_cache_parser.add_argument(
        "--corruption",
        action="append",
        dest="corruptions",
        help="Individual ImageNet-C corruption in the tar. Repeat; omit for all.",
    )
    imagenetc_cache_parser.add_argument(
        "--backend",
        choices=["torchvision", "pixel_stats"],
        default="torchvision",
    )
    imagenetc_cache_parser.add_argument(
        "--weights",
        choices=["default", "none"],
        default="default",
    )
    imagenetc_cache_parser.add_argument("--batch-size", type=int, default=128)
    imagenetc_cache_parser.add_argument("--device", default="cpu")
    imagenetc_cache_parser.add_argument("--seed", type=int, default=0)
    imagenetc_cache_parser.add_argument("--image-size", type=int, default=224)
    imagenetc_cache_parser.add_argument("--source-count", action="append", default=None)
    imagenetc_cache_parser.add_argument("--target-count", action="append", default=None)
    imagenetc_cache_parser.add_argument("--max-source-samples-per-class", type=int, default=None)
    imagenetc_cache_parser.add_argument("--max-target-samples-per-class", type=int, default=None)
    imagenetc_cache_parser.add_argument("--overwrite", action="store_true")

    sketch_cache_parser = sub.add_parser(
        "materialize-imagenet-sketch",
        help="Build ImageNet-Sketch cached logits/features and split manifests.",
    )
    sketch_cache_parser.add_argument("--archive", required=True, type=Path)
    sketch_cache_parser.add_argument(
        "--source-root",
        required=True,
        type=Path,
        help="Licensed ImageNet validation root with WNID class directories.",
    )
    sketch_cache_parser.add_argument(
        "--class-index-json",
        required=True,
        type=Path,
        help="JSON mapping ImageNet WNIDs to TorchVision logit indices.",
    )
    sketch_cache_parser.add_argument(
        "--base-model",
        required=True,
        choices=["vision_resnet50", "vision_vit_b16"],
    )
    sketch_cache_parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/processed/vision"),
    )
    sketch_cache_parser.add_argument(
        "--split-dir",
        type=Path,
        default=Path("coverstress/datasets/splits"),
    )
    sketch_cache_parser.add_argument(
        "--backend",
        choices=["torchvision", "pixel_stats"],
        default="torchvision",
    )
    sketch_cache_parser.add_argument("--weights", choices=["default", "none"], default="default")
    sketch_cache_parser.add_argument("--batch-size", type=int, default=128)
    sketch_cache_parser.add_argument("--device", default="cpu")
    sketch_cache_parser.add_argument("--seed", type=int, default=0)
    sketch_cache_parser.add_argument("--image-size", type=int, default=224)
    sketch_cache_parser.add_argument("--source-count", action="append", default=None)
    sketch_cache_parser.add_argument("--target-count", action="append", default=None)
    sketch_cache_parser.add_argument("--max-source-samples-per-class", type=int, default=None)
    sketch_cache_parser.add_argument("--max-target-samples-per-class", type=int, default=None)
    sketch_cache_parser.add_argument("--overwrite", action="store_true")

    render_parser = sub.add_parser(
        "render-figures", help="Render Figure 2/4/5 image artifacts from figure-data CSVs."
    )
    render_parser.add_argument(
        "--figure2-data", required=True, type=Path, help="Figure 2 data CSV path."
    )
    render_parser.add_argument(
        "--figure4-data", required=True, type=Path, help="Figure 4 data CSV path."
    )
    render_parser.add_argument(
        "--figure5-data", required=True, type=Path, help="Figure 5 data CSV path."
    )
    render_parser.add_argument(
        "--output-dir", required=True, type=Path, help="Directory for rendered figures."
    )
    render_parser.add_argument(
        "--formats",
        default="png,pdf",
        help="Comma-separated output formats. Supported: png,pdf,svg.",
    )
    render_parser.add_argument(
        "--stem-suffix",
        default=None,
        help="Optional suffix appended to output stems, for example 'smoke'.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return doctor()
    if args.command == "environment-audit":
        if args.assert_pass:
            frame = assert_environment_audit_pass(
                args.output,
                expected_python=args.expected_python,
                pyproject_path=args.pyproject,
                lock_path=args.lock,
            )
        else:
            frame = build_environment_audit_report(
                args.output,
                expected_python=args.expected_python,
                pyproject_path=args.pyproject,
                lock_path=args.lock,
            )
        print(f"wrote {len(frame)} environment-audit row(s) to {args.output}")
        return 0
    if args.command == "environment-remediation":
        if args.dry_run_json is not None and args.run_conda_dry_run:
            parser.error("use either --dry-run-json or --run-conda-dry-run, not both")
        dry_run = None
        if args.dry_run_json is not None:
            payload = json.loads(args.dry_run_json.read_text(encoding="utf-8"))
            dry_run = parse_conda_dry_run_json(
                payload,
                command=(
                    args.conda_executable,
                    "install",
                    "-n",
                    args.env_name,
                    f"python={args.expected_python}",
                    "--dry-run",
                    "--json",
                ),
            )
        elif args.run_conda_dry_run:
            dry_run = run_conda_python_dry_run(
                env_name=args.env_name,
                expected_python=args.expected_python,
                conda_executable=args.conda_executable,
                timeout_s=args.timeout_s,
            )
        history_text = None
        if args.history_text is not None:
            history_text = args.history_text.read_text(encoding="utf-8")
        elif args.run_conda_history:
            history_text = run_conda_history_export(
                env_name=args.env_name,
                conda_executable=args.conda_executable,
            )
        backup_artifacts = ()
        if args.backup_dir is not None:
            backup_artifacts = write_environment_backup_exports(
                args.backup_dir,
                env_name=args.env_name,
                conda_executable=args.conda_executable,
                timeout_s=args.timeout_s,
            )
        path = write_environment_remediation_report(
            args.output,
            env_name=args.env_name,
            expected_python=args.expected_python,
            active_python=args.current_python,
            history_text=history_text,
            dry_run=dry_run,
            backup_artifacts=backup_artifacts,
        )
        print(f"wrote environment-remediation report to {path}")
        return 0
    if args.command == "run-group":
        records = run_group(args.config, output=args.output)
        print(f"wrote {len(records)} record(s) to {args.output}")
        return 0
    if args.command == "aggregate":
        frame = aggregate_results(args.results, output=args.output)
        print(f"wrote {len(frame)} aggregate row(s) to {args.output}")
        return 0
    if args.command == "positive-controls":
        if args.assert_pass:
            frame = assert_positive_controls_pass(
                args.results,
                args.output,
                require_temporal_controls=args.require_temporal_controls,
            )
        else:
            frame = build_positive_control_report(
                args.results,
                args.output,
                require_temporal_controls=args.require_temporal_controls,
            )
        print(f"wrote {len(frame)} positive-control row(s) to {args.output}")
        return 0
    if args.command == "pilot-compute":
        required_tiers = tuple(args.required_tier or PILOT_COMPUTE_REQUIRED_TIERS)
        frame = build_pilot_compute_report(
            args.results,
            args.output,
            required_tiers=required_tiers,
        )
        print(f"wrote {len(frame)} pilot-compute row(s) to {args.output}")
        return 0
    if args.command == "pilot-compute-run":
        required_tiers = tuple(args.required_tier or PILOT_COMPUTE_REQUIRED_TIERS)
        frame = run_measured_pilot_compute(
            parse_tier_config_entries(args.config),
            output_root=args.output_root,
            report_output=args.report_output,
            required_tiers=required_tiers,
            allow_existing=args.allow_existing,
        )
        print(
            f"wrote measured pilot-compute records to {args.output_root} "
            f"and {len(frame)} report row(s) to {args.report_output}"
        )
        return 0
    if args.command == "temporal-fairness":
        if args.assert_pass:
            frame = assert_temporal_fairness_pass(args.results, args.output)
        else:
            frame = temporal_fairness_report(args.results, args.output)
        print(f"wrote {len(frame)} temporal-fairness row(s) to {args.output}")
        return 0
    if args.command == "base-model-reuse":
        if args.assert_pass:
            frame = assert_base_model_reuse_pass(
                args.results,
                args.output,
                min_methods=args.min_methods,
            )
        else:
            frame = base_model_reuse_report(args.results, args.output, min_methods=args.min_methods)
        print(f"wrote {len(frame)} base-model-reuse row(s) to {args.output}")
        return 0
    if args.command == "adapter-parity":
        if args.assert_pass:
            frame = assert_adapter_parity_pass(args.output)
        else:
            frame = build_adapter_parity_report(args.output)
        print(f"wrote {len(frame)} adapter-parity row(s) to {args.output}")
        return 0
    if args.command == "method-source-audit":
        if args.assert_pass:
            frame = assert_method_source_audit_pass(
                args.output,
                adapter_parity=args.adapter_parity,
                numerical_reproduction=args.numeric_evidence,
            )
        else:
            frame = build_method_source_audit_report(
                args.output,
                adapter_parity=args.adapter_parity,
                numerical_reproduction=args.numeric_evidence,
            )
        print(f"wrote {len(frame)} method-source-audit row(s) to {args.output}")
        return 0
    if args.command == "method-headline-audit":
        if args.assert_pass:
            frame = assert_method_headline_audit_pass(
                args.output,
                method_source_audit=args.method_source_audit,
            )
        else:
            frame = build_method_headline_audit_report(
                args.output,
                method_source_audit=args.method_source_audit,
            )
        print(f"wrote {len(frame)} method-headline-audit row(s) to {args.output}")
        return 0
    if args.command == "implementation-checklist":
        if args.assert_pass:
            frame = assert_implementation_checklist_pass(args.output)
        else:
            frame = build_implementation_checklist_report(args.output)
        failed = int((frame["status"].astype(str) != "pass").sum())
        print(
            f"wrote {len(frame)} implementation-checklist row(s) to {args.output}; "
            f"failed={failed}"
        )
        return 0
    if args.command == "result-provenance":
        result_roots = tuple(args.results) if args.results else (Path("results"),)
        repair_message = ""
        if args.repair_missing_derived_fields:
            repair_frame = repair_missing_derived_result_provenance(
                result_roots,
                dry_run=args.dry_run_repair,
                output=args.repair_output,
            )
            updated = int(sum(int(value) for value in repair_frame["updated_record_count"]))
            repair_message = f"; derived_field_updates={updated}"
            if args.dry_run_repair:
                repair_message += " dry_run=true"
            if args.repair_output is not None:
                repair_message += f" repair_output={args.repair_output}"
        if args.assert_pass:
            frame = assert_result_provenance_pass(result_roots, args.output)
        else:
            frame = build_result_provenance_report(result_roots, args.output)
        failed = int((frame["status"].astype(str) != "pass").sum())
        print(
            f"wrote {len(frame)} result-provenance row(s) to {args.output}; "
            f"failed={failed}{repair_message}"
        )
        return 0
    if args.command == "method-numerical-reproduction":
        if args.assert_pass:
            frame = assert_method_numerical_reproduction_pass(args.output)
        else:
            frame = build_method_numerical_reproduction_report(args.output)
        print(f"wrote {len(frame)} method-numerical-reproduction row(s) to {args.output}")
        return 0
    if args.command == "manifest-audit":
        if args.assert_pass:
            frame = assert_manifest_audit_pass(
                args.config_dir,
                args.output,
                base_config=args.base_config,
                shift_config_dir=args.shift_config_dir,
            )
        else:
            frame = build_manifest_audit_report(
                args.config_dir,
                args.output,
                base_config=args.base_config,
                shift_config_dir=args.shift_config_dir,
            )
        print(f"wrote {len(frame)} manifest-audit row(s) to {args.output}")
        return 0
    if args.command == "split-audit":
        split_inputs = args.splits or list(DEFAULT_SPLIT_AUDIT_INPUTS)
        if args.assert_pass:
            frame = assert_split_manifest_audit_pass(split_inputs, args.output)
        else:
            frame = split_manifest_audit_report(split_inputs, args.output)
        print(f"wrote {len(frame)} split-audit row(s) to {args.output}")
        return 0
    if args.command == "vision-cache-audit":
        if args.assert_pass:
            frame = assert_vision_cache_audit_pass(
                args.plan,
                args.output,
                experiments=args.experiments,
                datasets=args.datasets,
                domain_details=args.domain_details,
                methods=args.methods,
                intensities=args.intensities,
                base_models=args.base_models,
            )
        else:
            frame = vision_cache_audit_report(
                args.plan,
                args.output,
                experiments=args.experiments,
                datasets=args.datasets,
                domain_details=args.domain_details,
                methods=args.methods,
                intensities=args.intensities,
                base_models=args.base_models,
            )
        print(f"wrote {len(frame)} vision-cache-audit row(s) to {args.output}")
        return 0
    if args.command == "cell-plan":
        frame = build_cell_plan(
            args.output,
            config_dir=args.config_dir,
            dataset_config_dir=args.dataset_config_dir,
            shift_config_dir=args.shift_config_dir,
            base_config=args.base_config,
            experiments=args.experiments,
            expand_seeds=args.expand_seeds,
        )
        message = f"wrote {len(frame)} cell-plan row(s) to {args.output}"
        if args.summary_output is not None:
            summary = summarize_cell_plan(frame, args.summary_output)
            message += f" and {len(summary)} summary row(s) to {args.summary_output}"
        print(message)
        return 0
    if args.command == "execution-coverage":
        frame = execution_coverage_report(args.plan, args.results, args.output)
        message = f"wrote {len(frame)} execution-coverage row(s) to {args.output}"
        if args.summary_output is not None:
            summary = summarize_execution_coverage(frame, args.summary_output)
            message += f" and {len(summary)} summary row(s) to {args.summary_output}"
        print(message)
        return 0
    if args.command == "run-synthetic-plan":
        records, report = run_synthetic_plan(
            args.plan,
            output=args.output,
            report_output=args.report_output,
            experiments=args.experiments,
            datasets=args.datasets,
            methods=args.methods,
            intensities=args.intensities,
            seed_limit=args.seed_limit,
            seed_start=args.seed_start,
            seed_stop=args.seed_stop,
            max_cells=args.max_cells,
        )
        message = f"wrote {len(records)} synthetic plan record(s) to {args.output}"
        if args.report_output is not None:
            message += f" and {len(report)} report row(s) to {args.report_output}"
        print(message)
        return 0
    if args.command == "run-tabular-plan":
        records, report = run_tabular_plan(
            args.plan,
            output=args.output,
            report_output=args.report_output,
            experiments=args.experiments,
            datasets=args.datasets,
            methods=args.methods,
            intensities=args.intensities,
            base_models=args.base_models,
            seed_limit=args.seed_limit,
            seed_start=args.seed_start,
            seed_stop=args.seed_stop,
            max_cells=args.max_cells,
        )
        message = f"wrote {len(records)} tabular plan record(s) to {args.output}"
        if args.report_output is not None:
            message += f" and {len(report)} report row(s) to {args.report_output}"
        print(message)
        return 0
    if args.command == "run-temporal-plan":
        records, report = run_temporal_plan(
            args.plan,
            output=args.output,
            report_output=args.report_output,
            experiments=args.experiments,
            datasets=args.datasets,
            methods=args.methods,
            intensities=args.intensities,
            base_models=args.base_models,
            seed_limit=args.seed_limit,
            seed_start=args.seed_start,
            seed_stop=args.seed_stop,
            max_cells=args.max_cells,
        )
        message = f"wrote {len(records)} temporal plan record(s) to {args.output}"
        if args.report_output is not None:
            message += f" and {len(report)} report row(s) to {args.report_output}"
        print(message)
        return 0
    if args.command == "run-vision-plan":
        records, report = run_vision_plan(
            args.plan,
            output=args.output,
            report_output=args.report_output,
            experiments=args.experiments,
            datasets=args.datasets,
            domain_details=args.domain_details,
            methods=args.methods,
            intensities=args.intensities,
            base_models=args.base_models,
            seed_limit=args.seed_limit,
            seed_start=args.seed_start,
            seed_stop=args.seed_stop,
            max_cells=args.max_cells,
        )
        message = f"wrote {len(records)} vision plan record(s) to {args.output}"
        if args.report_output is not None:
            message += f" and {len(report)} report row(s) to {args.report_output}"
        print(message)
        return 0
    if args.command == "related-work":
        path = build_related_work_note(
            args.output,
            sweep_date=args.sweep_date,
            searched_after_june_2026=args.post_june_2026_sweep_complete,
        )
        print(f"wrote related-work note to {path}")
        return 0
    if args.command == "reproducibility-statement":
        path = build_reproducibility_statement(
            args.output,
            statement_date=args.statement_date,
            expected_python=args.expected_python,
            active_environment=args.active_environment,
            command_prefix=args.command_prefix,
        )
        print(f"wrote reproducibility statement to {path}")
        return 0
    if args.command == "clean-rebuild":
        rebuild_commands = tuple(args.rebuild_commands) if args.rebuild_commands else None
        command_results = None
        status = args.status
        notes = tuple(args.note) if args.note else None
        if args.run_local_checks:
            command_results = run_clean_rebuild_checks(
                rebuild_commands,
                timeout_s=args.timeout_s,
            )
            local_passed = all(result.passed for result in command_results)
            status = (
                "pass"
                if local_passed and args.clean_machine_verified
                else "local-pass"
                if local_passed
                else "blocked"
            )
            local_note = (
                "Local rebuild commands passed."
                if local_passed
                else "At least one local rebuild command failed or timed out."
            )
            notes = (local_note, *(notes or ()))
        path = build_clean_rebuild_report(
            args.output,
            status=status,
            clean_machine_verified=args.clean_machine_verified,
            commands=rebuild_commands,
            notes=notes,
            command_results=command_results,
        )
        message = f"wrote clean-rebuild report to {path}"
        if command_results is not None:
            passed = sum(1 for result in command_results if result.passed)
            message += f"; local_checks={passed}/{len(command_results)} status={status}"
        print(message)
        return 0
    if args.command == "clean-machine-availability":
        availability_commands = (
            tuple(args.availability_commands)
            if args.availability_commands
            else CLEAN_MACHINE_AVAILABILITY_DEFAULT_COMMANDS
        )
        command_results = None
        if args.run_checks:
            command_results = run_clean_machine_availability_checks(
                availability_commands,
                timeout_s=args.timeout_s,
            )
        path = build_clean_machine_availability_report(
            args.output,
            commands=availability_commands,
            command_results=command_results,
            notes=tuple(args.note) if args.note else None,
        )
        message = f"wrote clean-machine availability report to {path}"
        if command_results is not None:
            passed = sum(1 for result in command_results if result.passed)
            message += f"; probes={passed}/{len(command_results)}"
        print(message)
        return 0
    if args.command == "clean-machine-handoff":
        path = build_clean_machine_handoff(
            args.output,
            handoff_date=args.handoff_date,
            env_name=args.env_name,
            expected_python=args.expected_python,
            timeout_s=args.timeout_s,
        )
        print(f"wrote clean-machine handoff to {path}")
        return 0
    if args.command == "clean-machine-source-manifest":
        manifest_path, summary_path = build_clean_machine_source_manifest(
            args.output,
            summary_output=args.summary_output,
            root=args.root,
            release_bundle_manifest=args.release_bundle_manifest,
            required_paths=tuple(args.source_required_paths)
            if args.source_required_paths
            else None,
            max_files_per_path=args.max_files_per_path,
        )
        if args.assert_clone_ready:
            assert_clean_machine_source_manifest_pass(manifest_path)
        if args.assert_handoff_ready:
            assert_clean_machine_source_manifest_handoff_ready(manifest_path)
        message = f"wrote clean-machine source manifest to {manifest_path}"
        if summary_path is not None:
            message += f" and {summary_path}"
        print(message)
        return 0
    if args.command == "clean-machine-evidence":
        report_path, csv_path = build_clean_machine_evidence_report(
            args.output,
            csv_output=args.csv_output,
            root=args.root,
        )
        if args.assert_pass:
            if csv_path is None:
                raise ValueError("--csv-output is required when --assert-pass is used")
            assert_clean_machine_evidence_pass(csv_path)
        message = f"wrote clean-machine evidence report to {report_path}"
        if csv_path is not None:
            message += f" and {csv_path}"
        print(message)
        return 0
    if args.command == "release-bundle":
        manifest_path, summary_path, archive_path = build_release_bundle_manifest(
            args.manifest_output,
            summary_output=args.summary_output,
            archive_output=args.archive_output,
            root=args.root,
            include_paths=tuple(args.release_bundle_paths)
            if args.release_bundle_paths
            else None,
            max_files_per_path=args.max_files_per_path,
            create_archive=args.create_archive,
        )
        if args.assert_pass:
            assert_release_bundle_manifest_pass(manifest_path)
        message = f"wrote release bundle manifest to {manifest_path}"
        if summary_path is not None:
            message += f" and {summary_path}"
        if archive_path is not None:
            message += f"; archive={archive_path}"
        print(message)
        return 0
    if args.command == "package-build":
        package_build_commands = (
            tuple(args.package_build_commands)
            if args.package_build_commands
            else package_build_default_commands(build_dir=args.build_dir)
        )
        command_results = None
        if args.run_checks:
            command_results = run_package_build_checks(
                package_build_commands,
                build_dir=args.build_dir,
                timeout_s=args.timeout_s,
            )
        path = build_package_build_report(
            args.output,
            build_dir=args.build_dir,
            commands=package_build_commands,
            command_results=command_results,
            notes=tuple(args.note) if args.note else None,
        )
        message = f"wrote package-build report to {path}"
        if command_results is not None:
            passed = sum(1 for result in command_results if result.passed)
            message += f"; checks={passed}/{len(command_results)}"
        print(message)
        return 0
    if args.command == "clean-env-rebuild":
        notes = tuple(args.note) if args.note else ()
        include_create_env = bool(args.create_env)
        if args.create_env and conda_environment_exists(args.env_name):
            include_create_env = False
            notes = (
                f"Conda environment `{args.env_name}` already exists; creation skipped.",
                *notes,
            )
        clean_env_commands = (
            tuple(args.clean_env_commands)
            if args.clean_env_commands
            else clean_environment_default_commands(
                env_name=args.env_name,
                environment_file=args.environment_file,
                include_create_env=include_create_env,
            )
        )
        command_results = None
        if args.run_checks:
            command_results = run_clean_environment_rebuild_checks(
                clean_env_commands,
                timeout_s=args.timeout_s,
            )
        path = build_clean_environment_rebuild_report(
            args.output,
            env_name=args.env_name,
            environment_file=args.environment_file,
            commands=clean_env_commands,
            notes=notes,
            command_results=command_results,
        )
        message = f"wrote clean-environment rebuild report to {path}"
        if command_results is not None:
            passed = sum(1 for result in command_results if result.passed)
            status = "pass" if passed == len(command_results) else "blocked"
            message += f"; checks={passed}/{len(command_results)} status={status}"
        print(message)
        return 0
    if args.command == "claim-gate":
        artifacts = dict(DEFAULT_CLAIM_GATE_ARTIFACTS)
        try:
            artifacts.update(_parse_artifact_overrides(args.artifact))
        except ValueError as exc:
            parser.error(str(exc))
        frame = build_claim_gate_report(artifacts, args.output, min_rows=args.min_rows)
        report = evaluate_claim_gate(artifacts, min_rows=args.min_rows)
        failed = len(frame) - int(frame["passed"].sum())
        print(
            f"wrote {len(frame)} claim-gate row(s) to {args.output}; "
            f"allowed={str(report.allowed).lower()} failed={failed}"
        )
        if args.assert_pass and not report.allowed:
            return 1
        return 0
    if args.command == "current-artifacts":
        manifest = build_current_artifact_bundle(
            args.results,
            manifest_output=args.manifest_output,
        )
        print(
            f"wrote {len(manifest)} current artifact row(s) to {args.manifest_output}; "
            f"result_roots={int(manifest['result_root_count'].max())}"
        )
        return 0
    if args.command == "manuscript-claim-audit":
        try:
            if args.assert_pass:
                frame = assert_manuscript_claim_audit_pass(
                    args.output,
                    draft=args.draft,
                    claim_gate=args.claim_gate,
                )
            else:
                frame = build_manuscript_claim_audit_report(
                    args.output,
                    draft=args.draft,
                    claim_gate=args.claim_gate,
                )
        except (FileNotFoundError, ValueError) as exc:
            print(str(exc))
            return 1
        failed = int((frame["status"].astype(str) != "pass").sum())
        print(
            f"wrote {len(frame)} manuscript-claim-audit row(s) to {args.output}; "
            f"failed={failed}"
        )
        return 0
    if args.command == "manuscript-summary":
        path = build_manuscript_summary(
            args.output,
            table1=args.table1,
            table2=args.table2,
            table3=args.table3,
            table_s1=args.table_s1,
            table_a1=args.table_a1,
            figure2=args.figure2,
            figure4=args.figure4,
            figure5=args.figure5,
            claim_gate=args.claim_gate,
            manifest=None if args.no_manifest else args.manifest,
        )
        print(f"wrote manuscript summary to {path}")
        return 0
    if args.command == "claim-ledger":
        try:
            if args.assert_pass:
                frame = assert_claim_ledger_pass(
                    args.output,
                    table1=args.table1,
                    table2=args.table2,
                    table3=args.table3,
                    figure2=args.figure2,
                    figure4=args.figure4,
                    figure5=args.figure5,
                    manifest=args.manifest,
                    result_provenance=args.result_provenance,
                )
            else:
                frame = build_claim_ledger(
                    args.output,
                    table1=args.table1,
                    table2=args.table2,
                    table3=args.table3,
                    figure2=args.figure2,
                    figure4=args.figure4,
                    figure5=args.figure5,
                    manifest=args.manifest,
                    result_provenance=args.result_provenance,
                )
        except (FileNotFoundError, ValueError) as exc:
            print(str(exc))
            return 1
        failed = int((frame["status"].astype(str) != "pass").sum())
        print(f"wrote {len(frame)} claim-ledger row(s) to {args.output}; failed={failed}")
        return 0
    if args.command == "ieie-support":
        try:
            if args.assert_pass:
                frame = assert_ieie_statistical_support_pass(
                    args.output,
                    results=args.results,
                    table1=args.table1,
                    table2=args.table2,
                    table3=args.table3,
                    figure4=args.figure4,
                    figure5=args.figure5,
                )
            else:
                frame = build_ieie_statistical_support(
                    args.output,
                    results=args.results,
                    table1=args.table1,
                    table2=args.table2,
                    table3=args.table3,
                    figure4=args.figure4,
                    figure5=args.figure5,
                )
        except (FileNotFoundError, ValueError) as exc:
            print(str(exc))
            return 1
        failed = int((frame["status"].astype(str) != "pass").sum())
        print(f"wrote {len(frame)} IEIE support row(s) to {args.output}; failed={failed}")
        return 0
    if args.command == "ieie-readiness":
        try:
            if args.assert_ready:
                frame = assert_ieie_submission_ready(
                    args.output,
                    tex=args.tex,
                    pdf=args.pdf,
                    log=args.log,
                    support=args.support,
                    package_dir=args.package_dir,
                    package_archive=args.package_archive,
                    summary_output=args.summary_output,
                    orcid_scholarone_confirmed=args.orcid_scholarone_confirmed,
                )
            else:
                frame = build_ieie_submission_readiness(
                    args.output,
                    tex=args.tex,
                    pdf=args.pdf,
                    log=args.log,
                    support=args.support,
                    package_dir=args.package_dir,
                    package_archive=args.package_archive,
                    summary_output=args.summary_output,
                    orcid_scholarone_confirmed=args.orcid_scholarone_confirmed,
                )
        except (FileNotFoundError, ValueError) as exc:
            print(str(exc))
            return 1
        failed = int((frame["status"].astype(str) != "pass").sum())
        print(f"wrote {len(frame)} IEIE readiness row(s) to {args.output}; failed={failed}")
        return 0
    if args.command == "make-splits":
        manifest = build_snapshot_split_manifest(
            input_path=args.input,
            dataset=args.dataset,
            counts=parse_split_counts(args.count),
            output=args.output,
            splitter=args.splitter,
            seed=args.seed,
            overwrite=args.overwrite,
        )
        print(
            "wrote split manifest "
            f"{manifest.split_manifest_id} ({manifest.fingerprint()}) to {args.output}"
        )
        return 0
    if args.command == "imagenet-class-index":
        path = write_imagenet_class_index_from_sources(
            args.output,
            source_roots=args.source_root or (),
            imagenetc_archives=args.imagenetc_archive or (),
            sketch_archives=args.sketch_archive or (),
            expected_class_count=args.expected_class_count,
            allow_partial=args.allow_partial,
        )
        print(f"wrote ImageNet class index to {path}")
        return 0
    if args.command == "prepare-imagenet-val":
        prepared = prepare_imagenet_val_from_tar(
            image_archive=args.image_archive,
            devkit_archive=args.devkit_archive,
            output_root=args.output_root,
            max_images_per_class=args.max_images_per_class,
            overwrite=args.overwrite,
        )
        print(
            "prepared ImageNet validation root "
            f"output_root={prepared.output_root} "
            f"class_count={prepared.class_count} "
            f"image_count={prepared.image_count} "
            f"written_image_count={prepared.written_image_count} "
            f"skipped_existing_count={prepared.skipped_existing_count}"
        )
        return 0
    if args.command == "materialize-cifar10c":
        source_counts = (
            None if args.source_count is None else parse_split_counts(args.source_count)
        )
        target_counts = (
            None if args.target_count is None else parse_split_counts(args.target_count)
        )
        bundle = materialize_cifar10c_bundle(
            archive=args.archive,
            clean_source_npz=args.clean_source_npz,
            clean_torchvision_root=args.clean_torchvision_root,
            download_clean=args.download_clean,
            base_model_id=args.base_model,
            severity=args.severity,
            output_root=args.output_root,
            split_dir=args.split_dir,
            corruptions=args.corruptions or CIFAR10C_CORRUPTIONS,
            backend=args.backend,
            weights=args.weights,
            batch_size=args.batch_size,
            device=args.device,
            seed=args.seed,
            source_counts=source_counts,
            target_counts=target_counts,
            max_source_samples=args.max_source_samples,
            max_target_samples_per_corruption=args.max_target_samples_per_corruption,
            overwrite=args.overwrite,
        )
        print(
            "wrote CIFAR-10-C caches/splits "
            f"source_n={bundle.source_n} target_n={bundle.target_n} "
            f"source_cache={bundle.source_cache} target_cache={bundle.target_cache} "
            f"source_split={bundle.source_split_manifest} "
            f"target_split={bundle.target_split_manifest}"
        )
        return 0
    if args.command == "materialize-imagenetc":
        source_counts = (
            None if args.source_count is None else parse_split_counts(args.source_count)
        )
        target_counts = (
            None if args.target_count is None else parse_split_counts(args.target_count)
        )
        bundle = materialize_imagenetc_bundle(
            archive=args.archive,
            source_root=args.source_root,
            class_index_json=args.class_index_json,
            base_model_id=args.base_model,
            severity=args.severity,
            output_root=args.output_root,
            split_dir=args.split_dir,
            archive_id=args.archive_id,
            corruptions=args.corruptions,
            backend=args.backend,
            weights=args.weights,
            batch_size=args.batch_size,
            device=args.device,
            seed=args.seed,
            source_counts=source_counts,
            target_counts=target_counts,
            image_size=args.image_size,
            max_source_samples_per_class=args.max_source_samples_per_class,
            max_target_samples_per_class=args.max_target_samples_per_class,
            overwrite=args.overwrite,
        )
        print(
            "wrote ImageNet-C caches/splits "
            f"source_n={bundle.source_n} target_n={bundle.target_n} "
            f"source_cache={bundle.source_cache} target_cache={bundle.target_cache} "
            f"source_split={bundle.source_split_manifest} "
            f"target_split={bundle.target_split_manifest}"
        )
        return 0
    if args.command == "materialize-imagenet-sketch":
        source_counts = (
            None if args.source_count is None else parse_split_counts(args.source_count)
        )
        target_counts = (
            None if args.target_count is None else parse_split_counts(args.target_count)
        )
        bundle = materialize_imagenet_sketch_bundle(
            archive=args.archive,
            source_root=args.source_root,
            class_index_json=args.class_index_json,
            base_model_id=args.base_model,
            output_root=args.output_root,
            split_dir=args.split_dir,
            backend=args.backend,
            weights=args.weights,
            batch_size=args.batch_size,
            device=args.device,
            seed=args.seed,
            source_counts=source_counts,
            target_counts=target_counts,
            image_size=args.image_size,
            max_source_samples_per_class=args.max_source_samples_per_class,
            max_target_samples_per_class=args.max_target_samples_per_class,
            overwrite=args.overwrite,
        )
        print(
            "wrote ImageNet-Sketch caches/splits "
            f"source_n={bundle.source_n} target_n={bundle.target_n} "
            f"source_cache={bundle.source_cache} target_cache={bundle.target_cache} "
            f"source_split={bundle.source_split_manifest} "
            f"target_split={bundle.target_split_manifest}"
        )
        return 0
    if args.command == "render-figures":
        outputs = render_all_figures(
            figure2_data=args.figure2_data,
            figure4_data=args.figure4_data,
            figure5_data=args.figure5_data,
            output_dir=args.output_dir,
            formats=args.formats,
            stem_suffix=args.stem_suffix,
        )
        path_count = sum(len(paths) for paths in outputs.values())
        print(f"wrote {path_count} rendered figure file(s) to {args.output_dir}")
        return 0
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
