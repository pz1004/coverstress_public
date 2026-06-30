from __future__ import annotations

import hashlib
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from coverstress.analysis.adapter_parity import (
    assert_adapter_parity_pass,
    build_adapter_parity_report,
)
from coverstress.analysis.implementation_checklist import build_implementation_checklist_report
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
    CLEAN_REBUILD_DEFAULT_COMMANDS,
    DEFAULT_CLEAN_MACHINE_SOURCE_PATHS,
    DEFAULT_RELEASE_BUNDLE_PATHS,
    REQUIRED_POSITIVE_CONTROL_CHECK_IDS,
    CleanRebuildCommandResult,
    assert_clean_machine_evidence_pass,
    assert_clean_machine_source_manifest_handoff_ready,
    assert_clean_machine_source_manifest_pass,
    assert_positive_controls_pass,
    assert_release_bundle_archive_ready,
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
from coverstress.analysis.result_provenance import (
    assert_result_provenance_pass,
    build_result_provenance_report,
    repair_missing_derived_result_provenance,
)
from coverstress.cli import main
from coverstress.utils import write_json


def _record(method: str, seed: int, rho: float, signed_gap: float) -> dict:
    alpha = 0.1
    suffix = f"{method}_{seed}_{rho}"
    return {
        "cell_id": f"cell_{suffix}",
        "config_hash": "cfg",
        "method": method,
        "dataset": "synthetic_covariate",
        "split_manifest_id": "split",
        "source_train_id": "source_train",
        "source_tune_id": "source_tune",
        "source_cal_id": "source_cal",
        "target_adapt_unlabeled_id": "target_adapt",
        "c2st_pool_id": "c2st",
        "target_test_id": "target_test",
        "shift": "covariate",
        "rho": rho,
        "native_intensity": rho,
        "realized_intensity": rho,
        "realized_c2st_auc": 0.51 if rho == 0.0 else 0.7,
        "divergence_estimator_id": "c2st_fixture",
        "divergence_feature_map": "raw",
        "divergence_sample_n": 100,
        "divergence_heldout": True,
        "divergence_heldout_eval_n": 50,
        "seed": seed,
        "n_cal": 100,
        "alpha": alpha,
        "base_model_id": "bm",
        "architecture_family": "fixture",
        "horizon": None,
        "cov": 1.0 - alpha + signed_gap,
        "signed_gap": signed_gap,
        "worst_slice_cov": 0.9,
        "slice_def": "class:0",
        "slice_n": 60,
        "eligible_slice_count": 1,
        "worst_slice_ci_lo": 0.82,
        "worst_slice_ci_hi": 0.95,
        "mean_set_size": 1.5,
        "mean_interval_length": None,
        "effective_sample_size_ratio": None,
        "bbse_condition_number": None,
        "bbse_clipping_rate": None,
        "bbse_failure_flag": None,
        "bbse_failure_reason": None,
        "base_latency_ms": 1.0,
        "wrapper_latency_ms": 0.1,
        "total_latency_ms": 1.1,
        "latency_overhead_ratio": 1.1,
        "base_latency_p50_ms": 1.0,
        "base_latency_p95_ms": 1.1,
        "wrapper_latency_p50_ms": 0.1,
        "wrapper_latency_p95_ms": 0.2,
        "total_latency_p50_ms": 1.1,
        "total_latency_p95_ms": 1.3,
        "hardware_id": "fixture_cpu",
        "batch_size": 16,
        "cache_policy": "measured",
        "latency_warmup": 1,
        "latency_repeats": 3,
        "lib_versions": {
            "numpy": "fixture",
            "scipy": "fixture",
            "sklearn": "fixture",
            "pandas": "fixture",
        },
        "base_model_fingerprint": "fp",
        "runtime": 0.25,
        "peak_memory_mb": 256.0 + seed,
        "cache_size_mb": 64.0,
    }


def _write_fake_wheel(
    path: Path,
    *,
    name: str = "coverstress",
    requires_python: str = ">=3.12",
    include_cli: bool = True,
) -> None:
    metadata = f"Metadata-Version: 2.1\nName: {name}\nRequires-Python: {requires_python}\n"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("coverstress/__init__.py", "")
        if include_cli:
            archive.writestr("coverstress/cli.py", "")
        archive.writestr("coverstress-0.1.0.dist-info/METADATA", metadata)


def _write_records(root: Path, records: list[dict]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for idx, record in enumerate(records):
        write_json(root / f"{idx:03d}.json", record)


def _positive_records() -> list[dict]:
    records: list[dict] = []
    for seed in [0, 1, 2]:
        records.append(_record("split", seed, 0.0, 0.01))
        records.append(_record("weighted_oracle", seed, 0.0, 0.01))
        records.append(_record("split", seed, 0.75, -0.04))
        records.append(_record("weighted_oracle", seed, 0.75, -0.01))
    return records


def _temporal_record(
    method: str,
    seed: int,
    rho: float,
    signed_gap: float,
    interval_length: float,
    *,
    dataset: str = "synthetic_temporal",
    horizon: int = 1,
) -> dict:
    record = _record(method, seed, rho, signed_gap)
    record.update(
        {
            "cell_id": f"{dataset}_{method}_{seed}_{rho}_{horizon}",
            "method": method,
            "dataset": dataset,
            "shift": "temporal",
            "horizon": horizon,
            "rho": rho,
            "native_intensity": rho,
            "realized_intensity": rho,
            "realized_c2st_auc": 0.5 if rho == 0.0 else 0.65,
            "mean_set_size": None,
            "mean_interval_length": interval_length,
            "base_model_id": "ts_xgboost_direct",
            "architecture_family": "time_series",
        }
    )
    return record


def _temporal_positive_records() -> list[dict]:
    records: list[dict] = []
    for seed in [0, 1, 2]:
        records.append(_temporal_record("split", seed, 0.0, 0.01, 1.0))
        records.append(_temporal_record("split", seed, 0.75, -0.10, 1.0))
        records.append(_temporal_record("aci", seed, 0.75, -0.01, 1.4))
    return records


def test_positive_control_report_passes_expected_smoke_checks(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_records(results, _positive_records())
    report = assert_positive_controls_pass(results, tmp_path / "positive_controls.csv")
    assert set(report["check_id"]) == {
        "rho0_split_nominal_gap",
        "rho0_c2st_near_null",
        "oracle_weighting_improves_abs_gap",
    }
    assert report["passed"].all()
    assert pd.read_csv(tmp_path / "positive_controls.csv").shape[0] == 3


def test_positive_control_report_passes_required_temporal_controls(tmp_path: Path) -> None:
    covariate_results = tmp_path / "covariate"
    temporal_results = tmp_path / "temporal"
    _write_records(covariate_results, _positive_records())
    _write_records(temporal_results, _temporal_positive_records())

    report = assert_positive_controls_pass(
        [covariate_results, temporal_results],
        tmp_path / "positive_controls.csv",
        require_temporal_controls=True,
    )

    assert set(report["check_id"]) == set(REQUIRED_POSITIVE_CONTROL_CHECK_IDS)
    assert report["passed"].all()
    assert pd.read_csv(tmp_path / "positive_controls.csv").shape[0] == 6


def test_positive_control_uses_ts_stream_for_concept_drift_not_stationarity(
    tmp_path: Path,
) -> None:
    covariate_results = tmp_path / "covariate"
    temporal_results = tmp_path / "temporal"
    _write_records(covariate_results, _positive_records())
    records = [
        _temporal_record("split", 0, 0.0, 0.02, 1.0, dataset="synthetic_temporal"),
        _temporal_record("split", 0, 0.0, -0.50, 1.0, dataset="ts_stream"),
        _temporal_record("split", 0, 1.0, -0.50, 1.0, dataset="ts_stream"),
        _temporal_record("aci", 0, 1.0, -0.02, 2.0, dataset="ts_stream"),
    ]
    _write_records(temporal_results, records)

    report = assert_positive_controls_pass(
        [covariate_results, temporal_results],
        tmp_path / "positive_controls.csv",
        require_temporal_controls=True,
    )

    stationary = report.loc[report["check_id"] == "temporal_rho0_split_nominal_gap"].iloc[0]
    widening = report.loc[
        report["check_id"] == "temporal_concept_drift_aci_wider_than_split"
    ].iloc[0]
    assert float(stationary["observed"]) == pytest.approx(0.02)
    assert float(widening["observed"]) == pytest.approx(1.0)


def test_positive_control_cli_accepts_multiple_result_roots(tmp_path: Path) -> None:
    covariate_results = tmp_path / "covariate"
    temporal_results = tmp_path / "temporal"
    output = tmp_path / "positive_controls_cli.csv"
    _write_records(covariate_results, _positive_records())
    _write_records(temporal_results, _temporal_positive_records())

    exit_code = main(
        [
            "positive-controls",
            "--results",
            str(covariate_results),
            "--results",
            str(temporal_results),
            "--output",
            str(output),
            "--require-temporal-controls",
            "--assert-pass",
        ]
    )

    assert exit_code == 0
    assert set(pd.read_csv(output)["check_id"]) == set(REQUIRED_POSITIVE_CONTROL_CHECK_IDS)


def test_positive_control_report_required_temporal_controls_fail_when_absent(
    tmp_path: Path,
) -> None:
    results = tmp_path / "results"
    _write_records(results, _positive_records())

    report = build_positive_control_report(
        results,
        tmp_path / "positive_controls.csv",
        require_temporal_controls=True,
    )

    missing_temporal = report[report["check_id"].str.startswith("temporal_")]
    assert len(missing_temporal) == 3
    assert not missing_temporal["passed"].any()


def test_positive_control_report_fails_missing_oracle_pairs(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_records(results, [_record("split", 0, 0.0, 0.01), _record("split", 0, 0.75, -0.04)])
    report = build_positive_control_report(results, tmp_path / "positive_controls.csv")
    assert (
        report.loc[report["check_id"] == "oracle_weighting_improves_abs_gap", "passed"].item()
        is False
    )
    with pytest.raises(ValueError, match="positive-control report failed"):
        assert_positive_controls_pass(results, tmp_path / "positive_controls_assert.csv")


def test_result_provenance_report_accepts_complete_records(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_records(results, [_record("split", 0, 0.0, 0.01)])

    report = assert_result_provenance_pass(results, tmp_path / "result_provenance.csv")

    assert len(report) == 7
    assert report["passed"].all()
    assert report["record_count"].max() == 1


def test_result_provenance_report_rejects_missing_required_fields(tmp_path: Path) -> None:
    results = tmp_path / "results"
    bad_record = _record("split", 0, 0.0, 0.01)
    bad_record.pop("base_model_fingerprint")
    bad_record.pop("divergence_heldout")
    _write_records(results, [bad_record])

    report = build_result_provenance_report(results, tmp_path / "result_provenance.csv")

    assert not report["passed"].all()
    assert (
        "base_model_fingerprint:1"
        in report.loc[
            report["check_id"] == "result_record_version_and_model_provenance",
            "missing_fields",
        ].item()
    )
    assert (
        "divergence_heldout:1"
        in report.loc[
            report["check_id"] == "result_record_metrics_and_c2st",
            "missing_fields",
        ].item()
    )
    with pytest.raises(ValueError, match="result provenance audit failed"):
        assert_result_provenance_pass(results, tmp_path / "result_provenance_assert.csv")


def test_result_provenance_repair_fills_only_derived_fields(tmp_path: Path) -> None:
    results = tmp_path / "results"
    old_record = _record("split", 0, 0.0, 0.01)
    old_record.pop("divergence_heldout")
    old_record.pop("divergence_heldout_eval_n")
    old_record.pop("latency_warmup")
    old_record.pop("latency_repeats")
    proxy_record = _record("mscp", 1, 0.5, -0.01)
    proxy_record.update(
        {
            "cell_id": "proxy_cell",
            "divergence_estimator_id": "temporal_smoke_proxy",
            "divergence_sample_n": 19,
        }
    )
    proxy_record.pop("divergence_heldout")
    proxy_record.pop("divergence_heldout_eval_n")
    _write_records(results, [old_record, proxy_record])

    repair = repair_missing_derived_result_provenance(results)
    report = assert_result_provenance_pass(results, tmp_path / "result_provenance.csv")
    repaired_records = [
        pd.read_json(path, typ="series").to_dict() for path in results.glob("*.json")
    ]

    assert int(repair["updated_record_count"].sum()) == 6
    assert report["passed"].all()
    assert any(record["divergence_heldout"] is False for record in repaired_records)
    assert any(record["divergence_heldout_eval_n"] == 0 for record in repaired_records)


def test_result_provenance_cli_writes_report(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_records(results, [_record("split", 0, 0.0, 0.01)])
    output = tmp_path / "result_provenance.csv"

    assert (
        main(
            [
                "result-provenance",
                "--results",
                str(results),
                "--output",
                str(output),
                "--assert-pass",
            ]
        )
        == 0
    )

    assert pd.read_csv(output)["passed"].all()


def test_pilot_compute_report_summarizes_records(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_records(results, _positive_records())
    report = build_pilot_compute_report(results, tmp_path / "pilot_compute.csv")
    row = report.iloc[0]
    assert int(row["result_count"]) == len(_positive_records())
    assert row["methods"] == "split;weighted_oracle"
    assert int(row["seed_count"]) == 3
    assert float(row["runtime_total_s"]) > 0.0
    assert int(row["latency_measured_record_count"]) == len(_positive_records())
    assert row["tiers"] == "synthetic"
    assert set(str(row["missing_required_tiers"]).split(";")) == {
        "tabular",
        "vision",
        "temporal",
    }
    assert float(row["peak_memory_mb_max"]) > 0.0
    assert int(row["peak_memory_measured_record_count"]) == len(_positive_records())
    assert float(row["cache_size_mb_total"]) == 64.0 * len(_positive_records())
    assert int(row["cache_size_measured_record_count"]) == len(_positive_records())


def test_related_work_note_contains_gate_status(tmp_path: Path) -> None:
    path = build_related_work_note(tmp_path / "related_work.md", sweep_date="2026-06-12")
    text = path.read_text(encoding="utf-8")
    assert "Status: current" in text
    assert "Sweep date: 2026-06-12" in text
    assert "lr_qr" in text
    assert "torchcp" in text
    assert "puncc" in text
    assert "fortuna" in text
    assert "pseudo_calibrated_shift" in text
    assert "covid_shift_natural_experiment" in text
    assert "missingness_aware_cross_hospital" in text
    assert "unknown_subpopulation_shift" in text
    assert "levy_prokhorov_shift" in text
    assert "weight_clipping_covariate_shift" in text
    assert "dasc_streaming_drift" in text
    assert "Current sweep conclusion:" in text


def test_related_work_cli_accepts_sweep_date(tmp_path: Path) -> None:
    output = tmp_path / "related_work.md"

    assert (
        main(
            [
                "related-work",
                "--output",
                str(output),
                "--sweep-date",
                "2026-06-17",
            ]
        )
        == 0
    )

    text = output.read_text(encoding="utf-8")
    assert "Sweep date: 2026-06-17" in text
    assert "pseudo_calibrated_shift" in text


def test_reproducibility_statement_records_harness_boundary(tmp_path: Path) -> None:
    path = build_reproducibility_statement(
        tmp_path / "reproducibility_statement.md",
        statement_date="2026-06-15",
        active_environment="des_knn",
        command_prefix="conda run -n des_knn",
    )
    text = path.read_text(encoding="utf-8")
    assert "Reproducibility Status:" in text
    assert "## Environment" in text
    assert "## Regeneration Commands" in text
    assert "## Optional External QA" in text
    assert "split-audit --splits configs/splits --splits coverstress/datasets/splits" in text
    assert "package-build --output package_build_report.md" in text
    assert "result-provenance --results results" in text
    assert "Result-provenance artifact:" in text
    assert "manuscript-summary --output manuscript_summary.md" in text
    assert "claim-ledger --output tables/p10_claim_ledger_current.csv" in text
    assert "clean-machine-handoff --output clean_machine_handoff.md" in text
    assert "clean-machine-availability --output clean_machine_availability.md" in text
    assert "clean-machine-source-manifest" in text
    assert "Optional clean-machine source manifest:" in text
    assert "release-bundle --manifest-output tables/p10_release_bundle_manifest.csv" in text
    assert text.index("release-bundle --manifest-output") < text.index(
        "## Optional External QA"
    )
    optional_section = text.split("## Optional External QA", maxsplit=1)[1]
    assert optional_section.index("clean-machine-availability --output") < optional_section.index(
        "clean-machine-source-manifest --output"
    )
    assert "Release-bundle preflight artifact:" in text
    assert "Manuscript claim-ledger artifact:" in text
    assert "Optional clean-machine handoff artifact:" in text
    assert "package_build_report.md" in text
    assert "coverstress.cli claim-gate" in text
    assert "clean-env-rebuild" in text
    assert text.index("manuscript-summary --output manuscript_summary.md") < text.index(
        "claim-ledger --output tables/p10_claim_ledger_current.csv"
    )
    assert text.index("claim-ledger --output tables/p10_claim_ledger_current.csv") < text.index(
        "manuscript-claim-audit"
    )
    assert text.index("manuscript-claim-audit") < text.index("clean-env-rebuild")
    clean_rebuild_index = optional_section.index("clean-rebuild --output clean_rebuild.md")
    checklist_index = optional_section.index(
        "implementation-checklist --output tables/p10_implementation_checklist_current.csv"
    )
    claim_gate_index = optional_section.rindex(
        "claim-gate --output tables/p10_claim_gate_current.csv --assert-pass"
    )
    assert clean_rebuild_index < checklist_index
    assert optional_section.index(
        "implementation-checklist --output tables/p10_implementation_checklist_current.csv"
    ) < claim_gate_index
    assert optional_section.rindex(
        "claim-gate --output tables/p10_claim_gate_current.csv --assert-pass"
    ) < (
        optional_section.index("clean-machine-evidence --root .")
    )
    assert "Optional clean-machine evidence report:" in text
    assert "tables/p10_clean_machine_evidence_current.csv --assert-pass" in text
    assert "not required for interpreting the preliminary manuscript results" in text
    assert "supporting installability evidence, not clean-machine certification" in text
    assert "clean_rebuild.md" in text
    assert "Verification scope: clean-machine" in text
    assert "host run metadata" in text
    assert "Strict release/full-reproduction gates may remain incomplete" in text


def test_reproducibility_statement_cli_writes_markdown(tmp_path: Path) -> None:
    output = tmp_path / "statement.md"
    assert (
        main(
            [
                "reproducibility-statement",
                "--output",
                str(output),
                "--statement-date",
                "2026-06-15",
            ]
        )
        == 0
    )
    text = output.read_text(encoding="utf-8")
    assert "Statement date: 2026-06-15" in text
    assert "tables/p10_claim_gate_current.csv" in text


def test_clean_machine_handoff_records_external_contract(tmp_path: Path) -> None:
    path = build_clean_machine_handoff(
        tmp_path / "clean_machine_handoff.md",
        handoff_date="2026-06-15",
        env_name="des_knn",
        expected_python="3.12",
        timeout_s=123,
    )
    text = path.read_text(encoding="utf-8")

    assert "Status: optional_external_qa_ready" in text
    assert "Clean machine verified here: false" in text
    assert "not a paper experiment" in text
    assert "conda env create -n des_knn -f environment.lock.yml" in text
    assert "clean-machine-availability --output clean_machine_availability.md" in text
    assert text.index("clean-machine-availability --output") < text.index(
        "release-bundle --manifest-output"
    )
    assert "release-bundle --manifest-output tables/p10_release_bundle_manifest.csv" in text
    assert "release_bundle.md --create-archive" in text
    assert "clean-machine-source-manifest" in text
    assert "--assert-handoff-ready" in text
    assert "--assert-clone-ready" not in text
    assert "external release archive" in text
    assert "scripts/run_clean_machine_handoff.sh --archive" in text
    assert "records `clean-machine-availability` before rebuilding" in text
    assert "`--skip-env-create` is local-debug only" in text
    assert "scripts/run_clean_machine_remote_handoff.sh --host <vm-host>" in text
    assert "--pull-artifacts-dir returned_clean_machine_artifacts" in text
    assert "copies the returned clean-host reports and gate CSVs" in text
    assert "Add `--dry-run` to the optional SSH command" in text
    assert "--run-local-checks --timeout-s 123 --clean-machine-verified" in text
    assert text.index("clean-rebuild --output clean_rebuild.md") < text.index(
        "implementation-checklist --output tables/p10_implementation_checklist_current.csv"
    )
    assert text.index(
        "implementation-checklist --output tables/p10_implementation_checklist_current.csv"
    ) < text.index("claim-gate --output tables/p10_claim_gate_current.csv --assert-pass")
    assert text.index("claim-gate --output tables/p10_claim_gate_current.csv --assert-pass") < (
        text.index("clean-machine-evidence --root .")
    )
    assert "tables/p10_clean_machine_evidence_current.csv --assert-pass" in text
    assert "Clean machine verified: true" in text
    assert "Do not edit `clean_rebuild.md` by hand" in text
    assert "separate from the preliminary manuscript result readback" in text


def test_clean_machine_handoff_script_records_archive_contract() -> None:
    script = Path("scripts/run_clean_machine_handoff.sh")
    text = script.read_text(encoding="utf-8")

    assert script.exists()
    assert script.stat().st_mode & 0o111
    subprocess.run(["bash", "-n", str(script)], check=True, capture_output=True)
    assert "coverstress_release_bundle.tar.gz" in text
    assert "clean-machine-availability" in text
    assert text.index("clean-machine-availability") < text.index(
        "release-bundle"
    )
    assert "--assert-handoff-ready" in text
    assert "clean-rebuild" in text
    assert "--skip-env-create" in text
    assert "does not mark clean-rebuild as clean-machine verified" in text
    assert "--clean-machine-verified" in text
    assert "implementation-checklist" in text
    assert text.index("clean-rebuild") < text.index("implementation-checklist")
    assert text.index("implementation-checklist") < text.index("claim-gate")
    assert text.index("claim-gate") < text.index("clean-machine-evidence")
    assert "tables/p10_clean_machine_evidence_current.csv" in text
    assert "grep -q \"Status: pass\" clean_rebuild.md" in text
    assert "grep -q \"Clean machine verified: true\" clean_rebuild.md" in text
    assert "grep -q \"Verification scope: \\`clean-machine\\`\" clean_rebuild.md" in text


def test_clean_machine_remote_handoff_script_records_vm_contract() -> None:
    script = Path("scripts/run_clean_machine_remote_handoff.sh")
    text = script.read_text(encoding="utf-8")

    assert script.exists()
    assert script.stat().st_mode & 0o111
    subprocess.run(["bash", "-n", str(script)], check=True, capture_output=True)
    assert "--host HOST" in text
    assert "--dry-run" in text
    assert "--pull-artifacts-dir DIR" in text
    assert "rsync -a" in text
    assert "ssh -p" in text
    assert "conda env create -n \"$ENV_NAME\"" in text
    assert "clean-machine-availability" in text
    assert "--assert-handoff-ready" in text
    assert "--clean-machine-verified" in text
    assert "--skip-env-create" not in text
    assert "claim-gate" in text
    assert "clean-machine-evidence" in text
    assert text.index("claim-gate") < text.index("clean-machine-evidence")
    assert "Pulled clean-machine artifacts into" in text
    assert "tables/p10_claim_gate_current.csv" in text
    assert "tables/p10_clean_machine_evidence_current.csv" in text
    assert "grep -q \"Status: pass\" clean_rebuild.md" in text


def test_clean_machine_remote_handoff_script_dry_run_is_local_only(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "coverstress_release_bundle.tar.gz"
    archive.write_bytes(b"fake archive")

    completed = subprocess.run(
        [
            "bash",
            "scripts/run_clean_machine_remote_handoff.sh",
            "--host",
            "clean-vm.invalid",
            "--archive",
            str(archive),
            "--pull-artifacts-dir",
            str(tmp_path / "returned_artifacts"),
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Remote clean-machine handoff dry run" in completed.stdout
    assert str(archive) in completed.stdout
    assert "clean-vm.invalid" in completed.stdout
    assert str(tmp_path / "returned_artifacts") in completed.stdout
    assert "clean-rebuild --run-local-checks --clean-machine-verified" in (
        completed.stdout
    )
    assert "clean-machine-evidence --assert-pass" in completed.stdout
    assert "Planned pull-back" in completed.stdout
    assert "clean-machine-evidence --root" in completed.stdout


def test_clean_machine_handoff_cli_writes_markdown(tmp_path: Path) -> None:
    output = tmp_path / "clean_machine_handoff.md"

    assert (
        main(
            [
                "clean-machine-handoff",
                "--output",
                str(output),
                "--handoff-date",
                "2026-06-15",
            ]
        )
        == 0
    )

    text = output.read_text(encoding="utf-8")
    assert "QA date: 2026-06-15" in text
    assert "claim-gate --output tables/p10_claim_gate_current.csv --assert-pass" in text


def test_clean_machine_source_manifest_reports_git_publishability(
    tmp_path: Path,
) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    (tmp_path / "tracked.txt").write_text("tracked\n", encoding="utf-8")
    (tmp_path / "untracked.txt").write_text("untracked\n", encoding="utf-8")
    (tmp_path / "ignored.txt").write_text("ignored\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", ".gitignore", "tracked.txt"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )

    manifest, summary = build_clean_machine_source_manifest(
        tmp_path / "source_manifest.csv",
        summary_output=tmp_path / "source_manifest.md",
        root=tmp_path,
        required_paths=("tracked.txt", "untracked.txt", "ignored.txt", "missing.txt"),
    )

    rows = pd.read_csv(manifest).set_index("path")
    assert bool(rows.loc["tracked.txt", "clone_ready"])
    assert not bool(rows.loc["untracked.txt", "clone_ready"])
    assert not bool(rows.loc["ignored.txt", "clone_ready"])
    assert not bool(rows.loc["missing.txt", "clone_ready"])
    assert rows.loc["tracked.txt", "reason"] == "all_files_tracked"
    assert rows.loc["untracked.txt", "reason"] == "no_tracked_files_for_required_path"
    assert rows.loc["ignored.txt", "ignored_count"] == 1
    assert summary is not None
    assert "Status: not_clone_ready" in summary.read_text(encoding="utf-8")

    with pytest.raises(AssertionError, match="not clone-ready"):
        assert_clean_machine_source_manifest_pass(manifest)


def test_clean_machine_source_manifest_labels_release_artifact_paths(
    tmp_path: Path,
) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "record.json").write_text("{}", encoding="utf-8")

    manifest, summary = build_clean_machine_source_manifest(
        tmp_path / "source_manifest.csv",
        summary_output=tmp_path / "source_manifest.md",
        root=tmp_path,
        required_paths=("results",),
    )

    row = pd.read_csv(manifest).iloc[0]
    assert row["path_role"] == "release_artifact"
    assert row["delivery_requirement"] == "git_or_external_archive"
    assert row["reason"] == "release_artifact_requires_git_tracking_or_archive"
    assert summary is not None
    summary_text = summary.read_text(encoding="utf-8")
    assert "role=release_artifact" in summary_text
    assert "external archive" in summary_text


def test_clean_machine_source_manifest_handoff_ready_with_release_bundle(
    tmp_path: Path,
) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "source.txt").write_text("tracked\n", encoding="utf-8")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "record.json").write_text("{}", encoding="utf-8")
    subprocess.run(
        ["git", "add", "source.txt"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    bundle, _, _ = build_release_bundle_manifest(
        tmp_path / "release_bundle.csv",
        summary_output=tmp_path / "release_bundle.md",
        archive_output=tmp_path / "bundle.tar.gz",
        root=tmp_path,
        include_paths=("results",),
        create_archive=True,
    )

    manifest, summary = build_clean_machine_source_manifest(
        tmp_path / "source_manifest.csv",
        summary_output=tmp_path / "source_manifest.md",
        release_bundle_manifest=bundle,
        root=tmp_path,
        required_paths=("source.txt", "results"),
    )

    rows = pd.read_csv(manifest).set_index("path")
    assert bool(rows.loc["source.txt", "clone_ready"])
    assert not bool(rows.loc["results", "clone_ready"])
    assert bool(rows.loc["source.txt", "handoff_ready"])
    assert bool(rows.loc["results", "handoff_ready"])
    assert (
        rows.loc["results", "handoff_reason"]
        == "release_artifact_covered_by_release_archive"
    )
    assert summary is not None
    summary_text = summary.read_text(encoding="utf-8")
    assert "Handoff status: handoff_ready" in summary_text
    assert "Verification scope: clean-machine" in summary_text
    assert "host run metadata" in summary_text

    with pytest.raises(AssertionError, match="not clone-ready"):
        assert_clean_machine_source_manifest_pass(manifest)
    assert_clean_machine_source_manifest_handoff_ready(manifest)


def test_clean_machine_source_manifest_rejects_archive_with_bundle_manifest(
    tmp_path: Path,
) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "record.json").write_text("{}", encoding="utf-8")
    (tmp_path / "tables").mkdir()
    manifest_path = tmp_path / "tables" / "p10_release_bundle_manifest.csv"
    manifest_path.write_text("stale\n", encoding="utf-8")
    archive_path = tmp_path / "bundle.tar.gz"
    with tarfile.open(archive_path, mode="w:gz") as archive:
        archive.add(tmp_path / "results" / "record.json", arcname="results/record.json")
        archive.add(manifest_path, arcname="tables/p10_release_bundle_manifest.csv")
    archive_sha256 = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    manifest_path.write_text(
        "path,status,reason,file_count,archive_created,archive_path,"
        "archive_size_bytes,archive_sha256\n"
        f"results,pass,included,1,true,bundle.tar.gz,"
        f"{archive_path.stat().st_size},{archive_sha256}\n",
        encoding="utf-8",
    )

    source_manifest, summary = build_clean_machine_source_manifest(
        tmp_path / "source_manifest.csv",
        summary_output=tmp_path / "source_manifest.md",
        release_bundle_manifest=manifest_path,
        root=tmp_path,
        required_paths=("results",),
    )

    row = pd.read_csv(source_manifest).iloc[0]
    assert not bool(row["handoff_ready"])
    assert row["handoff_reason"] == "release_artifact_bundle_manifest_without_archive"
    assert summary is not None
    assert "Handoff status: not_handoff_ready" in summary.read_text(encoding="utf-8")
    with pytest.raises(AssertionError, match="not handoff-ready"):
        assert_clean_machine_source_manifest_handoff_ready(source_manifest)


def test_clean_machine_source_manifest_source_path_handoff_ready_from_archive(
    tmp_path: Path,
) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "source.txt").write_text("untracked but archived\n", encoding="utf-8")
    bundle, _, _ = build_release_bundle_manifest(
        tmp_path / "release_bundle.csv",
        summary_output=tmp_path / "release_bundle.md",
        archive_output=tmp_path / "bundle.tar.gz",
        root=tmp_path,
        include_paths=("source.txt",),
        create_archive=True,
    )

    manifest, _ = build_clean_machine_source_manifest(
        tmp_path / "source_manifest.csv",
        summary_output=tmp_path / "source_manifest.md",
        release_bundle_manifest=bundle,
        root=tmp_path,
        required_paths=("source.txt",),
    )

    row = pd.read_csv(manifest).iloc[0]
    assert not bool(row["clone_ready"])
    assert bool(row["handoff_ready"])
    assert row["reason"] == "no_tracked_files_for_required_path"
    assert row["handoff_reason"] == "source_covered_by_release_archive"
    assert_clean_machine_source_manifest_handoff_ready(manifest)


def test_clean_machine_source_manifest_cli_writes_report(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "tracked.txt").write_text("tracked\n", encoding="utf-8")
    subprocess.run(
        ["git", "add", "tracked.txt"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    manifest = tmp_path / "source_manifest.csv"
    summary = tmp_path / "source_manifest.md"

    assert (
        main(
            [
                "clean-machine-source-manifest",
                "--root",
                str(tmp_path),
                "--output",
                str(manifest),
                "--summary-output",
                str(summary),
                "--required-path",
                "tracked.txt",
                "--assert-clone-ready",
            ]
        )
        == 0
    )

    assert "Status: clone_ready" in summary.read_text(encoding="utf-8")


def test_clean_machine_source_manifest_cli_asserts_handoff_ready_with_bundle(
    tmp_path: Path,
) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "source.txt").write_text("tracked\n", encoding="utf-8")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "record.json").write_text("{}", encoding="utf-8")
    subprocess.run(
        ["git", "add", "source.txt"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    bundle = tmp_path / "release_bundle.csv"
    assert (
        main(
            [
                "release-bundle",
                "--root",
                str(tmp_path),
                "--manifest-output",
                str(bundle),
                "--summary-output",
                str(tmp_path / "release_bundle.md"),
                "--archive-output",
                str(tmp_path / "bundle.tar.gz"),
                "--include-path",
                "results",
                "--create-archive",
                "--assert-pass",
            ]
        )
        == 0
    )

    assert (
        main(
            [
                "clean-machine-source-manifest",
                "--root",
                str(tmp_path),
                "--output",
                str(tmp_path / "source_manifest.csv"),
                "--summary-output",
                str(tmp_path / "source_manifest.md"),
                "--release-bundle-manifest",
                str(bundle),
                "--required-path",
                "source.txt",
                "--required-path",
                "results",
                "--assert-handoff-ready",
            ]
        )
        == 0
    )


def test_clean_machine_evidence_markdown_is_default_handoff_source_path() -> None:
    assert "clean_machine_evidence.md" in DEFAULT_CLEAN_MACHINE_SOURCE_PATHS
    assert "clean_machine_evidence.md" in DEFAULT_RELEASE_BUNDLE_PATHS


def test_release_bundle_manifest_inventories_packageable_paths(tmp_path: Path) -> None:
    (tmp_path / "coverstress").mkdir()
    (tmp_path / "coverstress" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "record.json").write_text("{}", encoding="utf-8")
    manifest = tmp_path / "release_bundle.csv"
    summary = tmp_path / "release_bundle.md"

    manifest_path, summary_path, archive_path = build_release_bundle_manifest(
        manifest,
        summary_output=summary,
        archive_output=tmp_path / "bundle.tar.gz",
        root=tmp_path,
        include_paths=("coverstress", "results"),
    )

    frame = pd.read_csv(manifest_path).set_index("path")
    assert_release_bundle_manifest_pass(manifest_path)
    assert frame.loc["coverstress", "path_role"] == "source"
    assert frame.loc["results", "path_role"] == "release_artifact"
    assert int(frame.loc["results", "file_count"]) == 1
    assert not bool(frame.loc["results", "archive_created"])
    assert archive_path is None
    assert summary_path is not None
    summary_text = summary_path.read_text(encoding="utf-8")
    assert "Status: pass" in summary_text
    assert "Verification scope: clean-machine" in summary_text
    assert "host run metadata" in summary_text


def test_release_bundle_manifest_can_create_archive(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("readme\n", encoding="utf-8")
    (tmp_path / "clean_machine_evidence.md").write_text("Status: fail\n", encoding="utf-8")
    (tmp_path / "tables").mkdir()
    (tmp_path / "tables" / "table.csv").write_text("x\n1\n", encoding="utf-8")
    (tmp_path / "tables" / "p10_release_bundle_manifest.csv").write_text(
        "stale\n",
        encoding="utf-8",
    )
    archive = tmp_path / "bundle.tar.gz"

    manifest_path, _, archive_path = build_release_bundle_manifest(
        tmp_path / "tables" / "p10_release_bundle_manifest.csv",
        summary_output=tmp_path / "release_bundle.md",
        archive_output=archive,
        root=tmp_path,
        include_paths=("README.md", "tables", "clean_machine_evidence.md"),
        create_archive=True,
    )

    assert archive_path == archive
    frame = pd.read_csv(manifest_path)
    assert frame["archive_created"].map(bool).all()
    assert set(frame["archive_path"]) == {archive.as_posix()}
    assert (frame["archive_size_bytes"] > 0).all()
    assert set(frame["archive_sha256"]) == {hashlib.sha256(archive.read_bytes()).hexdigest()}
    assert int(frame.loc[frame["path"] == "tables", "file_count"].iloc[0]) == 1
    with tarfile.open(archive, mode="r:gz") as handle:
        assert sorted(handle.getnames()) == [
            "README.md",
            "clean_machine_evidence.md",
            "tables/table.csv",
        ]


def test_release_bundle_archive_ready_rejects_hash_mismatch(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("readme\n", encoding="utf-8")
    manifest_path, _, archive_path = build_release_bundle_manifest(
        tmp_path / "release_bundle.csv",
        summary_output=tmp_path / "release_bundle.md",
        archive_output=tmp_path / "bundle.tar.gz",
        root=tmp_path,
        include_paths=("README.md",),
        create_archive=True,
    )
    assert archive_path is not None
    frame = pd.read_csv(manifest_path)
    frame.loc[:, "archive_sha256"] = "0" * 64
    frame.to_csv(manifest_path, index=False)

    with pytest.raises(AssertionError, match="archive is not ready"):
        assert_release_bundle_archive_ready(manifest_path, root=tmp_path)


def test_release_bundle_cli_writes_manifest(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("readme\n", encoding="utf-8")
    manifest = tmp_path / "release_bundle.csv"
    summary = tmp_path / "release_bundle.md"

    assert (
        main(
            [
                "release-bundle",
                "--root",
                str(tmp_path),
                "--manifest-output",
                str(manifest),
                "--summary-output",
                str(summary),
                "--include-path",
                "README.md",
                "--assert-pass",
            ]
        )
        == 0
    )

    assert "Status: pass" in summary.read_text(encoding="utf-8")


def test_implementation_checklist_reports_release_blockers(tmp_path: Path) -> None:
    frame = build_implementation_checklist_report(tmp_path / "implementation_checklist.csv")
    assert "clean_machine_rebuild" in set(frame["check_id"])
    assert "clean_machine_source_manifest" in set(frame["check_id"])
    assert "release_bundle_archive" in set(frame["check_id"])
    assert "environment_and_record_provenance" in set(frame["check_id"])
    assert "execution_coverage_complete" in set(frame["check_id"])
    assert "current_artifacts_manifest" in set(frame["check_id"])
    assert "clean_environment_preflight" in set(frame["check_id"])
    assert "installable_package_distribution" in set(frame["check_id"])
    assert {"check_id", "guide_item", "passed", "status", "reason", "evidence"}.issubset(
        frame.columns
    )
    assert (tmp_path / "implementation_checklist.csv").exists()


def test_implementation_checklist_rejects_bad_release_bundle_archive(
    tmp_path: Path,
) -> None:
    release_bundle = tmp_path / "release_bundle.csv"
    release_bundle.write_text(
        "path,status,reason,file_count,archive_created,archive_path,"
        "archive_size_bytes,archive_sha256\n"
        "results,pass,included,1,true,missing.tar.gz,1,abc\n",
        encoding="utf-8",
    )

    frame = build_implementation_checklist_report(
        tmp_path / "implementation_checklist.csv",
        artifacts={"release_bundle": release_bundle},
    )
    row = frame.loc[frame["check_id"] == "release_bundle_archive"].iloc[0]

    assert bool(row["passed"]) is False
    assert row["reason"] == "release_bundle_archive_missing_or_invalid"


def test_implementation_checklist_rejects_not_clone_ready_source_manifest(
    tmp_path: Path,
) -> None:
    source_manifest = tmp_path / "source_manifest.csv"
    source_manifest.write_text(
        "path,clone_ready,status,reason\n"
        "results,false,fail,no_tracked_files_for_required_path\n",
        encoding="utf-8",
    )

    frame = build_implementation_checklist_report(
        tmp_path / "implementation_checklist.csv",
        artifacts={"clean_machine_source_manifest": source_manifest},
    )
    row = frame.loc[frame["check_id"] == "clean_machine_source_manifest"].iloc[0]

    assert bool(row["passed"]) is False
    assert row["reason"] == "clean_machine_source_manifest_not_clone_ready"


def test_implementation_checklist_accepts_handoff_ready_source_manifest(
    tmp_path: Path,
) -> None:
    source_manifest = tmp_path / "source_manifest.csv"
    source_manifest.write_text(
        "path,path_role,clone_ready,handoff_ready,status,reason,handoff_reason\n"
        "source.txt,source,true,true,pass,all_files_tracked,all_files_tracked\n"
        "results,release_artifact,false,true,fail,"
        "release_artifact_requires_git_tracking_or_archive,"
        "release_artifact_covered_by_release_archive\n",
        encoding="utf-8",
    )

    frame = build_implementation_checklist_report(
        tmp_path / "implementation_checklist.csv",
        artifacts={"clean_machine_source_manifest": source_manifest},
    )
    row = frame.loc[frame["check_id"] == "clean_machine_source_manifest"].iloc[0]

    assert bool(row["passed"]) is True
    assert row["reason"] == "clean_machine_source_manifest_handoff_ready"


def test_implementation_checklist_rejects_not_handoff_ready_source_manifest(
    tmp_path: Path,
) -> None:
    source_manifest = tmp_path / "source_manifest.csv"
    source_manifest.write_text(
        "path,path_role,clone_ready,handoff_ready,status,reason,handoff_reason\n"
        "source.txt,source,false,false,fail,"
        "no_tracked_files_for_required_path,source_path_not_git_tracked\n"
        "results,release_artifact,false,true,fail,"
        "release_artifact_requires_git_tracking_or_archive,"
        "release_artifact_covered_by_bundle_manifest\n",
        encoding="utf-8",
    )

    frame = build_implementation_checklist_report(
        tmp_path / "implementation_checklist.csv",
        artifacts={"clean_machine_source_manifest": source_manifest},
    )
    row = frame.loc[frame["check_id"] == "clean_machine_source_manifest"].iloc[0]

    assert bool(row["passed"]) is False
    assert row["reason"] == "clean_machine_source_manifest_not_handoff_ready"


def test_implementation_checklist_rejects_incomplete_execution_coverage(
    tmp_path: Path,
) -> None:
    coverage = tmp_path / "execution_coverage.csv"
    coverage.write_text(
        "cell_count,observed_cell_count,execution_status\n100,99,partial\n",
        encoding="utf-8",
    )

    frame = build_implementation_checklist_report(
        tmp_path / "implementation_checklist.csv",
        artifacts={"execution_coverage": coverage},
    )
    row = frame.loc[frame["check_id"] == "execution_coverage_complete"].iloc[0]

    assert bool(row["passed"]) is False
    assert row["reason"] == "execution_coverage_incomplete_or_malformed"


def test_implementation_checklist_tracks_clean_env_preflight_separately(
    tmp_path: Path,
) -> None:
    clean_env_results = run_clean_rebuild_checks(
        ('python -c "print(\'clean env ok\')"',),
        cwd=tmp_path,
        timeout_s=30,
    )
    clean_env = build_clean_environment_rebuild_report(
        tmp_path / "clean_environment_rebuild.md",
        command_results=clean_env_results,
    )
    local_rebuild = build_clean_rebuild_report(tmp_path / "clean_rebuild.md")

    frame = build_implementation_checklist_report(
        tmp_path / "implementation_checklist.csv",
        artifacts={
            "clean_environment_rebuild": clean_env,
            "clean_rebuild": local_rebuild,
        },
    )
    clean_env_row = frame.loc[frame["check_id"] == "clean_environment_preflight"].iloc[0]
    clean_machine_row = frame.loc[frame["check_id"] == "clean_machine_rebuild"].iloc[0]

    assert bool(clean_env_row["passed"]) is True
    assert clean_env_row["reason"] == "clean_environment_preflight_passed"
    assert bool(clean_machine_row["passed"]) is False
    assert clean_machine_row["reason"] == "clean_rebuild_not_clean_machine_verified"


def test_implementation_checklist_rejects_bad_clean_env_preflight(
    tmp_path: Path,
) -> None:
    bad_clean_env = tmp_path / "clean_environment_rebuild.md"
    bad_clean_env.write_text(
        "# Clean Environment Rebuild Report\n\n"
        "Status: pass\n"
        "Clean machine verified: true\n",
        encoding="utf-8",
    )

    frame = build_implementation_checklist_report(
        tmp_path / "implementation_checklist.csv",
        artifacts={"clean_environment_rebuild": bad_clean_env},
    )
    row = frame.loc[frame["check_id"] == "clean_environment_preflight"].iloc[0]

    assert bool(row["passed"]) is False
    assert row["reason"] == "clean_environment_preflight_missing_or_failed"


def test_implementation_checklist_cli_writes_csv(tmp_path: Path) -> None:
    output = tmp_path / "implementation_checklist.csv"
    assert main(["implementation-checklist", "--output", str(output)]) == 0
    frame = pd.read_csv(output)
    assert not frame.empty
    assert "reproducibility_statement" in set(frame["check_id"])


def test_clean_rebuild_report_distinguishes_local_and_clean_machine(tmp_path: Path) -> None:
    local_path = build_clean_rebuild_report(tmp_path / "clean_rebuild_local.md")
    local_text = local_path.read_text(encoding="utf-8")
    assert "Status: local-pass" in local_text
    assert "Clean machine verified: false" in local_text
    assert "## Run Metadata" in local_text
    assert "Verification scope: `local-only`" in local_text
    assert "Host fingerprint:" in local_text

    pass_path = build_clean_rebuild_report(
        tmp_path / "clean_rebuild_pass.md",
        status="pass",
        clean_machine_verified=True,
    )
    pass_text = pass_path.read_text(encoding="utf-8")
    assert "Status: pass" in pass_text
    assert "Clean machine verified: true" in pass_text
    assert "Verification scope: `clean-machine`" in pass_text
    assert "Host fingerprint:" in pass_text


def _write_clean_machine_evidence_csvs(root: Path, *, passing: bool = True) -> None:
    tables = root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "check_id": "clean_machine_rebuild",
                "passed": passing,
                "status": "pass" if passing else "fail",
                "reason": "ok" if passing else "clean_rebuild_not_clean_machine_verified",
            }
        ]
    ).to_csv(tables / "p10_implementation_checklist_current.csv", index=False)
    pd.DataFrame(
        [
            {
                "artifact_key": "clean_rebuild",
                "passed": passing,
                "status": "pass" if passing else "fail",
                "reason": "ok" if passing else "clean_rebuild:missing_pass_status",
            }
        ]
    ).to_csv(tables / "p10_claim_gate_current.csv", index=False)
    pd.DataFrame(
        [
            {
                "path": "coverstress",
                "handoff_ready": passing,
                "handoff_reason": "all_files_tracked" if passing else "source_bundle_missing",
            }
        ]
    ).to_csv(tables / "p10_clean_machine_source_manifest.csv", index=False)


def _clean_machine_metadata() -> dict[str, str]:
    return {
        "generated_at_utc": "2026-06-15T00:00:00+00:00",
        "verification_scope": "clean-machine",
        "working_directory": "/tmp/coverstress_clean_machine",
        "python_executable": "/opt/conda/envs/des_knn/bin/python",
        "python_version": "3.12.12",
        "platform": "Linux-test",
        "machine": "x86_64",
        "host_fingerprint": "abc123def456",
    }


def test_clean_machine_evidence_report_accepts_returned_clean_host_artifacts(
    tmp_path: Path,
) -> None:
    root = tmp_path / "returned"
    root.mkdir()
    build_clean_rebuild_report(
        root / "clean_rebuild.md",
        status="pass",
        clean_machine_verified=True,
        run_metadata=_clean_machine_metadata(),
    )
    _write_clean_machine_evidence_csvs(root, passing=True)

    report, csv_path = build_clean_machine_evidence_report(
        tmp_path / "clean_machine_evidence.md",
        csv_output=tmp_path / "tables/p10_clean_machine_evidence_current.csv",
        root=root,
        generated_at_utc="2026-06-15T00:01:00+00:00",
    )
    frame = pd.read_csv(csv_path)

    assert report.exists()
    assert "Status: pass" in report.read_text(encoding="utf-8")
    assert set(frame["check_id"]) == {
        "clean_rebuild_report",
        "implementation_checklist",
        "claim_gate",
        "clean_machine_source_manifest",
    }
    assert frame["passed"].map(str).str.lower().eq("true").all()
    assert_clean_machine_evidence_pass(csv_path)


def test_clean_machine_evidence_report_rejects_local_only_rebuild(
    tmp_path: Path,
) -> None:
    root = tmp_path / "local_only"
    root.mkdir()
    build_clean_rebuild_report(root / "clean_rebuild.md")
    _write_clean_machine_evidence_csvs(root, passing=True)

    _, csv_path = build_clean_machine_evidence_report(
        tmp_path / "clean_machine_evidence.md",
        csv_output=tmp_path / "tables/p10_clean_machine_evidence_current.csv",
        root=root,
    )
    frame = pd.read_csv(csv_path)
    clean_rebuild = frame.loc[frame["check_id"] == "clean_rebuild_report"].iloc[0]

    assert bool(clean_rebuild["passed"]) is False
    assert "missing_status_pass" in clean_rebuild["reason"]
    assert "missing_clean_machine_verified_true" in clean_rebuild["reason"]
    assert "missing_clean_machine_scope" in clean_rebuild["reason"]
    with pytest.raises(AssertionError, match="clean_rebuild_report"):
        assert_clean_machine_evidence_pass(csv_path)


def test_clean_machine_evidence_cli_rejects_missing_required_artifacts(
    tmp_path: Path,
) -> None:
    output = tmp_path / "clean_machine_evidence.md"
    csv_output = tmp_path / "tables/p10_clean_machine_evidence_current.csv"

    assert main(
        [
            "clean-machine-evidence",
            "--root",
            str(tmp_path / "missing_returned_root"),
            "--output",
            str(output),
            "--csv-output",
            str(csv_output),
        ]
    ) == 0
    frame = pd.read_csv(csv_output)
    assert not frame["passed"].map(lambda value: str(value).lower() == "true").any()
    assert "missing_path" in set(frame["reason"])

    with pytest.raises(AssertionError, match="missing_path"):
        main(
            [
                "clean-machine-evidence",
                "--root",
                str(tmp_path / "missing_returned_root"),
                "--output",
                str(output),
                "--csv-output",
                str(csv_output),
                "--assert-pass",
            ]
        )


def test_clean_machine_availability_report_records_blocked_diagnostic(
    tmp_path: Path,
) -> None:
    results = (
        CleanRebuildCommandResult("command -v docker", 0, 0.01, stdout_tail="/usr/bin/docker"),
        CleanRebuildCommandResult(
            "docker version",
            1,
            0.02,
            stderr_tail="permission denied while trying to connect",
        ),
        CleanRebuildCommandResult("podman version", 127, 0.01, stderr_tail="not found"),
        CleanRebuildCommandResult("bwrap --version", 0, 0.01, stdout_tail="bubblewrap 0.9.0"),
        CleanRebuildCommandResult(
            "qemu-system-x86_64 --version",
            0,
            0.01,
            stdout_tail="QEMU emulator version 8.2.2",
        ),
        CleanRebuildCommandResult("command -v qemu-img", 0, 0.01, stdout_tail="/usr/bin/qemu-img"),
        CleanRebuildCommandResult("command -v ssh", 0, 0.01, stdout_tail="/usr/bin/ssh"),
    )

    path = build_clean_machine_availability_report(
        tmp_path / "clean_machine_availability.md",
        command_results=results,
        generated_at_utc="2026-06-15T00:00:00+00:00",
    )
    text = path.read_text(encoding="utf-8")

    assert "Status: blocked" in text
    assert "Clean machine verified: false" in text
    assert "Container runtime accessible: false" in text
    assert "Namespace isolation tool available: true" in text
    assert "VM binary available: true" in text
    assert "Remote handoff tool available: true" in text
    assert "permission denied while trying to connect" in text
    assert "not treated as clean-machine proof" in text
    assert "scripts/run_clean_machine_remote_handoff.sh" in text
    assert "clean_machine_handoff.md" in text
    assert "must not be used to satisfy" in text


def test_clean_machine_availability_report_never_certifies_clean_machine(
    tmp_path: Path,
) -> None:
    results = (
        CleanRebuildCommandResult("docker --context default version", 0, 0.01),
    )

    path = build_clean_machine_availability_report(
        tmp_path / "clean_machine_availability.md",
        command_results=results,
    )
    text = path.read_text(encoding="utf-8")

    assert "Status: container-runtime-accessible" in text
    assert "Container runtime accessible: true" in text
    assert "Clean machine verified: false" in text
    assert "\nStatus: pass\n" not in text


def test_clean_machine_availability_cli_writes_recorded_report(tmp_path: Path) -> None:
    output = tmp_path / "clean_machine_availability.md"

    assert main(["clean-machine-availability", "--output", str(output)]) == 0

    text = output.read_text(encoding="utf-8")
    assert "Status: recorded" in text
    assert "Clean machine verified: false" in text
    assert "docker --context default version" in text
    assert "qemu-system-x86_64 --version" in text
    assert "qemu-img --version" in text
    assert "command -v ssh" in text
    assert "command -v rsync" in text


def test_clean_machine_availability_default_probe_can_run_custom_command() -> None:
    results = run_clean_machine_availability_checks(
        ('python -c "print(\'probe ok\')"',),
        timeout_s=5,
    )

    assert len(results) == 1
    assert results[0].passed
    assert "probe ok" in results[0].stdout_tail
    assert "docker version" in CLEAN_MACHINE_AVAILABILITY_DEFAULT_COMMANDS
    assert "lxc version" in CLEAN_MACHINE_AVAILABILITY_DEFAULT_COMMANDS
    assert "bwrap --version" in CLEAN_MACHINE_AVAILABILITY_DEFAULT_COMMANDS
    assert "qemu-system-x86_64 --version" in CLEAN_MACHINE_AVAILABILITY_DEFAULT_COMMANDS
    assert "qemu-img --version" in CLEAN_MACHINE_AVAILABILITY_DEFAULT_COMMANDS
    assert "command -v ssh" in CLEAN_MACHINE_AVAILABILITY_DEFAULT_COMMANDS
    assert "command -v rsync" in CLEAN_MACHINE_AVAILABILITY_DEFAULT_COMMANDS


def test_clean_rebuild_default_commands_rebuild_release_artifacts() -> None:
    commands = "\n".join(CLEAN_REBUILD_DEFAULT_COMMANDS)

    assert "ruff check coverstress tests scripts" in commands
    assert "python -m pytest -q" in commands
    assert "python -m compileall coverstress scripts tests" in commands
    assert "scripts/download_datasets.py --list" in commands
    assert "package-build --output package_build_report.md" in commands
    assert "clean-machine-availability --output clean_machine_availability.md" in commands
    assert commands.index("clean-machine-availability --output") < commands.index(
        "release-bundle --manifest-output"
    )
    assert "manifest-audit --output tables/p10_manifest_audit_smoke.csv --assert-pass" in commands
    assert (
        "split-audit --splits configs/splits --splits coverstress/datasets/splits "
        "--output tables/p10_split_audit_smoke.csv --assert-pass"
    ) in commands
    assert (
        "environment-audit --output tables/p10_environment_audit_current.csv --assert-pass"
        in commands
    )
    assert "adapter-parity --output tables/p10_adapter_parity_smoke.csv --assert-pass" in commands
    assert (
        "method-numerical-reproduction "
        "--output tables/p10_method_numerical_reproduction_current.csv --assert-pass"
    ) in commands
    assert "method-source-audit --adapter-parity tables/p10_adapter_parity_smoke.csv" in commands
    assert "--numeric-evidence tables/p10_method_numerical_reproduction_current.csv" in commands
    assert (
        "method-headline-audit "
        "--method-source-audit tables/p10_method_source_audit_current.csv "
        "--output tables/p10_method_headline_reproduction_current.csv --assert-pass"
    ) in commands
    assert commands.index("method-source-audit") < commands.index("method-headline-audit")
    assert "related-work --output related_work.md --sweep-date 2026-06-17" in commands
    assert "release-bundle --manifest-output tables/p10_release_bundle_manifest.csv" in commands
    assert "release_bundle.md --create-archive" in commands
    assert "clean-machine-source-manifest" in commands
    assert "tables/p10_clean_machine_source_manifest.csv" in commands
    assert "clean-machine-handoff --output clean_machine_handoff.md" in commands
    assert (
        "implementation-checklist --output tables/p10_implementation_checklist_current.csv"
        in commands
    )
    assert (
        "result-provenance --results results "
        "--output tables/p10_result_record_provenance_current.csv --assert-pass"
        in commands
    )
    assert "current-artifacts --results results" in commands
    assert "python -W error::UserWarning -m coverstress.cli render-figures" in commands
    assert "render-figures --figure2-data figures/p10_figure2_current.csv" in commands
    assert "reproducibility-statement --output reproducibility_statement.md" in commands
    assert "manuscript-claim-audit --draft coverstress_paper_draft.md" in commands
    assert "--output tables/p10_manuscript_claim_audit_current.csv --assert-pass" in commands
    assert "manuscript-summary --output manuscript_summary.md" in commands
    assert "claim-ledger --output tables/p10_claim_ledger_current.csv" in commands
    assert "claim-gate --output tables/p10_claim_gate_current.csv" in commands


def test_clean_environment_default_commands_are_separate_from_claim_gate() -> None:
    commands = clean_environment_default_commands(include_create_env=True)
    joined = "\n".join(commands)

    assert "conda env create -n coverstress_py312 -f environment.lock.yml" in joined
    assert "conda run -n coverstress_py312 python -m pip install -e .[dev]" in joined
    assert "tables/p10_environment_audit_clean_env.csv" in joined
    assert "clean-rebuild --output clean_rebuild.md" not in joined


def test_package_build_default_commands_build_wheel_without_isolation() -> None:
    commands = package_build_default_commands(build_dir="build/package_audit")
    joined = "\n".join(commands)

    assert "python -m pip wheel . --no-deps --no-build-isolation" in joined
    assert "--wheel-dir build/package_audit" in joined


def test_package_build_report_records_wheel_metadata(tmp_path: Path) -> None:
    build_dir = tmp_path / "package_audit"
    build_dir.mkdir()
    wheel = build_dir / "coverstress-0.1.0-py3-none-any.whl"
    _write_fake_wheel(wheel)
    results = run_package_build_checks(
        ('python -c "print(\'package build ok\')"',),
        build_dir=build_dir,
        cwd=tmp_path,
        timeout_s=30,
    )

    path = build_package_build_report(
        tmp_path / "package_build_report.md",
        build_dir=build_dir,
        command_results=results,
        wheel_path=wheel,
    )
    text = path.read_text(encoding="utf-8")

    assert "Status: pass" in text
    assert "Metadata name: `coverstress`" in text
    assert "Requires-Python: `>=3.12`" in text
    assert "Contains CLI: true" in text
    assert "does not certify a clean-machine rebuild" in text


def test_package_build_report_rejects_bad_python_metadata(tmp_path: Path) -> None:
    build_dir = tmp_path / "package_audit"
    build_dir.mkdir()
    wheel = build_dir / "coverstress-0.1.0-py3-none-any.whl"
    _write_fake_wheel(wheel, requires_python=">=3.11")
    results = run_clean_rebuild_checks(('python -c "print(\'package build ok\')"',), cwd=tmp_path)

    path = build_package_build_report(
        tmp_path / "package_build_report.md",
        build_dir=build_dir,
        command_results=results,
        wheel_path=wheel,
    )
    text = path.read_text(encoding="utf-8")

    assert "Status: blocked" in text
    assert "Requires-Python: `>=3.11`" in text


def test_package_build_cli_writes_report(tmp_path: Path) -> None:
    build_dir = tmp_path / "package_audit"
    build_dir.mkdir()
    _write_fake_wheel(build_dir / "coverstress-0.1.0-py3-none-any.whl")
    output = tmp_path / "package_build_report.md"

    assert (
        main(
            [
                "package-build",
                "--output",
                str(output),
                "--build-dir",
                str(build_dir),
                "--run-checks",
                "--command",
                'python -c "print(\'package cli ok\')"',
            ]
        )
        == 0
    )
    text = output.read_text(encoding="utf-8")
    assert "Status: pass" in text
    assert "package cli ok" in text


def test_implementation_checklist_tracks_package_build_report(tmp_path: Path) -> None:
    build_dir = tmp_path / "package_audit"
    build_dir.mkdir()
    wheel = build_dir / "coverstress-0.1.0-py3-none-any.whl"
    _write_fake_wheel(wheel)
    results = run_clean_rebuild_checks(('python -c "print(\'package build ok\')"',), cwd=tmp_path)
    package_report = build_package_build_report(
        tmp_path / "package_build_report.md",
        build_dir=build_dir,
        command_results=results,
        wheel_path=wheel,
    )

    frame = build_implementation_checklist_report(
        tmp_path / "implementation_checklist.csv",
        artifacts={"package_build": package_report},
    )
    row = frame.loc[frame["check_id"] == "installable_package_distribution"].iloc[0]

    assert bool(row["passed"]) is True
    assert row["reason"] == "package_build_report_passed"


def test_implementation_checklist_requires_result_provenance_report(tmp_path: Path) -> None:
    env_report = tmp_path / "environment_audit.csv"
    provenance_report = tmp_path / "result_provenance.csv"
    pd.DataFrame([{"passed": True, "status": "pass"}]).to_csv(env_report, index=False)
    pd.DataFrame([{"passed": True, "status": "pass"}]).to_csv(
        provenance_report, index=False
    )

    frame = build_implementation_checklist_report(
        tmp_path / "implementation_checklist.csv",
        artifacts={
            "environment_audit": env_report,
            "result_provenance": provenance_report,
        },
    )
    row = frame.loc[frame["check_id"] == "environment_and_record_provenance"].iloc[0]
    assert bool(row["passed"]) is True
    assert row["reason"] == "environment_and_result_provenance_pass"

    provenance_report.unlink()
    frame = build_implementation_checklist_report(
        tmp_path / "implementation_checklist_missing.csv",
        artifacts={
            "environment_audit": env_report,
            "result_provenance": provenance_report,
        },
    )
    row = frame.loc[frame["check_id"] == "environment_and_record_provenance"].iloc[0]
    assert bool(row["passed"]) is False
    assert row["reason"] == "result_provenance_not_passing"


def test_conda_environment_exists_parses_json_env_list(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=args,
            returncode=0,
            stdout='{"envs":["/tmp/base","/tmp/envs/coverstress_py312"]}',
            stderr="",
        )

    monkeypatch.setattr(
        "coverstress.analysis.release_artifacts.subprocess.run",
        fake_run,
    )

    assert conda_environment_exists("coverstress_py312") is True
    assert conda_environment_exists("missing") is False


def test_clean_environment_rebuild_report_never_claims_clean_machine(
    tmp_path: Path,
) -> None:
    results = run_clean_rebuild_checks(
        ('python -c "print(\'clean env ok\')"',),
        cwd=tmp_path,
        timeout_s=30,
    )
    path = build_clean_environment_rebuild_report(
        tmp_path / "clean_environment_rebuild.md",
        command_results=results,
    )
    text = path.read_text(encoding="utf-8")

    assert "Status: pass" in text
    assert "Clean machine verified: false" in text
    assert "does not satisfy the full-submission claim gate" in text
    assert "clean env ok" in text


def test_clean_environment_rebuild_checks_stop_after_first_failure(
    tmp_path: Path,
) -> None:
    results = run_clean_environment_rebuild_checks(
        (
            'python -c "raise SystemExit(7)"',
            'python -c "print(\'should not run\')"',
        ),
        cwd=tmp_path,
        timeout_s=30,
    )

    assert len(results) == 1
    assert results[0].exit_code == 7


def test_clean_rebuild_report_records_local_command_results(tmp_path: Path) -> None:
    results = run_clean_rebuild_checks(
        ['python -c "print(\'rebuild ok\')"'],
        cwd=tmp_path,
        timeout_s=30,
    )
    assert len(results) == 1
    assert results[0].passed is True
    assert results[0].exit_code == 0
    assert "rebuild ok" in results[0].stdout_tail

    path = build_clean_rebuild_report(
        tmp_path / "clean_rebuild_local.md",
        command_results=results,
    )
    text = path.read_text(encoding="utf-8")
    assert "Status: local-pass" in text
    assert "Clean machine verified: false" in text
    assert "Command results:" in text
    assert "exit_code: 0" in text
    assert "stdout_tail: `rebuild ok\\n`" in text


def test_clean_rebuild_cli_runs_local_checks(tmp_path: Path) -> None:
    output = tmp_path / "clean_rebuild.md"
    assert (
        main(
            [
                "clean-rebuild",
                "--output",
                str(output),
                "--run-local-checks",
                "--command",
                'python -c "print(\'cli rebuild ok\')"',
            ]
        )
        == 0
    )
    text = output.read_text(encoding="utf-8")
    assert "Status: local-pass" in text
    assert "Clean machine verified: false" in text
    assert "Command results:" in text
    assert "cli rebuild ok" in text


def test_clean_environment_rebuild_cli_runs_preflight_command(tmp_path: Path) -> None:
    output = tmp_path / "clean_environment_rebuild.md"
    assert (
        main(
            [
                "clean-env-rebuild",
                "--output",
                str(output),
                "--run-checks",
                "--command",
                'python -c "print(\'clean env cli ok\')"',
            ]
        )
        == 0
    )
    text = output.read_text(encoding="utf-8")
    assert "Status: pass" in text
    assert "Clean machine verified: false" in text
    assert "clean env cli ok" in text


def test_clean_environment_rebuild_cli_skips_existing_env_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "clean_environment_rebuild.md"
    monkeypatch.setattr("coverstress.cli.conda_environment_exists", lambda _env: True)

    assert (
        main(
            [
                "clean-env-rebuild",
                "--output",
                str(output),
                "--env-name",
                "coverstress_py312",
                "--create-env",
            ]
        )
        == 0
    )
    text = output.read_text(encoding="utf-8")
    assert "conda env create" not in text
    assert "already exists; creation skipped" in text


def test_adapter_parity_report_passes_required_checks(tmp_path: Path) -> None:
    report = assert_adapter_parity_pass(tmp_path / "adapter_parity.csv")
    expected = {
        "split_cross_library_agreement",
        "aps_cross_library_agreement",
        "raps_cross_library_agreement",
        "mscp_horizon_shape",
        "mscp_horizon_quantile_reproduction",
        "enbpi_ensemble_axis",
        "enbpi_degenerate_ensemble_matches_split",
        "enbpi_ensemble_mean_residual_quantile_reproduction",
        "aci_concept_drift_response",
        "aci_online_update_state_logging",
        "aci_source_formula_recursion",
        "agaci_conservative_union",
        "agaci_exact_union_envelope",
        "cptc_official_boundary_provenance",
        "cptc_online_state_alpha_updates",
        "lr_qr_high_dimensional_scope",
        "logistic_density_ratio_forbidden_on_vision",
    }
    assert set(report["check_id"]) == expected
    assert report["passed"].all()
    assert pd.read_csv(tmp_path / "adapter_parity.csv").shape[0] == len(expected)


def test_adapter_parity_report_builder_writes_status_columns(tmp_path: Path) -> None:
    report = build_adapter_parity_report(tmp_path / "adapter_parity.csv")
    assert {"check_id", "method", "passed", "status", "observed", "threshold"}.issubset(
        report.columns
    )
    assert set(report["status"]) == {"pass"}


def test_method_numerical_reproduction_report_passes_fixed_fixtures(tmp_path: Path) -> None:
    output = tmp_path / "method_numerical_reproduction.csv"

    report = assert_method_numerical_reproduction_pass(output)

    assert set(report["check_id"]) == {
        "mscp_source_paper_numeric_sanity",
        "enbpi_source_paper_numeric_sanity",
        "agaci_source_paper_numeric_sanity",
        "cptc_released_code_boundary_numeric_sanity",
        "lr_qr_source_paper_numeric_sanity",
    }
    assert report["passed"].all()
    assert set(report["status"]) == {"pass"}
    assert pd.read_csv(output).shape[0] == 5


def test_method_numerical_reproduction_cli_writes_report(tmp_path: Path) -> None:
    output = tmp_path / "method_numerical_reproduction_cli.csv"

    exit_code = main(
        [
            "method-numerical-reproduction",
            "--output",
            str(output),
            "--assert-pass",
        ]
    )

    assert exit_code == 0
    report = pd.read_csv(output)
    assert len(report) == 5
    assert set(report["status"]) == {"pass"}


def test_method_source_audit_blocks_missing_numeric_evidence(
    tmp_path: Path,
) -> None:
    parity_path = tmp_path / "adapter_parity.csv"
    numeric_path = tmp_path / "missing_numeric_evidence.csv"
    output = tmp_path / "method_source_audit.csv"
    build_adapter_parity_report(parity_path)

    report = build_method_source_audit_report(
        output,
        adapter_parity=parity_path,
        numerical_reproduction=numeric_path,
    )

    assert len(report) == 10
    assert {
        "check_id",
        "method",
        "evidence_kind",
        "required_for_submission",
        "passed",
        "status",
        "reason",
    }.issubset(report.columns)
    formula_rows = report.loc[~report["evidence_kind"].str.contains("numeric")]
    numeric_rows = report.loc[report["evidence_kind"].str.contains("numeric")]
    assert formula_rows["passed"].all()
    assert not numeric_rows["passed"].any()
    assert set(numeric_rows["reason"].str.startswith("missing_numerical_reproduction_check:")) == {
        True
    }
    with pytest.raises(ValueError, match="method-source audit failed"):
        assert_method_source_audit_pass(
            output,
            adapter_parity=parity_path,
            numerical_reproduction=numeric_path,
        )


def test_method_source_audit_passes_with_numeric_evidence(tmp_path: Path) -> None:
    parity_path = tmp_path / "adapter_parity.csv"
    numeric_path = tmp_path / "method_numerical_reproduction.csv"
    output = tmp_path / "method_source_audit.csv"
    build_adapter_parity_report(parity_path)
    build_method_numerical_reproduction_report(numeric_path)

    report = assert_method_source_audit_pass(
        output,
        adapter_parity=parity_path,
        numerical_reproduction=numeric_path,
    )

    assert len(report) == 10
    assert report["passed"].all()
    assert set(report["status"]) == {"pass"}
    assert "numeric_evidence_path" in report.columns


def test_method_source_audit_cli_writes_current_pass_report(tmp_path: Path) -> None:
    parity_path = tmp_path / "adapter_parity.csv"
    numeric_path = tmp_path / "method_numerical_reproduction.csv"
    output = tmp_path / "method_source_audit_cli.csv"
    build_adapter_parity_report(parity_path)
    build_method_numerical_reproduction_report(numeric_path)

    exit_code = main(
        [
            "method-source-audit",
            "--adapter-parity",
            str(parity_path),
            "--numeric-evidence",
            str(numeric_path),
            "--output",
            str(output),
            "--assert-pass",
        ]
    )

    assert exit_code == 0
    report = pd.read_csv(output)
    assert len(report) == 10
    assert set(report["status"]) == {"pass"}


def test_method_headline_audit_blocks_missing_source_evidence(tmp_path: Path) -> None:
    source_path = tmp_path / "missing_method_source_audit.csv"
    output = tmp_path / "method_headline_audit.csv"

    report = build_method_headline_audit_report(
        output,
        method_source_audit=source_path,
    )

    assert len(report) == 5
    assert {
        "check_id",
        "method",
        "headline_reproduction_status",
        "primary_claim_allowed",
        "passed",
        "status",
        "reason",
    }.issubset(report.columns)
    assert not report["passed"].any()
    assert set(report["reason"].str.startswith("missing_method_source_checks:")) == {True}
    with pytest.raises(ValueError, match="method-headline audit failed"):
        assert_method_headline_audit_pass(output, method_source_audit=source_path)


def test_method_headline_audit_passes_with_source_evidence(tmp_path: Path) -> None:
    parity_path = tmp_path / "adapter_parity.csv"
    numeric_path = tmp_path / "method_numerical_reproduction.csv"
    source_path = tmp_path / "method_source_audit.csv"
    output = tmp_path / "method_headline_audit.csv"
    build_adapter_parity_report(parity_path)
    build_method_numerical_reproduction_report(numeric_path)
    assert_method_source_audit_pass(
        source_path,
        adapter_parity=parity_path,
        numerical_reproduction=numeric_path,
    )

    report = assert_method_headline_audit_pass(output, method_source_audit=source_path)

    assert len(report) == 5
    assert report["passed"].all()
    assert set(report["status"]) == {"pass"}
    assert set(report["primary_claim_allowed"].astype(bool)) == {False}
    assert set(report["headline_reproduction_status"]) == {
        "not_reproduced_full_headline_table"
    }


def test_method_headline_audit_cli_writes_current_pass_report(tmp_path: Path) -> None:
    parity_path = tmp_path / "adapter_parity.csv"
    numeric_path = tmp_path / "method_numerical_reproduction.csv"
    source_path = tmp_path / "method_source_audit.csv"
    output = tmp_path / "method_headline_audit_cli.csv"
    build_adapter_parity_report(parity_path)
    build_method_numerical_reproduction_report(numeric_path)
    assert_method_source_audit_pass(
        source_path,
        adapter_parity=parity_path,
        numerical_reproduction=numeric_path,
    )

    exit_code = main(
        [
            "method-headline-audit",
            "--method-source-audit",
            str(source_path),
            "--output",
            str(output),
            "--assert-pass",
        ]
    )

    assert exit_code == 0
    report = pd.read_csv(output)
    assert len(report) == 5
    assert set(report["status"]) == {"pass"}
