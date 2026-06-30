from __future__ import annotations

import hashlib
import tarfile
from pathlib import Path

import pandas as pd
import pytest

from coverstress.analysis.claim_gate import (
    FULL_SUBMISSION_REQUIRED_ARTIFACTS,
    assert_claim_gate_passes,
    build_claim_gate_report,
    evaluate_claim_gate,
)
from coverstress.analysis.release_artifacts import (
    REQUIRED_POSITIVE_CONTROL_CHECK_IDS,
    build_clean_rebuild_report,
)
from coverstress.cli import main
from coverstress.metrics.latency import assert_latency_repeatability, latency_repeatability_report


def _latency_frame(values: list[float], *, cache_policy: str = "measured") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "method": ["split"] * len(values),
            "dataset": ["fixture"] * len(values),
            "base_model_id": ["bm"] * len(values),
            "batch_size": [32] * len(values),
            "hardware_id": ["cpu"] * len(values),
            "cache_policy": [cache_policy] * len(values),
            "wrapper_latency_p50_ms": values,
            "wrapper_latency_p95_ms": [value + 1.0 for value in values],
            "total_latency_p50_ms": [value + 5.0 for value in values],
            "total_latency_p95_ms": [value + 6.0 for value in values],
        }
    )


def test_latency_repeatability_passes_for_stable_repeats() -> None:
    frame = _latency_frame([10.0, 10.5, 11.0])
    report = assert_latency_repeatability(
        frame,
        relative_tolerance=0.20,
        absolute_tolerance_ms=0.25,
        min_repeats=3,
    )
    assert len(report) == 1
    assert bool(report.loc[0, "latency_repeatability_pass"]) is True
    assert report.loc[0, "latency_repeatability_reason"] == "ok"


def test_latency_repeatability_rejects_unstable_repeats() -> None:
    frame = _latency_frame([10.0, 20.0, 30.0])
    with pytest.raises(ValueError, match="latency repeatability"):
        assert_latency_repeatability(
            frame,
            relative_tolerance=0.20,
            absolute_tolerance_ms=0.25,
            min_repeats=3,
        )


def test_latency_repeatability_skips_unmeasured_smoke_records() -> None:
    frame = _latency_frame([0.0, 0.0], cache_policy="not_measured")
    report = latency_repeatability_report(frame, require_measured=False)
    assert report.empty
    with pytest.raises(ValueError, match="requires measured"):
        assert_latency_repeatability(frame, require_measured=True)


def _write_required_artifacts(root: Path) -> dict[str, Path]:
    artifacts: dict[str, Path] = {}
    for key in FULL_SUBMISSION_REQUIRED_ARTIFACTS:
        suffix = (
            ".csv"
            if key.startswith(("table", "figure", "pilot"))
            or key
            in {
                "current_artifacts_manifest",
                "positive_controls",
                "adapter_parity",
                "method_source_audit",
                "method_headline_audit",
                "implementation_checklist",
                "clean_machine_source_manifest",
                "release_bundle",
                "manifest_audit",
                "manuscript_claim_audit",
                "split_audit",
                "execution_coverage",
                "base_model_reuse",
                "vision_cache_audit",
                "environment_audit",
                "result_provenance",
            }
            else ".md"
        )
        path = root / f"{key}{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        if key == "current_artifacts_manifest":
            rows = "\n".join(
                f"{artifact_key},{artifacts[artifact_key]},1,3,pass"
                for artifact_key in (
                    "table1",
                    "table2",
                    "table3",
                    "table_s1",
                    "table_a1",
                    "figure2",
                    "figure4",
                    "figure5",
                )
            )
            path.write_text(
                "artifact_key,path,row_count,result_root_count,status\n"
                f"{rows}\n",
                encoding="utf-8",
            )
        elif key in {
            "positive_controls",
            "adapter_parity",
            "method_source_audit",
            "method_headline_audit",
            "implementation_checklist",
            "clean_machine_source_manifest",
            "release_bundle",
            "manifest_audit",
            "manuscript_claim_audit",
            "split_audit",
            "base_model_reuse",
            "vision_cache_audit",
            "environment_audit",
            "result_provenance",
        }:
            if key == "positive_controls":
                rows = "\n".join(
                    f"{check_id},true,pass" for check_id in REQUIRED_POSITIVE_CONTROL_CHECK_IDS
                )
                path.write_text(f"check_id,passed,status\n{rows}\n", encoding="utf-8")
            elif key == "clean_machine_source_manifest":
                path.write_text(
                    "path,clone_ready,status,reason\n"
                    "coverstress,true,pass,all_files_tracked\n",
                    encoding="utf-8",
                )
            elif key == "release_bundle":
                payload = root / "release_payload.txt"
                payload.write_text("payload\n", encoding="utf-8")
                archive = root / "release_bundle.tar.gz"
                with tarfile.open(archive, mode="w:gz") as handle:
                    handle.add(payload, arcname="release_payload.txt")
                archive_sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
                path.write_text(
                    "path,status,reason,file_count,archive_created,archive_path,"
                    "archive_size_bytes,archive_sha256\n"
                    f"release_payload.txt,pass,included,1,true,{archive},"
                    f"{archive.stat().st_size},{archive_sha256}\n",
                    encoding="utf-8",
                )
            else:
                path.write_text("check_id,passed,status\nok,true,pass\n", encoding="utf-8")
        elif key == "execution_coverage":
            path.write_text(
                "cell_count,observed_cell_count,execution_status\n100,100,complete\n",
                encoding="utf-8",
            )
        elif key == "pilot_compute":
            path.write_text(
                "tier_count,tiers,missing_required_tiers,result_count,"
                "runtime_total_s,runtime_median_s,runtime_max_s,"
                "runtime_measured_record_count,hardware_ids,cache_policies,"
                "latency_measured_record_count,latency_warmup_min,latency_repeats_min,"
                "peak_memory_mb_max,peak_memory_measured_record_count,"
                "cache_size_mb_total,cache_size_measured_record_count\n"
                "4,synthetic;tabular;vision;temporal,,4,"
                "12.0,3.0,4.0,4,cpu-amd-epyc,measured,4,1,3,2048.0,4,5120.0,4\n",
                encoding="utf-8",
            )
        elif suffix == ".csv":
            path.write_text("metric,value\nok,1\n", encoding="utf-8")
        elif key == "related_work":
            path.write_text(
                "# related_work\nStatus: current\nSweep date: 2026-06-12\n", encoding="utf-8"
            )
        elif key == "reproducibility_statement":
            path.write_text(
                "# Reproducibility Statement\n\n"
                "Reproducibility Status: pass.\n\n"
                "## Environment\n"
                "- fixture\n\n"
                "## Data And Splits\n"
                "- fixture\n\n"
                "## Regeneration Commands\n"
                "```bash\ncoverstress claim-gate\n```\n\n"
                "## Current Gate\n"
                "- fixture\n\n"
                "## Boundary\n"
                "- fixture\n",
                encoding="utf-8",
            )
        elif key == "manuscript_summary":
            path.write_text(
                "# CoverStress Manuscript Artifact Summary\n\n"
                "## Submission Status\n"
                "- Submission claim status: pass.\n\n"
                "## Current Artifact Counts\n"
                "- table1: 1 rows from `table1.csv`.\n\n"
                "## Conservative Empirical Readback\n"
                "- Table 1 has fixture rows.\n\n"
                "## Claim Boundary\n"
                "- Do not describe the package as full-submission-ready while any "
                "blocker remains.\n",
                encoding="utf-8",
            )
        elif key == "clean_rebuild":
            build_clean_rebuild_report(
                path,
                status="pass",
                clean_machine_verified=True,
                run_metadata={
                    "generated_at_utc": "2026-06-15T00:00:00+00:00",
                    "verification_scope": "clean-machine",
                    "working_directory": str(root),
                    "python_executable": "python",
                    "python_version": "3.12.0",
                    "platform": "fixture-platform",
                    "machine": "fixture-machine",
                    "host_fingerprint": "fixturehost",
                },
            )
        else:
            path.write_text(f"# {key}\ncomplete\n", encoding="utf-8")
        artifacts[key] = path
    return artifacts


def test_claim_gate_blocks_missing_full_submission_artifacts(tmp_path: Path) -> None:
    artifacts = {"table1": tmp_path / "table1.csv"}
    artifacts["table1"].write_text("metric,value\nok,1\n", encoding="utf-8")
    report = evaluate_claim_gate(artifacts)
    assert report.allowed is False
    assert "table2" in report.missing_keys
    with pytest.raises(ValueError, match="full-submission claim gate failed"):
        assert_claim_gate_passes(artifacts)


def test_claim_gate_requires_table_a1() -> None:
    assert "table_a1" in FULL_SUBMISSION_REQUIRED_ARTIFACTS


def test_claim_gate_requires_manuscript_summary() -> None:
    assert "manuscript_summary" in FULL_SUBMISSION_REQUIRED_ARTIFACTS


def test_claim_gate_requires_method_source_audit() -> None:
    assert "method_source_audit" in FULL_SUBMISSION_REQUIRED_ARTIFACTS


def test_claim_gate_requires_method_headline_audit() -> None:
    assert "method_headline_audit" in FULL_SUBMISSION_REQUIRED_ARTIFACTS


def test_claim_gate_requires_implementation_checklist() -> None:
    assert "implementation_checklist" in FULL_SUBMISSION_REQUIRED_ARTIFACTS


def test_claim_gate_requires_manuscript_claim_audit() -> None:
    assert "manuscript_claim_audit" in FULL_SUBMISSION_REQUIRED_ARTIFACTS


def test_claim_gate_requires_reproducibility_statement() -> None:
    assert "reproducibility_statement" in FULL_SUBMISSION_REQUIRED_ARTIFACTS


def test_claim_gate_requires_current_artifacts_manifest() -> None:
    assert "current_artifacts_manifest" in FULL_SUBMISSION_REQUIRED_ARTIFACTS


def test_claim_gate_requires_result_provenance() -> None:
    assert "result_provenance" in FULL_SUBMISSION_REQUIRED_ARTIFACTS


def test_claim_gate_requires_clean_machine_source_manifest() -> None:
    assert "clean_machine_source_manifest" in FULL_SUBMISSION_REQUIRED_ARTIFACTS


def test_claim_gate_requires_release_bundle() -> None:
    assert "release_bundle" in FULL_SUBMISSION_REQUIRED_ARTIFACTS


def test_claim_gate_passes_when_all_required_artifacts_exist(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    report = assert_claim_gate_passes(artifacts)
    assert report.allowed is True
    assert report.missing_keys == ()
    assert report.empty_artifacts == ()


def test_claim_gate_report_writes_per_artifact_status(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["clean_rebuild"].write_text(
        "# clean_rebuild\nStatus: local-pass\nClean machine verified: false\n",
        encoding="utf-8",
    )
    output = tmp_path / "claim_gate.csv"
    frame = build_claim_gate_report(artifacts, output)
    assert output.exists()
    assert set(frame["artifact_key"]) == set(FULL_SUBMISSION_REQUIRED_ARTIFACTS)
    assert bool(frame.loc[frame["artifact_key"] == "table_a1", "passed"].item()) is True
    clean_row = frame.loc[frame["artifact_key"] == "clean_rebuild"].iloc[0]
    assert clean_row["status"] == "fail"
    assert clean_row["reason"] == "clean_rebuild:missing_pass_status"


def test_claim_gate_rejects_local_only_clean_rebuild(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["clean_rebuild"].write_text(
        "# clean_rebuild\nStatus: local-pass\nClean machine verified: false\n",
        encoding="utf-8",
    )
    report = evaluate_claim_gate(artifacts)
    assert report.allowed is False
    assert "clean_rebuild:missing_pass_status" in report.reasons


def test_claim_gate_rejects_clean_rebuild_without_run_metadata(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["clean_rebuild"].write_text(
        "# clean_rebuild\nStatus: pass\nClean machine verified: true\n",
        encoding="utf-8",
    )

    report = evaluate_claim_gate(artifacts)

    assert report.allowed is False
    assert any(
        reason.startswith("clean_rebuild:missing_run_metadata:")
        for reason in report.reasons
    )


def test_claim_gate_rejects_placeholder_manuscript_summary(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["manuscript_summary"].write_text("# summary\nplaceholder\n", encoding="utf-8")

    report = evaluate_claim_gate(artifacts)

    assert report.allowed is False
    assert any(
        reason.startswith("manuscript_summary:missing_sections:")
        for reason in report.reasons
    )


def test_claim_gate_rejects_placeholder_reproducibility_statement(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["reproducibility_statement"].write_text(
        "# reproducibility\nplaceholder\n", encoding="utf-8"
    )

    report = evaluate_claim_gate(artifacts)

    assert report.allowed is False
    assert any(
        reason.startswith("reproducibility_statement:missing_sections:")
        for reason in report.reasons
    )


def test_claim_gate_cli_writes_report_and_asserts(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    output = tmp_path / "claim_gate_pass.csv"
    args = ["claim-gate", "--output", str(output), "--assert-pass"]
    for key, path in artifacts.items():
        args.extend(["--artifact", f"{key}={path}"])
    assert main(args) == 0
    frame = pd.read_csv(output)
    assert len(frame) == len(FULL_SUBMISSION_REQUIRED_ARTIFACTS)
    assert frame["passed"].all()

    artifacts["clean_rebuild"].write_text(
        "# clean_rebuild\nStatus: local-pass\nClean machine verified: false\n",
        encoding="utf-8",
    )
    fail_output = tmp_path / "claim_gate_fail.csv"
    fail_args = ["claim-gate", "--output", str(fail_output), "--assert-pass"]
    for key, path in artifacts.items():
        fail_args.extend(["--artifact", f"{key}={path}"])
    assert main(fail_args) == 1
    fail_frame = pd.read_csv(fail_output)
    assert "clean_rebuild:missing_pass_status" in set(fail_frame["reason"])


def test_claim_gate_rejects_failed_adapter_parity(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["adapter_parity"].write_text(
        "check_id,passed,status\nlr_qr,false,fail\n",
        encoding="utf-8",
    )
    report = evaluate_claim_gate(artifacts)
    assert report.allowed is False
    assert "adapter_parity:failed_rows" in report.reasons


def test_claim_gate_rejects_failed_method_source_audit(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["method_source_audit"].write_text(
        "check_id,passed,status\nlr_qr_full,false,fail\n",
        encoding="utf-8",
    )

    report = evaluate_claim_gate(artifacts)

    assert report.allowed is False
    assert "method_source_audit:failed_rows" in report.reasons


def test_claim_gate_rejects_failed_method_headline_audit(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["method_headline_audit"].write_text(
        "check_id,passed,status\nlr_qr_headline,false,fail\n",
        encoding="utf-8",
    )

    report = evaluate_claim_gate(artifacts)

    assert report.allowed is False
    assert "method_headline_audit:failed_rows" in report.reasons


def test_claim_gate_rejects_failed_implementation_checklist(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["implementation_checklist"].write_text(
        "check_id,passed,status\nclean_machine_rebuild,false,fail\n",
        encoding="utf-8",
    )

    report = evaluate_claim_gate(artifacts)

    assert report.allowed is False
    assert "implementation_checklist:failed_rows" in report.reasons


def test_claim_gate_rejects_not_clone_ready_source_manifest(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["clean_machine_source_manifest"].write_text(
        "path,clone_ready,status,reason\n"
        "results,false,fail,no_tracked_files_for_required_path\n",
        encoding="utf-8",
    )

    report = evaluate_claim_gate(artifacts)

    assert report.allowed is False
    assert "clean_machine_source_manifest:not_clone_ready" in report.reasons


def test_claim_gate_rejects_bad_release_bundle_archive(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["release_bundle"].write_text(
        "path,status,reason,file_count,archive_created,archive_path,"
        "archive_size_bytes,archive_sha256\n"
        "results,pass,included,1,true,missing.tar.gz,1,abc\n",
        encoding="utf-8",
    )

    report = evaluate_claim_gate(artifacts)

    assert report.allowed is False
    assert "release_bundle:archive_not_ready" in report.reasons


def test_claim_gate_accepts_handoff_ready_source_manifest(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["clean_machine_source_manifest"].write_text(
        "path,path_role,clone_ready,handoff_ready,status,reason,handoff_reason\n"
        "source.txt,source,true,true,pass,all_files_tracked,all_files_tracked\n"
        "results,release_artifact,false,true,fail,"
        "release_artifact_requires_git_tracking_or_archive,"
        "release_artifact_covered_by_release_archive\n",
        encoding="utf-8",
    )

    report = evaluate_claim_gate(artifacts)

    assert "clean_machine_source_manifest:not_handoff_ready" not in report.reasons
    assert "clean_machine_source_manifest:not_clone_ready" not in report.reasons


def test_claim_gate_accepts_archive_handoff_manifest_without_path_roles(
    tmp_path: Path,
) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["clean_machine_source_manifest"].write_text(
        "path,clone_ready,handoff_ready,status,reason,handoff_reason\n"
        "source.txt,true,true,pass,all_files_tracked,all_files_tracked\n"
        "results,false,true,fail,release_artifact_requires_git_tracking_or_archive,"
        "release_artifact_covered_by_bundle_manifest\n",
        encoding="utf-8",
    )
    report = evaluate_claim_gate(artifacts)
    assert "clean_machine_source_manifest:nonpass_status" not in report.reasons


def test_claim_gate_rejects_failed_manuscript_claim_audit(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["manuscript_claim_audit"].write_text(
        "check_id,passed,status\nunsupported_improvement_claim_guard,false,fail\n",
        encoding="utf-8",
    )

    report = evaluate_claim_gate(artifacts)

    assert report.allowed is False
    assert "manuscript_claim_audit:failed_rows" in report.reasons


def test_claim_gate_rejects_incomplete_positive_controls(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["positive_controls"].write_text(
        "check_id,passed,status\nrho0_split_nominal_gap,true,pass\n",
        encoding="utf-8",
    )
    report = evaluate_claim_gate(artifacts)
    assert report.allowed is False
    assert any(
        reason.startswith("positive_controls:missing_checks:")
        for reason in report.reasons
    )


def test_claim_gate_rejects_failed_base_model_reuse(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["base_model_reuse"].write_text(
        "group_id,passed,status\nbm,false,fail\n",
        encoding="utf-8",
    )
    report = evaluate_claim_gate(artifacts)
    assert report.allowed is False
    assert "base_model_reuse:failed_rows" in report.reasons


def test_claim_gate_rejects_failed_split_audit(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["split_audit"].write_text(
        "split_path,passed,status\nbad.npz,false,fail\n",
        encoding="utf-8",
    )
    report = evaluate_claim_gate(artifacts)
    assert report.allowed is False
    assert "split_audit:failed_rows" in report.reasons


def test_claim_gate_rejects_failed_manifest_audit(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["manifest_audit"].write_text(
        "check_id,passed,status\nmanifest,false,fail\n",
        encoding="utf-8",
    )
    report = evaluate_claim_gate(artifacts)
    assert report.allowed is False
    assert "manifest_audit:failed_rows" in report.reasons


def test_claim_gate_rejects_incomplete_execution_coverage(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["execution_coverage"].write_text(
        "cell_count,observed_cell_count,execution_status\n100,99,partial\n",
        encoding="utf-8",
    )
    report = evaluate_claim_gate(artifacts)
    assert report.allowed is False
    assert "execution_coverage:incomplete_rows:1" in report.reasons


def test_claim_gate_rejects_stale_current_artifacts_manifest(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["current_artifacts_manifest"].write_text(
        "artifact_key,path,row_count,result_root_count,status\n"
        f"table1,{artifacts['table1']},999,3,pass\n"
        f"table2,{artifacts['table2']},1,3,pass\n"
        f"table3,{artifacts['table3']},1,3,pass\n"
        f"table_s1,{artifacts['table_s1']},1,3,pass\n"
        f"table_a1,{artifacts['table_a1']},1,3,pass\n"
        f"figure2,{artifacts['figure2']},1,3,pass\n"
        f"figure4,{artifacts['figure4']},1,3,pass\n"
        f"figure5,{artifacts['figure5']},1,3,pass\n",
        encoding="utf-8",
    )

    report = evaluate_claim_gate(artifacts)

    assert report.allowed is False
    assert "current_artifacts_manifest:row_count_mismatch:table1" in report.reasons


def test_claim_gate_rejects_unmeasured_pilot_compute(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["pilot_compute"].write_text(
        "tier_count,tiers,missing_required_tiers,result_count,"
        "runtime_total_s,runtime_median_s,runtime_max_s,"
        "runtime_measured_record_count,hardware_ids,cache_policies,"
        "latency_measured_record_count,latency_warmup_min,latency_repeats_min,"
        "peak_memory_mb_max,peak_memory_measured_record_count,"
        "cache_size_mb_total,cache_size_measured_record_count\n"
        "1,synthetic,tabular;vision;temporal,18,0.0,0.0,0.0,0,"
        "local-unknown,not_measured,0,0,0,,0,,0\n",
        encoding="utf-8",
    )
    report = evaluate_claim_gate(artifacts)
    assert report.allowed is False
    reason = next(reason for reason in report.reasons if reason.startswith("pilot_compute:"))
    assert "missing_tiers=tabular|temporal|vision" in reason
    assert "wall_clock" in reason
    assert "hardware" in reason
    assert "latency" in reason
    assert "peak_memory" in reason
    assert "cache_size" in reason


def test_claim_gate_rejects_failed_vision_cache_audit(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["vision_cache_audit"].write_text(
        "cell_plan_id,passed,status\nvision,false,fail\n",
        encoding="utf-8",
    )
    report = evaluate_claim_gate(artifacts)
    assert report.allowed is False
    assert "vision_cache_audit:failed_rows" in report.reasons


def test_claim_gate_rejects_failed_environment_audit(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["environment_audit"].write_text(
        "check_id,passed,status\npython_version_exact,false,fail\n",
        encoding="utf-8",
    )
    report = evaluate_claim_gate(artifacts)
    assert report.allowed is False
    assert "environment_audit:failed_rows" in report.reasons


def test_claim_gate_rejects_failed_result_provenance(tmp_path: Path) -> None:
    artifacts = _write_required_artifacts(tmp_path)
    artifacts["result_provenance"].write_text(
        "check_id,passed,status\nresult_record_metrics_and_c2st,false,fail\n",
        encoding="utf-8",
    )

    report = evaluate_claim_gate(artifacts)
    assert report.allowed is False
    assert "result_provenance:failed_rows" in report.reasons
