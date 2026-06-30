from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from coverstress.analysis.claim_ledger import CLAIM_LEDGER_COLUMNS, build_claim_ledger
from coverstress.analysis.current_artifacts import build_current_artifact_bundle
from coverstress.analysis.ieie_readiness import (
    assert_ieie_submission_ready,
    build_ieie_submission_readiness,
)
from coverstress.analysis.make_figures import (
    make_figure2_data,
    make_figure4_data,
    make_figure5_data,
)
from coverstress.analysis.make_tables import (
    make_table1,
    make_table2,
    make_table3,
    make_table_a1,
    make_table_s1,
)
from coverstress.analysis.manuscript_summary import build_manuscript_summary
from coverstress.analysis.render_figures import render_all_figures
from coverstress.cli import main
from coverstress.harness.aggregate import aggregate_results
from coverstress.utils import write_json


def _record(
    *,
    method: str,
    seed: int,
    rho: float,
    cov: float,
    n_cal: int = 100,
    base_model_id: str = "bm_a",
    dataset: str = "synthetic_covariate",
    shift: str = "covariate",
    horizon: int | None = None,
    bbse_failure_flag: bool | None = None,
    bbse_failure_reason: str | None = None,
    domain_detail: str | None = None,
) -> dict[str, Any]:
    alpha = 0.1
    signed_gap = cov - (1.0 - alpha)
    suffix = f"{method}_{seed}_{rho}_{n_cal}_{base_model_id}_{horizon}"
    record = {
        "cell_id": f"cell_{suffix}",
        "config_hash": f"cfg_{suffix}",
        "method": method,
        "dataset": dataset,
        "split_manifest_id": "fixture_split",
        "source_train_id": "source_train",
        "source_tune_id": "source_tune",
        "source_cal_id": "source_cal",
        "target_adapt_unlabeled_id": "target_adapt",
        "c2st_pool_id": "c2st",
        "target_test_id": "target_test",
        "shift": shift,
        "rho": rho,
        "native_intensity": rho,
        "realized_intensity": rho,
        "realized_c2st_auc": 0.5 + 0.1 * rho,
        "divergence_estimator_id": "c2st_fixture",
        "divergence_feature_map": "raw",
        "divergence_sample_n": 100,
        "seed": seed,
        "n_cal": n_cal,
        "alpha": alpha,
        "base_model_id": base_model_id,
        "architecture_family": "fixture",
        "horizon": horizon,
        "cov": cov,
        "signed_gap": signed_gap,
        "worst_slice_cov": cov - 0.03,
        "slice_def": "class:class=0",
        "slice_n": 60,
        "eligible_slice_count": 2,
        "worst_slice_ci_lo": cov - 0.08,
        "worst_slice_ci_hi": cov + 0.02,
        "mean_set_size": 1.5 + (0.2 if method in {"aps", "raps"} else 0.0),
        "mean_interval_length": 2.0 if horizon is not None else None,
        "effective_sample_size_ratio": 0.8 if "weighted" in method else None,
        "bbse_condition_number": 10.0 if method == "bbse_label_shift" else None,
        "bbse_clipping_rate": 0.1 if method == "bbse_label_shift" else None,
        "bbse_failure_flag": bbse_failure_flag,
        "bbse_failure_reason": bbse_failure_reason,
        "base_latency_ms": 1.0,
        "wrapper_latency_ms": 0.2,
        "total_latency_ms": 1.2,
        "latency_overhead_ratio": 1.2,
        "base_latency_p50_ms": 1.0,
        "base_latency_p95_ms": 1.1,
        "wrapper_latency_p50_ms": 0.2,
        "wrapper_latency_p95_ms": 0.3,
        "total_latency_p50_ms": 1.2,
        "total_latency_p95_ms": 1.4,
        "hardware_id": "fixture_cpu",
        "batch_size": 16,
        "cache_policy": "fixture",
        "lib_versions": {"numpy": "fixture"},
        "base_model_fingerprint": f"fp_{base_model_id}",
        "runtime": 0.0,
    }
    if domain_detail is not None:
        record["domain_detail"] = domain_detail
    return record


def _write_records(path: Path, records: list[dict[str, Any]]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for idx, record in enumerate(records):
        write_json(path / f"{idx:03d}.json", record)


def _fake_pdf(path: Path, *, pages: int = 9) -> None:
    page_objects = "\n".join(f"{idx} 0 obj << /Type /Page >> endobj" for idx in range(pages))
    path.write_bytes(("%PDF-1.5\n" + page_objects + "\n%%EOF\n").encode())


def _ieie_tex(*, placeholder: bool) -> str:
    abstract = " ".join(["coverage"] * 120)
    author = "Author Name(s)*" if placeholder else "First Author\\orcid{0000-0000-0000-0000}*"
    running = "Author et al." if placeholder else "CoverStress Authors"
    affiliation = (
        "Affiliation(s), City, Country"
        if placeholder
        else "Department, University, City, Country"
    )
    email = "email@example.com" if placeholder else "first.author@example.edu"
    corresponding = (
        "Corresponding Author, email@example.com"
        if placeholder
        else "First Author, first.author@example.edu"
    )
    biography = (
        "Author biography will be inserted after final author metadata is supplied."
        if placeholder
        else "First Author received the Ph.D. degree and works on reliable machine learning."
    )
    return f"""
\\documentclass{{SPC}}
\\begin{{document}}
\\title{{CoverStress}}
\\author{{{author}}}
\\institute{{{affiliation}}}
\\authoremails{{{email}}}
\\correspondingauthor{{{corresponding}}}
\\begin{{abstract}}{abstract}\\end{{abstract}}
\\begin{{keywords}}
Conformal prediction, Dataset shift, Uncertainty quantification, Benchmark,
Coverage auditing, Smart computing
\\end{{keywords}}
\\maketitle
\\runningtitle{{{running}}}{{CoverStress}}
This paper cites \\cite{{a,b}} and includes a figure.
\\includegraphics{{figure_fixture}}
\\begin{{reference}}
\\bibitem{{a}} A. Author, ``Title,'' 2024.
\\bibitem{{b}} B. Author, ``Title,'' 2025.
\\end{{reference}}
\\biography{{}}{{First Author}}{{{biography}}}
\\end{{document}}
"""


def _write_ieie_readiness_fixture(
    tmp_path: Path,
    *,
    placeholder: bool,
) -> dict[str, Path]:
    tex = tmp_path / "Template_IEIE SPC_Manuscript.tex"
    pdf = tmp_path / "Template_IEIE SPC_Manuscript.pdf"
    log = tmp_path / "Template_IEIE SPC_Manuscript.log"
    support = tmp_path / "ieie_support.csv"
    tex.write_text(_ieie_tex(placeholder=placeholder))
    _fake_pdf(pdf, pages=9)
    log.write_text("No blocking warnings.\n")
    support.write_text("support_id,status\nfixture,pass\n")
    (tmp_path / "figure_fixture.pdf").write_text("figure")
    return {"tex": tex, "pdf": pdf, "log": log, "support": support}


def _artifact_records() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for seed in [0, 1, 2]:
        for rho in [0.0, 1.0]:
            records.append(_record(method="split", seed=seed, rho=rho, cov=0.91 - 0.04 * rho))
            records.append(_record(method="aps", seed=seed, rho=rho, cov=0.92 - 0.03 * rho))
            records.append(_record(method="raps", seed=seed, rho=rho, cov=0.90 - 0.02 * rho))
            records.append(
                _record(method="weighted_oracle", seed=seed, rho=rho, cov=0.90 - 0.01 * rho)
            )
            records.append(
                _record(
                    method="weighted_estimated_logistic",
                    seed=seed,
                    rho=rho,
                    cov=0.89 - 0.02 * rho,
                )
            )
    records.append(
        _record(
            method="bbse_label_shift",
            seed=0,
            rho=1.0,
            cov=0.60,
            bbse_failure_flag=True,
            bbse_failure_reason="condition_number_exceeded",
        )
    )
    for seed in [0, 1]:
        for horizon in [1, 3, 6, 12]:
            records.append(
                _record(
                    method="aci",
                    seed=seed,
                    rho=1.0,
                    cov=0.88,
                    dataset="ts_stream",
                    shift="temporal",
                    horizon=horizon,
                )
            )
            records.append(
                _record(
                    method="mscp",
                    seed=seed,
                    rho=1.0,
                    cov=0.89,
                    dataset="ts_stream",
                    shift="temporal",
                    horizon=horizon,
                )
            )
    for n_cal in [50, 100, 200]:
        for seed in [0, 1]:
            records.append(
                _record(
                    method="split",
                    seed=seed,
                    rho=0.5,
                    cov=0.84 + 0.0002 * n_cal,
                    n_cal=n_cal,
                )
            )
    return records


def test_table_builders_emit_expected_columns(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_records(results, _artifact_records())

    table1 = make_table1(results, tmp_path / "table1.csv")
    assert "native_axis_signed_gap_slope" in table1.columns
    assert "vr_0p02" in table1.columns
    assert set(table1["method"]) == {"split"}

    table2 = make_table2(results, tmp_path / "table2.csv")
    assert "coverage_vs_native_slope" in table2.columns
    assert "within_task_slope_spread" in table2.columns
    assert set(table2["method"]).issubset({"split", "aps", "raps"})

    table3 = make_table3(results, tmp_path / "table3.csv")
    assert "weighted_oracle_cov_mean" in table3.columns
    assert int(table3["bbse_excluded_count"].max()) == 1
    assert "condition_number_exceeded:1" in table3["bbse_exclusion_reasons"].iloc[0]
    assert "aci_cov_mean" not in table3.columns
    assert "mscp_cov_mean" not in table3.columns

    table_a1 = make_table_a1(results, tmp_path / "table_a1.csv")
    assert {"vr_0p01", "vr_0p02", "vr_0p05"}.issubset(table_a1.columns)

    table_s1 = make_table_s1(results, tmp_path / "table_s1.csv")
    assert "worst_slice_cov_mean" in table_s1.columns
    assert int(table_s1["slice_n_min"].min()) >= 50


def test_figure_data_builders_emit_expected_columns(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_records(results, _artifact_records())

    fig2 = make_figure2_data(results, tmp_path / "figure2.csv")
    assert {"set_size_rank", "signed_gap_abs_rank", "rank_reversal_supported"}.issubset(
        fig2.columns
    )
    assert fig2["rank_reversal_supported"].eq(False).all()

    fig4 = make_figure4_data(results, tmp_path / "figure4.csv")
    assert set(fig4["horizon"].dropna().astype(int)).issubset({1, 3, 6, 12})
    assert "absolute_gap_mean" in fig4.columns

    fig5 = make_figure5_data(results, tmp_path / "figure5.csv")
    assert "signed_gap_vs_n_cal_slope" in fig5.columns
    assert fig5["n_cal"].nunique() >= 3
    assert set(fig5["method"]) == {"split"}
    assert "temporal" not in set(fig5["shift"].astype(str))


def test_domain_detail_prevents_task_pooling_in_aggregate_and_figure5(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_records(
        results,
        [
            _record(
                method="split",
                seed=0,
                rho=1.0,
                cov=0.88,
                dataset="openml_temporal",
                shift="temporal",
                n_cal=500,
                domain_detail="task_id=31",
            ),
            _record(
                method="split",
                seed=1,
                rho=1.0,
                cov=0.92,
                dataset="openml_temporal",
                shift="temporal",
                n_cal=500,
                domain_detail="task_id=7592",
            ),
        ],
    )

    aggregate = aggregate_results(results, output=tmp_path / "aggregate.csv")
    figure5 = make_figure5_data(results, tmp_path / "figure5.csv")

    assert set(aggregate["domain_detail"]) == {"task_id=31", "task_id=7592"}
    assert set(figure5["domain_detail"]) == {"task_id=31", "task_id=7592"}
    assert len(aggregate) == 2
    assert len(figure5) == 2


def test_multi_root_aggregate_deduplicates_cell_ids_by_source_priority(tmp_path: Path) -> None:
    pilot = tmp_path / "pilot_fixture"
    plan = tmp_path / "plan_fixture"
    _write_records(pilot, [_record(method="split", seed=0, rho=0.0, cov=0.10)])
    _write_records(plan, [_record(method="split", seed=0, rho=0.0, cov=0.90)])

    aggregate = aggregate_results([pilot, plan], output=tmp_path / "aggregate.csv")

    assert len(aggregate) == 1
    assert aggregate["seed_count"].iloc[0] == 1
    assert aggregate["cov_mean"].iloc[0] == pytest.approx(0.90)


def test_table_s1_ignores_records_without_structural_slice(tmp_path: Path) -> None:
    results = tmp_path / "results"
    temporal_record = _record(
        method="split",
        seed=1,
        rho=0.0,
        cov=0.90,
        dataset="ts_stream",
        shift="temporal",
        horizon=1,
    )
    temporal_record["worst_slice_cov"] = None
    temporal_record["slice_def"] = None
    temporal_record["slice_n"] = None
    _write_records(
        results,
        [
            _record(method="split", seed=0, rho=0.0, cov=0.91),
            temporal_record,
        ],
    )

    table = make_table_s1(results, tmp_path / "table_s1.csv")

    assert len(table) == 1
    assert table["slice_def"].iloc[0] == "class:class=0"
    assert int(table["slice_n_min"].iloc[0]) == 60


def test_current_artifact_bundle_writes_manifest_and_outputs(tmp_path: Path) -> None:
    results_root = tmp_path / "results"
    _write_records(results_root / "plan_fixture", _artifact_records())
    artifact_paths = {
        "table1": tmp_path / "tables" / "table1.csv",
        "table2": tmp_path / "tables" / "table2.csv",
        "table3": tmp_path / "tables" / "table3.csv",
        "table_s1": tmp_path / "tables" / "table_s1.csv",
        "table_a1": tmp_path / "tables" / "table_a1.csv",
        "figure2": tmp_path / "figures" / "figure2.csv",
        "figure4": tmp_path / "figures" / "figure4.csv",
        "figure5": tmp_path / "figures" / "figure5.csv",
    }
    manifest_output = tmp_path / "tables" / "manifest.csv"

    manifest = build_current_artifact_bundle(
        results_root,
        artifact_paths=artifact_paths,
        manifest_output=manifest_output,
    )

    assert set(manifest["artifact_key"]) == set(artifact_paths)
    assert manifest["status"].eq("pass").all()
    assert manifest["row_count"].gt(0).all()
    assert manifest["result_root_count"].eq(1).all()
    assert manifest_output.exists()
    for path in artifact_paths.values():
        assert path.exists()
        assert len(pd.read_csv(path)) > 0


def _build_summary_fixture_artifacts(tmp_path: Path) -> dict[str, Path]:
    results = tmp_path / "results"
    _write_records(results, _artifact_records())
    paths = {
        "table1": tmp_path / "table1.csv",
        "table2": tmp_path / "table2.csv",
        "table3": tmp_path / "table3.csv",
        "table_s1": tmp_path / "table_s1.csv",
        "table_a1": tmp_path / "table_a1.csv",
        "figure2": tmp_path / "figure2.csv",
        "figure4": tmp_path / "figure4.csv",
        "figure5": tmp_path / "figure5.csv",
    }
    make_table1(results, paths["table1"])
    make_table2(results, paths["table2"])
    make_table3(results, paths["table3"])
    make_table_s1(results, paths["table_s1"])
    make_table_a1(results, paths["table_a1"])
    make_figure2_data(results, paths["figure2"])
    make_figure4_data(results, paths["figure4"])
    make_figure5_data(results, paths["figure5"])
    claim_gate = tmp_path / "claim_gate.csv"
    claim_gate.write_text(
        "artifact_key,path,exists,has_content,passed,status,reason\n"
        "table1,table1.csv,true,true,true,pass,ok\n"
        "implementation_checklist,checklist.csv,true,true,false,fail,implementation_checklist:failed_rows\n"
        "clean_rebuild,clean_rebuild.md,true,true,false,fail,clean_rebuild:missing_pass_status\n",
        encoding="utf-8",
    )
    paths["claim_gate"] = claim_gate
    return paths


def test_manuscript_summary_describes_artifacts_without_unlocking_claims(
    tmp_path: Path,
) -> None:
    paths = _build_summary_fixture_artifacts(tmp_path)
    output = build_manuscript_summary(
        tmp_path / "manuscript_summary.md",
        table1=paths["table1"],
        table2=paths["table2"],
        table3=paths["table3"],
        table_s1=paths["table_s1"],
        table_a1=paths["table_a1"],
        figure2=paths["figure2"],
        figure4=paths["figure4"],
        figure5=paths["figure5"],
        claim_gate=paths["claim_gate"],
        manifest=None,
    )

    text = output.read_text(encoding="utf-8")
    assert "Submission claim status: preliminary-results-ready" in text
    assert "Preliminary result status: current local CSV artifacts" in text
    assert "implementation_checklist:failed_rows" in text
    assert "clean_rebuild:missing_pass_status" in text
    assert "Current Artifact Counts" in text
    assert "Conservative Empirical Readback" in text
    assert "preliminary manuscript results" in text
    assert "full-release-ready" in text


def test_manuscript_summary_cli_writes_markdown(tmp_path: Path) -> None:
    paths = _build_summary_fixture_artifacts(tmp_path)
    output = tmp_path / "cli_summary.md"

    exit_code = main(
        [
            "manuscript-summary",
            "--output",
            str(output),
            "--table1",
            str(paths["table1"]),
            "--table2",
            str(paths["table2"]),
            "--table3",
            str(paths["table3"]),
            "--table-s1",
            str(paths["table_s1"]),
            "--table-a1",
            str(paths["table_a1"]),
            "--figure2",
            str(paths["figure2"]),
            "--figure4",
            str(paths["figure4"]),
            "--figure5",
            str(paths["figure5"]),
            "--claim-gate",
            str(paths["claim_gate"]),
            "--no-manifest",
        ]
    )

    assert exit_code == 0
    assert "CoverStress Manuscript Artifact Summary" in output.read_text(encoding="utf-8")


def _write_claim_ledger_fixture_artifacts(tmp_path: Path) -> dict[str, Path]:
    paths = {
        "table1": tmp_path / "table1.csv",
        "table2": tmp_path / "table2.csv",
        "table3": tmp_path / "table3.csv",
        "figure2": tmp_path / "figure2.csv",
        "figure4": tmp_path / "figure4.csv",
        "figure5": tmp_path / "figure5.csv",
        "manifest": tmp_path / "manifest.csv",
        "result_provenance": tmp_path / "result_provenance.csv",
    }
    pd.DataFrame(
        [
            {
                "dataset": "synthetic_covariate",
                "shift": "covariate",
                "method": "split",
                "base_model_id": "bm_a",
                "rho": 0.0,
                "cov_mean": 0.9,
                "signed_gap_mean": 0.0,
                "vr_0p02": 0.0,
            },
            {
                "dataset": "ts_stream",
                "shift": "temporal",
                "method": "split",
                "base_model_id": "ts_xgboost_direct",
                "rho": 1.0,
                "cov_mean": 0.2,
                "signed_gap_mean": -0.7,
                "vr_0p02": 1.0,
            },
        ]
    ).to_csv(paths["table1"], index=False)
    pd.DataFrame(
        [
            {
                "dataset": "ts_stream",
                "shift": "temporal",
                "method": "split",
                "base_model_id": "ts_autoarima",
                "signed_gap_vs_native_slope": -0.1,
                "within_task_slope_spread": 0.5,
            },
            {
                "dataset": "ts_stream",
                "shift": "temporal",
                "method": "split",
                "base_model_id": "ts_xgboost_direct",
                "signed_gap_vs_native_slope": -0.6,
                "within_task_slope_spread": 0.5,
            },
        ]
    ).to_csv(paths["table2"], index=False)
    pd.DataFrame(
        [
            {
                "weighted_oracle_signed_gap_mean": 0.01,
                "bbse_label_shift_signed_gap_mean": 0.02,
                "weighted_estimated_logistic_signed_gap_mean": 0.03,
                "lr_qr_signed_gap_mean": 0.04,
                "split_signed_gap_mean": -0.1,
                "bbse_excluded_count": 0,
            }
        ]
    ).to_csv(paths["table3"], index=False)
    pd.DataFrame(
        [
            {
                "method": "aps",
                "rank_reversal_candidate": True,
                "rank_reversal_supported": False,
            },
            {
                "method": "split",
                "rank_reversal_candidate": False,
                "rank_reversal_supported": False,
            },
        ]
    ).to_csv(paths["figure2"], index=False)
    pd.DataFrame(
        [
            {"method": "cptc", "horizon": 1, "absolute_gap_mean": 0.01},
            {"method": "split", "horizon": 1, "absolute_gap_mean": 0.2},
        ]
    ).to_csv(paths["figure4"], index=False)
    pd.DataFrame(
        [
            {
                "dataset": "openml_temporal",
                "domain_detail": "task_id=31",
                "shift": "temporal",
                "rho": 1.0,
                "n_cal": 50,
                "signed_gap_vs_n_cal_slope": -0.00005,
            },
            {
                "dataset": "synthetic_covariate",
                "domain_detail": "",
                "shift": "covariate",
                "rho": 0.5,
                "n_cal": 100,
                "signed_gap_vs_n_cal_slope": 0.00001,
            },
        ]
    ).to_csv(paths["figure5"], index=False)
    pd.DataFrame(
        [
            {
                "artifact_key": key,
                "path": str(paths[key]),
                "row_count": len(pd.read_csv(paths[key])),
                "result_root_count": 3,
                "status": "pass",
            }
            for key in ["table1", "table2", "table3", "figure2", "figure4", "figure5"]
        ]
    ).to_csv(paths["manifest"], index=False)
    pd.DataFrame(
        [
            {
                "check_id": "result_record_identity_and_splits",
                "status": "pass",
                "record_count": 12,
                "result_root_count": 3,
            }
        ]
    ).to_csv(paths["result_provenance"], index=False)
    return paths


def test_claim_ledger_builds_traceable_rows(tmp_path: Path) -> None:
    paths = _write_claim_ledger_fixture_artifacts(tmp_path)
    output = tmp_path / "claim_ledger.csv"

    frame = build_claim_ledger(
        output,
        table1=paths["table1"],
        table2=paths["table2"],
        table3=paths["table3"],
        figure2=paths["figure2"],
        figure4=paths["figure4"],
        figure5=paths["figure5"],
        manifest=paths["manifest"],
        result_provenance=paths["result_provenance"],
    )

    assert list(frame.columns) == CLAIM_LEDGER_COLUMNS
    assert frame["status"].eq("pass").all()
    assert set(frame["claim_id"]) == {
        "artifact_boundary_counts",
        "result_record_provenance",
        "table1_split_degradation",
        "table2_base_predictor_sensitivity",
        "figure2_rank_reversal_support",
        "table3_recovery_gap_means",
        "figure4_temporal_absolute_gap",
        "figure5_calibration_size_sensitivity",
    }
    assert frame["artifact_path"].map(lambda path: Path(path).exists()).all()
    assert frame["row_filter"].astype(str).str.len().min() > 0
    assert frame["forbidden_wording"].astype(str).str.len().min() > 0
    observed = frame.loc[
        frame["claim_id"] == "table3_recovery_gap_means", "observed_value"
    ].iloc[0]
    assert "split=0.1000" in observed


def test_claim_ledger_cli_writes_csv(tmp_path: Path) -> None:
    paths = _write_claim_ledger_fixture_artifacts(tmp_path)
    output = tmp_path / "claim_ledger_cli.csv"

    exit_code = main(
        [
            "claim-ledger",
            "--output",
            str(output),
            "--table1",
            str(paths["table1"]),
            "--table2",
            str(paths["table2"]),
            "--table3",
            str(paths["table3"]),
            "--figure2",
            str(paths["figure2"]),
            "--figure4",
            str(paths["figure4"]),
            "--figure5",
            str(paths["figure5"]),
            "--manifest",
            str(paths["manifest"]),
            "--result-provenance",
            str(paths["result_provenance"]),
            "--assert-pass",
        ]
    )

    assert exit_code == 0
    frame = pd.read_csv(output)
    assert len(frame) == 8
    assert frame["status"].eq("pass").all()


def test_ieie_readiness_reports_author_metadata_blockers(tmp_path: Path) -> None:
    paths = _write_ieie_readiness_fixture(tmp_path, placeholder=True)
    output = tmp_path / "ieie_readiness.csv"
    summary = tmp_path / "ieie_readiness.md"

    frame = build_ieie_submission_readiness(
        output,
        tex=paths["tex"],
        pdf=paths["pdf"],
        log=paths["log"],
        support=paths["support"],
        package_dir=None,
        package_archive=None,
        summary_output=summary,
    )

    failed = set(frame.loc[~frame["passed"].astype(bool), "check_id"])
    assert "metadata_placeholder_author_names" in failed
    assert "metadata_placeholder_running_author" in failed
    assert "metadata_placeholder_email" in failed
    assert "orcid_scholarone_confirmed" in failed
    assert "regular_paper_page_count" not in failed
    assert "abstract_word_count" not in failed
    assert summary.exists()
    assert "Overall status: not_ready" in summary.read_text()


def test_ieie_readiness_passes_clean_metadata_fixture(tmp_path: Path) -> None:
    paths = _write_ieie_readiness_fixture(tmp_path, placeholder=False)
    output = tmp_path / "ieie_readiness.csv"

    frame = assert_ieie_submission_ready(
        output,
        tex=paths["tex"],
        pdf=paths["pdf"],
        log=paths["log"],
        support=paths["support"],
        package_dir=None,
        package_archive=None,
        summary_output=None,
    )

    assert output.exists()
    assert frame["passed"].astype(bool).all()


def test_ieie_readiness_cli_asserts_on_placeholders(tmp_path: Path) -> None:
    paths = _write_ieie_readiness_fixture(tmp_path, placeholder=True)
    output = tmp_path / "ieie_readiness_cli.csv"

    exit_code = main(
        [
            "ieie-readiness",
            "--output",
            str(output),
            "--summary-output",
            str(tmp_path / "ieie_readiness_cli.md"),
            "--tex",
            str(paths["tex"]),
            "--pdf",
            str(paths["pdf"]),
            "--log",
            str(paths["log"]),
            "--support",
            str(paths["support"]),
            "--package-dir",
            str(tmp_path / "missing_package"),
            "--package-archive",
            str(tmp_path / "missing_package.zip"),
            "--assert-ready",
        ]
    )

    assert exit_code == 1
    frame = pd.read_csv(output)
    failed = set(frame.loc[~frame["passed"].astype(bool), "check_id"])
    assert "metadata_placeholder_author_names" in failed
    assert "package_expected_files_present" in failed


def test_figure4_requires_temporal_horizon_records(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_records(results, [_record(method="split", seed=0, rho=0.0, cov=0.9)])
    with pytest.raises(ValueError, match="non-null horizon"):
        make_figure4_data(results, tmp_path / "figure4.csv")


def test_artifact_csvs_are_written(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_records(results, _artifact_records())
    output = tmp_path / "table1.csv"
    frame = make_table1(results, output)
    reloaded = pd.read_csv(output)
    assert len(reloaded) == len(frame)


def test_render_all_figures_writes_nonempty_files(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_records(results, _artifact_records())
    figure2 = make_figure2_data(results, tmp_path / "figure2.csv")
    figure4 = make_figure4_data(results, tmp_path / "figure4.csv")
    figure5 = make_figure5_data(results, tmp_path / "figure5.csv")

    outputs = render_all_figures(
        figure2_data=figure2,
        figure4_data=figure4,
        figure5_data=figure5,
        output_dir=tmp_path / "rendered",
        formats=("png",),
        stem_suffix="fixture",
    )

    assert set(outputs) == {"figure2", "figure4", "figure5"}
    for paths in outputs.values():
        assert len(paths) == 1
        assert paths[0].exists()
        assert paths[0].stat().st_size > 0


def test_render_figures_cli_writes_nonempty_files(tmp_path: Path) -> None:
    results = tmp_path / "results"
    _write_records(results, _artifact_records())
    figure2 = tmp_path / "figure2.csv"
    figure4 = tmp_path / "figure4.csv"
    figure5 = tmp_path / "figure5.csv"
    make_figure2_data(results, figure2)
    make_figure4_data(results, figure4)
    make_figure5_data(results, figure5)

    exit_code = main(
        [
            "render-figures",
            "--figure2-data",
            str(figure2),
            "--figure4-data",
            str(figure4),
            "--figure5-data",
            str(figure5),
            "--output-dir",
            str(tmp_path / "cli_rendered"),
            "--formats",
            "png",
            "--stem-suffix",
            "cli",
        ]
    )

    assert exit_code == 0
    for name in ["figure2_cli.png", "figure4_cli.png", "figure5_cli.png"]:
        path = tmp_path / "cli_rendered" / name
        assert path.exists()
        assert path.stat().st_size > 0
