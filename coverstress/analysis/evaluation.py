"""Venue-neutral evidence gates and paired statistical estimands."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from coverstress.analysis.evidence_manifest import load_frozen_evidence_manifest
from coverstress.utils import ensure_dir, load_yaml

PAIRING_KEYS = [
    "dataset",
    "domain_detail",
    "shift",
    "rho",
    "base_model_id",
    "alpha",
    "n_cal",
    "horizon",
    "seed",
]
PAIRED_EFFECT_COLUMNS = [
    "dataset",
    "method",
    "baseline",
    "paired_seed_cell_count",
    "mean_absolute_gap_improvement",
    "improvement_fraction",
    "mean_relative_normalized_set_size_reduction",
    "mean_relative_mean_interval_length_reduction",
]
SUMMARY_COLUMNS = [
    "metric",
    "configured_cell_weighted_mean",
    "equal_dataset_macro_mean",
    "hierarchical_bootstrap_ci_low",
    "hierarchical_bootstrap_ci_high",
    "cell_count",
    "dataset_count",
    "seed_count",
]
CALIBRATION_CONTRAST_COLUMNS = [
    "contrast",
    "paired_count",
    "mean_change_in_absolute_gap_high_minus_low",
    "improved_fraction",
    "median_high_n_cal",
]
RANK_REVERSAL_COLUMNS = [
    "dataset",
    "method",
    "n_cal",
    "alpha",
    "horizon",
    "predictor_a",
    "predictor_b",
    "low_rho",
    "high_rho",
    "seed_count",
    "low_mean_difference",
    "low_ci_low",
    "low_ci_high",
    "high_mean_difference",
    "high_ci_low",
    "high_ci_high",
    "low_p_value",
    "high_p_value",
    "low_p_holm",
    "high_p_holm",
    "rank_reversal_supported",
]


def _normalise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    normalized = frame.copy()
    for column in ("domain_detail", "horizon"):
        if column not in normalized:
            normalized[column] = ""
        normalized[column] = normalized[column].astype(object)
        normalized.loc[normalized[column].isna(), column] = ""
    for column in (
        "normalized_set_size",
        "mean_interval_length",
    ):
        if column not in normalized:
            normalized[column] = np.nan
    if "rho" not in normalized and "native_intensity" in normalized:
        normalized["rho"] = normalized["native_intensity"]
    return normalized


def hierarchical_bootstrap_mean_ci(
    frame: pd.DataFrame,
    *,
    value_column: str,
    dataset_column: str = "dataset",
    seed_column: str = "seed",
    n_boot: int = 5000,
    seed: int = 0,
) -> tuple[float, float]:
    """Resample datasets first, then seeds within each sampled dataset."""

    data = frame[[dataset_column, seed_column, value_column]].copy()
    data[value_column] = pd.to_numeric(data[value_column], errors="coerce")
    data = data.dropna()
    datasets = sorted(data[dataset_column].astype(str).unique())
    if not datasets:
        return float("nan"), float("nan")
    rng = np.random.default_rng(int(seed))
    draws = np.empty(int(n_boot), dtype=float)
    grouped = {
        dataset: data.loc[data[dataset_column].astype(str) == dataset]
        for dataset in datasets
    }
    for bootstrap_index in range(int(n_boot)):
        sampled_datasets = rng.choice(datasets, size=len(datasets), replace=True)
        dataset_means: list[float] = []
        for dataset in sampled_datasets:
            group = grouped[str(dataset)]
            seeds = group[seed_column].unique()
            sampled_seeds = rng.choice(seeds, size=len(seeds), replace=True)
            seed_means = [
                float(group.loc[group[seed_column] == sampled_seed, value_column].mean())
                for sampled_seed in sampled_seeds
            ]
            dataset_means.append(float(np.mean(seed_means)))
        draws[bootstrap_index] = float(np.mean(dataset_means))
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def configured_and_dataset_macro_summaries(frame: pd.DataFrame) -> pd.DataFrame:
    """Report cell-weighted and equal-dataset macro summaries side by side."""

    data = _normalise_columns(frame)
    metric_columns = [
        column
        for column in ("signed_gap", "normalized_set_size", "mean_interval_length")
        if column in data
    ]
    cell_keys = [
        key
        for key in (
            "method",
            "dataset",
            "domain_detail",
            "shift",
            "rho",
            "base_model_id",
            "alpha",
            "n_cal",
            "horizon",
        )
        if key in data
    ]
    rows: list[dict[str, Any]] = []
    for metric in metric_columns:
        cell_means = (
            data.groupby(cell_keys, dropna=False)[metric].mean().reset_index()
        )
        valid = pd.to_numeric(cell_means[metric], errors="coerce").dropna()
        dataset_means = (
            cell_means.groupby("dataset", dropna=False)[metric].mean().dropna()
        )
        ci_low, ci_high = hierarchical_bootstrap_mean_ci(
            data,
            value_column=metric,
        )
        rows.append(
            {
                "metric": metric,
                "configured_cell_weighted_mean": float(valid.mean()),
                "equal_dataset_macro_mean": float(dataset_means.mean()),
                "hierarchical_bootstrap_ci_low": ci_low,
                "hierarchical_bootstrap_ci_high": ci_high,
                "cell_count": int(len(valid)),
                "dataset_count": int(len(dataset_means)),
                "seed_count": int(data["seed"].nunique()),
            }
        )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def exact_paired_method_effects(
    frame: pd.DataFrame,
    *,
    baseline_by_dataset: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Pair every method to its baseline on the exact cell-and-seed key."""

    data = _normalise_columns(frame)
    baseline_by_dataset = baseline_by_dataset or {}
    rows: list[dict[str, Any]] = []
    for dataset, dataset_frame in data.groupby("dataset", dropna=False):
        default_baseline = "mscp" if dataset_frame["horizon"].astype(str).ne("").any() else "split"
        baseline_method = baseline_by_dataset.get(str(dataset), default_baseline)
        baseline = dataset_frame.loc[
            dataset_frame["method"] == baseline_method,
            PAIRING_KEYS + ["signed_gap", "normalized_set_size", "mean_interval_length"],
        ].copy()
        for method in sorted(set(dataset_frame["method"]) - {baseline_method}):
            candidate = dataset_frame.loc[
                dataset_frame["method"] == method,
                PAIRING_KEYS + ["signed_gap", "normalized_set_size", "mean_interval_length"],
            ].copy()
            paired = candidate.merge(
                baseline,
                on=PAIRING_KEYS,
                suffixes=("_method", "_baseline"),
                validate="one_to_one",
            )
            if paired.empty:
                continue
            gap_improvement = (
                paired["signed_gap_baseline"].abs()
                - paired["signed_gap_method"].abs()
            )
            row = {
                "dataset": dataset,
                "method": method,
                "baseline": baseline_method,
                "paired_seed_cell_count": int(len(paired)),
                "mean_absolute_gap_improvement": float(gap_improvement.mean()),
                "improvement_fraction": float((gap_improvement >= 0.01).mean()),
            }
            for efficiency in ("normalized_set_size", "mean_interval_length"):
                baseline_column = f"{efficiency}_baseline"
                method_column = f"{efficiency}_method"
                valid = paired[[baseline_column, method_column]].dropna()
                if valid.empty:
                    row[f"mean_relative_{efficiency}_reduction"] = float("nan")
                else:
                    denominator = valid[baseline_column].abs().clip(lower=1e-12)
                    row[f"mean_relative_{efficiency}_reduction"] = float(
                        ((valid[baseline_column] - valid[method_column]) / denominator).mean()
                    )
            rows.append(row)
    return pd.DataFrame(rows, columns=PAIRED_EFFECT_COLUMNS)


def temporal_paired_effects_vs_mscp(frame: pd.DataFrame) -> pd.DataFrame:
    data = _normalise_columns(frame)
    temporal = data.loc[data["horizon"].astype(str).ne("")].copy()
    if temporal.empty:
        return pd.DataFrame(columns=PAIRED_EFFECT_COLUMNS)
    return exact_paired_method_effects(
        temporal,
        baseline_by_dataset={str(dataset): "mscp" for dataset in temporal["dataset"].unique()},
    )


def calibration_size_contrasts(frame: pd.DataFrame) -> pd.DataFrame:
    """Pair n_cal=50 vs 500 and 500 vs each cell's maximum feasible size."""

    data = _normalise_columns(frame)
    match_keys = [
        key
        for key in (
            "method",
            "dataset",
            "domain_detail",
            "shift",
            "rho",
            "base_model_id",
            "alpha",
            "horizon",
            "seed",
        )
        if key in data
    ]
    rows: list[dict[str, Any]] = []
    max_by_key = data.groupby(match_keys, dropna=False)["n_cal"].transform("max")
    data = data.assign(max_feasible_n_cal=max_by_key)
    for low, high_label in ((50, "500"), (500, "max")):
        low_frame = data.loc[data["n_cal"] == low].copy()
        high_frame = (
            data.loc[data["n_cal"] == 500].copy()
            if high_label == "500"
            else data.loc[data["n_cal"] == data["max_feasible_n_cal"]].copy()
        )
        paired = low_frame.merge(
            high_frame,
            on=match_keys,
            suffixes=("_low", "_high"),
        )
        if paired.empty:
            continue
        paired = paired.loc[paired["n_cal_low"] != paired["n_cal_high"]]
        if paired.empty:
            continue
        gap_change = paired["signed_gap_high"].abs() - paired["signed_gap_low"].abs()
        rows.append(
            {
                "contrast": f"{low}_vs_{high_label}",
                "paired_count": int(len(paired)),
                "mean_change_in_absolute_gap_high_minus_low": float(gap_change.mean()),
                "improved_fraction": float((gap_change < 0).mean()),
                "median_high_n_cal": float(paired["n_cal_high"].median()),
            }
        )
    return pd.DataFrame(rows, columns=CALIBRATION_CONTRAST_COLUMNS)


def _paired_bootstrap_ci(
    values: np.ndarray,
    *,
    seed: int,
    n_boot: int = 5000,
) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(int(seed))
    draws = np.asarray(
        [
            np.mean(rng.choice(array, size=len(array), replace=True))
            for _ in range(int(n_boot))
        ]
    )
    return tuple(float(value) for value in np.quantile(draws, [0.025, 0.975]))


def _holm_adjust(p_values: Sequence[float]) -> list[float]:
    count = len(p_values)
    order = np.argsort(np.asarray(p_values, dtype=float))
    adjusted = np.empty(count, dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, float(p_values[index]) * (count - rank))
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def pairwise_rank_reversal_support(
    frame: pd.DataFrame,
    *,
    metric: str = "signed_gap",
    minimum_seeds: int = 30,
    effect_threshold: float = 0.02,
) -> pd.DataFrame:
    """Test predictor-order reversals between lowest and highest shift on common seeds."""

    data = _normalise_columns(frame)
    rows: list[dict[str, Any]] = []
    group_keys = ["dataset", "method", "n_cal", "alpha", "horizon"]
    for group_values, group in data.groupby(group_keys, dropna=False):
        predictors = sorted(group["base_model_id"].astype(str).unique())
        rho_values = sorted(pd.to_numeric(group["rho"], errors="coerce").dropna().unique())
        if len(predictors) < 2 or len(rho_values) < 2:
            continue
        low_rho, high_rho = float(rho_values[0]), float(rho_values[-1])
        for predictor_a, predictor_b in combinations(predictors, 2):
            differences: dict[str, pd.Series] = {}
            for label, rho in (("low", low_rho), ("high", high_rho)):
                subset = group.loc[pd.to_numeric(group["rho"]) == rho]
                wide = subset.pivot_table(
                    index="seed",
                    columns="base_model_id",
                    values=metric,
                    aggfunc="mean",
                )
                if predictor_a in wide and predictor_b in wide:
                    differences[label] = (wide[predictor_a] - wide[predictor_b]).dropna()
            if set(differences) != {"low", "high"}:
                continue
            common = differences["low"].index.intersection(differences["high"].index)
            low = differences["low"].loc[common].to_numpy(dtype=float)
            high = differences["high"].loc[common].to_numpy(dtype=float)
            if len(common) == 0:
                continue
            low_ci = _paired_bootstrap_ci(low, seed=11)
            high_ci = _paired_bootstrap_ci(high, seed=17)
            try:
                low_p = 1.0 if np.allclose(low, 0.0) else float(wilcoxon(low).pvalue)
            except ValueError:
                low_p = 1.0
            try:
                high_p = (
                    1.0 if np.allclose(high, 0.0) else float(wilcoxon(high).pvalue)
                )
            except ValueError:
                high_p = 1.0
            rows.append(
                {
                    **dict(zip(group_keys, group_values, strict=True)),
                    "predictor_a": predictor_a,
                    "predictor_b": predictor_b,
                    "low_rho": low_rho,
                    "high_rho": high_rho,
                    "seed_count": int(len(common)),
                    "low_mean_difference": float(np.mean(low)),
                    "low_ci_low": low_ci[0],
                    "low_ci_high": low_ci[1],
                    "high_mean_difference": float(np.mean(high)),
                    "high_ci_low": high_ci[0],
                    "high_ci_high": high_ci[1],
                    "low_p_value": low_p,
                    "high_p_value": high_p,
                }
            )
    result = pd.DataFrame(rows)
    if result.empty:
        return pd.DataFrame(columns=RANK_REVERSAL_COLUMNS)
    p_values = result[["low_p_value", "high_p_value"]].to_numpy().ravel().tolist()
    adjusted = np.asarray(_holm_adjust(p_values)).reshape(-1, 2)
    result["low_p_holm"] = adjusted[:, 0]
    result["high_p_holm"] = adjusted[:, 1]
    result["rank_reversal_supported"] = (
        (result["seed_count"] >= int(minimum_seeds))
        & (result["low_mean_difference"].abs() >= float(effect_threshold))
        & (result["high_mean_difference"].abs() >= float(effect_threshold))
        & (np.sign(result["low_mean_difference"]) != np.sign(result["high_mean_difference"]))
        & (
            ((result["low_ci_low"] > 0) & (result["high_ci_high"] < 0))
            | ((result["low_ci_high"] < 0) & (result["high_ci_low"] > 0))
        )
        & (result["low_p_holm"] <= 0.05)
        & (result["high_p_holm"] <= 0.05)
    )
    return result.loc[:, RANK_REVERSAL_COLUMNS]


def _load_gate_spec(gate_spec: str | Path | dict[str, Any]) -> tuple[dict[str, Any], str]:
    if isinstance(gate_spec, dict):
        payload = dict(gate_spec)
    else:
        payload = load_yaml(Path(gate_spec))
    if int(payload.get("schema_version", -1)) != 1:
        raise ValueError("gate specification schema_version must be 1")
    required_conditions = {
        "static_degradation",
        "predictor_interaction",
        "non_oracle_signal",
        "traceability",
    }
    conditions = payload.get("conditions")
    if not isinstance(conditions, dict) or set(conditions) != required_conditions:
        raise ValueError(
            "gate specification must define exactly: "
            + ", ".join(sorted(required_conditions))
        )
    decision = payload.get("decision")
    if not isinstance(decision, dict) or not {"pass", "fail"}.issubset(decision):
        raise ValueError("gate specification decision must define pass and fail labels")
    checksum_payload = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return payload, hashlib.sha256(checksum_payload).hexdigest()


def evaluate_gate(
    evidence_manifest: str | Path,
    *,
    gate_spec: str | Path | dict[str, Any],
    fidelity_verified_methods: Iterable[str],
    output: str | Path,
) -> dict[str, Any]:
    """Evaluate a versioned, predeclared gate against one frozen universe."""

    specification, specification_checksum = _load_gate_spec(gate_spec)
    conditions = specification["conditions"]
    manifest, frame = load_frozen_evidence_manifest(
        evidence_manifest,
        require_included=False,
    )
    expected_universe = str(specification.get("universe", manifest.get("universe", "")))
    if expected_universe != str(manifest.get("universe", "")):
        raise ValueError(
            "gate specification universe does not match evidence manifest: "
            f"{expected_universe!r} != {manifest.get('universe')!r}"
        )
    data = _normalise_columns(frame)
    fidelity = {str(method) for method in fidelity_verified_methods}

    degradation_spec = conditions["static_degradation"]
    baseline_by_task = degradation_spec["baseline_by_task"]
    mean_threshold = float(degradation_spec["mean_signed_gap_max"])
    per_seed_threshold = float(degradation_spec["per_seed_signed_gap_max"])
    minimum_passing_seeds = int(degradation_spec["minimum_passing_seeds"])
    minimum_passing_datasets = int(degradation_spec["minimum_passing_datasets"])
    degradation_rows: list[dict[str, Any]] = []
    for dataset, group in data.groupby("dataset", dropna=False):
        task = "forecasting" if group["horizon"].astype(str).ne("").any() else "classification"
        baseline = str(baseline_by_task[task])
        baseline_rows = group.loc[group["method"] == baseline]
        if baseline_rows.empty:
            continue
        high_rho = pd.to_numeric(baseline_rows["rho"], errors="coerce").max()
        high = baseline_rows.loc[pd.to_numeric(baseline_rows["rho"]) == high_rho]
        per_cell = high.groupby(
            ["base_model_id", "domain_detail", "n_cal", "horizon"], dropna=False
        )
        for key, cell in per_cell:
            gaps = pd.to_numeric(cell["signed_gap"], errors="coerce").dropna()
            passing_seed_count = int((gaps < per_seed_threshold).sum())
            degradation_rows.append(
                {
                    "dataset": dataset,
                    "cell": [str(value) for value in key],
                    "mean_signed_gap": float(gaps.mean()),
                    "passing_seed_count": passing_seed_count,
                    "seed_count": int(len(gaps)),
                    "passes": bool(
                        float(gaps.mean()) <= mean_threshold
                        and passing_seed_count >= minimum_passing_seeds
                    ),
                }
            )
    degradation_dataset_count = len(
        {str(row["dataset"]) for row in degradation_rows if row["passes"]}
    )

    interaction_spec = conditions["predictor_interaction"]
    interaction_threshold = float(interaction_spec["minimum_absolute_difference"])
    minimum_direction_agreement = int(interaction_spec["minimum_direction_agreement"])
    minimum_interactions = int(interaction_spec["minimum_passing_comparisons"])
    interaction_rows: list[dict[str, Any]] = []
    for (dataset, method), group in data.groupby(["dataset", "method"], dropna=False):
        predictors = sorted(group["base_model_id"].astype(str).unique())
        rho_values = sorted(pd.to_numeric(group["rho"], errors="coerce").dropna().unique())
        if len(predictors) < 2 or len(rho_values) < 2:
            continue
        low_rho, high_rho = rho_values[0], rho_values[-1]
        per_seed = (
            group.groupby(["base_model_id", "seed", "rho"], dropna=False)["signed_gap"]
            .mean()
            .reset_index()
        )
        for predictor_a, predictor_b in combinations(predictors, 2):
            changes: dict[str, pd.Series] = {}
            for predictor in (predictor_a, predictor_b):
                subset = per_seed.loc[per_seed["base_model_id"] == predictor]
                wide = subset.pivot(index="seed", columns="rho", values="signed_gap")
                if low_rho in wide and high_rho in wide:
                    changes[predictor] = wide[high_rho] - wide[low_rho]
            if len(changes) != 2:
                continue
            common = changes[predictor_a].index.intersection(changes[predictor_b].index)
            difference = (
                changes[predictor_a].loc[common] - changes[predictor_b].loc[common]
            )
            mean_difference = float(difference.mean())
            direction_count = int((np.sign(difference) == np.sign(mean_difference)).sum())
            interaction_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "predictors": [predictor_a, predictor_b],
                    "mean_between_predictor_degradation_difference": mean_difference,
                    "direction_agreement_count": direction_count,
                    "seed_count": int(len(difference)),
                    "passes": bool(
                        abs(mean_difference) >= interaction_threshold
                        and direction_count >= minimum_direction_agreement
                    ),
                }
            )

    signal_spec = conditions["non_oracle_signal"]
    minimum_gap_improvement = float(
        signal_spec["minimum_mean_absolute_gap_improvement"]
    )
    minimum_improvement_fraction = float(signal_spec["minimum_improvement_fraction"])
    minimum_efficiency_reduction = float(
        signal_spec["minimum_relative_efficiency_reduction"]
    )
    maximum_gap_worsening = float(signal_spec["maximum_allowed_gap_worsening"])
    minimum_signals = int(signal_spec["minimum_passing_comparisons"])
    paired = exact_paired_method_effects(data)
    signal_rows: list[dict[str, Any]] = []
    if not paired.empty:
        for row in paired.to_dict(orient="records"):
            if str(row["method"]) not in fidelity:
                continue
            gap_pass = (
                float(row["mean_absolute_gap_improvement"]) >= minimum_gap_improvement
                and float(row["improvement_fraction"]) >= minimum_improvement_fraction
            )
            efficiency_values = [
                row.get("mean_relative_normalized_set_size_reduction"),
                row.get("mean_relative_mean_interval_length_reduction"),
            ]
            efficiency_pass = any(
                value is not None
                and np.isfinite(float(value))
                and float(value) >= minimum_efficiency_reduction
                for value in efficiency_values
            ) and float(row["mean_absolute_gap_improvement"]) >= -maximum_gap_worsening
            signal_rows.append(
                {
                    **row,
                    "gap_signal_pass": bool(gap_pass),
                    "efficiency_signal_pass": bool(efficiency_pass),
                    "passes": bool(gap_pass or efficiency_pass),
                }
            )

    traceability_spec = conditions["traceability"]
    traceability_passes = bool(
        (
            not bool(traceability_spec.get("require_included", True))
            or manifest.get("inclusion_status") == "included"
        )
        and float(manifest.get("planned_to_observed_coverage", 0.0))
        >= float(traceability_spec["required_coverage"])
        and (
            not bool(traceability_spec.get("require_no_exclusions", True))
            or not manifest.get("exclusion_reasons")
        )
    )
    gate = {
        "schema_version": 1,
        "gate_id": specification.get("gate_id", "unnamed_gate"),
        "gate_specification": (
            str(gate_spec) if not isinstance(gate_spec, dict) else "<in-memory>"
        ),
        "gate_specification_checksum": specification_checksum,
        "evidence_manifest": str(evidence_manifest),
        "evidence_universe": manifest.get("universe"),
        "static_degradation": {
            "passes": degradation_dataset_count >= minimum_passing_datasets,
            "passing_dataset_count": degradation_dataset_count,
            "required_passing_dataset_count": minimum_passing_datasets,
            "cells": degradation_rows,
        },
        "predictor_interaction": {
            "passes": sum(bool(row["passes"]) for row in interaction_rows)
            >= minimum_interactions,
            "passing_comparison_count": sum(
                bool(row["passes"]) for row in interaction_rows
            ),
            "required_passing_comparison_count": minimum_interactions,
            "cells": interaction_rows,
        },
        "non_oracle_signal": {
            "passes": sum(bool(row["passes"]) for row in signal_rows) >= minimum_signals,
            "passing_comparison_count": sum(bool(row["passes"]) for row in signal_rows),
            "required_passing_comparison_count": minimum_signals,
            "fidelity_verified_methods": sorted(fidelity),
            "cells": signal_rows,
        },
        "traceability": {
            "passes": traceability_passes,
            "inclusion_status": manifest.get("inclusion_status"),
            "coverage": manifest.get("planned_to_observed_coverage"),
            "exclusion_reasons": manifest.get("exclusion_reasons", []),
        },
    }
    gate["all_gates_pass"] = all(
        gate[name]["passes"]
        for name in (
            "static_degradation",
            "predictor_interaction",
            "non_oracle_signal",
            "traceability",
        )
    )
    gate["decision"] = specification["decision"][
        "pass" if gate["all_gates_pass"] else "fail"
    ]
    target = Path(output)
    ensure_dir(target.parent)
    target.write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return gate


def build_analysis_bundle(
    evidence_manifest: str | Path,
    *,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Build analysis artifacts exclusively from one included evidence manifest."""

    _, frame = load_frozen_evidence_manifest(evidence_manifest, require_included=True)
    target = ensure_dir(output_dir)
    artifacts = {
        "summaries": target / "configured_and_dataset_macro_summaries.csv",
        "paired_effects": target / "exact_paired_method_effects.csv",
        "temporal_effects": target / "temporal_effects_vs_mscp.csv",
        "calibration_size": target / "calibration_size_contrasts.csv",
        "rank_reversal": target / "rank_reversal_support.csv",
    }
    configured_and_dataset_macro_summaries(frame).to_csv(artifacts["summaries"], index=False)
    exact_paired_method_effects(frame).to_csv(artifacts["paired_effects"], index=False)
    temporal_paired_effects_vs_mscp(frame).to_csv(artifacts["temporal_effects"], index=False)
    calibration_size_contrasts(frame).to_csv(artifacts["calibration_size"], index=False)
    pairwise_rank_reversal_support(frame).to_csv(artifacts["rank_reversal"], index=False)
    return artifacts
