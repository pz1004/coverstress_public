"""Numerical fidelity gate for primary method comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coverstress.utils import ensure_dir

REQUIRED_METHODS = ("mscp", "enbpi", "agaci", "cptc", "lr_qr")


def evaluate_method_fidelity(
    evidence: str | Path,
    *,
    output: str | Path,
    coverage_tolerance: float = 0.02,
    relative_efficiency_tolerance: float = 0.10,
) -> pd.DataFrame:
    """Label adapters verified only when a published headline metric is reproduced."""

    source = Path(evidence)
    if not source.exists():
        raise FileNotFoundError(f"method-fidelity evidence not found: {source}")
    frame = pd.read_csv(source)
    rows: list[dict[str, Any]] = []
    for method in REQUIRED_METHODS:
        candidates = frame.loc[frame.get("method", pd.Series(dtype=str)).astype(str) == method]
        if candidates.empty:
            rows.append(
                {
                    "method": method,
                    "fidelity_status": "illustrative_adapter",
                    "primary_comparison_eligible": False,
                    "coverage_absolute_error": np.nan,
                    "efficiency_relative_error": np.nan,
                    "reason": "missing_published_headline_reproduction",
                }
            )
            continue
        candidate = candidates.iloc[-1]
        coverage_error = np.nan
        efficiency_error = np.nan
        if pd.notna(candidate.get("reference_coverage")) and pd.notna(
            candidate.get("reproduced_coverage")
        ):
            coverage_error = abs(
                float(candidate["reproduced_coverage"])
                - float(candidate["reference_coverage"])
            )
        if pd.notna(candidate.get("reference_efficiency")) and pd.notna(
            candidate.get("reproduced_efficiency")
        ):
            denominator = max(abs(float(candidate["reference_efficiency"])), 1e-12)
            efficiency_error = abs(
                float(candidate["reproduced_efficiency"])
                - float(candidate["reference_efficiency"])
            ) / denominator
        metric = str(candidate.get("headline_metric", "")).strip().lower()
        if metric == "coverage":
            passed = bool(np.isfinite(coverage_error) and coverage_error <= coverage_tolerance)
            reason = "coverage_within_tolerance" if passed else "coverage_outside_tolerance"
        elif metric == "efficiency":
            passed = bool(
                np.isfinite(efficiency_error)
                and efficiency_error <= relative_efficiency_tolerance
            )
            reason = "efficiency_within_tolerance" if passed else "efficiency_outside_tolerance"
        else:
            passed = bool(
                (
                    np.isfinite(coverage_error)
                    and coverage_error <= coverage_tolerance
                )
                or (
                    np.isfinite(efficiency_error)
                    and efficiency_error <= relative_efficiency_tolerance
                )
            )
            reason = (
                "published_metric_within_tolerance"
                if passed
                else "no_published_metric_within_tolerance"
            )
        rows.append(
            {
                "method": method,
                "fidelity_status": "verified" if passed else "illustrative_adapter",
                "primary_comparison_eligible": passed,
                "coverage_absolute_error": coverage_error,
                "efficiency_relative_error": efficiency_error,
                "reason": reason,
                "source_reference": candidate.get("source_reference", ""),
                "official_code_reference": candidate.get("official_code_reference", ""),
            }
        )
    result = pd.DataFrame(rows)
    target = Path(output)
    ensure_dir(target.parent)
    result.to_csv(target, index=False)
    return result


def fidelity_verified_methods(path: str | Path) -> tuple[str, ...]:
    frame = pd.read_csv(path)
    eligible = frame.loc[
        frame["primary_comparison_eligible"].astype(str).str.lower().isin(
            {"true", "1", "yes"}
        )
    ]
    return tuple(sorted(eligible["method"].astype(str).unique()))
