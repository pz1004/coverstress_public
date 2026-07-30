#!/usr/bin/env python3
"""Measure repeated real-case analysis and synthetic manifest overhead."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import tempfile
import time
import tracemalloc
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pandas as pd

from coverstress.analysis.evaluation import build_analysis_bundle
from coverstress.analysis.evidence_manifest import (
    build_evidence_manifest,
    load_frozen_evidence_manifest,
)
from coverstress.utils import ensure_dir


def _timed_with_peak[T](function: Callable[[], T]) -> tuple[T, float, int]:
    tracemalloc.start()
    started = time.perf_counter()
    try:
        result = function()
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, elapsed, int(peak)


def _iqr(values: list[float]) -> float:
    series = pd.Series(values, dtype=float)
    return float(series.quantile(0.75) - series.quantile(0.25))


def _summarize(
    raw: pd.DataFrame,
    *,
    group_column: str,
    metrics: tuple[str, ...],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for value, group in raw.groupby(group_column, sort=True):
        row: dict[str, object] = {
            group_column: int(value),
            "repeats": int(len(group)),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        }
        for metric in metrics:
            values = group[metric].astype(float).tolist()
            row[f"{metric}_median"] = statistics.median(values)
            row[f"{metric}_iqr"] = _iqr(values)
        row["manifest_checksum_deterministic"] = (
            group["manifest_checksum"].astype(str).nunique() == 1
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _real_benchmark(
    *,
    result_root: Path,
    source_paths: list[Path],
    counts: list[int],
    repeats: int,
    temporary_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    record_paths = sorted(result_root.glob("*.json"))
    if not record_paths:
        raise ValueError(f"no JSON records found under {result_root}")
    bounded_counts = sorted({min(int(value), len(record_paths)) for value in counts})
    if not bounded_counts or bounded_counts[0] < 1:
        raise ValueError("--count values must be positive")

    raw_rows: list[dict[str, object]] = []
    for count in bounded_counts:
        root = ensure_dir(temporary_root / f"real_records_{count}")
        records: list[dict[str, object]] = []
        for index, source_record in enumerate(record_paths[:count]):
            payload = json.loads(source_record.read_text(encoding="utf-8"))
            records.append(payload)
            (root / f"record_{index:05d}.json").write_text(
                json.dumps(payload, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        expected_path = temporary_root / f"real_expected_{count}.csv"
        pd.DataFrame(records).to_csv(expected_path, index=False)
        for repeat in range(repeats):
            manifest_path = temporary_root / f"real_manifest_{count}_{repeat}.json"
            analysis_dir = temporary_root / f"real_analysis_{count}_{repeat}"

            manifest, manifest_seconds, manifest_peak = _timed_with_peak(
                partial(
                    build_evidence_manifest,
                    result_roots=[root],
                    expected_cells=expected_path,
                    source_paths=source_paths,
                    output=manifest_path,
                    universe="diagnostic",
                )
            )
            if manifest["inclusion_status"] != "included":
                raise ValueError(manifest["exclusion_reasons"])

            _, analysis_seconds, analysis_peak = _timed_with_peak(
                partial(
                    build_analysis_bundle,
                    manifest_path,
                    output_dir=analysis_dir,
                )
            )
            raw_rows.append(
                {
                    "record_count": count,
                    "repeat": repeat,
                    "record_bytes": sum(
                        path.stat().st_size for path in sorted(root.glob("*.json"))
                    ),
                    "manifest_seconds": manifest_seconds,
                    "analysis_5000_draw_seconds": analysis_seconds,
                    "manifest_peak_python_bytes": manifest_peak,
                    "analysis_peak_python_bytes": analysis_peak,
                    "manifest_checksum": manifest["manifest_checksum"],
                }
            )
    raw = pd.DataFrame(raw_rows)
    summary = _summarize(
        raw,
        group_column="record_count",
        metrics=(
            "manifest_seconds",
            "analysis_5000_draw_seconds",
            "manifest_peak_python_bytes",
            "analysis_peak_python_bytes",
        ),
    )
    return raw, summary


def _synthetic_record(index: int) -> dict[str, object]:
    return {
        "cell_id": f"synthetic-{index:05d}",
        "config_hash": "synthetic-serialization-v1",
        "method": "split",
        "dataset": "synthetic_serialization",
        "domain_detail": "",
        "shift": "covariate",
        "rho": float(index),
        "native_intensity": float(index),
        "seed": 0,
        "n_cal": 500,
        "alpha": 0.1,
        "base_model_id": "fixed_predictor",
        "horizon": None,
        "signed_gap": -0.05,
        "mean_set_size": 2.0,
        "class_count": 4,
        "normalized_set_size": 0.5,
        "mean_interval_length": None,
        "source_target_identity_overlap_count": 0,
        "probability_width": 4,
        "label_min": 0,
        "label_max": 3,
    }


def _synthetic_benchmark(
    *,
    counts: list[int],
    repeats: int,
    temporary_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    source = temporary_root / "synthetic_source.yaml"
    source.write_text("schema_version: 1\nbenchmark: serialization\n", encoding="utf-8")
    raw_rows: list[dict[str, object]] = []
    for count in sorted(set(int(value) for value in counts)):
        if count < 1:
            raise ValueError("synthetic counts must be positive")
        root = ensure_dir(temporary_root / f"synthetic_records_{count}")
        records = [_synthetic_record(index) for index in range(count)]
        for index, payload in enumerate(records):
            (root / f"record_{index:05d}.json").write_text(
                json.dumps(payload, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        expected = temporary_root / f"synthetic_expected_{count}.csv"
        pd.DataFrame(records).to_csv(expected, index=False)
        for repeat in range(repeats):
            manifest_path = temporary_root / f"synthetic_manifest_{count}_{repeat}.json"

            manifest, manifest_seconds, manifest_peak = _timed_with_peak(
                partial(
                    build_evidence_manifest,
                    result_roots=[root],
                    expected_cells=expected,
                    source_paths=[source],
                    output=manifest_path,
                    universe="release",
                )
            )
            if manifest["inclusion_status"] != "included":
                raise ValueError(manifest["exclusion_reasons"])

            _, reload_seconds, reload_peak = _timed_with_peak(
                partial(load_frozen_evidence_manifest, manifest_path)
            )
            raw_rows.append(
                {
                    "synthetic_cell_count": count,
                    "repeat": repeat,
                    "record_bytes": sum(
                        path.stat().st_size for path in sorted(root.glob("*.json"))
                    ),
                    "manifest_seconds": manifest_seconds,
                    "frozen_reload_seconds": reload_seconds,
                    "manifest_peak_python_bytes": manifest_peak,
                    "frozen_reload_peak_python_bytes": reload_peak,
                    "manifest_checksum": manifest["manifest_checksum"],
                }
            )
    raw = pd.DataFrame(raw_rows)
    summary = _summarize(
        raw,
        group_column="synthetic_cell_count",
        metrics=(
            "manifest_seconds",
            "frozen_reload_seconds",
            "manifest_peak_python_bytes",
            "frozen_reload_peak_python_bytes",
        ),
    )
    return raw, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", required=True, type=Path)
    parser.add_argument("--source", action="append", required=True, type=Path)
    parser.add_argument("--count", action="append", type=int, default=None)
    parser.add_argument("--synthetic-count", action="append", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--synthetic-output", required=True, type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be positive")
    with tempfile.TemporaryDirectory(prefix="coverstress_overhead_") as temporary:
        temporary_root = Path(temporary)
        real_raw, real_summary = _real_benchmark(
            result_root=args.result_root,
            source_paths=args.source,
            counts=args.count or [60, 120, 240, 480],
            repeats=args.repeats,
            temporary_root=temporary_root,
        )
        synthetic_raw, synthetic_summary = _synthetic_benchmark(
            counts=args.synthetic_count or [1000, 5000, 10000],
            repeats=args.repeats,
            temporary_root=temporary_root,
        )
    ensure_dir(args.output.parent)
    ensure_dir(args.synthetic_output.parent)
    real_summary.to_csv(args.output, index=False)
    real_raw.to_csv(args.output.with_name(f"{args.output.stem}_raw.csv"), index=False)
    synthetic_summary.to_csv(args.synthetic_output, index=False)
    synthetic_raw.to_csv(
        args.synthetic_output.with_name(f"{args.synthetic_output.stem}_raw.csv"),
        index=False,
    )
    print(
        f"wrote {len(real_summary)} real and {len(synthetic_summary)} synthetic "
        f"overhead summaries"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
