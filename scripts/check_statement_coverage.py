#!/usr/bin/env python3
"""Fail closed on statement-coverage thresholds recorded in coverage JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CRITICAL_MODULES = (
    "coverstress/analysis/evidence_manifest.py",
    "coverstress/analysis/evaluation.py",
    "coverstress/analysis/comparison.py",
    "coverstress/analysis/fault_injection.py",
    "coverstress/analysis/method_fidelity.py",
    "coverstress/basemodels/cache.py",
    "coverstress/basemodels/vision.py",
    "coverstress/datasets/vision.py",
    "coverstress/datasets/vision_splits.py",
    "coverstress/workflows/case_study.py",
)


def _module_summary(payload: dict, module: str) -> dict | None:
    files = payload["files"]
    if module in files:
        return files[module]["summary"]
    normalized = module.replace("\\", "/")
    matches = [
        row["summary"]
        for path, row in files.items()
        if path.replace("\\", "/").endswith(f"/{normalized}")
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage-json", type=Path, required=True)
    parser.add_argument("--package-minimum", type=float, default=90.0)
    parser.add_argument("--critical-minimum", type=float, default=100.0)
    args = parser.parse_args()
    payload = json.loads(args.coverage_json.read_text(encoding="utf-8"))
    failures: list[str] = []
    package = float(payload["totals"]["percent_statements_covered"])
    if package + 1e-12 < args.package_minimum:
        failures.append(
            f"package statement coverage {package:.4f}% < {args.package_minimum:.4f}%"
        )
    for module in CRITICAL_MODULES:
        summary = _module_summary(payload, module)
        if summary is None:
            failures.append(f"critical module absent from coverage JSON: {module}")
            continue
        covered = float(summary["percent_statements_covered"])
        if covered + 1e-12 < args.critical_minimum:
            failures.append(
                f"{module} statement coverage {covered:.4f}% "
                f"< {args.critical_minimum:.4f}%"
            )
    if failures:
        raise SystemExit("\n".join(failures))
    print(
        f"statement coverage passed: package={package:.4f}% "
        f"critical_modules={len(CRITICAL_MODULES)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
