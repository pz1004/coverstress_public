#!/usr/bin/env python3
"""Compare two portable CoverStress case-study evidence bundles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from coverstress.analysis.comparison import compare_evidence_bundles


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-bundle", required=True, type=Path)
    parser.add_argument("--candidate-bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = compare_evidence_bundles(
        args.reference_bundle,
        args.candidate_bundle,
        output=args.output,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
