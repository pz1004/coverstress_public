"""Split-manifest leakage and immutability audit helpers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coverstress.datasets.splits import SPLIT_ROLES, load_split_manifest
from coverstress.utils import ensure_dir

DEFAULT_SPLIT_AUDIT_INPUTS = (Path("configs/splits"), Path("coverstress/datasets/splits"))


def _normalize_inputs(paths: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(paths, (str, Path)):
        raw_paths = [Path(paths)]
    else:
        raw_paths = [Path(path) for path in paths]
    expanded: list[Path] = []
    for path in raw_paths:
        if path.is_dir():
            expanded.extend(sorted(path.glob("*.npz")))
        else:
            expanded.append(path)
    return sorted(dict.fromkeys(expanded))


def _fmt_role_counts(counts: dict[str, int]) -> str:
    return ";".join(f"{role}={counts[role]}" for role in SPLIT_ROLES)


def _stored_fingerprint(path: Path) -> str:
    with np.load(path, allow_pickle=False) as data:
        if "fingerprint" not in data:
            return "missing"
        return str(data["fingerprint"].item())


def _audit_one(path: Path) -> dict[str, Any]:
    base = {
        "split_path": str(path),
        "dataset": "",
        "split_manifest_id": "",
        "stored_fingerprint": "",
        "computed_fingerprint": "",
        "fingerprint_match": False,
        "role_counts": "",
        "total_assigned": 0,
        "metadata_n_total": "",
        "passed": False,
        "status": "fail",
        "scope": "split_manifest",
        "failure_reason": "",
    }
    if not path.exists():
        return {**base, "failure_reason": "missing_file"}
    try:
        stored = _stored_fingerprint(path)
        manifest = load_split_manifest(path)
        computed = manifest.fingerprint()
        counts = {role: int(len(manifest.role(role))) for role in SPLIT_ROLES}
        metadata_n_total = manifest.metadata.get("n_total", "")
        fingerprint_match = stored == computed
        passed = fingerprint_match
        return {
            **base,
            "dataset": manifest.dataset,
            "split_manifest_id": manifest.split_manifest_id,
            "stored_fingerprint": stored,
            "computed_fingerprint": computed,
            "fingerprint_match": fingerprint_match,
            "role_counts": _fmt_role_counts(counts),
            "total_assigned": sum(counts.values()),
            "metadata_n_total": metadata_n_total,
            "passed": passed,
            "status": "pass" if passed else "fail",
            "failure_reason": "" if passed else "fingerprint_mismatch",
        }
    except Exception as exc:
        return {
            **base,
            "failure_reason": f"{exc.__class__.__name__}: {exc}",
        }


def split_manifest_audit_report(
    splits: str | Path | Sequence[str | Path] = DEFAULT_SPLIT_AUDIT_INPUTS,
    output: str | Path | None = None,
) -> pd.DataFrame:
    """Audit split manifests for disjointness, C2ST isolation, and fingerprint drift."""

    rows = [_audit_one(path) for path in _normalize_inputs(splits)]
    if not rows:
        rows = [
            {
                "split_path": "",
                "dataset": "",
                "split_manifest_id": "",
                "stored_fingerprint": "",
                "computed_fingerprint": "",
                "fingerprint_match": False,
                "role_counts": "",
                "total_assigned": 0,
                "metadata_n_total": "",
                "passed": False,
                "status": "fail",
                "scope": "split_manifest",
                "failure_reason": "no_split_files",
            }
        ]
    frame = pd.DataFrame(rows)
    if output is not None:
        target = Path(output)
        ensure_dir(target.parent)
        frame.to_csv(target, index=False)
    return frame


def assert_split_manifest_audit_pass(
    splits: str | Path | Sequence[str | Path] = DEFAULT_SPLIT_AUDIT_INPUTS,
    output: str | Path | None = None,
) -> pd.DataFrame:
    report = split_manifest_audit_report(splits=splits, output=output)
    failed = report.loc[~report["passed"].astype(bool), ["split_path", "failure_reason"]]
    if not failed.empty:
        raise ValueError(f"split manifest audit failed: {failed.to_dict(orient='records')}")
    return report
