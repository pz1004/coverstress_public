"""Generic claim-to-evidence mapping over a frozen evidence universe."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from coverstress.analysis.evidence_manifest import load_frozen_evidence_manifest
from coverstress.utils import ensure_dir

REQUIRED_COLUMNS = (
    "claim_id",
    "manuscript_location",
    "claim",
    "evidence_artifact",
    "selector",
    "statistic",
    "observed_value",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_claim_evidence_map(
    claims: str | Path,
    *,
    evidence_manifest: str | Path,
    output: str | Path,
) -> pd.DataFrame:
    """Validate claim rows and bind each evidence artifact to its current hash."""

    manifest, _ = load_frozen_evidence_manifest(evidence_manifest)
    frame = pd.read_csv(claims, dtype=str, keep_default_na=False)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"claim map is missing required columns: {missing}")
    if frame.empty:
        raise ValueError("claim map must contain at least one claim")
    if frame["claim_id"].duplicated().any():
        raise ValueError("claim map contains duplicate claim_id values")

    rows: list[dict[str, object]] = []
    for row in frame.to_dict(orient="records"):
        artifact = Path(row["evidence_artifact"])
        reasons: list[str] = []
        if not artifact.is_file():
            reasons.append("missing_evidence_artifact")
        if not row["selector"].strip():
            reasons.append("missing_selector")
        if not row["statistic"].strip():
            reasons.append("missing_statistic")
        expected_hash = row.get("expected_sha256", "").strip()
        observed_hash = _sha256(artifact) if artifact.is_file() else ""
        if expected_hash and observed_hash != expected_hash:
            reasons.append("evidence_hash_mismatch")
        rows.append(
            {
                **row,
                "evidence_sha256": observed_hash,
                "evidence_manifest": str(evidence_manifest),
                "evidence_universe": manifest["universe"],
                "status": "pass" if not reasons else "fail",
                "failure_reasons": ";".join(reasons),
            }
        )
    report = pd.DataFrame(rows)
    target = Path(output)
    ensure_dir(target.parent)
    report.to_csv(target, index=False)
    return report


def assert_claim_evidence_map_pass(
    claims: str | Path,
    *,
    evidence_manifest: str | Path,
    output: str | Path,
) -> pd.DataFrame:
    report = build_claim_evidence_map(
        claims,
        evidence_manifest=evidence_manifest,
        output=output,
    )
    failed = report.loc[report["status"] != "pass"]
    if not failed.empty:
        identifiers = ", ".join(failed["claim_id"].astype(str))
        raise ValueError(f"claim-to-evidence map failed: {identifiers}")
    return report
