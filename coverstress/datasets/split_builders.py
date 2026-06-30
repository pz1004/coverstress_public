"""Build fixed split manifests from local dataset snapshots."""

from __future__ import annotations

from pathlib import Path

from coverstress.datasets.splits import (
    SPLIT_ROLES,
    SplitManifest,
    build_ordered_split_manifest,
    build_random_split_manifest,
    save_split_manifest,
)
from coverstress.datasets.tabular import read_table


def parse_split_counts(values: list[str]) -> dict[str, int]:
    """Parse CLI count entries like ``source_train=100``."""

    counts: dict[str, int] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"split count must use role=count syntax: {value}")
        role, raw_count = value.split("=", 1)
        if role not in SPLIT_ROLES:
            raise ValueError(f"unknown split role: {role}")
        if role in counts:
            raise ValueError(f"duplicate split role: {role}")
        try:
            count = int(raw_count)
        except ValueError as exc:
            raise ValueError(f"split count for {role} must be an integer") from exc
        if count < 0:
            raise ValueError(f"split count for {role} must be non-negative")
        counts[role] = count
    missing = [role for role in SPLIT_ROLES if role not in counts]
    if missing:
        raise ValueError(f"split counts missing required roles: {missing}")
    return counts


def infer_snapshot_n_rows(path: str | Path) -> int:
    frame = read_table(path)
    return int(len(frame))


def build_snapshot_split_manifest(
    *,
    input_path: str | Path,
    dataset: str,
    counts: dict[str, int],
    output: str | Path,
    splitter: str = "random",
    seed: int = 0,
    overwrite: bool = False,
) -> SplitManifest:
    n_total = infer_snapshot_n_rows(input_path)
    metadata = {"source_path": str(input_path), "n_total": n_total}
    if splitter == "random":
        manifest = build_random_split_manifest(
            dataset=dataset,
            n_total=n_total,
            counts=counts,
            seed=seed,
            metadata=metadata,
        )
    elif splitter == "ordered":
        manifest = build_ordered_split_manifest(
            dataset=dataset,
            n_total=n_total,
            counts=counts,
            metadata=metadata,
        )
    else:
        raise ValueError("splitter must be 'random' or 'ordered'")
    save_split_manifest(manifest, output, overwrite=overwrite)
    return manifest
