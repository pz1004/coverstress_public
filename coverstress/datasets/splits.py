"""Immutable split manifest support and leakage guards."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from coverstress.utils import scientific_metadata, stable_hash

SPLIT_ROLES = (
    "source_train",
    "source_tune",
    "source_cal",
    "target_adapt_unlabeled",
    "c2st_pool",
    "target_test",
)


@dataclass(frozen=True)
class SplitManifest:
    """Named split indices for leakage-controlled CoverStress datasets."""

    dataset: str
    split_manifest_id: str
    splits: dict[str, NDArray[np.int64]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        missing = [role for role in SPLIT_ROLES if role not in self.splits]
        if missing:
            raise ValueError(f"split manifest missing required roles: {missing}")
        normalized = {
            role: np.asarray(indices, dtype=np.int64) for role, indices in self.splits.items()
        }
        object.__setattr__(self, "splits", normalized)
        assert_disjoint_splits(self)

    def role(self, name: str) -> NDArray[np.int64]:
        if name not in self.splits:
            raise KeyError(f"unknown split role: {name}")
        return self.splits[name]

    def fingerprint(self) -> str:
        return stable_hash(
            {
                "dataset": self.dataset,
                "split_manifest_id": self.split_manifest_id,
                "splits": {role: self.splits[role].tolist() for role in sorted(self.splits)},
                "metadata": scientific_metadata(self.metadata),
            },
            length=20,
        )


def assert_disjoint_splits(manifest: SplitManifest | dict[str, NDArray[np.int64]]) -> None:
    splits = manifest.splits if isinstance(manifest, SplitManifest) else manifest
    seen: dict[int, str] = {}
    for role in SPLIT_ROLES:
        values = np.asarray(splits[role], dtype=np.int64)
        if len(np.unique(values)) != len(values):
            raise ValueError(f"duplicate index inside split role '{role}'")
        for idx in values.tolist():
            previous = seen.get(int(idx))
            if previous is not None:
                raise ValueError(f"index {idx} appears in both '{previous}' and '{role}'")
            seen[int(idx)] = role


def assert_c2st_pool_disjoint(manifest: SplitManifest) -> None:
    c2st = set(manifest.role("c2st_pool").tolist())
    forbidden = {
        "source_cal": set(manifest.role("source_cal").tolist()),
        "target_test": set(manifest.role("target_test").tolist()),
    }
    for role, indices in forbidden.items():
        overlap = c2st.intersection(indices)
        if overlap:
            sample = sorted(overlap)[:5]
            raise ValueError(f"c2st_pool overlaps {role}: sample={sample}")


def _validate_counts(counts: dict[str, int], n_total: int) -> None:
    missing = [role for role in SPLIT_ROLES if role not in counts]
    if missing:
        raise ValueError(f"counts missing required roles: {missing}")
    if any(counts[role] < 0 for role in SPLIT_ROLES):
        raise ValueError("split counts must be non-negative")
    total = sum(int(counts[role]) for role in SPLIT_ROLES)
    if total > n_total:
        raise ValueError(f"split counts sum to {total}, exceeding n_total={n_total}")


def build_random_split_manifest(
    *,
    dataset: str,
    n_total: int,
    counts: dict[str, int],
    seed: int,
    metadata: dict[str, Any] | None = None,
) -> SplitManifest:
    _validate_counts(counts, n_total)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_total)
    cursor = 0
    splits: dict[str, NDArray[np.int64]] = {}
    for role in SPLIT_ROLES:
        count = int(counts[role])
        splits[role] = np.sort(order[cursor : cursor + count]).astype(np.int64)
        cursor += count
    split_manifest_id = stable_hash(
        {"dataset": dataset, "n_total": n_total, "counts": counts, "seed": seed},
        length=20,
    )
    return SplitManifest(
        dataset=dataset,
        split_manifest_id=split_manifest_id,
        splits=splits,
        metadata={"splitter": "random", "seed": seed, **(metadata or {})},
    )


def build_ordered_split_manifest(
    *,
    dataset: str,
    n_total: int,
    counts: dict[str, int],
    metadata: dict[str, Any] | None = None,
) -> SplitManifest:
    _validate_counts(counts, n_total)
    cursor = 0
    splits: dict[str, NDArray[np.int64]] = {}
    for role in SPLIT_ROLES:
        count = int(counts[role])
        splits[role] = np.arange(cursor, cursor + count, dtype=np.int64)
        cursor += count
    split_manifest_id = stable_hash(
        {"dataset": dataset, "n_total": n_total, "counts": counts, "splitter": "ordered"},
        length=20,
    )
    return SplitManifest(
        dataset=dataset,
        split_manifest_id=split_manifest_id,
        splits=splits,
        metadata={"splitter": "ordered", **(metadata or {})},
    )


def save_split_manifest(
    manifest: SplitManifest, path: str | Path, *, overwrite: bool = False
) -> Path:
    target = Path(path)
    if target.exists() and not overwrite:
        raise FileExistsError(f"split manifest already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": np.array(manifest.dataset),
        "split_manifest_id": np.array(manifest.split_manifest_id),
        "fingerprint": np.array(manifest.fingerprint()),
        "metadata_json": np.array(json.dumps(manifest.metadata, sort_keys=True)),
    }
    payload.update({role: manifest.splits[role] for role in SPLIT_ROLES})
    np.savez_compressed(target, **payload)
    return target


def load_split_manifest(path: str | Path) -> SplitManifest:
    source = Path(path)
    with np.load(source, allow_pickle=False) as data:
        dataset = str(data["dataset"].item())
        split_manifest_id = str(data["split_manifest_id"].item())
        metadata = json.loads(str(data["metadata_json"].item())) if "metadata_json" in data else {}
        splits = {role: data[role].astype(np.int64) for role in SPLIT_ROLES}
    manifest = SplitManifest(
        dataset=dataset,
        split_manifest_id=split_manifest_id,
        splits=splits,
        metadata=metadata,
    )
    assert_c2st_pool_disjoint(manifest)
    return manifest
