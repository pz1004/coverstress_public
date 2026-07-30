"""Identity-aware, seed-specific vision split construction."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from coverstress.datasets.splits import SPLIT_ROLES, SplitManifest
from coverstress.datasets.vision import VisionCache
from coverstress.utils import stable_hash


def underlying_vision_identity(sample_id: Any, *, dataset: str) -> str:
    """Map corruption records to the underlying clean-image identity."""

    raw = str(sample_id)
    dataset_key = str(dataset).lower()
    if "cifar" in dataset_key:
        token = raw.rsplit(":", 1)[-1]
        try:
            index = int(token)
        except ValueError as exc:
            raise ValueError(f"cannot parse CIFAR identity from sample_id={raw!r}") from exc
        if ":train:" in raw:
            split = "train"
        else:
            split = "test"
        return f"cifar10:{split}:{index}"
    if "imagenet" in dataset_key:
        filename = Path(raw).name
        if not filename:
            raise ValueError(f"cannot parse ImageNet identity from sample_id={raw!r}")
        return f"imagenet_val:{filename.lower()}"
    raise ValueError(f"unsupported identity policy for dataset={dataset!r}")


def cache_identities(cache: VisionCache, *, dataset: str) -> NDArray[Any]:
    return np.asarray(
        [underlying_vision_identity(item, dataset=dataset) for item in cache.sample_ids]
    )


def _empty_splits() -> dict[str, NDArray[np.int64]]:
    return {role: np.asarray([], dtype=np.int64) for role in SPLIT_ROLES}


def build_seeded_source_manifest(
    template: SplitManifest,
    *,
    seed: int,
    fixed_roles: tuple[str, ...] = ("source_train", "source_tune"),
) -> SplitManifest:
    """Keep fit roles fixed while reseeding calibration/evaluation source roles."""

    fixed = set(fixed_roles)
    if not fixed.issubset(SPLIT_ROLES):
        raise ValueError(f"unknown fixed source roles: {sorted(fixed - set(SPLIT_ROLES))}")
    all_template_indices = np.concatenate([template.role(role) for role in SPLIT_ROLES])
    universe = np.unique(all_template_indices)
    fixed_indices = (
        np.concatenate([template.role(role) for role in fixed_roles])
        if fixed_roles
        else np.asarray([], dtype=np.int64)
    )
    remaining = np.setdiff1d(universe, fixed_indices, assume_unique=False)
    required = sum(len(template.role(role)) for role in SPLIT_ROLES if role not in fixed)
    if required > len(remaining):
        raise ValueError(
            f"seeded source roles require {required} identities, only {len(remaining)} remain"
        )
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(remaining)
    cursor = 0
    splits = _empty_splits()
    for role in SPLIT_ROLES:
        count = len(template.role(role))
        if role in fixed:
            splits[role] = np.sort(template.role(role)).astype(np.int64)
        else:
            splits[role] = np.sort(order[cursor : cursor + count]).astype(np.int64)
            cursor += count
    manifest_id = stable_hash(
        {
            "template_fingerprint": template.fingerprint(),
            "seed": int(seed),
            "fixed_roles": list(fixed_roles),
            "splits": {role: splits[role].tolist() for role in SPLIT_ROLES},
        },
        length=20,
    )
    return SplitManifest(
        dataset=template.dataset,
        split_manifest_id=manifest_id,
        splits=splits,
        metadata={
            **template.metadata,
            "splitter": "seeded_fixed_fit_roles",
            "seed": int(seed),
            "fixed_roles": list(fixed_roles),
            "template_fingerprint": template.fingerprint(),
        },
    )


def _balanced_identity_indices(
    cache: VisionCache,
    *,
    dataset: str,
    count: int,
    seed: int,
    excluded_identities: set[str],
) -> NDArray[np.int64]:
    identities = cache_identities(cache, dataset=dataset)
    domains = np.asarray(cache.groups.get("domain", np.full(cache.n, "target")))
    by_identity: dict[str, list[int]] = defaultdict(list)
    for index, identity in enumerate(identities.tolist()):
        if identity not in excluded_identities:
            by_identity[str(identity)].append(index)
    if count > len(by_identity):
        raise ValueError(
            f"target roles require {count} identities, only {len(by_identity)} are eligible"
        )
    rng = np.random.default_rng(int(seed))
    identity_order = np.asarray(sorted(by_identity), dtype=object)
    identity_order = identity_order[rng.permutation(len(identity_order))][:count]
    domain_names = sorted({str(value) for value in domains.tolist()})
    domain_offset = int(seed) % max(len(domain_names), 1)
    selected: list[int] = []
    for position, identity in enumerate(identity_order.tolist()):
        candidates = sorted(by_identity[str(identity)])
        desired = domain_names[(position + domain_offset) % len(domain_names)]
        matching = [index for index in candidates if str(domains[index]) == desired]
        selected.append(
            matching[0]
            if matching
            else candidates[(position + seed) % len(candidates)]
        )
    return np.asarray(selected, dtype=np.int64)


def build_identity_aware_target_manifest(
    cache: VisionCache,
    *,
    dataset: str,
    seed: int,
    counts: dict[str, int],
    excluded_identities: Iterable[str] = (),
) -> SplitManifest:
    """Select at most one corruption for each target identity and balance domains."""

    unexpected = {
        role for role in SPLIT_ROLES[:3] if int(counts.get(role, 0)) != 0
    }
    if unexpected:
        raise ValueError(f"target manifest cannot allocate source roles: {sorted(unexpected)}")
    missing = [role for role in SPLIT_ROLES if role not in counts]
    if missing:
        raise ValueError(f"target counts missing roles: {missing}")
    total = sum(int(counts[role]) for role in SPLIT_ROLES)
    selected = _balanced_identity_indices(
        cache,
        dataset=dataset,
        count=total,
        seed=int(seed),
        excluded_identities={str(value) for value in excluded_identities},
    )
    splits = _empty_splits()
    cursor = 0
    for role in SPLIT_ROLES:
        count = int(counts[role])
        splits[role] = np.sort(selected[cursor : cursor + count]).astype(np.int64)
        cursor += count
    identities = cache_identities(cache, dataset=dataset)
    chosen_identities = identities[selected]
    if len(np.unique(chosen_identities)) != len(chosen_identities):
        raise ValueError("target manifest selected more than one corruption per identity")
    manifest_id = stable_hash(
        {
            "dataset": dataset,
            "seed": int(seed),
            "counts": {role: int(counts[role]) for role in SPLIT_ROLES},
            "selected_identities": chosen_identities.tolist(),
            "selected_indices": selected.tolist(),
        },
        length=20,
    )
    return SplitManifest(
        dataset=dataset,
        split_manifest_id=manifest_id,
        splits=splits,
        metadata={
            "splitter": "identity_aware_balanced_corruption",
            "seed": int(seed),
            "identity_policy": (
                "one_target_corruption_per_underlying_identity; "
                "source_target_identity_disjoint"
            ),
            "selected_identity_count": int(len(chosen_identities)),
            "selected_domain_counts": {
                str(domain): int(np.sum(np.asarray(cache.groups.get("domain"))[selected] == domain))
                for domain in sorted(
                    {str(value) for value in np.asarray(cache.groups.get("domain")).tolist()}
                )
            }
            if "domain" in cache.groups
            else {"target": int(len(selected))},
        },
    )


def assert_source_target_identity_disjoint(
    source_cache: VisionCache,
    source_manifest: SplitManifest,
    target_cache: VisionCache,
    target_manifest: SplitManifest,
    *,
    source_dataset: str,
    target_dataset: str,
) -> None:
    source_ids = cache_identities(source_cache, dataset=source_dataset)
    target_ids = cache_identities(target_cache, dataset=target_dataset)
    source_indices = np.concatenate([source_manifest.role(role) for role in SPLIT_ROLES])
    target_indices = np.concatenate([target_manifest.role(role) for role in SPLIT_ROLES])
    overlap = set(source_ids[source_indices].tolist()).intersection(
        target_ids[target_indices].tolist()
    )
    if overlap:
        raise ValueError(
            "source/target underlying identities overlap: "
            + ", ".join(sorted(str(item) for item in overlap)[:5])
        )


def build_joint_imagenet_identity_manifests(
    source_cache: VisionCache,
    target_cache: VisionCache,
    *,
    seed: int,
    source_counts: dict[str, int],
    target_counts: dict[str, int],
    fixed_fit_seed: int = 0,
) -> tuple[SplitManifest, SplitManifest]:
    """Jointly partition ImageNet validation identities with fixed fit roles."""

    source_ids = cache_identities(source_cache, dataset="imagenet_val")
    unique_source = np.asarray(sorted(set(source_ids.tolist())), dtype=object)
    rng_fit = np.random.default_rng(int(fixed_fit_seed))
    fit_order = unique_source[rng_fit.permutation(len(unique_source))]
    fit_count = int(source_counts["source_train"]) + int(source_counts["source_tune"])
    fixed_fit_ids = set(fit_order[:fit_count].tolist())

    remaining = np.asarray(
        [identity for identity in unique_source.tolist() if identity not in fixed_fit_ids],
        dtype=object,
    )
    rng = np.random.default_rng(int(seed))
    order = remaining[rng.permutation(len(remaining))]
    source_variable_count = int(source_counts["source_cal"]) + int(source_counts["c2st_pool"])
    target_total = sum(int(target_counts[role]) for role in SPLIT_ROLES)
    if source_variable_count + target_total > len(order):
        raise ValueError("joint ImageNet identity counts exceed the validation identity universe")

    role_ids: dict[str, list[str]] = {role: [] for role in SPLIT_ROLES}
    fit_cursor = 0
    for role in ("source_train", "source_tune"):
        count = int(source_counts[role])
        role_ids[role] = fit_order[fit_cursor : fit_cursor + count].tolist()
        fit_cursor += count
    cursor = 0
    for role in ("source_cal", "c2st_pool"):
        count = int(source_counts[role])
        role_ids[role] = order[cursor : cursor + count].tolist()
        cursor += count
    source_lookup = {str(identity): index for index, identity in enumerate(source_ids.tolist())}
    source_splits = _empty_splits()
    for role, identities in role_ids.items():
        source_splits[role] = np.sort(
            np.asarray([source_lookup[str(identity)] for identity in identities], dtype=np.int64)
        )
    source_manifest = SplitManifest(
        dataset="imagenet_val_source_joint",
        split_manifest_id=stable_hash(
            {"seed": int(seed), "role_ids": role_ids, "fixed_fit_seed": int(fixed_fit_seed)},
            length=20,
        ),
        splits=source_splits,
        metadata={
            "splitter": "joint_identity_fixed_fit_roles",
            "seed": int(seed),
            "fixed_fit_seed": int(fixed_fit_seed),
        },
    )
    excluded = set(
        source_ids[
            np.concatenate([source_manifest.role(role) for role in SPLIT_ROLES])
        ].tolist()
    )
    target_manifest = build_identity_aware_target_manifest(
        target_cache,
        dataset="imagenetc",
        seed=int(seed),
        counts=target_counts,
        excluded_identities=excluded,
    )
    assert_source_target_identity_disjoint(
        source_cache,
        source_manifest,
        target_cache,
        target_manifest,
        source_dataset="imagenet_val",
        target_dataset="imagenetc",
    )
    return source_manifest, target_manifest
