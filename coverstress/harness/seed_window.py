"""Seed-window helpers for resumable cell-plan execution."""

from __future__ import annotations

from typing import Any

import pandas as pd


def validate_seed_window(
    *,
    seed_limit: int | None = None,
    seed_start: int | None = None,
    seed_stop: int | None = None,
) -> None:
    """Validate common seed-window arguments."""

    if seed_limit is not None and seed_limit < 1:
        raise ValueError("seed_limit must be positive")
    if seed_start is not None and seed_start < 0:
        raise ValueError("seed_start must be non-negative")
    if seed_stop is not None and seed_stop < 0:
        raise ValueError("seed_stop must be non-negative")
    if seed_start is not None and seed_stop is not None and seed_start > seed_stop:
        raise ValueError("seed_start must be <= seed_stop")


def planned_seeds(
    row: pd.Series,
    *,
    seed_limit: int | None = None,
    seed_start: int | None = None,
    seed_stop: int | None = None,
) -> list[int]:
    """Return concrete planned seeds after applying an inclusive seed window."""

    if str(row["seed"]) != "*":
        seeds = [int(row["seed"])]
    else:
        seeds = list(range(int(row["seed_start"]), int(row["seed_stop"]) + 1))
    if seed_start is not None:
        seeds = [seed for seed in seeds if seed >= seed_start]
    if seed_stop is not None:
        seeds = [seed for seed in seeds if seed <= seed_stop]
    if seed_limit is not None:
        seeds = seeds[:seed_limit]
    return seeds


def seed_window_empty_report(base: dict[str, Any]) -> dict[str, Any]:
    """Build a common report row for supported plan rows outside the seed window."""

    return {
        **base,
        "status": "skipped",
        "reason": "seed_window_empty",
        "record_cell_id": "",
        "record_path": "",
    }
