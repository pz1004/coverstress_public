"""ElectricityLoadDiagrams archive loaders."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from coverstress.datasets.splits import SplitManifest, build_ordered_split_manifest

DEFAULT_MEMBER = "LD2011_2014.txt"


def require_electricity_archive(path: str | Path) -> Path:
    archive = Path(path)
    if not archive.exists():
        raise FileNotFoundError(f"ElectricityLoadDiagrams archive not found: {archive}")
    return archive


def list_electricity_members(path: str | Path) -> list[str]:
    archive = require_electricity_archive(path)
    with ZipFile(archive) as handle:
        return [
            info.filename
            for info in handle.infolist()
            if not info.is_dir() and not info.filename.startswith("__MACOSX/")
        ]


def load_electricity_wide(
    path: str | Path,
    *,
    member: str = DEFAULT_MEMBER,
    nrows: int | None = None,
    meter_ids: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Load a bounded wide ElectricityLoadDiagrams frame from the zip archive."""

    archive = require_electricity_archive(path)
    with ZipFile(archive) as handle:
        names = set(handle.namelist())
        if member not in names:
            raise FileNotFoundError(f"archive member not found: {member}")
        usecols = None
        if meter_ids is not None:
            meter_set = set(meter_ids)

            def usecols(column: str) -> bool:
                return column == "Unnamed: 0" or column in meter_set

        with handle.open(member) as stream:
            frame = pd.read_csv(
                stream,
                sep=";",
                decimal=",",
                quotechar='"',
                nrows=nrows,
                usecols=usecols,
            )
    first = frame.columns[0]
    frame = frame.rename(columns={first: "timestamp"})
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
    return frame


def load_electricity_long(
    path: str | Path,
    *,
    member: str = DEFAULT_MEMBER,
    nrows: int | None = None,
    meter_ids: list[str] | tuple[str, ...] | None = None,
    max_meters: int | None = None,
) -> pd.DataFrame:
    """Load a bounded long ElectricityLoadDiagrams frame for smoke forecasting."""

    wide = load_electricity_wide(path, member=member, nrows=nrows, meter_ids=meter_ids)
    meters = [column for column in wide.columns if column != "timestamp"]
    if max_meters is not None:
        if max_meters <= 0:
            raise ValueError("max_meters must be positive")
        meters = meters[:max_meters]
    long = wide.melt(
        id_vars=["timestamp"],
        value_vars=meters,
        var_name="meter_id",
        value_name="load",
    )
    long["load"] = pd.to_numeric(long["load"], errors="coerce").fillna(0.0).astype(float)
    return long.sort_values(["meter_id", "timestamp"]).reset_index(drop=True)


def select_active_electricity_meters(
    path: str | Path,
    *,
    member: str = DEFAULT_MEMBER,
    nrows: int = 1024,
    max_meters: int = 3,
    min_nonzero: int = 1,
) -> list[str]:
    """Select active meters by nonzero count and mean load in a bounded window."""

    if max_meters <= 0:
        raise ValueError("max_meters must be positive")
    wide = load_electricity_wide(path, member=member, nrows=nrows)
    values = wide.drop(columns=["timestamp"]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    stats = []
    for column in values.columns:
        series = values[column].to_numpy(dtype=float)
        nonzero = int(np.count_nonzero(series))
        if nonzero < min_nonzero:
            continue
        stats.append((nonzero, float(np.mean(series)), float(np.max(series)), str(column)))
    stats.sort(reverse=True)
    return [item[3] for item in stats[:max_meters]]


def build_electricity_rolling_manifest(
    *,
    n_total: int,
    counts: dict[str, int],
    metadata: dict | None = None,
) -> SplitManifest:
    return build_ordered_split_manifest(
        dataset="electricity_load",
        n_total=n_total,
        counts=counts,
        metadata={"splitter": "rolling_origin", **(metadata or {})},
    )
