"""OpenML temporal manifest and snapshot loaders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from coverstress.datasets.splits import SplitManifest
from coverstress.datasets.tabular import (
    TabularSnapshot,
    batches_from_manifest,
    infer_feature_columns,
    read_table,
)
from coverstress.types import SampleBatch


def read_openml_manifest(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"OpenML manifest not found: {source}")
    text = source.read_text(encoding="utf-8")
    if source.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(text)
    elif source.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = {}
        for line in text.splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                data[key.strip()] = value.strip()
    if not isinstance(data, dict):
        raise ValueError(f"OpenML manifest must contain a mapping: {source}")
    return data


def _select_manifest_entry(manifest: dict[str, Any], task_id: int | str | None) -> dict[str, Any]:
    if "tasks" not in manifest:
        return dict(manifest)
    tasks = manifest["tasks"]
    if not isinstance(tasks, list):
        raise ValueError("OpenML manifest 'tasks' must be a list")
    if task_id is None:
        if len(tasks) != 1:
            raise ValueError("task_id is required when an OpenML manifest contains multiple tasks")
        selected = tasks[0]
    else:
        selected = next(
            (task for task in tasks if str(task.get("task_id")) == str(task_id)),
            None,
        )
        if selected is None:
            raise KeyError(f"OpenML task_id not found in manifest: {task_id}")
    if not isinstance(selected, dict):
        raise ValueError("OpenML task entry must be a mapping")
    return selected


def load_openml_temporal_snapshot(
    manifest_path: str | Path,
    *,
    task_id: int | str | None = None,
    dataset: str = "openml_temporal",
) -> TabularSnapshot:
    manifest = read_openml_manifest(manifest_path)
    entry = _select_manifest_entry(manifest, task_id)
    required = ["data_path", "target_column"]
    missing = [key for key in required if key not in entry]
    if missing:
        raise ValueError(f"OpenML manifest entry missing required keys: {missing}")
    manifest_dir = Path(manifest_path).parent
    data_path = Path(entry["data_path"])
    if not data_path.is_absolute():
        data_path = manifest_dir / data_path
    frame = read_table(data_path)
    time_column = entry.get("time_column")
    if time_column is not None:
        if time_column not in frame.columns:
            raise ValueError(f"time_column not found in OpenML snapshot: {time_column}")
        frame = frame.sort_values(str(time_column), kind="mergesort").reset_index(drop=True)
    group_columns = tuple(entry.get("group_columns", ()))
    feature_columns = entry.get("feature_columns")
    if feature_columns is None:
        feature_tuple = infer_feature_columns(
            frame,
            label_column=str(entry["target_column"]),
            group_columns=group_columns,
            excluded_columns=(str(time_column),) if time_column is not None else (),
        )
    else:
        feature_tuple = tuple(feature_columns)
    return TabularSnapshot(
        dataset=dataset,
        frame=frame,
        label_column=str(entry["target_column"]),
        feature_columns=feature_tuple,
        group_columns=group_columns,
        metadata={
            "loader": "openml_temporal_snapshot",
            "manifest_path": str(Path(manifest_path)),
            "data_path": str(data_path),
            "task_id": entry.get("task_id", task_id),
            "time_column": time_column,
            "ordered_by_time": time_column is not None,
        },
    )


def load_openml_temporal_batches(
    manifest_path: str | Path,
    *,
    split_manifest: SplitManifest,
    task_id: int | str | None = None,
) -> dict[str, SampleBatch]:
    snapshot = load_openml_temporal_snapshot(
        manifest_path,
        task_id=task_id,
        dataset=split_manifest.dataset,
    )
    return batches_from_manifest(snapshot, split_manifest)
