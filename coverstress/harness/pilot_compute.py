"""Measured pilot-compute runner for guide-level dry-run evidence."""

from __future__ import annotations

import os
import platform
import resource
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from coverstress.analysis.release_artifacts import (
    PILOT_COMPUTE_REQUIRED_TIERS,
    build_pilot_compute_report,
)
from coverstress.harness.run_group import run_group
from coverstress.utils import ensure_dir, load_yaml, read_json, write_json

_MEASURED_CACHE_POLICY = "pilot_end_to_end_measured"


def parse_tier_config_entries(entries: Sequence[str]) -> dict[str, Path]:
    """Parse CLI entries of the form ``tier=path``."""

    parsed: dict[str, Path] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"pilot config entry must be tier=path, got: {entry}")
        tier, raw_path = entry.split("=", 1)
        tier = tier.strip()
        if not tier:
            raise ValueError(f"pilot config tier is empty: {entry}")
        if tier in parsed:
            raise ValueError(f"duplicate pilot config tier: {tier}")
        parsed[tier] = Path(raw_path)
    return parsed


def current_hardware_id() -> str:
    """Return a stable-enough CPU/GPU label for pilot reports."""

    cpu = _cpu_model_name()
    gpu = _torch_gpu_name()
    if gpu:
        return f"cpu:{cpu};gpu:{gpu}"
    return f"cpu:{cpu}"


def current_process_peak_memory_mb() -> float:
    """Return process peak resident memory in MiB."""

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if usage <= 0:
        return 0.0
    if platform.system().lower() == "darwin":
        return float(usage) / (1024.0 * 1024.0)
    return float(usage) / 1024.0


def path_size_mb(paths: Sequence[Path]) -> float:
    total_bytes = 0
    seen: set[Path] = set()
    for raw_path in paths:
        path = raw_path
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if resolved in seen or not path.exists():
            continue
        seen.add(resolved)
        if path.is_file():
            total_bytes += path.stat().st_size
        elif path.is_dir():
            for root, _, filenames in os.walk(path):
                root_path = Path(root)
                for filename in filenames:
                    item = root_path / filename
                    if item.is_file():
                        total_bytes += item.stat().st_size
    return float(total_bytes) / (1024.0 * 1024.0)


def run_measured_pilot_compute(
    tier_configs: Mapping[str, str | Path],
    *,
    output_root: str | Path,
    report_output: str | Path,
    required_tiers: Sequence[str] = PILOT_COMPUTE_REQUIRED_TIERS,
    allow_existing: bool = False,
) -> Any:
    """Run representative smoke configs and write measured pilot-compute records.

    The measurement scope is intentionally end-to-end at the tier-group level. It records
    wall-clock time, process peak memory, hardware ID, and generated/cache footprint, then
    distributes group-level runtime/cache size over the records produced by that group.
    """

    missing = [tier for tier in required_tiers if tier not in tier_configs]
    if missing:
        raise ValueError(f"missing pilot config tiers: {missing}")
    output_path = ensure_dir(output_root)
    if not allow_existing and any(output_path.glob("*.json")):
        raise ValueError(
            f"pilot output root already contains JSON records: {output_path}; "
            "choose a fresh output root or pass allow_existing=True"
        )

    hardware_id = current_hardware_id()
    for tier in required_tiers:
        config_path = Path(tier_configs[tier])
        config = load_yaml(config_path)
        started = time.perf_counter()
        records = run_group(config_path, output=output_path)
        elapsed_s = max(time.perf_counter() - started, 1e-9)
        record_paths = sorted({output_path / f"{record.cell_id}.json" for record in records})
        if not record_paths:
            raise ValueError(f"pilot config produced no JSON records for tier={tier}")

        peak_memory_mb = max(current_process_peak_memory_mb(), 1e-9)
        cache_paths = _cache_paths_for_config(config, config_path=config_path)
        cache_size_total_mb = path_size_mb([*cache_paths, *record_paths])
        cache_size_per_record_mb = max(cache_size_total_mb / len(record_paths), 1e-9)
        runtime_per_record_s = max(elapsed_s / len(record_paths), 1e-9)
        latency_ms = runtime_per_record_s * 1000.0

        for path in record_paths:
            record = read_json(path)
            record.update(
                {
                    "tier": tier,
                    "runtime": runtime_per_record_s,
                    "peak_memory_mb": peak_memory_mb,
                    "cache_size_mb": cache_size_per_record_mb,
                    "hardware_id": hardware_id,
                    "cache_policy": _MEASURED_CACHE_POLICY,
                    "latency_warmup": 1,
                    "latency_repeats": 1,
                    "base_latency_ms": 0.0,
                    "wrapper_latency_ms": latency_ms,
                    "total_latency_ms": latency_ms,
                    "latency_overhead_ratio": 1.0,
                    "base_latency_p50_ms": 0.0,
                    "base_latency_p95_ms": 0.0,
                    "wrapper_latency_p50_ms": latency_ms,
                    "wrapper_latency_p95_ms": latency_ms,
                    "total_latency_p50_ms": latency_ms,
                    "total_latency_p95_ms": latency_ms,
                    "pilot_compute_measurement_scope": "tier_group_end_to_end",
                }
            )
            write_json(path, record)

    return build_pilot_compute_report(
        output_path,
        report_output,
        required_tiers=required_tiers,
    )


def _cpu_model_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                value = line.split(":", 1)[1].strip()
                if value:
                    return _clean_hardware_token(value)
    processor = platform.processor() or platform.machine() or "cpu"
    return _clean_hardware_token(processor)


def _torch_gpu_name() -> str | None:
    try:
        import torch
    except Exception:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        return _clean_hardware_token(str(torch.cuda.get_device_name(0)))
    except Exception:
        return None


def _clean_hardware_token(value: str) -> str:
    cleaned = " ".join(value.replace("\x00", "").split())
    return cleaned or "cpu"


def _cache_paths_for_config(config: Mapping[str, Any], *, config_path: Path) -> list[Path]:
    paths: list[Path] = []
    for key, value in config.items():
        if "cache" not in str(key).lower():
            continue
        paths.extend(_paths_from_value(value, config_path=config_path))
    return paths


def _paths_from_value(value: Any, *, config_path: Path) -> list[Path]:
    if isinstance(value, str):
        path = Path(value)
        if path.exists():
            return [path]
        relative = config_path.parent / path
        if relative.exists():
            return [relative]
        return []
    if isinstance(value, Mapping):
        paths: list[Path] = []
        for item in value.values():
            paths.extend(_paths_from_value(item, config_path=config_path))
        return paths
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray, str)):
        paths: list[Path] = []
        for item in value:
            paths.extend(_paths_from_value(item, config_path=config_path))
        return paths
    return []
