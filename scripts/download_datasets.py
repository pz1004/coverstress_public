#!/usr/bin/env python3
"""Download or stage CoverStress real-tier datasets.

The script is intentionally conservative:
- ImageNet-C requires --include-large because the archives are large.
- OpenML temporal tasks require explicit task IDs; no defaults are invented.
- ImageNet validation/source images are not downloaded because redistribution is
  license-controlled. Point configs at a locally licensed ImageNet directory.

Examples:
  python scripts/download_datasets.py --list
  python scripts/download_datasets.py --datasets electricity cifar10c --extract
  python scripts/download_datasets.py --datasets imagenetc --include-large
  python scripts/download_datasets.py --datasets openml --openml-task 31
  python scripts/download_datasets.py --datasets imagenet-sketch
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tarfile
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

DEFAULT_ROOT = Path("data/raw")
IMAGENET_SKETCH_DRIVE_ID = "1Mj0i5HBthqH1p_yeXzsg22gZduvgoNeA"


@dataclass(frozen=True)
class Artifact:
    dataset: str
    filename: str
    url: str
    md5: str | None = None
    large: bool = False
    note: str = ""


DATASET_SUMMARY = {
    "folktables": "ACS PUMS through folktables; configurable years/states.",
    "openml": "OpenML tasks by explicit task ID; IDs must come from configs or CLI.",
    "cifar10c": "CIFAR-10-C corruption archive from Zenodo record 2535967.",
    "imagenetc": "ImageNet-C corruption archives from Zenodo record 2235448; large opt-in.",
    "imagenet-sketch": "ImageNet-Sketch through Google Drive/gdown by default; HF is opt-in.",
    "electricity": "UCI ElectricityLoadDiagrams20112014 static zip archive.",
    "imagenet-val": "Not downloaded; provide a local licensed ImageNet validation path.",
}


CIFAR10C_ARTIFACTS = [
    Artifact(
        dataset="cifar10c",
        filename="CIFAR-10-C.tar",
        url="https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1",
        md5="56bf5dcef84df0e2308c6dcbcbbd8499",
        note="2.9 GB archive",
    )
]


IMAGENETC_ARTIFACTS = [
    Artifact(
        dataset="imagenetc",
        filename="blur.tar",
        url="https://zenodo.org/records/2235448/files/blur.tar?download=1",
        md5="2d8e81fdd8e07fef67b9334fa635e45c",
        large=True,
        note="7.1 GB",
    ),
    Artifact(
        dataset="imagenetc",
        filename="digital.tar",
        url="https://zenodo.org/records/2235448/files/digital.tar?download=1",
        md5="89157860d7b10d5797849337ca2e5c03",
        large=True,
        note="7.8 GB",
    ),
    Artifact(
        dataset="imagenetc",
        filename="extra.tar",
        url="https://zenodo.org/records/2235448/files/extra.tar?download=1",
        md5="d492dfba5fc162d8ec2c3cd8ee672984",
        large=True,
        note="15.8 GB",
    ),
    Artifact(
        dataset="imagenetc",
        filename="noise.tar",
        url="https://zenodo.org/records/2235448/files/noise.tar?download=1",
        md5="e80562d7f6c3f8834afb1ecf27252745",
        large=True,
        note="22.6 GB",
    ),
    Artifact(
        dataset="imagenetc",
        filename="weather.tar",
        url="https://zenodo.org/records/2235448/files/weather.tar?download=1",
        md5="33ffea4db4d93fe4a428c40a6ce0c25d",
        large=True,
        note="12.8 GB",
    ),
]


ELECTRICITY_ARTIFACTS = [
    Artifact(
        dataset="electricity",
        filename="electricityloaddiagrams20112014.zip",
        url="https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip",
        note="UCI static archive",
    )
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Download root directory.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=[
            "all-public",
            "folktables",
            "openml",
            "cifar10c",
            "imagenetc",
            "imagenet-sketch",
            "electricity",
        ],
        help="Datasets to download. Omit to print the list and exit.",
    )
    parser.add_argument(
        "--list", action="store_true", help="List dataset keys and acquisition routes."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print planned actions without downloading."
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-download files that already exist."
    )
    parser.add_argument(
        "--extract", action="store_true", help="Extract downloaded tar/zip archives."
    )
    parser.add_argument(
        "--include-large", action="store_true", help="Allow large downloads such as ImageNet-C."
    )

    parser.add_argument(
        "--folktables-years", nargs="+", default=["2018"], help="ACS years to fetch."
    )
    parser.add_argument(
        "--folktables-states", nargs="+", default=["CA", "MI"], help="ACS state abbreviations."
    )
    parser.add_argument("--folktables-horizon", default="1-Year", help="Folktables ACS horizon.")
    parser.add_argument("--folktables-survey", default="person", help="Folktables ACS survey.")

    parser.add_argument(
        "--openml-task", action="append", type=int, default=[], help="OpenML task ID."
    )
    parser.add_argument(
        "--imagenet-sketch-source",
        choices=["hf", "gdrive"],
        default="gdrive",
        help=(
            "Use Google Drive/gdown or Hugging Face datasets for ImageNet-Sketch. "
            "Default is gdrive because current HF datasets rejects legacy dataset scripts."
        ),
    )
    return parser.parse_args()


def list_datasets() -> None:
    print("CoverStress dataset keys:")
    for key, text in DATASET_SUMMARY.items():
        print(f"  {key:16s} {text}")
    print()
    print("Safe default group:")
    print("  all-public -> folktables, electricity, cifar10c, imagenet-sketch")
    print("  add --include-large to include imagenetc in all-public")
    print()
    print("Not automatic:")
    print("  openml requires --openml-task IDs")
    print("  imagenet-val must be supplied locally under the user's ImageNet license")


def normalize_dataset_keys(keys: list[str] | None, include_large: bool) -> list[str]:
    if not keys:
        return []
    expanded: list[str] = []
    for key in keys:
        if key == "all-public":
            expanded.extend(["folktables", "electricity", "cifar10c", "imagenet-sketch"])
            if include_large:
                expanded.append("imagenetc")
        else:
            expanded.append(key)
    seen: set[str] = set()
    ordered: list[str] = []
    for key in expanded:
        if key not in seen:
            seen.add(key)
            ordered.append(key)
    return ordered


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def compute_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_url(artifact: Artifact, root: Path, *, force: bool, dry_run: bool) -> Path:
    archive_dir = root / artifact.dataset / "archives"
    dest = archive_dir / artifact.filename

    if artifact.large and not dry_run:
        print(f"[large] {artifact.dataset}/{artifact.filename}: {artifact.note}")

    if dest.exists() and not force:
        if artifact.md5:
            current_md5 = compute_md5(dest)
            if current_md5 != artifact.md5:
                raise RuntimeError(
                    f"Checksum mismatch for existing {dest}: "
                    f"got {current_md5}, expected {artifact.md5}. "
                    "Use --force to re-download."
                )
        print(f"[skip] {dest} already exists")
        return dest

    print(f"[download] {artifact.url}")
    print(f"           -> {dest}")
    if dry_run:
        return dest

    ensure_parent(dest)
    request = Request(artifact.url, headers={"User-Agent": "coverstress-dataset-downloader/0.1"})
    tmp = dest.with_suffix(dest.suffix + ".partial")
    try:
        with urlopen(request) as response, tmp.open("wb") as handle:
            shutil.copyfileobj(response, handle, length=1024 * 1024)
    except URLError as exc:
        raise RuntimeError(f"Failed to download {artifact.url}: {exc}") from exc
    tmp.replace(dest)

    if artifact.md5:
        current_md5 = compute_md5(dest)
        if current_md5 != artifact.md5:
            raise RuntimeError(
                f"Checksum mismatch for {dest}: got {current_md5}, expected {artifact.md5}"
            )
    return dest


def assert_safe_member(base_dir: Path, member_name: str) -> None:
    target = (base_dir / member_name).resolve()
    base = base_dir.resolve()
    if not target.is_relative_to(base):
        raise RuntimeError(f"Archive member escapes extraction directory: {member_name}")


def extract_archive(path: Path, extract_dir: Path, *, dry_run: bool) -> None:
    print(f"[extract] {path} -> {extract_dir}")
    if dry_run:
        return
    extract_dir.mkdir(parents=True, exist_ok=True)
    if tarfile.is_tarfile(path):
        with tarfile.open(path) as archive:
            for member in archive.getmembers():
                assert_safe_member(extract_dir, member.name)
            archive.extractall(extract_dir)
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                assert_safe_member(extract_dir, member)
            archive.extractall(extract_dir)
    else:
        raise RuntimeError(f"Unsupported archive type: {path}")


def download_artifacts(artifacts: Iterable[Artifact], args: argparse.Namespace) -> None:
    artifacts = list(artifacts)
    if any(artifact.large for artifact in artifacts) and not args.include_large:
        names = ", ".join(artifact.filename for artifact in artifacts if artifact.large)
        raise RuntimeError(f"Refusing large download(s) without --include-large: {names}")

    for artifact in artifacts:
        dest = download_url(artifact, args.root, force=args.force, dry_run=args.dry_run)
        if args.extract:
            extract_archive(dest, args.root / artifact.dataset / "extracted", dry_run=args.dry_run)


def download_folktables(args: argparse.Namespace) -> None:
    out_dir = args.root / "folktables"
    print(
        "[folktables] years="
        f"{','.join(map(str, args.folktables_years))} states={','.join(args.folktables_states)} "
        f"horizon={args.folktables_horizon} survey={args.folktables_survey}"
    )
    if args.dry_run:
        return

    try:
        from folktables import ACSDataSource
    except ImportError as exc:
        raise RuntimeError("Install folktables first: python -m pip install folktables") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    for year in args.folktables_years:
        data_source = ACSDataSource(
            survey_year=str(year),
            horizon=args.folktables_horizon,
            survey=args.folktables_survey,
        )
        for state in args.folktables_states:
            print(f"[folktables] downloading ACS {year} {state}")
            frame = data_source.get_data(states=[state], download=True)
            dest = (
                out_dir
                / f"acs_{year}_{state}_{args.folktables_survey}_{args.folktables_horizon}.csv.gz"
            )
            frame.to_csv(dest, index=False, compression="gzip")
            print(f"             -> {dest}")


def download_openml(args: argparse.Namespace) -> None:
    if not args.openml_task:
        raise RuntimeError("OpenML selected but no task IDs were supplied. Use --openml-task <id>.")
    print(f"[openml] task ids={','.join(map(str, args.openml_task))}")
    if args.dry_run:
        return

    try:
        import openml
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError(
            "Install openml and pandas first: python -m pip install openml pandas"
        ) from exc

    cache_dir = args.root / "openml" / "cache"
    manifest_dir = args.root / "openml" / "manifests"
    snapshot_dir = args.root / "openml" / "snapshots"
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    openml.config.cache_directory = str(cache_dir)

    for task_id in args.openml_task:
        print(f"[openml] downloading task {task_id}")
        task = openml.tasks.get_task(task_id, download_splits=True)
        dataset = task.get_dataset()
        try:
            features, target, _, _ = dataset.get_data(
                target=task.target_name,
                dataset_format="dataframe",
            )
        except TypeError:
            features, target, _, _ = dataset.get_data(target=task.target_name)

        frame = pd.DataFrame(features).reset_index(drop=True)
        target_column = str(task.target_name or "target")
        if target_column in frame.columns:
            target_column = f"{target_column}_target"
        row_index_column = "_coverstress_row_index"
        while row_index_column in frame.columns:
            row_index_column = "_" + row_index_column
        frame.insert(0, row_index_column, range(len(frame)))

        for column in frame.columns:
            if column == row_index_column:
                continue
            if not pd.api.types.is_numeric_dtype(frame[column]):
                frame[column] = pd.Categorical(frame[column]).codes.astype(float)
            else:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame[target_column] = pd.Series(target).reset_index(drop=True)
        snapshot = snapshot_dir / f"task_{task_id}.csv.gz"
        frame.to_csv(snapshot, index=False, compression="gzip")

        manifest = manifest_dir / f"task_{task_id}.txt"
        manifest.write_text(
            "\n".join(
                [
                    f"task_id={task_id}",
                    f"dataset_id={task.dataset_id}",
                    f"target_name={task.target_name}",
                    f"target_column={target_column}",
                    f"data_path=../snapshots/task_{task_id}.csv.gz",
                    f"time_column={row_index_column}",
                    f"cache_dir={cache_dir}",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"         -> {snapshot}")
        print(f"         -> {manifest}")


def download_imagenet_sketch(args: argparse.Namespace) -> None:
    out_dir = args.root / "imagenet-sketch"

    if args.imagenet_sketch_source == "hf":
        print("[imagenet-sketch] Hugging Face datasets: load_dataset('imagenet_sketch')")
        if args.dry_run:
            return
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError("Install datasets first: python -m pip install datasets") from exc
        cache_dir = out_dir / "hf_cache"
        try:
            load_dataset("imagenet_sketch", cache_dir=str(cache_dir))
        except RuntimeError as exc:
            if "Dataset scripts are no longer supported" in str(exc):
                raise RuntimeError(
                    "Hugging Face datasets rejected the legacy ImageNet-Sketch loading script. "
                    "Use the default Google Drive route instead: "
                    "python scripts/download_datasets.py --datasets imagenet-sketch "
                    "--imagenet-sketch-source gdrive"
                ) from exc
            raise
        (out_dir / "README.coverstress.txt").write_text(
            "Downloaded through Hugging Face datasets as load_dataset('imagenet_sketch').\n"
            f"cache_dir={cache_dir}\n",
            encoding="utf-8",
        )
        return

    print(f"[imagenet-sketch] Google Drive id={IMAGENET_SKETCH_DRIVE_ID}")
    dest = out_dir / "imagenet-sketch.zip"
    command = [
        "gdown",
        f"https://drive.google.com/uc?id={IMAGENET_SKETCH_DRIVE_ID}",
        "-O",
        str(dest),
    ]
    if dest.exists() and not args.force:
        print(f"[skip] {dest} already exists")
        if args.extract:
            extract_archive(dest, out_dir / "extracted", dry_run=args.dry_run)
        return
    print("[run] " + " ".join(command))
    if args.dry_run:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    if shutil.which("gdown") is None:
        raise RuntimeError("Install gdown first: python -m pip install gdown")
    subprocess.run(command, check=True)
    if args.extract:
        extract_archive(dest, out_dir / "extracted", dry_run=False)


def main() -> int:
    args = parse_args()
    if args.list or not args.datasets:
        list_datasets()
        if not args.datasets:
            return 0

    keys = normalize_dataset_keys(args.datasets, args.include_large)
    print(f"[root] {args.root}")
    for key in keys:
        if key == "folktables":
            download_folktables(args)
        elif key == "openml":
            download_openml(args)
        elif key == "cifar10c":
            download_artifacts(CIFAR10C_ARTIFACTS, args)
        elif key == "imagenetc":
            download_artifacts(IMAGENETC_ARTIFACTS, args)
        elif key == "imagenet-sketch":
            download_imagenet_sketch(args)
        elif key == "electricity":
            download_artifacts(ELECTRICITY_ARTIFACTS, args)
        else:
            raise RuntimeError(f"Unhandled dataset key: {key}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
