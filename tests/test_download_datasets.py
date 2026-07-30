import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

PUBLIC_ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD_SCRIPT = PUBLIC_ROOT / "scripts/download_datasets.py"
SPEC = importlib.util.spec_from_file_location(
    "coverstress_public_download_datasets",
    DOWNLOAD_SCRIPT,
)
assert SPEC is not None and SPEC.loader is not None
download_datasets = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = download_datasets
SPEC.loader.exec_module(download_datasets)


def test_all_public_dry_run_uses_gdrive_for_imagenet_sketch() -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(DOWNLOAD_SCRIPT),
            "--datasets",
            "all-public",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=PUBLIC_ROOT,
    )
    assert "[imagenet-sketch] Google Drive id=" in result.stdout
    assert "load_dataset('imagenet_sketch')" not in result.stdout


def test_openml_download_materializes_snapshot_and_manifest(tmp_path, monkeypatch) -> None:
    class FakeDataset:
        def get_data(self, *, target, dataset_format=None):
            assert target == "class"
            assert dataset_format == "dataframe"
            features = pd.DataFrame(
                {
                    "num": [1.0, 2.0, 3.0],
                    "cat": ["low", "high", "low"],
                }
            )
            y = pd.Series(["good", "bad", "good"])
            return features, y, [False, True], ["num", "cat"]

    class FakeTask:
        target_name = "class"
        dataset_id = 31

        def get_dataset(self):
            return FakeDataset()

    class FakeTasks:
        @staticmethod
        def get_task(task_id, download_splits=True):
            assert task_id == 31
            assert download_splits is True
            return FakeTask()

    fake_openml = SimpleNamespace(
        config=SimpleNamespace(cache_directory=""),
        tasks=FakeTasks(),
    )
    monkeypatch.setitem(sys.modules, "openml", fake_openml)

    args = SimpleNamespace(root=tmp_path, openml_task=[31], dry_run=False)
    download_datasets.download_openml(args)

    snapshot = tmp_path / "openml" / "snapshots" / "task_31.csv.gz"
    manifest = tmp_path / "openml" / "manifests" / "task_31.txt"
    assert snapshot.exists()
    assert manifest.exists()

    text = manifest.read_text(encoding="utf-8")
    assert "target_column=class" in text
    assert "data_path=../snapshots/task_31.csv.gz" in text
    assert "time_column=_coverstress_row_index" in text

    frame = pd.read_csv(snapshot)
    assert frame["_coverstress_row_index"].tolist() == [0, 1, 2]
    assert frame["cat"].tolist() == [1.0, 0.0, 1.0]
    assert frame["class"].tolist() == ["good", "bad", "good"]
