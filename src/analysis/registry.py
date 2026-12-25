"""Central index of finished runs (``outputs/registry.csv``).

One row per (run, inference setup): a checkpoint evaluated with and without TTA has two rows that
share a ``run_id``. Evaluation suites fill in their columns as they are run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.io import file_lock

KEY = ["run_id", "eval_variant"]
COLUMNS = [
    "run_id", "timestamp", "config_hash", "device", "device_name", "dataset", "train_fraction", "model", "symmetry",
    "pretrained", "rotation_strategy", "tta_angles", "border_mode", "norm", "loss", "optimizer", "lr", "seed",
    "params", "flops", "best_val_acc", "test_acc", "test_f1", "mean_rot_acc", "consistency", "run_dir",
    # additional measurements
    "eval_variant", "native_norm", "test_top5", "min_rot_acc", "best_epoch", "epoch_time_s", "train_time_s", "macs",
    "equiv_error", "output_inv_error", "cam_consistency", "latency_ms_cpu", "latency_ms_cuda"]
# Columns that define an experiment; averaging over runs that differ in these would be a mistake.
CONFIG_COLUMNS = ["dataset", "train_fraction", "model", "rotation_strategy", "tta_angles", "border_mode", "norm",
                  "loss", "optimizer", "lr", "eval_variant"]


def update_registry(path: Path, row: dict[str, Any]) -> None:
    """Insert ``row`` or update the existing row with the same key. Safe with parallel runs."""
    unknown = set(row) - set(COLUMNS)
    if unknown:
        raise KeyError(f"Not registry columns: {sorted(unknown)}")
    with file_lock(path, timeout=120):
        rows = pd.read_csv(path, dtype=object).to_dict("records") if path.exists() else []
        for existing in rows:
            if all(str(existing[k]) == str(row[k]) for k in KEY):
                existing.update({k: v for k, v in row.items() if v is not None})
                break
        else:
            rows.append(row)
        tmp = path.with_suffix(".tmp")
        pd.DataFrame(rows, columns=COLUMNS).to_csv(tmp, index=False)
        tmp.replace(path)


def load_registry(path: Path) -> pd.DataFrame:
    """Read the registry with proper dtypes."""
    if not path.exists():
        raise FileNotFoundError(f"No registry at {path}. Train something first: python scripts/train.py")
    return pd.read_csv(path)
