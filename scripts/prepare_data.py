"""Download, verify and cache the datasets, and create the fixed splits.

    python scripts/prepare_data.py --dataset eurosat resisc45
    python scripts/prepare_data.py --dataset resisc45 --image-size 224 --no-download

Training does the same on demand; running this first keeps downloads out of long sweeps.
"""

import argparse

import _bootstrap  # noqa: F401  (must come first)
import numpy as np
from hydra import compose, initialize_config_dir

from src.data.loaders import split_path
from src.data.sources import load_image_cache
from src.data.splits import load_or_create_split, nested_subset
from src.utils.logging import get_logger
from src.utils.paths import CONFIG_DIR, portable_path, resolve_path

FRACTIONS = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0)


def prepare(name: str, image_size: int | None, download: bool, data_dir: str) -> None:
    """Prepare one dataset and print the size of every training fraction."""
    log = get_logger()
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose("config", overrides=[f"dataset={name}"])
    cfg.paths.data = data_dir
    ds = cfg.dataset
    cache = load_image_cache(name, image_size or ds.image_size, resolve_path(cfg.paths.data), download)
    path = split_path(cfg)
    split = load_or_create_split(path, cache.labels, tuple(ds.split), ds.split_seed, cache.fingerprint)
    log.info("%s: %d images, %d classes | train %d, val %d, test %d | %s", name, len(cache.labels),
             len(cache.class_names), *(len(split[k]) for k in ("train", "val", "test")), portable_path(path))
    for fraction in FRACTIONS:
        labels = cache.labels[nested_subset(cache.labels, split["train"], fraction, seed=0)]
        counts = np.bincount(labels)
        log.info("  %5.1f%% of train: %6d images, %d-%d per class", 100 * fraction, len(labels), counts.min(), counts.max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", nargs="+", default=["eurosat", "resisc45"], choices=["eurosat", "resisc45", "synthetic"])
    parser.add_argument("--image-size", type=int, default=None, help="cache resolution (default: from the dataset config)")
    parser.add_argument("--no-download", action="store_true", help="use manually placed files only")
    parser.add_argument("--data-dir", default="data", help="dataset directory (same as paths.data when training)")
    args = parser.parse_args()
    for name in args.dataset:
        prepare(name, args.image_size, not args.no_download, args.data_dir)


if __name__ == "__main__":
    main()
