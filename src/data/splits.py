"""Deterministic stratified splits and nested training subsets.

Two independent seeds are used on purpose:

* ``split_seed`` fixes train/val/test. Every model and every training seed is scored on the same test set.
* ``subset_seed`` orders the training images of each class. A fraction ``f`` takes the first
  ``round(f * n_c)`` images of class ``c``, so smaller subsets are always contained in larger ones
  (1% within 5% within 10% ...), and the subset varies with the training seed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.utils.io import file_lock, load_json, save_json


def stratified_split(labels: np.ndarray, ratios: tuple[float, float, float], seed: int) -> dict[str, np.ndarray]:
    """Split indices into train/val/test with the same class proportions in each part."""
    rng = np.random.default_rng(seed)
    parts: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    for cls in np.unique(labels):
        members = rng.permutation(np.flatnonzero(labels == cls))
        n_val = max(1, round(ratios[1] * len(members)))
        n_test = max(1, round(ratios[2] * len(members)))
        if len(members) - n_val - n_test < 1:
            raise ValueError(f"Class {cls} has only {len(members)} images, too few to split.")
        parts["val"].append(members[:n_val])
        parts["test"].append(members[n_val:n_val + n_test])
        parts["train"].append(members[n_val + n_test:])
    return {name: np.sort(np.concatenate(chunks)) for name, chunks in parts.items()}


def nested_subset(labels: np.ndarray, train: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Return a stratified subset of ``train``; subsets of one seed are nested across fractions.

    Each class keeps at least one image, so tiny fractions still cover every class.
    """
    rng = np.random.default_rng([seed, 0x5B5E7])  # separate stream from the train/val/test split
    chosen = []
    for cls in np.unique(labels[train]):
        # The permutation depends only on (seed, class order), never on the fraction: hence nesting.
        order = rng.permutation(train[labels[train] == cls])
        chosen.append(order[: max(1, round(fraction * len(order)))])
    return np.sort(np.concatenate(chosen))


def load_or_create_split(path: Path, labels: np.ndarray, ratios: tuple[float, float, float], seed: int,
                         fingerprint: str) -> dict[str, np.ndarray]:
    """Load a saved split, or create and save it.

    ``fingerprint`` identifies the image list. A mismatch means the split file belongs to different
    data, and silently reusing it could leak test images into training, so it is an error.
    """
    with file_lock(path):
        if path.exists():
            saved = load_json(path)
            if saved["fingerprint"] != fingerprint:
                raise RuntimeError(
                    f"{path} was created for a different set of images. Check the dataset download, "
                    "or delete the split file to regenerate it (results will not be comparable)."
                )
        else:
            split = stratified_split(labels, ratios, seed)
            saved = {"seed": seed, "ratios": list(ratios), "fingerprint": fingerprint,
                     "sizes": {k: len(v) for k, v in split.items()}, **split}
            save_json(saved, path, indent=None)
    return {name: np.asarray(saved[name], dtype=np.int64) for name in ("train", "val", "test")}
