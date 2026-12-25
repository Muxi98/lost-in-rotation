"""Splits: no leakage, determinism, nesting, class coverage."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from conftest import ROOT, make_config
from src.data.loaders import EpochSampler, build_data
from src.data.splits import load_or_create_split, nested_subset, stratified_split
from src.utils.io import file_lock

FRACTIONS = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0)
LABELS = np.random.default_rng(0).integers(0, 10, 5000)
RATIOS = (0.70, 0.15, 0.15)


def test_no_overlap_and_full_coverage():
    parts = stratified_split(LABELS, RATIOS, seed=0)
    joined = np.concatenate(list(parts.values()))
    assert len(joined) == len(np.unique(joined)) == len(LABELS)
    share = np.bincount(LABELS[parts["test"]]) / np.bincount(LABELS)
    assert np.allclose(share, 0.15, atol=0.01), "test split is not stratified"


def test_splits_are_deterministic_and_seeded():
    first, again, other = (stratified_split(LABELS, RATIOS, seed=s) for s in (3, 3, 4))
    assert all(np.array_equal(first[k], again[k]) for k in first)
    assert not np.array_equal(first["test"], other["test"])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_training_fractions_are_nested(seed):
    train = stratified_split(LABELS, RATIOS, seed=0)["train"]
    subsets = [set(nested_subset(LABELS, train, f, seed)) for f in FRACTIONS]
    for smaller, larger in zip(subsets, subsets[1:]):
        assert smaller < larger, "subsets must be strictly nested"
    assert subsets[-1] == set(train)
    assert len(subsets[0]) == pytest.approx(0.01 * len(train), rel=0.2)


def test_every_class_survives_tiny_fractions():
    train = stratified_split(LABELS, RATIOS, seed=0)["train"]
    assert set(LABELS[nested_subset(LABELS, train, 1e-6, 0)]) == set(range(10))


def test_subsets_differ_between_seeds():
    train = stratified_split(LABELS, RATIOS, seed=0)["train"]
    assert set(nested_subset(LABELS, train, 0.1, 0)) != set(nested_subset(LABELS, train, 0.1, 1))


def test_saved_split_is_reused_and_protected(tmp_path):
    path = tmp_path / "split.json"
    created = load_or_create_split(path, LABELS, RATIOS, 0, "abc")
    loaded = load_or_create_split(path, LABELS, RATIOS, 0, "abc")
    assert all(np.array_equal(created[k], loaded[k]) for k in created)
    with pytest.raises(RuntimeError, match="different set of images"):
        load_or_create_split(path, LABELS, RATIOS, 0, "other")


def test_lock_is_exclusive_and_survives_a_killed_process(tmp_path):
    target = tmp_path / "shared.csv"
    code = ("import sys, time; from pathlib import Path; from src.utils.io import file_lock\n"
            "with file_lock(Path(sys.argv[1])):\n    print('locked', flush=True); time.sleep(60)")
    holder = subprocess.Popen([sys.executable, "-c", code, str(target)], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "locked"
        with pytest.raises(TimeoutError), file_lock(target, timeout=0.3):
            pass
    finally:
        holder.kill()
        holder.wait()
    with file_lock(target, timeout=5):  # released by the OS although the holder never cleaned up
        pass


def test_epoch_sampler_repeats_small_datasets():
    sampler = EpochSampler(size=10, num_samples=25, seed=0)
    order = list(sampler)
    assert len(order) == len(sampler) == 25
    assert sorted(order[:10]) == list(range(10)), "every image is used once before any repeats"
    assert order == list(sampler)
    sampler.epoch = 1
    assert order != list(sampler)


def test_data_bundle(tmp_path):
    cfg = make_config(f"paths.data={tmp_path.as_posix()}", "dataset.train_fraction=0.5", "batch_size=8")
    data = build_data(cfg)
    images, labels = next(iter(data.train))
    assert images.shape == (8, 3, 32, 32) and images.dtype.is_floating_point is False
    assert sum(data.class_counts.values()) == data.train_size == 60
    subset = data.test_subset(8)
    assert np.bincount([y for _, y in subset.dataset]).tolist() == [2, 2, 2, 2], "subset must be class-balanced"
