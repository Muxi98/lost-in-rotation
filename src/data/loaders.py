"""PyTorch datasets and loaders built on top of the image cache and the saved splits."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Sampler

from src.data.sources import ImageCache, load_image_cache
from src.data.splits import load_or_create_split, nested_subset
from src.utils.logging import get_logger
from src.utils.paths import resolve_path
from src.utils.seed import seed_worker


class CachedImages(Dataset):
    """Serves ``(uint8 CHW image, label)`` pairs from the memory-mapped cache."""

    def __init__(self, cache: ImageCache, indices: np.ndarray) -> None:
        self.path, self.indices = cache.images, indices
        self.labels = cache.labels[indices]
        self._array: np.ndarray | None = None

    def __getstate__(self) -> dict:
        # Workers reopen the file; otherwise pickling would copy the whole array into each of them.
        return {**self.__dict__, "_array": None}

    @property
    def array(self) -> np.ndarray:
        if self._array is None:
            self._array = np.load(self.path, mmap_mode="r")
        return self._array

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[Tensor, int]:
        image = torch.from_numpy(np.array(self.array[self.indices[i]])).permute(2, 0, 1)
        return image, int(self.labels[i])


class EpochSampler(Sampler[int]):
    """Shuffles per epoch from ``(seed, epoch)`` and repeats small datasets up to ``num_samples``.

    Repetition keeps the number of optimizer steps reasonable when training on 1% of the data;
    otherwise low-data runs would be under-trained rather than data-limited.
    """

    def __init__(self, size: int, num_samples: int, seed: int) -> None:
        self.size, self.num_samples, self.seed, self.epoch = size, max(size, num_samples), seed, 0

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator().manual_seed(self.seed * 100_003 + self.epoch)
        rounds = math.ceil(self.num_samples / self.size)
        order = torch.cat([torch.randperm(self.size, generator=generator) for _ in range(rounds)])
        return iter(order[: self.num_samples].tolist())


@dataclass
class DataBundle:
    """Everything a run needs to know about its data."""

    train: DataLoader
    val: DataLoader
    test: DataLoader
    class_names: list[str]
    image_size: int
    mean: list[float]
    std: list[float]
    class_counts: dict[str, int]
    train_size: int

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def test_subset(self, max_samples: int | None) -> DataLoader:
        """Test loader limited to ``max_samples`` images, spread evenly over classes and fixed across runs."""
        dataset: CachedImages = self.test.dataset  # type: ignore[assignment]
        if max_samples is None or max_samples >= len(dataset):
            return self.test
        rng = np.random.default_rng(0)
        rank = np.empty(len(dataset))
        for cls in np.unique(dataset.labels):  # rank images within their class, then interleave classes
            members = rng.permutation(np.flatnonzero(dataset.labels == cls))
            rank[members] = np.arange(len(members)) + cls / self.num_classes
        keep = np.argsort(rank)[:max_samples]
        subset = torch.utils.data.Subset(dataset, keep.tolist())
        return DataLoader(subset, batch_size=self.test.batch_size, shuffle=False)


def channel_stats(cache: ImageCache, indices: np.ndarray, chunk: int = 2048) -> tuple[list[float], list[float]]:
    """Per-channel mean and std of the given images in [0, 1], computed in chunks."""
    array = np.load(cache.images, mmap_mode="r")
    total, squares, count = np.zeros(3), np.zeros(3), 0
    for start in range(0, len(indices), chunk):
        block = array[indices[start:start + chunk]].astype(np.float64) / 255.0
        total += block.sum(axis=(0, 1, 2))
        squares += (block**2).sum(axis=(0, 1, 2))
        count += block.shape[0] * block.shape[1] * block.shape[2]
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean**2, 1e-8))
    return mean.tolist(), std.tolist()


def split_path(cfg: Any) -> Path:
    """Location of the split file for a dataset, ratio and split seed."""
    ratios = "-".join(f"{100 * r:g}" for r in cfg.dataset.split)
    return resolve_path(cfg.paths.data) / "splits" / f"{cfg.dataset.name}_{ratios}_seed{cfg.dataset.split_seed}.json"


def build_data(cfg: Any, pin_memory: bool = False) -> DataBundle:
    """Create train/val/test loaders for a configuration."""
    ds = cfg.dataset
    cache = load_image_cache(ds.name, ds.image_size, resolve_path(cfg.paths.data), ds.download)
    if len(cache.class_names) != ds.num_classes:
        raise RuntimeError(f"Found {len(cache.class_names)} classes, but dataset.num_classes={ds.num_classes}.")
    split = load_or_create_split(split_path(cfg), cache.labels, tuple(ds.split), ds.split_seed, cache.fingerprint)
    train_idx = nested_subset(cache.labels, split["train"], ds.train_fraction, ds.subset_seed)

    counts = np.bincount(cache.labels[train_idx], minlength=len(cache.class_names))
    get_logger().info("Data: %s, %g%% of train = %d images (per class: min %d, max %d), val %d, test %d",
                      ds.name, 100 * ds.train_fraction, len(train_idx), counts.min(), counts.max(),
                      len(split["val"]), len(split["test"]))

    # Statistics come from the training subset only: nothing leaks from unused, val or test images.
    mean, std = channel_stats(cache, train_idx)
    common = dict(num_workers=cfg.num_workers, pin_memory=pin_memory, worker_init_fn=seed_worker,
                  persistent_workers=cfg.num_workers > 0)
    train_set = CachedImages(cache, train_idx)
    sampler = EpochSampler(len(train_set), cfg.min_steps_per_epoch * cfg.batch_size, cfg.seed)
    return DataBundle(
        train=DataLoader(train_set, batch_size=cfg.batch_size, sampler=sampler, **common),
        val=DataLoader(CachedImages(cache, split["val"]), batch_size=cfg.eval_batch_size, **common),
        test=DataLoader(CachedImages(cache, split["test"]), batch_size=cfg.eval_batch_size, **common),
        class_names=cache.class_names, image_size=ds.image_size, mean=mean, std=std,
        class_counts=dict(zip(cache.class_names, counts.tolist())), train_size=len(train_idx))


def to_float(images: Tensor, device: torch.device) -> Tensor:
    """Move a uint8 batch to the device and scale it to [0, 1]."""
    return images.to(device, non_blocking=True).float().div_(255.0)
