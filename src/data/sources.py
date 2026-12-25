"""Raw dataset sources: download, verification, and conversion to a memory-mapped image cache.

All images of a dataset are decoded and resized once into a single uint8 array. Loading is then fast
enough that DataLoader workers are unnecessary, which avoids slow process start-up on Windows.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.utils.io import file_digest, file_lock, load_json, save_json
from src.utils.logging import get_logger

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


@dataclass(frozen=True)
class Source:
    """Where a dataset comes from and what a complete copy looks like."""

    url: str
    archive: str
    algorithm: str
    checksum: str
    num_classes: int
    num_images: int
    homepage: str


SOURCES = {
    # Same mirror and checksum as torchvision.datasets.EuroSAT.
    "eurosat": Source(
        "https://huggingface.co/datasets/torchgeo/eurosat/resolve/c877bcd43f099cd0196738f714544e355477f3fd/EuroSAT.zip",
        "EuroSAT.zip", "md5", "c8fa014336c82ac7804f0398fcb19387", 10, 27_000, "https://github.com/phelber/EuroSAT"),
    # Same mirror and checksum as torchgeo.datasets.RESISC45.
    "resisc45": Source(
        "https://hf.co/datasets/isaaccorley/resisc45/resolve/883edc0eee77b2c84225472f10f126e3ed83fa6e/NWPU-RESISC45.zip",
        "NWPU-RESISC45.zip", "sha256", "beeecd0b63656290ae6d65cf7763185b0c1c4c54a753ef8088d6fba3faaf1f53", 45, 31_500,
        "https://doi.org/10.1109/JPROC.2017.2675998"),
}


@dataclass(frozen=True)
class ImageCache:
    """Handle to a decoded dataset: ``images`` is a ``(N, H, W, 3)`` uint8 .npy file."""

    images: Path
    labels: np.ndarray
    class_names: list[str]
    fingerprint: str


def _manual_instructions(name: str, raw_dir: Path) -> str:
    src = SOURCES[name]
    return (f"To install '{name}' manually, get it from {src.homepage} and place either\n"
            f"  - the archive at  {raw_dir / src.archive}\n"
            f"  - or the images at {raw_dir / '<class_name>' / '<image>.jpg'}  ({src.num_classes} class folders)\n"
            f"then run: python scripts/prepare_data.py --dataset {name}")


def _download(src: Source, destination: Path) -> None:
    """Download to a temporary name and rename, so an interrupted download is never mistaken for a full one."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".part")
    request = urllib.request.Request(src.url, headers={"User-Agent": "python-dataset-downloader"})
    with urllib.request.urlopen(request, timeout=60) as response, open(partial, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        with tqdm(total=total, unit="B", unit_scale=True, desc=destination.name) as bar:
            while chunk := response.read(1 << 20):
                out.write(chunk)
                bar.update(len(chunk))
    partial.replace(destination)


def _find_class_root(raw_dir: Path, num_classes: int) -> Path | None:
    """Find the folder whose sub-folders are the classes, however deeply the archive nested it."""
    if not raw_dir.is_dir():
        return None
    for folder in [raw_dir, *sorted(p for p in raw_dir.rglob("*") if p.is_dir())]:
        children = [c for c in folder.iterdir() if c.is_dir()]
        if len(children) == num_classes and all(
                any(f.suffix.lower() in IMAGE_SUFFIXES for f in c.iterdir()) for c in children):
            return folder
    return None


def _ensure_raw(name: str, raw_dir: Path, download: bool) -> Path:
    """Return the class-folder root, extracting or downloading the archive when necessary."""
    src, log = SOURCES[name], get_logger()
    root = _find_class_root(raw_dir, src.num_classes)
    if root is not None:
        return root
    archive = raw_dir / src.archive
    if not archive.exists():
        if not download:
            raise FileNotFoundError(f"Dataset '{name}' not found.\n{_manual_instructions(name, raw_dir)}")
        log.info("Downloading %s ...", name)
        try:
            _download(src, archive)
        except OSError as error:
            raise RuntimeError(f"Download of '{name}' failed: {error}\n{_manual_instructions(name, raw_dir)}") from error
    log.info("Verifying %s ...", archive.name)
    if file_digest(archive, src.algorithm) != src.checksum:
        raise RuntimeError(f"{archive} is corrupted or a different version (checksum mismatch). Delete it and "
                           f"retry, or extract a trusted copy yourself.\n{_manual_instructions(name, raw_dir)}")
    log.info("Extracting %s ...", archive.name)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(raw_dir)
    root = _find_class_root(raw_dir, src.num_classes)
    if root is None:
        raise RuntimeError(f"No folder with {src.num_classes} class sub-folders under {raw_dir}.")
    return root


def _build_cache(root: Path, size: int, images_path: Path, meta_path: Path, expected: int) -> None:
    """Decode every image under ``root`` into one array, in an order that is identical on every OS."""
    log = get_logger()
    class_names = sorted(p.name for p in root.iterdir() if p.is_dir())
    files = [(f, label) for label, cls in enumerate(class_names)
             for f in sorted((root / cls).iterdir(), key=lambda p: p.name) if f.suffix.lower() in IMAGE_SUFFIXES]
    if len(files) != expected:
        log.warning("Expected %d images but found %d under %s.", expected, len(files), root)
    names = [f"{class_names[label]}/{f.name}" for f, label in files]
    images_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = images_path.with_name("tmp_" + images_path.name)
    array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(len(files), size, size, 3))

    def decode(path: Path) -> np.ndarray:
        with Image.open(path) as image:
            image = image.convert("RGB")
            if image.size != (size, size):
                image = image.resize((size, size), Image.Resampling.BICUBIC)
            return np.asarray(image)

    # Threads help because opening many small files is slow; map() keeps the order of `files`.
    with ThreadPoolExecutor(max_workers=8) as pool:
        decoded = pool.map(decode, [f for f, _ in files])
        for i, image in enumerate(tqdm(decoded, total=len(files), desc=f"Caching {images_path.stem}")):
            array[i] = image
    array.flush()
    del array  # release the mapping; Windows cannot rename a mapped file
    shutil.move(str(tmp), str(images_path))
    save_json({"labels": [label for _, label in files], "class_names": class_names,
               "fingerprint": hashlib.sha256("\n".join(names).encode()).hexdigest()[:16]}, meta_path, indent=None)


def _build_synthetic(size: int, images_path: Path, meta_path: Path, per_class: int = 50) -> None:
    """Generate four rotation-independent pattern classes at random orientations (smoke tests only)."""
    rng = np.random.default_rng(0)
    axis = (np.arange(size) - (size - 1) / 2) / (size / 2)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    images, labels = [], []
    for label in range(4):
        for _ in range(per_class):
            angle, phase = rng.uniform(0, 2 * np.pi, 2)
            u, v = np.cos(angle) * xx + np.sin(angle) * yy, -np.sin(angle) * xx + np.cos(angle) * yy
            pattern = [np.sin(8 * u + phase), np.sin(8 * u) * np.sin(8 * v),
                       np.cos(10 * np.hypot(u, v) + phase), np.where((np.abs(u) < 0.2) | (np.abs(v) < 0.2), 1.0, -1.0)][label]
            color = rng.uniform(0.6, 1.0, 3)
            noisy = 0.5 + 0.4 * pattern[..., None] * color + rng.normal(0, 0.05, (size, size, 3))
            images.append((np.clip(noisy, 0, 1) * 255).astype(np.uint8))
            labels.append(label)
    images_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(images_path, np.stack(images))
    save_json({"labels": labels, "class_names": ["stripes", "checker", "rings", "cross"],
               "fingerprint": f"synthetic-v1-{size}"}, meta_path, indent=None)


def load_image_cache(name: str, image_size: int, data_dir: Path, download: bool = True) -> ImageCache:
    """Return the decoded dataset, building it on first use (safe with parallel runs)."""
    images_path = data_dir / "processed" / f"{name}_{image_size}.npy"
    meta_path = images_path.with_suffix(".json")
    with file_lock(images_path):
        if not (images_path.exists() and meta_path.exists()):
            if name == "synthetic":
                _build_synthetic(image_size, images_path, meta_path)
            else:
                root = _ensure_raw(name, data_dir / "raw" / name, download)
                _build_cache(root, image_size, images_path, meta_path, SOURCES[name].num_images)
    meta = load_json(meta_path)
    return ImageCache(images_path, np.asarray(meta["labels"], dtype=np.int64), meta["class_names"], meta["fingerprint"])
