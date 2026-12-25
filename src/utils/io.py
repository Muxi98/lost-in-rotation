"""Small file-IO helpers: JSON, checksums, atomic writes, and a cross-platform lock."""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from src.utils.logging import get_logger


class _NumpyEncoder(json.JSONEncoder):
    """Serialize NumPy scalars and arrays as plain JSON numbers and lists."""

    def default(self, o: Any) -> Any:
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def save_json(obj: Any, path: Path, indent: int | None = 2) -> None:
    """Write ``obj`` as JSON atomically (temporary file, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=indent, cls=_NumpyEncoder), encoding="utf-8")
    os.replace(tmp, path)


def load_json(path: Path) -> Any:
    """Read a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_digest(path: Path, algorithm: str) -> str:
    """Return the hex digest of a file, read in chunks."""
    digest = hashlib.new(algorithm)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _try_lock(descriptor: int) -> bool:
    """Try to take an exclusive OS lock without waiting."""
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


@contextmanager
def file_lock(target: Path, timeout: float = 3600.0) -> Iterator[None]:
    """Hold an exclusive lock for ``target`` so parallel runs do not corrupt shared files.

    The operating system releases the lock when the process ends, even if it is killed, so a crashed
    run never blocks later ones. The empty ``<target>.lock`` file stays behind and is harmless.
    """
    lock = target.with_name(target.name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(lock, os.O_CREAT | os.O_RDWR)
    started, notified = time.monotonic(), False
    try:
        while not _try_lock(descriptor):
            waited = time.monotonic() - started
            if waited > timeout:
                raise TimeoutError(f"Another process has been holding {lock} for {timeout:.0f} s.")
            if waited > 10 and not notified:
                get_logger().info("Waiting for another run to finish with %s ...", target.name)
                notified = True
            time.sleep(0.05)
        yield
    finally:
        os.close(descriptor)  # also releases the lock
