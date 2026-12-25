"""Path helpers. All relative paths are anchored at the repository root, on every OS."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


def resolve_path(path: str | Path) -> Path:
    """Return an absolute path; relative inputs are resolved against the repository root."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def portable_path(path: str | Path) -> str:
    """Return a POSIX path relative to the repository root when possible (used in saved files)."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()
