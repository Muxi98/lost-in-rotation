"""Import guard for ``escnn`` on machines without its compiled SO(3) dependencies.

``escnn`` imports ``lie_learn`` at module level, but calls it only when building representations
of 3D rotation groups. ``lie_learn`` ships no Windows wheels. This project uses planar groups only,
so if ``lie_learn`` is missing we register a placeholder that raises if it is ever called.
A real installation always takes precedence.
"""

from __future__ import annotations

import sys
import types
import warnings


def _unavailable(*args: object, **kwargs: object) -> None:
    raise ImportError(
        "lie_learn is not installed. It is needed only for 3D rotation groups (SO(3)), "
        "which this project does not use."
    )


def prepare_escnn_import() -> None:
    """Make ``import escnn`` work without ``lie_learn`` / ``py3nj``. Safe to call repeatedly."""
    warnings.filterwarnings("ignore", message=".*py3nj.*")
    try:
        import lie_learn.representations.SO3.wigner_d  # noqa: F401
        return
    except ImportError:
        pass
    parent = None
    path = ""
    for part in ("lie_learn", "representations", "SO3", "wigner_d"):
        path = f"{path}.{part}" if path else part
        module = types.ModuleType(path)
        module.__path__ = []  # type: ignore[attr-defined]  # mark as package
        sys.modules[path] = module
        if parent is not None:
            setattr(parent, part, module)
        parent = module
    parent.wigner_D_matrix = _unavailable  # type: ignore[union-attr]
