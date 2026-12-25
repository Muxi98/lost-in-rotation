"""Lookup table from ``eval=<name>`` to the suite that implements it."""

from __future__ import annotations

from typing import Any, Callable

from src.eval.context import EvalContext
from src.eval.cost import run_cost
from src.eval.equivariance import run_equivariance
from src.eval.gradcam import run_gradcam
from src.eval.robustness import run_robustness
from src.eval.standard import run_standard

# Each suite writes its files to ctx.out_dir and returns the columns it adds to the registry.
SUITES: dict[str, Callable[[EvalContext], dict[str, Any]]] = {
    "standard": run_standard, "robustness": run_robustness, "equivariance": run_equivariance,
    "cost": run_cost, "gradcam": run_gradcam}

# Suites that look inside the network or explain a single view; averaging over TTA views does not apply.
SINGLE_VIEW_SUITES = ("equivariance", "gradcam")
