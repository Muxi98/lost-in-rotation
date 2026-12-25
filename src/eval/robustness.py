"""Experiment 2: accuracy and prediction consistency while the test image is rotated 0-360 degrees."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

from src.analysis.plots import plot_robustness
from src.eval.context import EvalContext
from src.utils.io import save_json

_EPS = 1e-12


def _kl(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return (p * (np.log(p + _EPS) - np.log(q + _EPS))).sum(-1)


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Jensen-Shannon divergence in bits, so it lies in [0, 1]."""
    m = 0.5 * (p + q)
    return np.maximum(0.0, 0.5 * (_kl(p, m) + _kl(q, m)) / np.log(2))


def pairwise_agreement(predictions: np.ndarray, num_classes: int) -> float:
    """Probability that two different angles give the same label, averaged over images.

    With ``k_c`` of ``A`` angles voting for class ``c``, the share of agreeing pairs is
    ``sum_c k_c (k_c - 1) / (A (A - 1))``, which avoids looping over all pairs of angles.
    """
    num_angles = predictions.shape[0]
    if num_angles < 2:
        return 1.0
    counts = np.stack([(predictions == c).sum(0) for c in range(num_classes)])
    return float(((counts * (counts - 1)).sum(0) / (num_angles * (num_angles - 1))).mean())


def robustness_metrics(probs: np.ndarray, labels: np.ndarray, angles: list[float]) -> tuple[pd.DataFrame, dict[str, float]]:
    """Per-angle table and summary from ``(angles, images, classes)`` probabilities.

    ``angles[0]`` must be 0, the reference orientation.
    """
    if angles[0] != 0:
        raise ValueError("The first angle must be 0 (reference orientation).")
    predictions = probs.argmax(-1)
    reference = predictions[0]
    rows = []
    for i, angle in enumerate(angles):
        rows.append({
            "angle": angle,
            "in_grid": abs(angle / 90 - round(angle / 90)) < 1e-6,  # exact pixel permutation, no interpolation
            "accuracy": float((predictions[i] == labels).mean()),
            "f1": float(f1_score(labels, predictions[i], average="macro", zero_division=0)),
            "consistency": float((predictions[i] == reference).mean()),
            "js_divergence": float(js_divergence(probs[i], probs[0]).mean()),
            "kl_divergence": float(np.maximum(0, _kl(probs[0], probs[i])).mean()),
            "entropy": float(-(probs[i] * np.log(probs[i] + _EPS)).sum(-1).mean())})
    table = pd.DataFrame(rows)
    rotated = table.iloc[1:] if len(table) > 1 else table
    off_grid = table[~table.in_grid]
    summary = {
        "mean_acc": table.accuracy.mean(), "min_acc": table.accuracy.min(), "std_acc": table.accuracy.std(ddof=0),
        "acc_at_0": table.accuracy.iloc[0], "max_drop": table.accuracy.iloc[0] - table.accuracy.min(),
        "mean_acc_in_grid": table[table.in_grid].accuracy.mean(),
        "mean_acc_off_grid": off_grid.accuracy.mean() if len(off_grid) else None,
        "consistency": rotated.consistency.mean(),  # the trivial 100% at 0 degrees is excluded
        "pairwise_consistency": pairwise_agreement(predictions, probs.shape[-1]),
        "js_divergence": rotated.js_divergence.mean(), "kl_divergence": rotated.kl_divergence.mean(),
        "entropy": table.entropy.mean(),
        # Share of images whose label changes at least once anywhere in the sweep.
        "flip_rate": float((predictions != reference).any(0).mean()),
        # Share of label changes between neighboring angles, closing the circle at 360.
        "adjacent_flip_rate": float((predictions != np.roll(predictions, -1, axis=0)).mean())}
    return table, summary


def run_robustness(ctx: EvalContext) -> dict[str, Any]:
    """Sweep the test angle and save the per-angle table, summary, and line/polar plots."""
    ev = ctx.cfg.eval
    angles = sorted({float(a) % 360 for a in ev.angles} | {0.0}) if ev.angles is not None \
        else [float(a) for a in np.arange(0, 360, ev.angle_step)]
    predict = ctx.predictor()
    per_batch, labels = [], []
    for x, y in ctx.batches(ev.max_samples):
        per_batch.append(torch.stack([predict(x, angle).cpu() for angle in angles]))
        labels.append(y)
    probs, target = torch.cat(per_batch, dim=1).numpy(), torch.cat(labels).numpy()
    table, summary = robustness_metrics(probs, target, angles)
    table.to_csv(ctx.out_dir / "robustness.csv", index=False)
    save_json({**summary, "num_samples": len(target)}, ctx.out_dir / "robustness.json")
    plot_robustness({"this run": table.assign(accuracy_std=0.0)}, ctx.out_dir / "robustness")
    return {"mean_rot_acc": summary["mean_acc"], "min_rot_acc": summary["min_acc"], "consistency": summary["consistency"]}
