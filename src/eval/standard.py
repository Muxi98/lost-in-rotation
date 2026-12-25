"""Standard test metrics: accuracy, macro-F1, top-k accuracy and confusion matrix."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from src.analysis.plots import plot_confusion
from src.eval.context import EvalContext
from src.utils.io import save_json


def classification_metrics(probs: np.ndarray, labels: np.ndarray, top_k: int = 5) -> dict[str, float]:
    """Accuracy, macro-F1 and top-k accuracy. Top-k is omitted when it would be trivial."""
    predictions = probs.argmax(1)
    metrics = {"acc": float((predictions == labels).mean()),
               "f1": float(f1_score(labels, predictions, average="macro", zero_division=0))}
    if probs.shape[1] > 2 * top_k:  # with 10 classes, top-5 is close to meaningless
        top = np.argpartition(-probs, top_k, axis=1)[:, :top_k]
        metrics["top5" if top_k == 5 else f"top{top_k}"] = float((top == labels[:, None]).any(1).mean())
    return metrics


def run_standard(ctx: EvalContext) -> dict[str, Any]:
    """Evaluate upright test images and save metrics, per-class scores and the confusion matrix."""
    predict = ctx.predictor()
    batches = [(predict(x).cpu(), y) for x, y in ctx.batches(ctx.cfg.eval.max_samples)]
    probs = torch.cat([p for p, _ in batches]).numpy()
    labels = torch.cat([y for _, y in batches]).numpy()
    metrics = classification_metrics(probs, labels, ctx.cfg.eval.top_k)
    names = ctx.data.class_names

    precision, recall, f1, support = precision_recall_fscore_support(
        labels, probs.argmax(1), labels=range(len(names)), average=None, zero_division=0)
    pd.DataFrame({"class": names, "precision": precision, "recall": recall, "f1": f1, "support": support}).to_csv(
        ctx.out_dir / "per_class.csv", index=False)
    matrix = confusion_matrix(labels, probs.argmax(1), labels=range(len(names)))
    pd.DataFrame(matrix, index=names, columns=names).to_csv(ctx.out_dir / "confusion_matrix.csv")
    plot_confusion(matrix, names, ctx.out_dir / "confusion_matrix.png")
    save_json({**metrics, "num_samples": len(labels)}, ctx.out_dir / "standard.json")
    return {f"test_{name}": value for name, value in metrics.items()}
