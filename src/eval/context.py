"""Inputs shared by all evaluation suites, and the predictor that implements TTA."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from src.data.loaders import DataBundle, to_float
from src.data.rotation import RotationPolicy
from src.models.base import RotationClassifier
from src.utils.device import Compute


def tta_angles(num_angles: int) -> list[float]:
    """Evenly spaced TTA rotations, starting at 0 degrees.

    ``rotation.angle_mode=discrete_90`` limits ``num_angles`` to 2 or 4 (checked in the config
    validation), so that every view is an exact pixel permutation without interpolation.
    """
    return [k * 360.0 / num_angles for k in range(num_angles)]


def aggregate(logits: Tensor, method: str) -> Tensor:
    """Combine ``(views, batch, classes)`` logits into ``(batch, classes)`` probabilities."""
    probs = logits.softmax(-1)
    if method == "prob_mean":
        return probs.mean(0)
    if method == "logit_mean":
        return logits.mean(0).softmax(-1)
    # Majority vote: share of views voting for each class. The tiny mean-probability term breaks ties.
    votes = torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).to(probs.dtype).mean(0)
    scores = votes + 1e-3 * probs.mean(0)
    return scores / scores.sum(-1, keepdim=True)


class Predictor:
    """Turns images into class probabilities, with or without test-time rotation averaging."""

    def __init__(self, model: torch.nn.Module, rotation_cfg: Any, compute: Compute) -> None:
        self.model, self.compute = model, compute
        self.policy = RotationPolicy.from_config(rotation_cfg)
        self.aggregation = rotation_cfg.aggregation
        self.angles = tta_angles(rotation_cfg.num_angles) if rotation_cfg.tta else [0.0]

    @torch.no_grad()
    def __call__(self, x: Tensor, angle: float = 0.0) -> Tensor:
        """Probabilities for images in [0, 1] that were first rotated by ``angle`` degrees.

        TTA only gets to see the already rotated image, exactly as it would in practice, so its
        views are rotations of a rotation, including the second round of interpolation.
        """
        rotated = self.policy.rotate(x, angle)
        with self.compute.autocast():
            logits = [self.model(self.policy.view(rotated, view)).float() for view in self.angles]
        return aggregate(torch.stack(logits), self.aggregation)


@dataclass
class EvalContext:
    """A trained model together with its data, configuration and output directory."""

    cfg: Any
    model: RotationClassifier
    data: DataBundle
    compute: Compute
    out_dir: Path
    summary: dict[str, Any]  # training summary, used by the cost suite

    @property
    def policy(self) -> RotationPolicy:
        return RotationPolicy.from_config(self.cfg.rotation)

    def predictor(self) -> Predictor:
        return Predictor(self.model, self.cfg.rotation, self.compute)

    def batches(self, max_samples: int | None = None):
        """Yield ``(images in [0, 1] on device, labels on CPU)`` from the test split."""
        for images, labels in self.data.test_subset(max_samples):
            yield to_float(images, self.compute.device), labels
