"""Common interface of all classifiers.

Every model takes images in [0, 1] at dataset resolution and resizes/normalizes them internally.
Rotation, TTA and Grad-CAM therefore operate on exactly the same pixels for every architecture.

Models expose intermediate activations under shared stage names (``stem``, ``stage1``, ``stage2``,
``stage3``, ``pooled``, ``logits``), which is what Experiments 3 and 5 are built on.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

SPATIAL_STAGES = ("stem", "stage1", "stage2", "stage3")


class RotationClassifier(nn.Module, ABC):
    """Base class: input adapter plus stage-level feature access."""

    family: str = ""
    cam_stage: str = "stage3"  # activation used by Grad-CAM

    def __init__(self, input_size: int, mean: Sequence[float], std: Sequence[float]) -> None:
        super().__init__()
        self.input_size = input_size
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, -1, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, -1, 1, 1))

    # ---- forward passes -------------------------------------------------------------------
    def preprocess(self, x: Tensor) -> Tensor:
        """Resize to the model's input size if needed and normalize channels."""
        if x.shape[-1] != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        return (x - self.mean) / self.std

    def forward(self, x: Tensor) -> Tensor:
        """Return class logits for images in [0, 1]."""
        return self._run(self.preprocess(x), None)

    def forward_with_stages(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Return logits and the raw activation of every stage.

        The activations are the tensors the network itself consumes, so gradients of the logits
        with respect to them are available (needed for Grad-CAM). Use :meth:`spatial_map` to view
        them as ``(B, C, H, W)``.
        """
        stages: dict[str, Tensor] = {}
        logits = self._run(self.preprocess(x), stages)
        stages["logits"] = logits
        return logits, stages

    @abstractmethod
    def _run(self, x: Tensor, stages: dict[str, Tensor] | None) -> Tensor:
        """Forward pass on normalized input; records activations when ``stages`` is a dict."""

    # ---- geometry of the features ---------------------------------------------------------
    def spatial_map(self, stage: str, activation: Tensor) -> Tensor:
        """View a raw stage activation (or its gradient) as a ``(B, C, H, W)`` map."""
        return activation

    def fiber_action(self, stage: str, feature: Tensor, angle: float) -> Tensor:
        """Channel part of the group action rho(theta) on a spatial map.

        Ordinary networks have no prescribed channel transformation, so equivariance there means
        "the feature map rotates and its channels stay put": the identity.
        """
        return feature

    def in_group(self, angle: float) -> bool:
        """Whether the model has an exactly defined group action for ``angle`` (degrees)."""
        return True

    def invariant_vectors(self, stages: dict[str, Tensor]) -> dict[str, Tensor]:
        """Vector activations that should not change at all under rotation."""
        return {name: stages[name] for name in ("pooled", "logits")}


def record(stages: dict[str, Tensor] | None, name: str, value: Any) -> None:
    """Store an activation if recording is on."""
    if stages is not None:
        stages[name] = value
