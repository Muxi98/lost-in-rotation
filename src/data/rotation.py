"""Image rotation with explicit control over border artifacts.

Rotating a square image leaves four corner triangles without data. If they are filled naively, a
CNN can read the rotation angle from the corners, which would contaminate every comparison in this
project. ``border_mode`` controls this:

* ``zero``            black corners. The simplest option, and the one that leaks the angle most.
* ``reflect``         corners filled by mirroring the image. No hard edge, but content is invented.
* ``inscribed_crop``  crop the largest square that contains real pixels at EVERY angle, then resize
                      back. No leak at all, at the price of a smaller field of view. The crop is
                      applied at every angle, 0 included, so zoom level cannot reveal the angle.

``circular_mask`` additionally blacks out everything outside the inscribed disc.

Convention: positive angles rotate counter-clockwise as seen on screen, like ``torch.rot90``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor


def _as_angle_tensor(angles: float | Tensor, batch: int) -> Tensor:
    angles = torch.as_tensor(angles, dtype=torch.float64)
    return angles.expand(batch) if angles.ndim == 0 else angles


def rotate(x: Tensor, angles: float | Tensor, fill: str = "reflect", interpolation: str = "bilinear") -> Tensor:
    """Rotate a square batch ``(B, C, H, H)`` counter-clockwise by ``angles`` degrees.

    ``angles`` is a scalar or one value per sample. Multiples of 90 degrees use ``torch.rot90``,
    which permutes pixels and is exact; other angles are resampled.
    """
    if x.shape[-1] != x.shape[-2]:
        raise ValueError(f"rotate() needs square inputs, got {tuple(x.shape)}.")
    angles = _as_angle_tensor(angles, x.shape[0]) % 360.0
    quarter_turns = (angles / 90.0).round()
    exact = (angles - 90.0 * quarter_turns).abs() < 1e-6

    if bool(exact.all()) and bool((quarter_turns == quarter_turns[0]).all()):
        return torch.rot90(x, int(quarter_turns[0]) % 4, dims=(-2, -1))

    out = torch.empty_like(x)
    for k in range(4):
        rows = (exact & (quarter_turns % 4 == k)).nonzero().flatten().to(x.device)
        if len(rows):
            out[rows] = torch.rot90(x[rows], k, dims=(-2, -1))
    rows = (~exact).nonzero().flatten()
    if len(rows):
        out[rows.to(x.device)] = _resample(x[rows.to(x.device)], angles[rows], fill, interpolation)
    return out


def _resample(x: Tensor, angles: Tensor, fill: str, interpolation: str) -> Tensor:
    """Rotate by arbitrary angles with ``grid_sample``.

    ``grid_sample`` needs the map from output to input coordinates, i.e. the inverse rotation. With
    the image y-axis pointing down, the inverse of a counter-clockwise turn is [[cos, -sin], [sin, cos]].
    """
    radians = torch.deg2rad(angles).to(x.device, torch.float32)
    cos, sin, zero = radians.cos(), radians.sin(), torch.zeros_like(radians)
    theta = torch.stack([torch.stack([cos, -sin, zero], -1), torch.stack([sin, cos, zero], -1)], dim=1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False).to(x.dtype)
    padding = "zeros" if fill == "zero" else "reflection"
    return F.grid_sample(x, grid, mode=interpolation, padding_mode=padding, align_corners=False)


def inscribed_side(size: int) -> int:
    """Side of the largest centered square inside the inscribed disc, with the parity of ``size``."""
    side = int(math.floor(size / math.sqrt(2)))
    return side - (size - side) % 2  # same parity keeps the crop exactly centered


def disc_mask(size: int, radius: float = 1.0, device: torch.device | str = "cpu") -> Tensor:
    """Boolean ``(size, size)`` mask of a centered disc; ``radius`` is relative to ``size / 2``."""
    coords = torch.arange(size, device=device, dtype=torch.float32) - (size - 1) / 2
    return coords[None, :] ** 2 + coords[:, None] ** 2 <= (radius * size / 2) ** 2


@dataclass(frozen=True)
class RotationPolicy:
    """How images are rotated and how borders are handled, for training and evaluation alike."""

    train_mode: str = "none"
    border_mode: str = "reflect"
    circular_mask: bool = False
    interpolation: str = "bilinear"

    @classmethod
    def from_config(cls, rotation_cfg: Any) -> "RotationPolicy":
        return cls(rotation_cfg.train_mode, rotation_cfg.border_mode, rotation_cfg.circular_mask,
                   rotation_cfg.interpolation)

    def rotate(self, x: Tensor, angles: float | Tensor) -> Tensor:
        """Rotate without cropping or masking (rotations may be chained, e.g. test angle then TTA)."""
        return rotate(x, angles, "zero" if self.border_mode == "zero" else "reflect", self.interpolation)

    def finalize(self, x: Tensor) -> Tensor:
        """Apply the angle-independent border handling. Must be the last step for every image."""
        size = x.shape[-1]
        if self.border_mode == "inscribed_crop":
            side = inscribed_side(size)
            start = (size - side) // 2
            x = F.interpolate(x[..., start:start + side, start:start + side], size=(size, size),
                              mode="bilinear", align_corners=False)
        if self.circular_mask:
            x = x * disc_mask(size, 1.0, x.device).to(x.dtype)
        return x

    def view(self, x: Tensor, angles: float | Tensor = 0.0) -> Tensor:
        """Rotate and finalize: the image a model actually sees."""
        return self.finalize(self.rotate(x, angles))

    def training_view(self, x: Tensor) -> Tensor:
        """Random training rotation, drawn from the global (seeded) torch generator."""
        batch = x.shape[0]
        if self.train_mode == "discrete_90":
            angles: float | Tensor = 90.0 * torch.randint(0, 4, (batch,))
        elif self.train_mode == "continuous":
            angles = 360.0 * torch.rand(batch, dtype=torch.float64)
        else:
            angles = 0.0
        return self.view(x, angles)
