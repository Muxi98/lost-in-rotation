"""Normalization layers for each model family (compatibility rules live in ``src/utils/config.py``)."""

from __future__ import annotations

from typing import Any, Callable

from torch import Tensor, nn


class ChannelLayerNorm(nn.LayerNorm):
    """LayerNorm over the channels of a ``(B, C, H, W)`` map, independently at each location."""

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class TokenBatchNorm(nn.BatchNorm1d):
    """BatchNorm over the channels of ``(B, N, D)`` tokens (statistics over batch and tokens)."""

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


class TokenGroupNorm(nn.GroupNorm):
    """GroupNorm applied to each token on its own, so it never mixes information between tokens."""

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.flatten(0, -2)).view_as(x)


def _groups(requested: int, channels: int) -> int:
    """Largest group count that divides ``channels`` and does not exceed the request."""
    return max(g for g in range(1, min(requested, channels) + 1) if channels % g == 0)


def conv_norm(cfg: Any) -> Callable[[int], nn.Module]:
    """Norm factory for standard CNN feature maps."""
    return {
        "batchnorm": lambda c: nn.BatchNorm2d(c, eps=cfg.eps, momentum=cfg.momentum),
        "groupnorm": lambda c: nn.GroupNorm(_groups(cfg.num_groups, c), c, eps=cfg.eps),
        "layernorm": lambda c: ChannelLayerNorm(c, eps=cfg.eps),
        "instancenorm": lambda c: nn.InstanceNorm2d(c, eps=cfg.eps, affine=True),
    }[cfg.name]


def token_norm(cfg: Any) -> Callable[..., nn.Module]:
    """Norm factory for transformer tokens. Returns a plain function, as timm expects."""

    def make(dim: int, **_: Any) -> nn.Module:
        if cfg.name == "batchnorm":
            return TokenBatchNorm(dim, eps=cfg.eps, momentum=cfg.momentum)
        if cfg.name == "groupnorm":
            return TokenGroupNorm(_groups(cfg.num_groups, dim), dim, eps=cfg.eps)
        return nn.LayerNorm(dim, eps=cfg.eps)

    return make


def equivariant_norm(cfg: Any) -> Callable[[Any], nn.Module]:
    """Norm factory for escnn field types.

    A regular C_N field is permuted by rotations, so all its channels must share one mean and
    variance; ``InnerBatchNorm`` pools statistics over the field. For irrep fields (SO(2)) only the
    invariant part may be shifted and each irrep may only be scaled as a whole, which is what
    ``GNormBatchNorm`` and ``IIDBatchNorm2d`` do.
    """
    import escnn.nn as enn

    layer = {"inner": enn.InnerBatchNorm, "gnorm": enn.GNormBatchNorm, "iid": enn.IIDBatchNorm2d}[cfg.equivariant_impl]
    return lambda field_type: layer(field_type, eps=cfg.eps, momentum=cfg.momentum)
