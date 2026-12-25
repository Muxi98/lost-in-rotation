"""Build a model from its config, optionally rescaled to a parameter budget."""

from __future__ import annotations

import copy
from typing import Any, Sequence

from torch import nn

from src.models.base import RotationClassifier
from src.utils.logging import get_logger


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Number of (trainable) parameters. For escnn these are the free basis coefficients."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def _construct(cfg: Any, norm_cfg: Any, num_classes: int, input_size: int, mean: Sequence[float],
               std: Sequence[float], initialize: bool = True) -> RotationClassifier:
    # Imported here so that, for example, a ResNet run never needs escnn to be installed.
    if cfg.family == "resnet":
        from src.models.resnet import ResNetSmall
        return ResNetSmall(cfg, norm_cfg, num_classes, input_size, mean, std)
    if cfg.family == "escnn":
        from src.models.equivariant import EscnnClassifier
        return EscnnClassifier(cfg, norm_cfg, num_classes, input_size, mean, std, initialize)
    if cfg.family == "vit":
        from src.models.vit import ViTClassifier
        return ViTClassifier(cfg, norm_cfg, num_classes, input_size, mean, std)
    raise ValueError(f"Unknown model family {cfg.family!r}.")


def _match_budget(cfg: Any, norm_cfg: Any, num_classes: int, input_size: int) -> Any:
    """Return a config copy whose width (or ViT dim) gives the parameter count closest to the target.

    Parameter count grows monotonically with width, so bisection over integers is enough.
    """
    key, step = ("dim", cfg.heads) if cfg.family == "vit" else ("width", 1)
    cfg = copy.deepcopy(cfg)

    def params(units: int) -> int:
        cfg[key] = units * step
        stats = ([0.5] * 3, [0.5] * 3)
        return count_parameters(_construct(cfg, norm_cfg, num_classes, input_size, *stats, initialize=False))

    low, high = 1, 2
    while params(high) < cfg.target_params:
        low, high = high, high * 2
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if params(middle) < cfg.target_params else (low, middle)
    best = min((low, high), key=lambda units: abs(params(units) - cfg.target_params))
    cfg[key] = best * step
    get_logger().info("Parameter matching: %s.%s = %d for a target of %s parameters.",
                      cfg.name, key, cfg[key], f"{cfg.target_params:,}")
    return cfg


def build_model(model_cfg: Any, norm_cfg: Any, num_classes: int, image_size: int,
                mean: Sequence[float] = (0.5, 0.5, 0.5), std: Sequence[float] = (0.25, 0.25, 0.25)) -> RotationClassifier:
    """Create a classifier. ``norm_cfg`` must be resolved (see ``normalize_config``)."""
    input_size = model_cfg.input_size or image_size
    if model_cfg.target_params is not None:
        model_cfg = _match_budget(model_cfg, norm_cfg, num_classes, input_size)
    return _construct(model_cfg, norm_cfg, num_classes, input_size, mean, std)
