"""Loss functions, optimizers and learning-rate schedules."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class FocalLoss(nn.Module):
    """Focal loss (Lin et al., 2017): cross-entropy scaled by ``(1 - p_true) ** gamma``."""

    def __init__(self, gamma: float) -> None:
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        cross_entropy = F.cross_entropy(logits, target, reduction="none")
        p_true = torch.exp(-cross_entropy)
        return ((1 - p_true) ** self.gamma * cross_entropy).mean()


def build_loss(cfg: Any) -> nn.Module:
    """Create the training loss. Validation loss is always plain cross-entropy, for comparability."""
    if cfg.name == "focal":
        return FocalLoss(cfg.gamma)
    return nn.CrossEntropyLoss(label_smoothing=cfg.smoothing if cfg.name == "label_smoothing" else 0.0)


def _decays(name: str, parameter: Tensor) -> bool:
    """Weight decay applies to weights, not to biases, norm scales or ViT embeddings.

    The usual shortcut "skip 1-D tensors" would wrongly skip escnn convolutions, whose free
    coefficients are stored as one flat vector called ``weights``.
    """
    if name.endswith(".weights"):
        return True
    return parameter.ndim > 1 and not name.endswith("bias") and not name.endswith(("pos_embed", "cls_token")) \
        and "norm" not in name.lower()


def build_optimizer(cfg: Any, model: nn.Module, lr_mult: float = 1.0) -> torch.optim.Optimizer:
    """Create the optimizer with separate groups for decayed and non-decayed parameters."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [
        {"params": [p for n, p in named if _decays(n, p)], "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in named if not _decays(n, p)], "weight_decay": 0.0}]
    lr = cfg.lr * lr_mult
    if cfg.name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=cfg.momentum, nesterov=cfg.momentum > 0)
    return torch.optim.AdamW(groups, lr=lr, betas=tuple(cfg.betas))


def build_scheduler(cfg: Any, optimizer: torch.optim.Optimizer, steps_per_epoch: int,
                    epochs: int) -> torch.optim.lr_scheduler.LambdaLR:
    """Per-step schedule: linear warm-up, then cosine, step, or constant."""
    total = steps_per_epoch * epochs
    warmup = min(cfg.warmup_epochs * steps_per_epoch, total // 2)  # short runs still leave warm-up

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        if cfg.scheduler == "cosine":
            progress = min(1.0, (step - warmup) / max(1, total - warmup))
            return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
        if cfg.scheduler == "step":
            return cfg.step_gamma ** (step // steps_per_epoch // cfg.step_epochs)
        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
