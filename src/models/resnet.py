"""Standard CNN baseline: a small ResNet for low-resolution satellite tiles.

Written for this project, following He et al. (2016). The stem keeps full resolution, because a
7x7 stride-2 stem with max-pooling would shrink a 64x64 tile to 16x16 before the first block.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from torch import Tensor, nn

from src.models.base import RotationClassifier, record
from src.models.norms import conv_norm


class BasicBlock(nn.Module):
    """Two 3x3 convolutions with a residual connection."""

    def __init__(self, c_in: int, c_out: int, stride: int, norm: Callable[[int], nn.Module]) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), norm(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False), norm(c_out))
        self.skip: nn.Module = nn.Identity()
        if stride != 1 or c_in != c_out:
            self.skip = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), norm(c_out))
        self.act = nn.ReLU()  # not in-place: stage outputs are recorded for analysis

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.body(x) + self.skip(x))


class ResNetSmall(RotationClassifier):
    """Three-stage ResNet with widths ``width x {1, 2, 4}``."""

    family = "resnet"

    def __init__(self, cfg: Any, norm_cfg: Any, num_classes: int, input_size: int,
                 mean: Sequence[float], std: Sequence[float]) -> None:
        super().__init__(input_size, mean, std)
        norm, width = conv_norm(norm_cfg), cfg.width
        if cfg.stem == "small":
            self.stem = nn.Sequential(nn.Conv2d(3, width, 3, 1, 1, bias=False), norm(width), nn.ReLU())
        else:
            self.stem = nn.Sequential(nn.Conv2d(3, width, 7, 2, 3, bias=False), norm(width), nn.ReLU(),
                                      nn.MaxPool2d(3, 2, 1))
        channels = width
        for i, (blocks, stride) in enumerate(zip(cfg.blocks, cfg.downsample)):
            out = width * 2**i
            layers = [BasicBlock(channels if j == 0 else out, out, stride if j == 0 else 1, norm)
                      for j in range(blocks)]
            self.add_module(f"stage{i + 1}", nn.Sequential(*layers))
            channels = out
        self.dropout = nn.Dropout(cfg.dropout)
        self.fc = nn.Linear(channels, num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def _run(self, x: Tensor, stages: dict[str, Tensor] | None) -> Tensor:
        for name in ("stem", "stage1", "stage2", "stage3"):
            x = getattr(self, name)(x)
            record(stages, name, x)
        pooled = x.mean(dim=(2, 3))
        record(stages, "pooled", pooled)
        return self.fc(self.dropout(pooled))
