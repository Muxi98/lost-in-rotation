"""Shared fixtures. All tests run on CPU, offline, on generated data."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import build_model  # noqa: E402
from src.utils.config import normalize_config  # noqa: E402

# Narrow versions of every architecture, so each test takes seconds.
TINY = {
    "resnet_small": ["model=resnet_small", "model.width=8", "model.blocks=[1,1,1]"],
    "escnn_c4": ["model=escnn_c4", "model.width=2", "model.blocks=[1,1,1]"],
    "escnn_c8": ["model=escnn_c8", "model.width=2", "model.blocks=[1,1,1]"],
    "escnn_so2": ["model=escnn_so2", "model.width=2", "model.blocks=[1,1,1]"],
    "vit_small_scratch": ["model=vit_small_scratch", "model.dim=24", "model.depth=3"],
    # Same code path as the pretrained model, with random weights, so no download is needed.
    "vit_small_pretrained": ["model=vit_small_pretrained", "model.download_weights=false",
                             "model.timm_name=vit_tiny_patch16_224.augreg_in21k_ft_in1k", "model.input_size=64"],
}


def make_config(*overrides: str):
    """Compose the real Hydra config on the synthetic dataset."""
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs")):
        return compose("config", overrides=["dataset=synthetic", "device=cpu", *overrides])


def make_model(name: str, *overrides: str, num_classes: int = 4, image_size: int = 32):
    """Build a tiny model by name with fixed weights."""
    cfg = normalize_config(make_config(*TINY[name], *overrides))
    torch.manual_seed(0)
    return build_model(cfg.model, cfg.norm, num_classes, image_size)


@pytest.fixture
def images() -> torch.Tensor:
    """A small batch of smooth random images in [0, 1]."""
    generator = torch.Generator().manual_seed(1)
    coarse = torch.rand(3, 3, 8, 8, generator=generator)
    return torch.nn.functional.interpolate(coarse, size=(32, 32), mode="bicubic", align_corners=False).clamp(0, 1)
