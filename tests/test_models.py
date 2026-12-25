"""Every architecture: shapes, gradients, stage access, export, parameter budgets."""

from __future__ import annotations

import pytest
import torch
from conftest import TINY, make_config, make_model

from src.models import build_model
from src.models.base import SPATIAL_STAGES
from src.models.factory import count_parameters
from src.training.trainer import clean_state, load_state
from src.utils.config import normalize_config


@pytest.mark.parametrize("name", TINY)
def test_forward_backward(name, images):
    model = make_model(name).train()
    logits = model(images)
    assert logits.shape == (3, 4)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2])).backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"no gradient for {missing}"
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("name", TINY)
def test_stages_are_spatial_maps(name, images):
    model = make_model(name).eval()
    logits, stages = model.forward_with_stages(images)
    assert torch.allclose(logits, model(images), atol=1e-5)
    for stage in SPATIAL_STAGES:
        feature = model.spatial_map(stage, stages[stage])
        assert feature.ndim == 4 and feature.shape[-1] == feature.shape[-2]
    assert model.cam_stage in stages and stages["pooled"].ndim == 2


@pytest.mark.parametrize("name,norm", [("resnet_small", n) for n in ("batchnorm", "groupnorm", "layernorm", "instancenorm")]
                         + [("vit_small_scratch", n) for n in ("layernorm", "batchnorm", "groupnorm")]
                         + [("escnn_c8", "batchnorm"), ("escnn_so2", "batchnorm")])
def test_supported_norms_run(name, norm, images):
    assert make_model(name, f"norm={norm}")(images).isfinite().all()


@pytest.mark.parametrize("name", ["escnn_c4", "escnn_c8"])
def test_export_matches_original(name, images):
    from escnn.nn import EquivariantModule

    model = make_model(name)
    model.train()(images)  # move batch-norm statistics away from their initial values
    model.eval()
    expected = model(images)
    exported = model.export()
    assert not any(isinstance(m, EquivariantModule) for m in exported.modules())
    assert torch.allclose(exported(images), expected, atol=1e-4)


@pytest.mark.parametrize("name", ["escnn_c4", "escnn_so2", "vit_small_scratch"])
def test_checkpoint_roundtrip_from_eval_mode(name, images):
    """escnn adds cached filters to the state in eval mode; checkpoints must not depend on that."""
    model = make_model(name).eval()
    expected = model(images)
    state = clean_state(model)
    fresh = make_model(name).eval()
    for p in fresh.parameters():
        p.data.add_(1.0)
    load_state(fresh, state)
    assert torch.allclose(fresh(images), expected, atol=1e-5)


@pytest.mark.parametrize("name", ["resnet_small", "escnn_c4", "vit_small_scratch"])
def test_target_params(name):
    cfg = normalize_config(make_config(f"model={name}", "model.target_params=150000"))
    model = build_model(cfg.model, cfg.norm, 10, 64)
    assert abs(count_parameters(model) - 150_000) / 150_000 < 0.15


def test_attention_rollout_is_a_distribution(images):
    model = make_model("vit_small_scratch").eval()
    rollout = model.attention_rollout(images)
    assert rollout.shape == (3, 4, 4)
    assert (rollout >= 0).all() and (rollout.sum((1, 2)) <= 1 + 1e-5).all()
    assert all(block.attn.fused_attn == make_model("vit_small_scratch").vit.blocks[0].attn.fused_attn
               for block in model.vit.blocks), "fused attention must be restored"
