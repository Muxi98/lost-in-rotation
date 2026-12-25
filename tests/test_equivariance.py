"""Mathematical checks of the equivariant models and of the Experiment 3 metric itself."""

from __future__ import annotations

import pytest
import torch
from conftest import make_model

from src.data.rotation import rotate
from src.eval.equivariance import equivariance_errors
from src.models.base import SPATIAL_STAGES


def errors(model, x, angle, radius=1.0):
    with torch.no_grad():
        _, base = model.forward_with_stages(x)
    result = equivariance_errors(model, base, rotate(x, angle), angle, radius)
    return {stage: item["error"].max().item() for stage, item in result.items()}


@pytest.mark.parametrize("angle", [90, 180, 270])
@pytest.mark.parametrize("name", ["escnn_c4", "escnn_c8", "escnn_so2"])
def test_exact_equivariance_at_quarter_turns(name, angle, images):
    """Quarter turns only permute pixels, so the error must vanish up to rounding, at every layer."""
    result = errors(make_model(name).eval(), images, angle)
    assert max(result.values()) < 1e-3, result


@pytest.mark.parametrize("name", ["resnet_small", "vit_small_scratch"])
def test_metric_detects_missing_equivariance(name, images):
    """Negative control: without this, a metric that always returns 0 would pass the test above."""
    result = errors(make_model(name).eval(), images, 90)
    assert result["stage3"] > 0.05, result


def test_metric_uses_the_channel_action(images):
    """Rotating feature maps in space but ignoring the fiber permutation must NOT look equivariant."""
    model = make_model("escnn_c4").eval()
    model.fiber_action = lambda stage, feature, angle: feature
    assert errors(model, images, 90)["stage3"] > 0.05


@pytest.mark.parametrize("name,angle", [("escnn_c4", 90), ("escnn_c8", 90), ("escnn_so2", 90)])
def test_action_matches_escnn_reference(name, angle, images):
    """Our action (fiber action, then shared resampler) equals escnn's GeometricTensor.transform."""
    import math

    import escnn.nn as enn
    from src.eval.equivariance import act_on_feature

    model = make_model(name).eval()
    with torch.no_grad():
        _, stages = model.forward_with_stages(images)
    group = model.gspace.fibergroup
    element = group.element(math.radians(angle)) if name == "escnn_so2" else group.element(angle * group.order() // 360)
    for stage in SPATIAL_STAGES:
        expected = enn.GeometricTensor(stages[stage], model.stage_types[stage]).transform(element).tensor
        ours = act_on_feature(model, stage, stages[stage], angle)
        # The outermost pixels are excluded: SciPy may treat them as outside the image due to rounding.
        assert torch.allclose(ours[..., 1:-1, 1:-1], expected[..., 1:-1, 1:-1], atol=1e-3), stage


def test_c8_beats_c4_at_45_degrees():
    """45 degrees belongs to C8 but not to C4: enforcing the larger group must pay off there."""
    generator = torch.Generator().manual_seed(0)
    x = torch.nn.functional.interpolate(torch.rand(4, 3, 6, 6, generator=generator), size=(64, 64), mode="bicubic",
                                        align_corners=False).clamp(0, 1)
    c4 = make_model("escnn_c4", "model.kernel_size=5", image_size=64).eval()
    c8 = make_model("escnn_c8", image_size=64).eval()
    assert not c4.in_group(45) and c8.in_group(45)
    assert errors(c8, x, 45, 0.6)["stage1"] < errors(c4, x, 45, 0.6)["stage1"]
