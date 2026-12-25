"""Rotation operator and border handling."""

from __future__ import annotations

import math

import pytest
import torch

from src.data.rotation import RotationPolicy, _resample, disc_mask, inscribed_side, rotate


def test_quarter_turns_are_exact(images):
    for k in range(-4, 5):
        assert torch.equal(rotate(images, 90.0 * k), torch.rot90(images, k % 4, (-2, -1)))


def test_resampling_agrees_with_rot90(images):
    """The interpolating path must use the same direction and center as the exact path."""
    turned = _resample(images, torch.full((3,), 90.0, dtype=torch.float64), "zero", "bilinear")
    assert torch.allclose(turned, torch.rot90(images, 1, (-2, -1)), atol=1e-4)


def test_per_sample_angles_match_single_calls(images):
    angles = torch.tensor([0.0, 90.0, 33.0])
    batch = rotate(images, angles)
    for i, angle in enumerate(angles.tolist()):
        assert torch.allclose(batch[i:i + 1], rotate(images[i:i + 1], angle), atol=1e-6)


def test_rotate_and_back_recovers_the_interior(images):
    back = rotate(rotate(images, 30.0), -30.0)
    mask = disc_mask(32, 0.8)
    assert (back - images)[..., mask].abs().mean() < 0.03


@pytest.mark.parametrize("size", [32, 33, 64, 224])
def test_inscribed_crop_only_contains_real_pixels(size):
    """With black corners, a white image stays white after the crop, whatever the angle."""
    side = inscribed_side(size)
    assert (size - side) % 2 == 0 and side <= size / math.sqrt(2)
    policy = RotationPolicy(border_mode="inscribed_crop")
    white = torch.ones(1, 1, size, size)
    start = (size - side) // 2
    for angle in (0, 17, 45, 80, 135):
        rotated = rotate(white, angle, fill="zero")[..., start:start + side, start:start + side]
        assert rotated.min() > 0.99
    assert policy.view(white, 45).shape == white.shape


def test_zero_border_leaves_black_corners_and_reflect_does_not():
    white = torch.ones(1, 1, 32, 32)
    assert RotationPolicy(border_mode="zero").view(white, 45)[0, 0, 0, 0] == 0
    assert RotationPolicy(border_mode="reflect").view(white, 45).min() > 0.99


def test_border_handling_is_applied_at_zero_degrees_too(images):
    """Otherwise the crop's zoom or the disc's edge would reveal whether an image was rotated."""
    for policy in (RotationPolicy(border_mode="inscribed_crop"), RotationPolicy(circular_mask=True)):
        assert not torch.allclose(policy.view(images, 0), images)
        assert torch.allclose(policy.view(rotate(images, 90), 0), policy.view(images, 90), atol=1e-5)


def test_training_modes(images):
    torch.manual_seed(0)
    assert torch.equal(RotationPolicy("none").training_view(images), images)
    big = images[:1].expand(64, -1, -1, -1)
    turned = RotationPolicy("discrete_90").training_view(big)
    options = [torch.rot90(images[0], k, (-2, -1)) for k in range(4)]
    matches = [next(k for k, o in enumerate(options) if torch.equal(o, t)) for t in turned]
    assert set(matches) == {0, 1, 2, 3}
    assert RotationPolicy("continuous").training_view(big).std(0).mean() > 0
