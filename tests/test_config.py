"""Configuration checks fail early and clearly; CPU fallback is automatic."""

from __future__ import annotations

import pytest
import torch
from conftest import make_config

from src.pipeline import apply_eval_overrides
from src.utils.config import ConfigError, config_hash, eval_variant, normalize_config, rotation_strategy, validate_config
from src.utils.device import resolve_compute

MODELS = ("resnet_small", "escnn_c4", "escnn_c8", "escnn_so2", "vit_small_scratch", "vit_small_pretrained")


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("rotation", ["none", "train_aug_90", "train_aug_continuous", "tta"])
def test_shipped_options_are_valid(model, rotation):
    for dataset in ("eurosat", "resisc45"):
        validate_config(make_config(f"model={model}", f"rotation={rotation}", f"dataset={dataset}"))


@pytest.mark.parametrize("norm", ["groupnorm", "layernorm", "instancenorm"])
@pytest.mark.parametrize("model", ["escnn_c4", "escnn_c8", "escnn_so2"])
def test_escnn_rejects_non_equivariant_norms(model, norm):
    with pytest.raises(ConfigError, match="equivariant"):
        validate_config(make_config(f"model={model}", f"norm={norm}"))


@pytest.mark.parametrize("overrides,message", [
    (["dataset.train_fraction=0"], "train_fraction"),
    (["dataset.train_fraction=1.5"], "train_fraction"),
    (["dataset.split=[0.8,0.1,0.2]"], "sum to 1"),
    (["device=tpu"], "device"),
    (["rotation.border_mode=wrap"], "border_mode"),
    (["model=vit_small_scratch", "model.patch_size=7"], "patch_size"),
    (["model=vit_small_scratch", "model.dim=100"], "divisible by model.heads"),
    (["model=vit_small_scratch", "norm=instancenorm"], "instancenorm"),
    (["model=vit_small_pretrained", "norm=batchnorm"], "pretrained"),
    (["model=escnn_so2", "model.fourier_samples=10"], "multiple of 4"),
    (["model=escnn_so2", "norm.equivariant_impl=inner"], "irreps"),
    (["model=escnn_c4", "dataset.image_size=30"], "divisible"),
    (["rotation=tta", "rotation.num_angles=1"], "num_angles"),
    (["rotation=tta", "rotation.angle_mode=discrete_90"], "2 or 4"),
    (["eval=robustness", "eval.angle_step=7"], "divide 360"),
])
def test_invalid_values_are_explained(overrides, message):
    with pytest.raises(ConfigError, match=message):
        validate_config(make_config(*overrides))


def test_all_problems_are_reported_together():
    with pytest.raises(ConfigError) as error:
        validate_config(make_config("dataset.train_fraction=2", "epochs=0"))
    assert "train_fraction" in str(error.value) and "epochs" in str(error.value)


def test_cpu_disables_gpu_features():
    cfg = make_config("device=cpu", "amp=true", "pin_memory=true")
    compute = resolve_compute(cfg)
    assert compute.device.type == "cpu" and not compute.amp and not compute.pin_memory
    assert compute.peak_memory_mb() is None
    compute.synchronize()
    with compute.autocast():
        assert (torch.ones(2, 2) @ torch.ones(2, 2)).dtype == torch.float32


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without CUDA")
def test_missing_gpu_is_reported():
    with pytest.raises(RuntimeError, match="device=auto"):
        resolve_compute(make_config("device=cuda"))


def test_hash_covers_weights_only():
    base = config_hash(make_config())
    for same in (["device=auto"], ["rotation=tta"], ["eval=cost"], ["num_workers=2"], ["norm=batchnorm"]):
        assert config_hash(make_config(*same)) == base, same
    for different in (["seed=1"], ["optim.lr=0.01"], ["dataset.train_fraction=0.5"], ["rotation=train_aug_90"],
                      ["rotation.border_mode=zero"], ["norm=groupnorm"]):
        assert config_hash(make_config(*different)) != base, different


def test_eval_overrides_keep_training_settings():
    saved = normalize_config(make_config("rotation=train_aug_continuous", "rotation.border_mode=inscribed_crop"))
    cost, robust = apply_eval_overrides(saved, ["eval=cost,robustness", "rotation=tta", "rotation.num_angles=16",
                                                "eval.angle_step=45"])
    assert (cost.eval.name, robust.eval.name, robust.eval.angle_step) == ("cost", "robustness", 45)
    assert robust.rotation.border_mode == "inscribed_crop" and robust.rotation.train_mode == "continuous"
    assert rotation_strategy(robust) == "train_aug_continuous+tta"
    assert eval_variant(robust) == "tta16-prob-crop"
    with pytest.raises(ConfigError, match="cannot change after training"):
        apply_eval_overrides(saved, ["model.width=64"])
