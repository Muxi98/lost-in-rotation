"""Configuration checks, normalization, hashing and run naming.

Hydra already rejects unknown keys. This module rejects invalid *values* and *combinations* before
any data is loaded or model built, and reports every problem at once.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from omegaconf import DictConfig, OmegaConf, open_dict


class ConfigError(ValueError):
    """Raised when a configuration is invalid."""


# Norm layers that make sense per model family. For escnn, a standard PyTorch norm would treat the
# channels of one group-representation field differently and break equivariance, and escnn 1.0.11
# only offers batch-statistics layers, so everything except `batchnorm` is rejected.
NORM_SUPPORT: dict[str, tuple[str, ...]] = {
    "resnet": ("batchnorm", "groupnorm", "layernorm", "instancenorm"),
    "escnn": ("batchnorm",),
    "vit": ("layernorm", "batchnorm", "groupnorm"),
}
DEFAULT_NORM = {"resnet": "batchnorm", "escnn": "batchnorm", "vit": "layernorm"}

# Keys that define the trained weights. Hardware, logging, evaluation and TTA settings are left out,
# so the same experiment maps to the same run directory wherever and however it is evaluated.
_TRAINING_KEYS = ("dataset", "model", "norm", "loss", "optim", "seed", "epochs", "batch_size",
                  "min_steps_per_epoch", "early_stopping")
_TRAINING_ROTATION_KEYS = ("train_mode", "border_mode", "circular_mask", "interpolation")


def resolve_norm(cfg: DictConfig) -> str:
    """Return the concrete norm name (`auto` becomes the family's native choice)."""
    return DEFAULT_NORM[cfg.model.family] if cfg.norm.name == "auto" else cfg.norm.name


def normalize_config(cfg: DictConfig) -> DictConfig:
    """Return a copy with interpolations and `auto` choices resolved, ready to save and hash."""
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    with open_dict(cfg):
        cfg.norm.name = resolve_norm(cfg)
        if cfg.model.family == "escnn" and cfg.norm.equivariant_impl == "auto":
            cfg.norm.equivariant_impl = "gnorm" if cfg.model.symmetry == "so2" else "inner"
    OmegaConf.set_struct(cfg, True)
    return cfg


def validate_config(cfg: DictConfig) -> None:
    """Raise :class:`ConfigError` listing every invalid value or combination."""
    errors: list[str] = []

    def check(ok: bool, message: str) -> None:
        if not ok:
            errors.append(message)

    def one_of(key: str, value: Any, options: tuple[Any, ...]) -> None:
        check(value in options, f"{key}={value!r} is not one of {list(options)}.")

    # --- run settings ---
    one_of("device", cfg.device, ("auto", "cuda", "cpu"))
    for key in ("epochs", "batch_size", "eval_batch_size"):
        check(isinstance(cfg[key], int) and cfg[key] >= 1, f"{key} must be an integer >= 1, got {cfg[key]!r}.")
    check(cfg.num_workers >= 0, "num_workers must be >= 0.")
    check(cfg.min_steps_per_epoch >= 0, "min_steps_per_epoch must be >= 0.")

    # --- dataset ---
    ds = cfg.dataset
    one_of("dataset.name", ds.name, ("eurosat", "resisc45", "synthetic"))
    check(0 < ds.train_fraction <= 1, f"dataset.train_fraction must be in (0, 1], got {ds.train_fraction}.")
    check(len(ds.split) == 3 and min(ds.split) > 0 and math.isclose(sum(ds.split), 1.0, abs_tol=1e-6),
          f"dataset.split must be three positive numbers that sum to 1, got {list(ds.split)}.")
    check(ds.image_size >= 16, "dataset.image_size must be >= 16.")

    # --- model ---
    model = cfg.model
    one_of("model.family", model.family, tuple(NORM_SUPPORT))
    size = model.input_size or ds.image_size
    if model.family == "resnet":
        one_of("model.stem", model.stem, ("small", "large"))
    if model.family == "escnn":
        one_of("model.symmetry", model.symmetry, ("c4", "c8", "so2"))
        check(model.kernel_size % 2 == 1, "model.kernel_size must be odd so filters have a center pixel.")
        reduction = math.prod(model.downsample)
        check(size % reduction == 0,
              f"input size {size} must be divisible by the total downsampling {reduction}: "
              "odd grids make pooling asymmetric and break exact 90-degree equivariance.")
        if model.symmetry == "so2":
            n, limit = model.fourier_samples, model.max_frequency
            check(limit is not None and limit >= 1, "model.max_frequency must be >= 1 for SO(2).")
            check(n is not None and n % 4 == 0 and n >= 2 * (limit or 1) + 1,
                  "model.fourier_samples must be a multiple of 4 (keeps 90-degree rotations exact) and "
                  "at least 2 * max_frequency + 1 (sampling theorem).")
    if model.family in ("resnet", "escnn"):
        check(len(model.blocks) == 3 and len(model.downsample) == 3, "model.blocks and model.downsample need 3 entries.")
        check(all(d in (1, 2) for d in model.downsample), "model.downsample entries must be 1 or 2.")
        check(model.width >= 1, "model.width must be >= 1.")
    if model.family == "vit":
        check(size % model.patch_size == 0, f"input size {size} is not divisible by model.patch_size={model.patch_size}.")
        if model.pretrained:
            check(model.target_params is None, "model.target_params cannot be used with a pretrained model.")
        else:
            check(model.dim % model.heads == 0, f"model.dim={model.dim} must be divisible by model.heads={model.heads}.")
            one_of("model.pos_embed", model.pos_embed, ("learn", "none"))

    # --- normalization ---
    one_of("norm.name", cfg.norm.name, ("auto", "batchnorm", "groupnorm", "layernorm", "instancenorm"))
    one_of("norm.equivariant_impl", cfg.norm.equivariant_impl, ("auto", "inner", "gnorm", "iid"))
    if model.family in NORM_SUPPORT and cfg.norm.name != "auto":
        supported = NORM_SUPPORT[model.family]
        if cfg.norm.name not in supported:
            reason = {
                "escnn": "it has no equivariant counterpart in escnn, and a plain PyTorch norm would break equivariance",
                "vit": "it would normalize each token channel over the image and erase global content",
            }.get(model.family, "it is not implemented for this family")
            errors.append(f"norm={cfg.norm.name} is incompatible with model={model.name}: {reason}. "
                          f"Use one of {['auto', *supported]}.")
        if model.family == "vit" and model.pretrained and cfg.norm.name != "layernorm":
            errors.append(f"norm={cfg.norm.name} is incompatible with model={model.name}: the pretrained "
                          "weights were trained with layernorm. Use norm=layernorm or norm=auto.")
    if model.family == "escnn" and model.symmetry == "so2":
        check(cfg.norm.equivariant_impl != "inner",
              "norm.equivariant_impl=inner needs permutation (regular) representations; SO(2) uses irreps. "
              "Use auto, gnorm or iid.")

    # --- rotation ---
    rot = cfg.rotation
    one_of("rotation.train_mode", rot.train_mode, ("none", "discrete_90", "continuous"))
    one_of("rotation.border_mode", rot.border_mode, ("zero", "reflect", "inscribed_crop"))
    one_of("rotation.interpolation", rot.interpolation, ("bilinear", "bicubic", "nearest"))
    one_of("rotation.angle_mode", rot.angle_mode, ("uniform", "discrete_90"))
    one_of("rotation.aggregation", rot.aggregation, ("prob_mean", "logit_mean", "majority_vote"))
    if rot.tta:
        check(rot.num_angles >= 2, "rotation.num_angles must be >= 2 when rotation.tta is on.")
        if rot.angle_mode == "discrete_90":
            check(rot.num_angles in (2, 4), "rotation.angle_mode=discrete_90 supports num_angles 2 or 4.")

    # --- loss / optimizer ---
    one_of("loss.name", cfg.loss.name, ("cross_entropy", "label_smoothing", "focal"))
    check(0 <= cfg.loss.smoothing < 1, "loss.smoothing must be in [0, 1).")
    check(cfg.loss.gamma >= 0, "loss.gamma must be >= 0.")
    opt = cfg.optim
    one_of("optim.name", opt.name, ("adamw", "sgd"))
    one_of("optim.scheduler", opt.scheduler, ("cosine", "step", "none"))
    check(opt.lr > 0, "optim.lr must be > 0.")
    check(opt.warmup_epochs >= 0, "optim.warmup_epochs must be >= 0.")

    # --- evaluation ---
    ev = cfg.eval
    one_of("eval.name", ev.name, ("standard", "robustness", "equivariance", "cost", "gradcam"))
    if ev.name == "robustness" and ev.angles is None:
        check(0 < ev.angle_step <= 180 and 360 % ev.angle_step == 0, "eval.angle_step must divide 360.")
    if ev.name == "equivariance":
        one_of("eval.off_group", ev.off_group, ("nearest", "skip"))
        check(0 < ev.mask_radius <= 1, "eval.mask_radius must be in (0, 1].")
    if ev.name == "gradcam":
        one_of("eval.target", ev.target, ("label", "pred"))

    if errors:
        raise ConfigError("Invalid configuration:\n  - " + "\n  - ".join(errors))


def config_hash(cfg: DictConfig) -> str:
    """Short hash of everything that influences the trained weights (see ``_TRAINING_KEYS``)."""
    full = OmegaConf.to_container(normalize_config(cfg), resolve=True)
    relevant = {key: full[key] for key in _TRAINING_KEYS}
    relevant["rotation"] = {key: full["rotation"][key] for key in _TRAINING_ROTATION_KEYS}
    return hashlib.sha256(json.dumps(relevant, sort_keys=True).encode()).hexdigest()[:8]


def train_strategy(cfg: DictConfig) -> str:
    """Training-time rotation strategy label."""
    return {"none": "none", "discrete_90": "train_aug_90", "continuous": "train_aug_continuous"}[cfg.rotation.train_mode]


def rotation_strategy(cfg: DictConfig) -> str:
    """Label of the full strategy: training augmentation, plus ``tta`` when used at inference."""
    base = train_strategy(cfg)
    if not cfg.rotation.tta:
        return base
    return "tta" if base == "none" else f"{base}+tta"


# Directory names use short forms, because Windows limits full paths to 260 characters.
_SHORT = {"none": "none", "discrete_90": "aug90", "continuous": "aug360",
          "batchnorm": "bn", "groupnorm": "gn", "layernorm": "ln", "instancenorm": "in",
          "cross_entropy": "ce", "label_smoothing": "ls", "focal": "focal",
          "prob_mean": "prob", "logit_mean": "logit", "majority_vote": "vote",
          "zero": "zero", "reflect": "reflect", "inscribed_crop": "crop"}


def run_name(cfg: DictConfig) -> str:
    """Readable, unique run identifier: key settings followed by the config hash."""
    return "_".join([cfg.dataset.name, f"f{cfg.dataset.train_fraction:g}", cfg.model.name,
                     _SHORT[cfg.rotation.train_mode], _SHORT[resolve_norm(cfg)], _SHORT[cfg.loss.name],
                     f"s{cfg.seed}", config_hash(cfg)])


def eval_variant(cfg: DictConfig) -> str:
    """Directory name of an inference setup, so TTA and single-view results never overwrite each other."""
    rot = cfg.rotation
    name = f"tta{rot.num_angles}-{_SHORT[rot.aggregation]}" if rot.tta else "single"
    return f"{name}-{_SHORT[rot.border_mode]}" + ("-disc" if rot.circular_mask else "")
