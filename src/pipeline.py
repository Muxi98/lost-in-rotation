"""Orchestration: configuration -> trained run directory -> evaluations -> registry.

A run directory is named after a hash of the settings that determine the weights. Launching the same
settings again therefore reuses the checkpoint and only runs evaluations that are missing. That makes
sweeps restartable, and lets experiments 1-5 share checkpoints.
"""

from __future__ import annotations

import glob
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import torch
from hydra.core.override_parser.overrides_parser import OverridesParser
from omegaconf import DictConfig, OmegaConf, open_dict

from src.analysis.registry import update_registry
from src.data.loaders import build_data
from src.eval.context import EvalContext
from src.eval.cost import count_macs
from src.eval.suites import SINGLE_VIEW_SUITES, SUITES
from src.models.factory import build_model, count_parameters
from src.training.trainer import Trainer, load_state
from src.utils.config import (DEFAULT_NORM, ConfigError, config_hash, eval_variant, normalize_config, rotation_strategy, run_name,
                              validate_config)
from src.utils.device import resolve_compute
from src.utils.io import load_json, save_json
from src.utils.logging import get_logger, log_to_file
from src.utils.paths import CONFIG_DIR, portable_path, resolve_path
from src.utils.seed import seed_everything

# Settings that may change when an existing checkpoint is evaluated. Everything else is part of the model.
_EVAL_TIME_KEYS = ("eval", "rotation", "device", "amp", "num_workers", "pin_memory", "eval_batch_size", "paths",
                   "deterministic")


def load_group(group: str, name: str) -> DictConfig:
    """Load one option of a config group, e.g. ``configs/eval/standard.yaml``."""
    path = CONFIG_DIR / group / f"{name}.yaml"
    if not path.exists():
        options = sorted(p.stem for p in path.parent.glob("*.yaml"))
        raise ConfigError(f"Unknown {group}={name}. Available: {options}")
    return OmegaConf.load(path)  # type: ignore[return-value]


def train_run(cfg: DictConfig) -> Path:
    """Train one configuration (or reuse a finished run), then evaluate it."""
    validate_config(cfg)
    cfg = normalize_config(cfg)
    run_dir = resolve_path(cfg.paths.outputs) / "runs" / run_name(cfg)
    log = get_logger()
    if cfg.overwrite and run_dir.exists():
        log.info("overwrite=true: discarding the previous results in %s", portable_path(run_dir))
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    with log_to_file(run_dir / "run.log"):
        log.info("Run %s", run_dir.name)
        seed_everything(cfg.seed, cfg.deterministic)
        compute = resolve_compute(cfg, cfg.model.amp_safe)
        log.info("Device: %s (%s), AMP %s", compute.device, compute.device_name, "on" if compute.amp else "off")
        data = build_data(cfg, compute.pin_memory)
        model = build_model(cfg.model, cfg.norm, data.num_classes, data.image_size, data.mean, data.std)

        summary_path = run_dir / "summary.json"
        if summary_path.exists():
            log.info("Identical run already finished: reusing its checkpoint (overwrite=true forces retraining).")
            summary = load_json(summary_path)
            load_state(model, torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)["model"])
            model.to(compute.device)
        else:
            OmegaConf.save(cfg, run_dir / "resolved_config.yaml")
            model.to(compute.device)
            size = data.image_size
            macs = count_macs(model, torch.rand(1, 3, size, size, device=compute.device))
            details = {"params": count_parameters(model), "macs": macs, "mean": data.mean, "std": data.std,
                       "class_counts": data.class_counts, "train_size": data.train_size,
                       "device": compute.device.type, "device_name": compute.device_name, "amp": compute.amp}
            log.info("Model: %s, %s trainable parameters, %.1f M MACs per image", cfg.model.name,
                     f"{details['params']:,}", macs / 1e6)
            result = Trainer(cfg, model, data, compute, run_dir).fit()
            summary = {**details, **result, "config_hash": config_hash(cfg), "timestamp": f"{datetime.now():%Y-%m-%d %H:%M:%S}"}
            save_json(summary, summary_path)  # written last: its presence marks the run as finished

        context = EvalContext(cfg, model, data, compute, run_dir, summary)
        for name in dict.fromkeys(("standard", cfg.eval.name)):
            settings = cfg.eval if name == cfg.eval.name else load_group("eval", name)
            run_suite(context, run_dir, settings, skip_existing=True)
    return run_dir


def run_suite(context: EvalContext, run_dir: Path, settings: DictConfig, skip_existing: bool = False) -> None:
    """Run one evaluation suite and record its headline numbers in the registry."""
    log, name = get_logger(), settings.name
    cfg = OmegaConf.create(OmegaConf.to_container(context.cfg, resolve=True))
    cfg.eval = settings
    if cfg.rotation.tta and name in SINGLE_VIEW_SUITES:
        log.info("eval=%s analyzes single views; TTA is ignored for it.", name)
        cfg.rotation.tta = False
    validate_config(cfg)
    variant = eval_variant(cfg)
    out_dir = run_dir / "eval" / variant
    out_dir.mkdir(parents=True, exist_ok=True)

    # The settings are saved next to the results, so a changed angle step is not mistaken for "done".
    stamp = out_dir / (f"cost_{context.compute.device.type}.yaml" if name == "cost" else f"{name}.yaml")
    if skip_existing and stamp.exists() and OmegaConf.load(stamp) == cfg.eval:
        log.info("eval=%s (%s): results exist, skipped.", name, variant)
        return
    log.info("eval=%s (%s) ...", name, variant)
    if name in ("standard", "robustness") and cfg.eval.max_samples is not None:
        log.warning("eval.max_samples=%d: registry scores for this setup now come from a subset of the test split.",
                    cfg.eval.max_samples)
    was_training = context.model.training
    context.model.eval()
    metrics = SUITES[name](EvalContext(cfg, context.model, context.data, context.compute, out_dir, context.summary))
    context.model.train(was_training)
    OmegaConf.save(cfg.eval, stamp)

    summary, rot = context.summary, cfg.rotation
    views = rot.num_angles if rot.tta else 1
    update_registry(resolve_path(cfg.paths.outputs) / "registry.csv", {
        "run_id": run_dir.name, "eval_variant": variant, "run_dir": portable_path(run_dir),
        **{k: summary[k] for k in ("timestamp", "config_hash", "device", "device_name", "params", "best_val_acc",
                                   "best_epoch", "epoch_time_s", "train_time_s")},
        "macs": views * summary["macs"], "flops": 2 * views * summary["macs"],
        "dataset": cfg.dataset.name, "train_fraction": cfg.dataset.train_fraction, "model": cfg.model.name,
        "symmetry": cfg.model.symmetry, "pretrained": cfg.model.pretrained, "rotation_strategy": rotation_strategy(cfg),
        "tta_angles": views, "border_mode": rot.border_mode, "norm": cfg.norm.name,
        "native_norm": cfg.norm.name == DEFAULT_NORM[cfg.model.family], "loss": cfg.loss.name,
        "optimizer": cfg.optim.name, "lr": cfg.optim.lr, "seed": cfg.seed, **metrics})
    log.info("eval=%s: %s", name, ", ".join(f"{k}={v:.4g}" for k, v in metrics.items() if v is not None))


def find_runs(patterns: Iterable[str]) -> list[Path]:
    """Expand run directories or glob patterns (also on Windows, whose shells do not expand them)."""
    runs: list[Path] = []
    for pattern in patterns:
        matches = [Path(p) for p in sorted(glob.glob(str(resolve_path(pattern))))]
        finished = [p for p in matches if (p / "summary.json").exists()]
        if not finished:
            raise FileNotFoundError(f"No finished run matches {pattern!r}.")
        runs += finished
    return list(dict.fromkeys(runs))


def apply_eval_overrides(cfg: DictConfig, overrides: list[str]) -> list[DictConfig]:
    """Apply ``key=value`` overrides to a saved config; returns one config per requested ``eval``.

    ``rotation=tta`` switches the inference strategy only. How the checkpoint was trained, including its
    border handling, is kept unless a field such as ``rotation.border_mode`` is overridden explicitly.
    """
    suites = ["standard"]
    values: list[tuple[str, Any]] = []
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    for override in OverridesParser.create().parse_overrides(overrides):
        key = override.key_or_group
        if key.split(".")[0] not in _EVAL_TIME_KEYS or key == "rotation.train_mode":
            raise ConfigError(f"{key!r} cannot change after training. Overridable here: {', '.join(_EVAL_TIME_KEYS)}.")
        if key == "eval":
            suites = [str(s) for s in override.sweep_string_iterator()] if override.is_sweep_override() \
                else [str(override.value())]
        elif override.is_sweep_override():
            raise ConfigError(f"Only eval accepts several values here (got {key}).")
        elif key == "rotation":
            option = load_group("rotation", str(override.value()))
            for field in ("name", "tta", "num_angles", "angle_mode", "aggregation"):
                cfg.rotation[field] = option[field]
        else:
            values.append((key, override.value()))
    configs = []
    for suite in suites:
        current = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        with open_dict(current):
            current.eval = load_group("eval", suite)
        OmegaConf.set_struct(current, True)  # from here on, misspelled keys are errors
        for key, value in values:
            if key.startswith("eval.") and len(suites) > 1 and OmegaConf.select(current, key, default="?") == "?":
                continue  # with several suites, an eval.* option applies to those that have it
            OmegaConf.update(current, key, value)
        validate_config(current)
        configs.append(current)
    return configs


def evaluate_run(run_dir: Path, overrides: list[str]) -> None:
    """Evaluate a finished run with new evaluation, TTA or device settings. Never retrains."""
    configs = apply_eval_overrides(OmegaConf.load(run_dir / "resolved_config.yaml"), overrides)  # type: ignore[arg-type]
    cfg, log = configs[0], get_logger()
    with log_to_file(run_dir / "run.log"):
        log.info("Evaluating %s", run_dir.name)
        seed_everything(cfg.seed, cfg.deterministic)
        compute = resolve_compute(cfg, cfg.model.amp_safe)
        data = build_data(cfg, compute.pin_memory)
        with open_dict(cfg):
            model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model))
            if model_cfg.pretrained:
                model_cfg.download_weights = False  # the checkpoint already contains the fine-tuned weights
        model = build_model(model_cfg, cfg.norm, data.num_classes, data.image_size, data.mean, data.std)
        load_state(model, torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)["model"])
        model.to(compute.device)
        summary = load_json(run_dir / "summary.json")
        for current in configs:
            run_suite(EvalContext(current, model, data, compute, run_dir, summary), run_dir, current.eval)
