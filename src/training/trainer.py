"""Device-agnostic training loop with checkpointing, early stopping and exact resume."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.loaders import DataBundle, to_float
from src.data.rotation import RotationPolicy
from src.training.objectives import build_loss, build_optimizer, build_scheduler
from src.utils.device import Compute
from src.utils.logging import get_logger
from src.utils.seed import restore_rng_state, rng_state


def clean_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """CPU copy of the weights, without the filters escnn caches in eval mode.

    In eval mode ``R2Conv`` stores expanded filters as extra buffers. They are redundant and would
    not fit a freshly built model, so the state is always taken in training mode.
    """
    was_training = model.training
    model.train()
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.train(was_training)
    return state


def load_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Load weights saved by :func:`clean_state`; escnn rebuilds its cached filters on ``eval()``."""
    was_training = model.training
    model.train()
    model.load_state_dict(state)
    model.train(was_training)


class Trainer:
    """Trains one model and leaves ``best.pt``, ``last.pt`` and ``history.csv`` in the run directory."""

    def __init__(self, cfg: Any, model: nn.Module, data: DataBundle, compute: Compute, run_dir: Path) -> None:
        self.cfg, self.data, self.compute, self.run_dir = cfg, data, compute, run_dir
        self.model = model.to(compute.device)
        self.policy = RotationPolicy.from_config(cfg.rotation)
        self.loss_fn = build_loss(cfg.loss)
        self.optimizer = build_optimizer(cfg.optim, self.model, cfg.model.lr_mult)
        self.scheduler = build_scheduler(cfg.optim, self.optimizer, len(data.train), cfg.epochs)
        self.scaler = torch.amp.GradScaler("cuda", enabled=compute.amp)
        self.history: list[dict[str, float]] = []
        self.best = {"val_acc": -math.inf, "epoch": 0}
        self.log = get_logger()

    # ---- public API -----------------------------------------------------------------------
    def fit(self) -> dict[str, Any]:
        """Run training and return a summary."""
        start = self._resume() if self.cfg.resume else 0
        writers = _MetricWriters(self.cfg, self.run_dir)
        stop = self.cfg.early_stopping
        self.compute.reset_peak_memory()
        try:
            for epoch in range(start + 1, self.cfg.epochs + 1):
                if stop.enabled and epoch - 1 - self.best["epoch"] >= stop.patience:
                    self.log.info("Early stopping: no improvement for %d epochs.", stop.patience)
                    break
                row = {"epoch": epoch, "lr": self.optimizer.param_groups[0]["lr"], **self._train_epoch(epoch)}
                row.update(self.evaluate(self.data.val))
                self.history.append(row)
                improved = row["val_acc"] > self.best["val_acc"] + stop.min_delta
                if improved:
                    self.best = {"val_acc": row["val_acc"], "epoch": epoch}
                    torch.save({"model": clean_state(self.model), "epoch": epoch}, self.run_dir / "best.pt")
                pd.DataFrame(self.history).to_csv(self.run_dir / "history.csv", index=False)
                self._save_last(epoch)
                writers.write(row)
                self.log.info("epoch %3d/%d | train loss %.4f acc %.4f | val loss %.4f acc %.4f%s | %.1fs",
                              epoch, self.cfg.epochs, row["train_loss"], row["train_acc"], row["val_loss"],
                              row["val_acc"], " *" if improved else "", row["epoch_time_s"])
        finally:
            writers.close()
        load_state(self.model, torch.load(self.run_dir / "best.pt", map_location="cpu", weights_only=True)["model"])
        times = [r["epoch_time_s"] for r in self.history]
        return {"best_val_acc": self.best["val_acc"], "best_epoch": self.best["epoch"], "epochs_run": len(self.history),
                "epoch_time_s": sum(times) / len(times), "train_time_s": sum(times),
                "train_peak_memory_mb": self.compute.peak_memory_mb()}

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        """Upright, single-view loss and accuracy."""
        self.model.eval()
        loss, correct, total = 0.0, 0, 0
        for images, labels in loader:
            x, y = to_float(images, self.compute.device), labels.to(self.compute.device)
            with self.compute.autocast():
                logits = self.model(self.policy.view(x))
            loss += F.cross_entropy(logits.float(), y, reduction="sum").item()
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
        return {"val_loss": loss / total, "val_acc": correct / total}

    # ---- internals ------------------------------------------------------------------------
    def _train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        self.data.train.sampler.epoch = epoch  # type: ignore[attr-defined]  # new, reproducible order
        clip = self.cfg.optim.grad_clip or math.inf
        loss_sum, correct, total, norms = 0.0, 0, 0, []
        self.compute.synchronize()
        start = time.perf_counter()
        for images, labels in tqdm(self.data.train, desc=f"epoch {epoch}", leave=False,
                                   disable=not self.cfg.logging.progress_bar):
            x, y = to_float(images, self.compute.device), labels.to(self.compute.device, non_blocking=True)
            x = self.policy.training_view(x)
            with self.compute.autocast():
                logits = self.model(x)
            loss = self.loss_fn(logits.float(), y)
            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            norms.append(nn.utils.clip_grad_norm_(self.model.parameters(), clip).detach())
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
        self.compute.synchronize()
        elapsed = time.perf_counter() - start
        if not math.isfinite(loss_sum):
            raise RuntimeError(f"Training diverged in epoch {epoch} (loss is not finite). Try a lower optim.lr"
                               + (" or amp=false." if self.compute.amp else "."))
        finite = [n for n in torch.stack(norms).tolist() if math.isfinite(n)]  # AMP may skip overflowed steps
        return {"train_loss": loss_sum / total, "train_acc": correct / total,
                "grad_norm": sum(finite) / max(1, len(finite)), "epoch_time_s": elapsed}

    def _save_last(self, epoch: int) -> None:
        tmp = self.run_dir / "last.tmp"
        torch.save({"model": clean_state(self.model), "optimizer": self.optimizer.state_dict(),
                    "scheduler": self.scheduler.state_dict(), "scaler": self.scaler.state_dict(), "epoch": epoch,
                    "best": self.best, "history": self.history, "rng": rng_state()}, tmp)
        tmp.replace(self.run_dir / "last.pt")  # atomic: a crash while saving keeps the previous file

    def _resume(self) -> int:
        """Restore ``last.pt`` if present and return the number of finished epochs."""
        path = self.run_dir / "last.pt"
        if not path.exists():
            return 0
        # weights_only=False is needed for RNG states; the file was written by this run itself.
        state = torch.load(path, map_location="cpu", weights_only=False)
        load_state(self.model, state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.best, self.history = state["best"], state["history"]
        restore_rng_state(state["rng"])
        self.log.info("Resuming after epoch %d.", state["epoch"])
        return state["epoch"]


class _MetricWriters:
    """TensorBoard and optional Weights & Biases logging (history.csv is always written)."""

    def __init__(self, cfg: Any, run_dir: Path) -> None:
        self.board = self.wandb = None
        if cfg.logging.tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            self.board = SummaryWriter(str(run_dir / "tensorboard"))
        if cfg.wandb.enabled:
            import wandb
            from omegaconf import OmegaConf
            self.wandb = wandb.init(project=cfg.wandb.project, name=run_dir.name, dir=str(run_dir),
                                    config=OmegaConf.to_container(cfg, resolve=True), resume="allow", id=run_dir.name)

    def write(self, row: dict[str, float]) -> None:
        metrics = {k: v for k, v in row.items() if k != "epoch"}
        if self.board:
            for name, value in metrics.items():
                self.board.add_scalar(name, value, row["epoch"])
        if self.wandb:
            self.wandb.log(metrics, step=int(row["epoch"]))

    def close(self) -> None:
        if self.board:
            self.board.close()
        if self.wandb:
            self.wandb.finish()
