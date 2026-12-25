"""Experiment 5: do explanations rotate together with the image?

Grad-CAM (Selvaraju et al., 2017), written from scratch on the common stage interface.

The same formula covers all model families. For escnn features the channel sum runs over whole group
fibers. Activation A and gradient dY/dA of an orthogonal representation both transform by rho(theta), so
their spatially averaged product, summed over a fiber, does not depend on the orientation channel: the map
simply rotates with the image. No special pooling over the fiber is needed. For ViTs, patch tokens are
first arranged as a 2D grid.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor

from src.analysis.plots import plot_cam_grid
from src.data.rotation import disc_mask, rotate
from src.eval.context import EvalContext
from src.models.base import RotationClassifier
from src.utils.io import save_json


def grad_cam(model: RotationClassifier, x: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``(B, H, W)`` maps in [0, 1] at input resolution, and the logits."""
    with torch.enable_grad():
        # Tracking gradients from the input makes this work even if all weights are frozen.
        logits, stages = model.forward_with_stages(x.detach().requires_grad_(True))
        activation = stages[model.cam_stage]
        score = logits.gather(1, target[:, None]).sum()
        gradient, = torch.autograd.grad(score, activation)
    feature = model.spatial_map(model.cam_stage, activation).detach().float()
    weights = model.spatial_map(model.cam_stage, gradient).float().mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feature).sum(1, keepdim=True))  # keep only evidence FOR the class
    return _normalize_map(cam, x.shape[-1]), logits.detach()


def _normalize_map(maps: Tensor, size: int) -> Tensor:
    maps = F.interpolate(maps, size=(size, size), mode="bilinear", align_corners=False)[:, 0]
    low, high = maps.amin((1, 2), keepdim=True), maps.amax((1, 2), keepdim=True)
    return (maps - low) / (high - low).clamp_min(1e-8)


def map_similarity(a: Tensor, b: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
    """Pearson correlation and soft IoU (sum of minima over sum of maxima) inside a mask."""
    a, b = a[:, mask], b[:, mask]
    iou = torch.minimum(a, b).sum(1) / torch.maximum(a, b).sum(1).clamp_min(1e-8)
    a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True)
    pearson = (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-8)
    return pearson, iou


def run_gradcam(ctx: EvalContext) -> dict[str, Any]:
    """Explain rotated test images and score how well the maps follow the rotation."""
    ev, model, policy = ctx.cfg.eval, ctx.model, ctx.policy
    model.eval()
    angles = [0.0] + [float(a) for a in ev.angles if float(a) % 360 != 0]
    methods = ["gradcam"] + (["rollout"] if ev.rollout and model.family == "vit" else [])
    scores: list[dict[str, Any]] = []
    grid: dict[str, np.ndarray] = {}
    for x, labels in ctx.batches(ev.max_samples):
        labels = labels.to(x.device)
        upright = policy.view(x)
        if ev.target == "pred":
            with torch.no_grad():
                labels = model(upright).argmax(1)
        mask = disc_mask(x.shape[-1], 1.0, x.device)  # corners contain filled-in pixels
        reference: dict[str, Tensor] = {}
        collected: dict[str, list[Tensor]] = {m: [] for m in methods}
        images, predictions = [], []
        for angle in angles:
            view = policy.view(x, angle)
            cam, logits = grad_cam(model, view, labels)
            maps = {"gradcam": cam}
            if "rollout" in methods:
                maps["rollout"] = _normalize_map(model.attention_rollout(view)[:, None], x.shape[-1])
            for method, current in maps.items():
                # Turn the map back by -theta: if the explanation followed the image, it now matches 0 degrees.
                turned_back = rotate(current[:, None], -angle, fill="zero")[:, 0]
                reference.setdefault(method, current)
                pearson, iou = map_similarity(turned_back, reference[method], mask)
                scores.append({"method": method, "angle": angle, "pearson": pearson.sum().item(),
                               "soft_iou": iou.sum().item(), "n": len(x)})
                collected[method].append(current)
            images.append(view)
            predictions.append(logits.argmax(1))
        if not grid:  # the first batch holds the figure images; the same ones for every model
            n = ev.num_grid_samples
            grid = {"images": torch.stack(images, 1)[:n].cpu().numpy(), "angles": np.array(angles),
                    "labels": labels[:n].cpu().numpy(), "predictions": torch.stack(predictions, 1)[:n].cpu().numpy(),
                    **{m: torch.stack(maps, 1)[:n].cpu().numpy() for m, maps in collected.items()}}
    table = pd.DataFrame(scores).groupby(["method", "angle"], as_index=False).sum()
    for column in ("pearson", "soft_iou"):
        table[column] /= table["n"]
    table.to_csv(ctx.out_dir / "gradcam_consistency.csv", index=False)
    np.savez_compressed(ctx.out_dir / "gradcam.npz", class_names=np.array(ctx.data.class_names), **grid)
    for method in methods:
        plot_cam_grid(grid, method, ctx.data.class_names, ctx.out_dir / f"{method}_grid.png")
    moved = table[table.angle != 0].groupby("method")[["pearson", "soft_iou"]].mean()
    save_json({m: moved.loc[m].to_dict() for m in methods}, ctx.out_dir / "gradcam.json")
    return {"cam_consistency": float(moved.loc["gradcam", "pearson"])}
