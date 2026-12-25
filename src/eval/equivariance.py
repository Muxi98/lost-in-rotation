r"""Experiment 3: are internal features equivariant, or is only the output invariant?

For a layer f_l and rotation R_theta, equivariance means

    f_l(R_theta x) = rho_l(theta) f_l(x)

where rho_l(theta) rotates the feature map in space and, for group-equivariant models, also acts on
its channels. We report the relative error

    || f_l(R_theta x) - rho_l(theta) f_l(x) || / (|| rho_l(theta) f_l(x) || + eps)

and the cosine similarity of both sides, averaged over images. Values near 0 mean "equivariant";
two unrelated feature maps of equal norm give about 1.4.

Two details keep the numbers honest:

* Only a central disc is compared (``eval.mask_radius``), since the image corners contain filled-in
  pixels after rotation.
* At angles that are not multiples of 90 degrees both sides are interpolated, so even a perfect
  model has a small non-zero error. Compare models with each other, not with zero.

Vectors such as pooled features, class tokens and logits should not change at all, so their error is
measured without any transformation. Augmentation can push the logit error down while leaving the
feature-map error high; that is the "invariant output without equivariant features" case.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import pandas as pd
import torch
from torch import Tensor

from src.analysis.plots import plot_equivariance_heatmap
from src.data.rotation import disc_mask, rotate
from src.eval.context import EvalContext
from src.models.base import SPATIAL_STAGES, RotationClassifier
from src.utils.io import save_json

_EPS = 1e-8


def relative_error(actual: Tensor, expected: Tensor) -> Tensor:
    """Per-sample relative L2 error."""
    difference = (actual - expected).flatten(1).norm(dim=1)
    return difference / (expected.flatten(1).norm(dim=1) + _EPS)


def act_on_feature(model: RotationClassifier, stage: str, feature: Tensor, angle: float) -> Tensor:
    """rho_l(theta): channel action of the model's group, followed by a spatial rotation."""
    return rotate(model.fiber_action(stage, feature, angle), angle)


@torch.no_grad()
def equivariance_errors(model: RotationClassifier, base: dict[str, Tensor], rotated: Tensor, angle: float,
                        mask_radius: float = 1.0, stages: list[str] | None = None) -> dict[str, dict[str, Tensor]]:
    """Per-sample errors for each stage.

    ``base`` holds the stage activations of the upright images (from ``forward_with_stages``) and
    ``rotated`` the same images rotated by ``angle``.
    """
    _, turned = model.forward_with_stages(rotated)
    results: dict[str, dict[str, Tensor]] = {}
    for stage in stages or SPATIAL_STAGES:
        expected = act_on_feature(model, stage, model.spatial_map(stage, base[stage]).float(), angle)
        actual = model.spatial_map(stage, turned[stage]).float()
        mask = disc_mask(actual.shape[-1], mask_radius, actual.device).to(actual.dtype)
        actual, expected = actual * mask, expected * mask
        results[stage] = {"kind": "spatial", "error": relative_error(actual, expected),
                          "cosine": torch.cosine_similarity(actual.flatten(1), expected.flatten(1))}
    before, after = model.invariant_vectors(base), model.invariant_vectors(turned)
    for name in before:
        results[name] = {"kind": "vector", "error": relative_error(after[name].float(), before[name].float()),
                         "cosine": torch.cosine_similarity(after[name].float(), before[name].float())}
    return results


def run_equivariance(ctx: EvalContext) -> dict[str, Any]:
    """Measure errors per stage and angle on test images; save a table, a summary and a heatmap."""
    ev, model, policy = ctx.cfg.eval, ctx.model, ctx.policy
    model.eval()
    values: dict[tuple[str, str, float], dict[str, list[Tensor]]] = defaultdict(lambda: defaultdict(list))
    angles = [float(a) for a in ev.angles if model.in_group(float(a)) or ev.off_group == "nearest"]
    for x, _ in ctx.batches(ev.max_samples):
        with torch.no_grad():
            _, base = model.forward_with_stages(policy.view(x))
        for angle in angles:
            result = equivariance_errors(model, base, policy.view(x, angle), angle, ev.mask_radius, ev.stages)
            for stage, item in result.items():
                for metric in ("error", "cosine"):
                    values[(stage, item["kind"], angle)][metric].append(item[metric].cpu())
    rows = []
    for (stage, kind, angle), metrics in values.items():
        error, cosine = torch.cat(metrics["error"]), torch.cat(metrics["cosine"])
        rows.append({"stage": stage, "kind": kind, "angle": angle, "in_group": model.in_group(angle),
                     "error_mean": error.mean().item(), "error_std": error.std(unbiased=False).item(),
                     "cosine_mean": cosine.mean().item()})
    table = pd.DataFrame(rows)
    table.to_csv(ctx.out_dir / "equivariance.csv", index=False)
    plot_equivariance_heatmap(table, ctx.out_dir / "equivariance.png")

    moved = table[table.angle % 360 != 0]
    internal = moved[moved.kind == "spatial"]
    summary = {"internal_error": internal.error_mean.mean(),
               "internal_error_in_grid": internal[internal.angle % 90 == 0].error_mean.mean(),
               "output_error": moved[moved.stage == "logits"].error_mean.mean(),
               "per_stage": moved.groupby("stage").error_mean.mean().to_dict()}
    save_json(summary, ctx.out_dir / "equivariance.json")
    return {"equiv_error": summary["internal_error"], "output_inv_error": summary["output_error"]}
