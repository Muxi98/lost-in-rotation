"""Figures for single runs and cross-run comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter

from src.analysis.style import GRID, INK, LABELS, MUTED, SEQUENTIAL, legend_below, plt, save_figure

_STAGE_ORDER = ["stem", "stage1", "stage2", "stage3", "cls_stage1", "cls_stage2", "cls_stage3", "pooled", "logits"]
_DEFAULT = {"color": "#257de0", "linestyle": "-", "marker": "o"}


def plot_confusion(matrix: np.ndarray, names: Sequence[str], path: Path) -> None:
    """Row-normalized confusion matrix; numbers are printed only when they stay readable."""
    share = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    side = max(4.0, 0.32 * len(names) + 1.5)
    fig, ax = plt.subplots(figsize=(side, side))
    sns.heatmap(share, cmap=SEQUENTIAL, vmin=0, vmax=1, square=True, annot=len(names) <= 12, fmt=".2f",
                annot_kws={"size": 7}, xticklabels=names, yticklabels=names, linewidths=0.5, linecolor="white",
                cbar_kws={"shrink": 0.7, "label": "Share of true class"}, ax=ax)
    ax.set(xlabel="Predicted class", ylabel="True class")
    ax.tick_params(axis="both", length=0, labelsize=7)
    save_figure(fig, path)


def _band(ax: Any, x: Any, mean: Any, std: Any, style: dict[str, Any], label: str, **line: Any) -> None:
    """A mean line with a +/- one standard deviation band."""
    mean, std = np.asarray(mean, float), np.nan_to_num(np.asarray(std, float))
    ax.plot(x, mean, label=label, color=style["color"], linestyle=style["linestyle"], marker=style["marker"],
            markeredgecolor="white", markeredgewidth=0.8, **line)
    if std.any():
        ax.fill_between(x, mean - std, mean + std, color=style["color"], alpha=0.13, linewidth=0)


def plot_robustness(curves: dict[str, pd.DataFrame], stem: Path, styles: dict[str, dict] | None = None, title: str = "",
                    formats: Sequence[str] = ("png",), dpi: int = 300) -> list[Path]:
    """Accuracy against test rotation, as a line plot and as a polar plot."""
    styles = styles or {}
    low = min((c.accuracy - c.accuracy_std.fillna(0)).min() for c in curves.values())
    floor = max(0.0, np.floor(10 * low) / 10 - 0.05)
    written = []

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for label, curve in curves.items():
        _band(ax, curve.angle, curve.accuracy, curve.accuracy_std, styles.get(label, _DEFAULT), label, markersize=4)
    ax.set(xlabel="Test rotation (degrees)", ylabel="Accuracy", xlim=(-5, 360), ylim=(floor, 1.0), title=title)
    ax.set_xticks(range(0, 361, 45))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    legend_below(fig, ax)
    written += save_figure(fig, stem.with_name(stem.name + "_line"), formats, dpi)

    fig, ax = plt.subplots(figsize=(4.6, 4.6), subplot_kw={"projection": "polar"})
    for label, curve in curves.items():
        closed = pd.concat([curve, curve.iloc[:1]])  # connect 345 back to 0 degrees
        # No deviation bands here: overlapping rings become unreadable, and the line plot shows them.
        _band(ax, np.deg2rad(closed.angle), closed.accuracy, 0 * closed.accuracy, styles.get(label, _DEFAULT), label,
              markersize=3)
    ax.set_theta_zero_location("N")  # upright image at the top; angles grow counter-clockwise
    ax.set_ylim(floor, 1.0)
    ax.set_yticks([t for t in np.arange(0.2, 1.01, 0.2) if t > floor + 0.05])
    ax.set_rlabel_position(22.5)  # between two angle labels
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.spines["polar"].set_color(GRID)
    ax.set_title(title, pad=14)
    legend_below(fig, ax, columns=2)
    return written + save_figure(fig, stem.with_name(stem.name + "_polar"), formats, dpi)


def _stages(present: Any) -> list[str]:
    return [s for s in _STAGE_ORDER if s in set(present)]


def plot_equivariance_heatmap(table: pd.DataFrame, path: Path, title: str = "", formats: Sequence[str] = ("png",),
                              dpi: int = 300) -> list[Path]:
    """Relative equivariance error by layer and angle. ``*`` marks angles outside the model's group."""
    table = table[table.angle % 360 != 0]
    pivot = table.pivot_table(index="stage", columns="angle", values="error_mean").reindex(_stages(table.stage))
    outside = set(table.loc[~table.in_group.astype(bool), "angle"])
    fig, ax = plt.subplots(figsize=(0.55 * pivot.shape[1] + 2.4, 0.36 * pivot.shape[0] + 1.2))
    sns.heatmap(pivot, cmap=SEQUENTIAL, vmin=0, vmax=max(1.0, float(np.nanmax(pivot.values))), annot=True, fmt=".2f",
                annot_kws={"size": 7}, linewidths=1, linecolor="white", cbar_kws={"label": "Relative error"}, ax=ax,
                xticklabels=[f"{a:g}°" + ("*" if a in outside else "") for a in pivot.columns])
    ax.set(xlabel="Rotation" + ("  (* outside the model's group)" if outside else ""), ylabel="", title=title)
    ax.tick_params(axis="both", length=0, rotation=0)
    return save_figure(fig, path, formats, dpi)


def plot_equivariance_profiles(profiles: dict[str, pd.DataFrame], stem: Path, styles: dict[str, dict], title: str,
                               formats: Sequence[str], dpi: int) -> list[Path]:
    """Error through the network depth, one line per model: internal equivariance next to output invariance."""
    order = ["stem", "stage1", "stage2", "stage3", "pooled", "logits"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for label, profile in profiles.items():
        values = profile.set_index("stage").reindex(order)
        _band(ax, range(len(order)), values["mean"], values["std"], styles[label], label, markersize=5)
    ax.axvline(3.5, color=MUTED, linewidth=1, linestyle=(0, (6, 4)))
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top)
    ax.text(3.45, top, "feature maps ", ha="right", va="top", color=MUTED, fontsize=8)
    ax.text(3.55, top, " output", ha="left", va="top", color=MUTED, fontsize=8)
    ax.set_xticks(range(len(order)), order)
    ax.set(ylabel="Relative error (0 = equivariant)", title=title)
    legend_below(fig, ax)
    return save_figure(fig, stem, formats, dpi)


def plot_data_efficiency(curves: dict[str, pd.DataFrame], ylabel: str, stem: Path, styles: dict[str, dict], title: str,
                         formats: Sequence[str], dpi: int, percent: bool = True) -> list[Path]:
    """A metric against the share of training data on a log axis, with multi-seed bands."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for label, curve in curves.items():
        _band(ax, curve.train_fraction, curve["mean"], curve["std"], styles[label], label, markersize=5)
    ticks = sorted({f for c in curves.values() for f in c.train_fraction})
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{100 * t:g}%" for t in ticks])
    ax.minorticks_off()
    ax.set(xlabel="Training data used (log scale)", ylabel=ylabel, title=title)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    legend_below(fig, ax)
    return save_figure(fig, stem, formats, dpi)


def plot_pareto(points: pd.DataFrame, x: str, xlabel: str, y: str, ylabel: str, stem: Path, styles: dict[str, dict],
                title: str, formats: Sequence[str], dpi: int) -> list[Path]:
    """Cost against accuracy. The dashed line connects setups that no cheaper setup beats."""
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ordered = points.sort_values([x, y], ascending=[True, False])
    front = ordered[ordered[y] > ordered[y].cummax().shift(fill_value=-np.inf)]
    ax.plot(front[x], front[y], color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)), zorder=1, label="_nolegend_")
    for row in ordered.itertuples():
        style = styles[row.label]
        px, py = getattr(row, x), getattr(row, y)
        error = getattr(row, f"{y}_std", np.nan)
        if np.isfinite(error):
            ax.errorbar(px, py, yerr=error, color=style["color"], linewidth=1, capsize=2, zorder=2)
        ax.scatter(px, py, s=60, color=style["color"], marker=style["marker"], edgecolor="white", linewidth=1.2, zorder=3,
                   label=row.label)
        if "(N=" in row.label:  # TTA variants look alike, so the number of views is written next to them
            ax.annotate(row.label[row.label.index("(") + 1:-1], (px, py), xytext=(6, 4), textcoords="offset points",
                        fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.margins(x=0.08, y=0.1)
    ax.set(xlabel=f"{xlabel} (log scale)", ylabel=ylabel, title=title)
    ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    legend_below(fig, ax)
    return save_figure(fig, stem, formats, dpi)


def plot_convergence(curves: dict[str, pd.DataFrame], stem: Path, styles: dict[str, dict], title: str,
                     formats: Sequence[str], dpi: int) -> list[Path]:
    """Loss, accuracy and gradient norm per epoch. ``curves`` hold ``<metric>_mean`` / ``<metric>_std`` columns."""
    panels = [("train_loss", "Training loss (own objective)"), ("val_loss", "Validation cross-entropy"),
              ("val_acc", "Validation accuracy"), ("grad_norm", "Gradient norm")]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), sharex=True)
    for ax, (metric, name) in zip(axes.flat, panels):
        for label, curve in curves.items():
            style = {**styles[label], "marker": ""}
            _band(ax, curve.epoch, curve[f"{metric}_mean"], curve[f"{metric}_std"], style, label)
        ax.set_title(name, loc="left")
        if metric == "val_acc":
            ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    legend_below(fig, axes[0, 0], columns=4)
    return save_figure(fig, stem, formats, dpi)


def _show(ax: Any, image: np.ndarray, cam: np.ndarray | None = None) -> None:
    ax.imshow(np.clip(image.transpose(1, 2, 0), 0, 1), interpolation="nearest")
    if cam is not None:
        ax.imshow(cam, cmap="inferno", alpha=0.55, vmin=0, vmax=1, interpolation="bilinear")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_cam_grid(grid: dict[str, np.ndarray], method: str, class_names: Sequence[str], path: Path) -> None:
    """One run: for every sample a row of rotated inputs and a row of heatmaps."""
    images, cams, angles = grid["images"], grid[method], grid["angles"]
    rows, cols = 2 * len(images), len(angles)
    fig, axes = plt.subplots(rows, cols, figsize=(1.25 * cols, 1.32 * rows), squeeze=False)
    for s in range(len(images)):
        for a, angle in enumerate(angles):
            _show(axes[2 * s, a], images[s, a])
            _show(axes[2 * s + 1, a], images[s, a], cams[s, a])
            predicted, label = grid["predictions"][s, a], grid["labels"][s]
            axes[2 * s + 1, a].set_xlabel(f"{'✓' if predicted == label else '✗'} {class_names[predicted]}", fontsize=6)
            if s == 0:
                axes[0, a].set_title(f"{angle:g}°", fontsize=8)
        axes[2 * s, 0].set_ylabel(class_names[grid["labels"][s]], fontsize=7)
        axes[2 * s + 1, 0].set_ylabel(method, fontsize=7)
    fig.tight_layout(pad=0.3)
    save_figure(fig, path)


def plot_cam_models(runs: dict[str, dict[str, np.ndarray]], sample: int, stem: Path, title: str, formats: Sequence[str],
                    dpi: int) -> list[Path]:
    """One test image, many models: rows are models, columns are angles."""
    first = next(iter(runs.values()))
    angles = first["angles"]
    fig, axes = plt.subplots(len(runs) + 1, len(angles), figsize=(1.25 * len(angles) + 1.0, 1.28 * (len(runs) + 1)),
                             squeeze=False)
    for a, angle in enumerate(angles):
        _show(axes[0, a], first["images"][sample, a])
        axes[0, a].set_title(f"{angle:g}°", fontsize=8)
    axes[0, 0].set_ylabel("Input", fontsize=7)
    for r, (label, run) in enumerate(runs.items(), start=1):
        for a in range(len(angles)):
            _show(axes[r, a], run["images"][sample, a], run["gradcam"][sample, a])
        axes[r, 0].set_ylabel(label.replace(" + ", "\n+ ").replace(" (", "\n("), fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.suptitle(title, fontsize=9, y=1.0, va="bottom")  # above the angle headers
    return save_figure(fig, stem, formats, dpi)


def pretty(value: Any) -> str:
    """Display name for a config value."""
    return LABELS.get(str(value), str(value)) or str(value)
