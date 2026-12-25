"""Visual identity shared by all figures.

Colors follow the entity: ResNet is blue in every figure, however many models are shown. The order of the
palette was chosen to stay distinguishable under color-vision deficiency, and line style and marker repeat
the information so that no figure depends on color alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # no display needed on servers
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

_MODEL_COLORS = {"resnet_small": 0, "escnn_c4": 2, "vit_small_scratch": 4, "escnn_c8": 5, "escnn_so2": 6,
                 "vit_small_pretrained": 7}
_BASELINE_COLORS = {"train_aug_90": 1, "train_aug_continuous": 1, "tta": 3}  # ResNet variants get their own hue
_TTA_SHADES = {4: "#f7c95c", 8: "#f2a600", 16: "#b87d00", 36: "#7a5200"}  # more views = darker
_TTA_MARKERS = {4: "v", 8: "^", 16: "<", 36: ">"}
_LINES = {"none": "-", "train_aug_90": (0, (4, 2)), "train_aug_continuous": (0, (7, 2)), "tta": (0, (1.5, 1.5))}
_MARKERS = {"none": "o", "train_aug_90": "s", "train_aug_continuous": "D", "tta": "^"}

LABELS = {
    "resnet_small": "ResNet", "escnn_c4": "C4-CNN", "escnn_c8": "C8-CNN", "escnn_so2": "SO(2)-CNN",
    "vit_small_scratch": "ViT (scratch)", "vit_small_pretrained": "ViT (pretrained)",
    "none": "", "train_aug_90": "+ aug 90°", "train_aug_continuous": "+ aug 0–360°", "tta": "+ TTA",
    "cross_entropy": "Cross-entropy", "label_smoothing": "Label smoothing", "focal": "Focal",
    "batchnorm": "BatchNorm", "groupnorm": "GroupNorm", "layernorm": "LayerNorm", "instancenorm": "InstanceNorm",
    "eurosat": "EuroSAT", "resisc45": "RESISC45", "synthetic": "Synthetic (smoke test)"}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.8, "lines.solid_capstyle": "round", "legend.frameon": False, "pdf.fonttype": 42})


def series_label(keys: dict[str, Any]) -> str:
    """Human-readable name of a series, e.g. ``ResNet + TTA (N=8)``."""
    parts = []
    for column, value in keys.items():
        if column == "tta_angles":
            if float(value) > 1:
                parts.append(f"(N={int(value)})")
        elif column == "rotation_strategy":
            parts += [LABELS.get(p, p) for p in str(value).split("+")]
        elif column == "lr":
            parts.append(f"lr={float(value):g}")
        else:
            parts.append(LABELS.get(str(value), str(value)))
    return " ".join(p for p in parts if p) or "all runs"


def series_style(keys: dict[str, Any], position: int) -> dict[str, Any]:
    """Color, line style and marker of a series; ``position`` is used when no model is involved."""
    strategy = str(keys.get("rotation_strategy", "none")).split("+")[-1]
    if "model" in keys:
        slot = _MODEL_COLORS.get(keys["model"], position % len(PALETTE))
        if keys["model"] == "resnet_small":
            slot = _BASELINE_COLORS.get(strategy, slot)
        style = {"color": PALETTE[slot], "linestyle": _LINES.get(strategy, "-"), "marker": _MARKERS.get(strategy, "o")}
        if strategy == "tta" and "tta_angles" in keys:
            views = int(keys["tta_angles"])
            style["marker"] = _TTA_MARKERS.get(views, "^")
            if keys["model"] == "resnet_small":
                style["color"] = _TTA_SHADES.get(views, style["color"])
        return style
    markers = ["o", "s", "D", "^", "v", "P", "X", "*"]
    return {"color": PALETTE[position % len(PALETTE)], "linestyle": "-", "marker": markers[position % len(markers)]}


def legend_below(fig: Any, axis: Any, columns: int = 3) -> None:
    """Put the legend under the figure, where it can never cover data."""
    handles, labels = axis.get_legend_handles_labels()
    if len(labels) > 1:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=min(columns, len(labels)))


def save_figure(fig: Any, path: Path, formats: Sequence[str] = ("png",), dpi: int = 300) -> list[Path]:
    """Write a figure in every requested format and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stem = path.with_suffix("") if path.suffix in (".png", ".pdf") else path
    written = []
    for extension in formats:
        target = stem.with_name(f"{stem.name}.{extension}")
        fig.savefig(target, dpi=dpi, bbox_inches="tight")
        written.append(target)
    plt.close(fig)
    return written
