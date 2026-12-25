"""CSV, Markdown and LaTeX tables with ``mean ± std`` cells."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# metric -> (header, scale, decimals, suffix, better) with better in {"max", "min", None}
METRICS = {
    "test_acc": ("Accuracy (%)", 100, 2, "", "max"), "test_f1": ("Macro-F1 (%)", 100, 2, "", "max"),
    "test_top5": ("Top-5 (%)", 100, 2, "", "max"), "best_val_acc": ("Val. accuracy (%)", 100, 2, "", "max"),
    "mean_rot_acc": ("Mean rot. acc. (%)", 100, 2, "", "max"), "min_rot_acc": ("Worst rot. acc. (%)", 100, 2, "", "max"),
    "consistency": ("Consistency (%)", 100, 2, "", "max"), "best_epoch": ("Best epoch", 1, 1, "", None),
    "epochs_to_95": ("Epochs to 95% of best", 1, 1, "", "min"),
    "params": ("Params (M)", 1e-6, 2, "", None), "flops": ("FLOPs (G)", 1e-9, 3, "", None),
    "macs": ("MACs (G)", 1e-9, 3, "", None), "latency_ms": ("Latency (ms/img)", 1, 3, "", "min"),
    "epoch_time_s": ("Epoch time (s)", 1, 1, "", "min"), "peak_memory_mb": ("Peak VRAM (MiB)", 1, 0, "", "min"),
    "equiv_error": ("Internal equiv. error", 1, 3, "", "min"), "output_inv_error": ("Output inv. error", 1, 3, "", "min"),
    "cam_consistency": ("CAM consistency (r)", 1, 3, "", "max")}


def header(metric: str) -> str:
    return METRICS[metric][0] if metric in METRICS else metric


def _cell(mean: float, std: float, metric: str, plus_minus: str, default_decimals: int = 3) -> str:
    if mean is None or not np.isfinite(mean):
        return "–"
    _, scale, decimals, suffix, _ = METRICS.get(metric, (metric, 1, default_decimals, "", None))
    text = f"{scale * mean:.{decimals}f}"
    if std is not None and np.isfinite(std) and metric not in ("params", "flops", "macs"):
        text += f"{plus_minus}{scale * std:.{decimals}f}"
    return text + suffix


def _escape(text: str) -> str:
    replacements = {"\\": r"\textbackslash{}", "%": r"\%", "_": r"\_", "&": r"\&", "#": r"\#", "°": r"$^\circ$", "–": "--",
                    "±": r"$\pm$"}
    return "".join(replacements.get(ch, ch) for ch in str(text))


def write_table(rows: pd.DataFrame, keys: list[str], metrics: list[str], stem: Path, caption: str,
                decimals: int = 3) -> list[Path]:
    """Write ``rows`` (columns: keys, ``<metric>_mean``, ``<metric>_std``) as .csv, .md and .tex.

    CSV holds raw numbers; the other two hold formatted cells. LaTeX needs the packages ``booktabs`` and
    ``graphicx`` (wide tables are scaled to the text width). The best value of each column is bold.
    ``decimals`` applies to metrics without an entry in ``METRICS``.
    """
    stem.parent.mkdir(parents=True, exist_ok=True)
    metrics = [m for m in metrics if f"{m}_mean" in rows and rows[f"{m}_mean"].notna().any()]
    outputs = [stem.with_name(f"{stem.name}.{ext}") for ext in ("csv", "md", "tex")]
    rows.to_csv(outputs[0], index=False)

    best: dict[str, set[int]] = {}
    for metric in metrics:
        goal, values = METRICS.get(metric, (None,) * 5)[4], rows[f"{metric}_mean"]
        target = {"max": values.max(), "min": values.min()}.get(goal)
        best[metric] = set() if target is None or len(rows) < 2 else set(rows.index[np.isclose(values, target)])

    show_n = "n_seeds" in rows
    wide = len(keys) + len(metrics) + show_n > 6
    headers = [k.replace("_", " ").capitalize() for k in keys] + [header(m) for m in metrics] + (["Seeds"] if show_n else [])
    markdown = ["| " + " | ".join(headers) + " |", "|" + "|".join([" --- "] * len(headers)) + "|"]
    latex = [r"\begin{table}[t]", r"  \centering", f"  \\caption{{{_escape(caption)}}}", f"  \\label{{tab:{stem.name}}}",
             *([r"  \resizebox{\linewidth}{!}{%"] if wide else []),
             f"  \\begin{{tabular}}{{{'l' * len(keys) + 'r' * (len(headers) - len(keys))}}}", r"    \toprule",
             "    " + " & ".join(_escape(h) for h in headers) + r" \\", r"    \midrule"]
    for index, row in rows.iterrows():
        md, tex = [str(row[k]) for k in keys], [_escape(row[k]) for k in keys]
        for metric in metrics:
            mean, std = row[f"{metric}_mean"], row.get(f"{metric}_std", np.nan)
            plain = _cell(mean, std, metric, " ± ", decimals)
            math_text = _escape(plain)
            strong = index in best[metric]
            md.append(f"**{plain}**" if strong else plain)
            tex.append(f"\\textbf{{{math_text}}}" if strong else math_text)
        if show_n:
            md.append(str(int(row["n_seeds"])))
            tex.append(str(int(row["n_seeds"])))
        markdown.append("| " + " | ".join(md) + " |")
        latex.append("    " + " & ".join(tex) + r" \\")
    latex += [r"    \bottomrule", r"  \end{tabular}" + ("}" if wide else ""), r"\end{table}"]
    outputs[1].write_text("\n".join(markdown) + "\n", encoding="utf-8")
    outputs[2].write_text("\n".join(latex) + "\n", encoding="utf-8")
    return outputs
