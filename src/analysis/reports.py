"""Cross-run comparisons, driven by the YAML files in ``configs/compare``.

A report filters the registry, groups rows into series, averages over seeds, and writes figures and tables.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.analysis import plots
from src.analysis.registry import CONFIG_COLUMNS
from src.analysis.style import series_label, series_style
from src.analysis.tables import header, write_table
from src.utils.io import load_json
from src.utils.logging import get_logger
from src.utils.paths import resolve_path


def apply_filters(rows: pd.DataFrame, filters: dict[str, Any]) -> pd.DataFrame:
    """Select rows. A filter value is a scalar, a list of options, or ``{min: x, max: y}``."""
    for column, wanted in filters.items():
        if column not in rows:
            raise KeyError(f"Unknown filter column {column!r}. Available: {list(rows.columns)}")
        values = rows[column]
        if isinstance(wanted, dict):
            keep = values.between(wanted.get("min", -np.inf), wanted.get("max", np.inf))
        else:
            options = wanted if isinstance(wanted, (list, tuple)) else [wanted]
            keep = pd.Series(False, index=rows.index)
            for option in options:
                numeric = isinstance(option, (int, float)) and not isinstance(option, bool)
                keep |= np.isclose(values.astype(float), option) if numeric else values == option
        rows = rows[keep]
    return rows


def select_rows(rows: pd.DataFrame, *specs: dict[str, Any]) -> pd.DataFrame:
    """Apply ``filters`` (all must hold) and ``any_of`` (a list of filters; one must hold) of each spec."""
    for spec in specs:
        rows = apply_filters(rows, spec.get("filters") or {})
        if spec.get("any_of"):
            keep: set[Any] = set().union(*(apply_filters(rows, option).index for option in spec["any_of"]))
            rows = rows[rows.index.isin(keep)]
    return rows


def _groups(rows: pd.DataFrame, columns: list[str]) -> list[tuple[dict[str, Any], pd.DataFrame]]:
    """Group rows, returning the key of each group as a dict."""
    if not columns:
        return [({}, rows)]
    return [(dict(zip(columns, key)), group) for key, group in rows.groupby(columns, sort=True)]


class Report:
    """One entry of the ``reports`` list, applied to one ``split_by`` group."""

    def __init__(self, spec: dict[str, Any], rows: pd.DataFrame, split: dict[str, Any], out_dir: Path,
                 formats: list[str], dpi: int) -> None:
        self.spec, self.rows, self.out_dir = spec, rows, out_dir
        self.formats, self.dpi = formats, dpi
        suffix = "_".join(f"{v:g}" if isinstance(v, float) else str(v) for v in split.values())
        self.name = re.sub(r"[^\w.-]", "-", f"{spec['name']}_{suffix}" if suffix else spec["name"])
        self.title = ", ".join(f"lr={v:g}" if k == "lr" else f"{100 * v:g}% of training data" if k == "train_fraction"
                               else plots.pretty(v) for k, v in split.items())
        self.series_by: list[str] = spec["series_by"]
        self.series: dict[str, pd.DataFrame] = {}
        self.styles: dict[str, dict[str, Any]] = {}
        for i, (key, group) in enumerate(_groups(rows, self.series_by)):
            label = series_label(key)
            self.series[label], self.styles[label] = group, series_style(key, i)

    def path(self, suffix: str = "") -> Path:
        return self.out_dir / (self.name + suffix)

    def warn_if_mixed(self, allowed: tuple[str, ...] = ()) -> None:
        """Averaging must be over seeds only. Point out any other setting that varies within a series."""
        for label, group in self.series.items():
            mixed = {c: sorted(map(str, group[c].unique())) for c in CONFIG_COLUMNS
                     if c not in allowed and group[c].nunique(dropna=False) > 1}
            if mixed:
                get_logger().warning("%s: series '%s' averages over runs that differ in %s. Add a filter or a series_by "
                                     "column.", self.name, label, mixed)

    def aggregate(self, metrics: list[str], groups: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
        """Mean and sample standard deviation over seeds for every series."""
        rows = []
        for label, group in (groups or self.series).items():
            row: dict[str, Any] = {"model": label}
            for metric in metrics:
                values = pd.to_numeric(group[metric], errors="coerce")
                row[f"{metric}_mean"], row[f"{metric}_std"] = values.mean(), values.std(ddof=1)
            row["n_seeds"] = group.seed.nunique()
            rows.append(row)
        return pd.DataFrame(rows)

    def eval_files(self, filename: str) -> dict[str, list[Path]]:
        """Existing per-run evaluation files of each series."""
        found = {}
        for label, group in self.series.items():
            paths = [resolve_path(r.run_dir) / "eval" / r.eval_variant / filename for r in group.itertuples()]
            paths = [p for p in paths if p.exists()]
            if paths:
                found[label] = paths
        return found


# ---- report kinds -------------------------------------------------------------------------

def table_report(r: Report) -> list[Path]:
    """Summary table, one row per series."""
    r.warn_if_mixed()
    metrics = r.spec["metrics"]
    return write_table(r.aggregate(metrics), ["model"], metrics, r.path(), f"{r.title}. Mean ± std over seeds.")


def data_efficiency_report(r: Report) -> list[Path]:
    """Experiment 1: one figure and one table per metric."""
    r.warn_if_mixed(allowed=("train_fraction",))
    written = []
    for metric in r.spec["metrics"]:
        curves, cells = {}, []
        for label, group in r.series.items():
            values = group.dropna(subset=[metric])
            if values.empty:
                continue
            curve = values.groupby("train_fraction")[metric].agg(["mean", "std"]).reset_index()
            curves[label] = curve
            cells.append({"model": label, **{f"{f:g}": (m, s) for f, m, s in curve.itertuples(index=False)}})
        if not curves:
            continue
        name = header(metric)
        written += plots.plot_data_efficiency(curves, name.replace(" (%)", ""), r.path(f"_{metric}"), r.styles, r.title,
                                              r.formats, r.dpi, percent=name.endswith("(%)"))
        fractions = sorted({float(k) for c in cells for k in c if k != "model"})
        scale = 100 if name.endswith("(%)") else 1
        table = pd.DataFrame([{"model": c["model"], **{
            f"{100 * f:g}% data_{part}": (c[f"{f:g}"][i] * scale if f"{f:g}" in c else np.nan)
            for f in fractions for i, part in enumerate(("mean", "std"))}} for c in cells])
        written += write_table(table, ["model"], [f"{100 * f:g}% data" for f in fractions], r.path(f"_{metric}"),
                               f"{r.title}: {name} by share of training data. Mean ± std over seeds.",
                               decimals=2 if scale == 100 else 1)
    return written


def _mean_curves(files: dict[str, list[Path]], x: str, y: str) -> dict[str, pd.DataFrame]:
    curves = {}
    for label, paths in files.items():
        stacked = pd.concat([pd.read_csv(p) for p in paths])
        curves[label] = stacked.groupby(x)[y].agg(["mean", "std"]).reset_index()
    return curves


def robustness_report(r: Report) -> list[Path]:
    """Experiment 2: accuracy against rotation (line and polar) and a summary table."""
    files = r.eval_files("robustness.csv")
    if not files:
        return []
    r.warn_if_mixed()
    curves = {label: c.rename(columns={"mean": "accuracy", "std": "accuracy_std"})
              for label, c in _mean_curves(files, "angle", "accuracy").items()}
    written = plots.plot_robustness(curves, r.path(), r.styles, r.title, r.formats, r.dpi)
    fields = {"acc_at_0": "Acc. at 0°", "mean_acc": "Mean acc.", "mean_acc_in_grid": "Mean, multiples of 90°",
              "mean_acc_off_grid": "Mean, other angles", "min_acc": "Worst angle", "max_drop": "Max drop",
              "consistency": "Consistency", "pairwise_consistency": "Pairwise consistency", "flip_rate": "Flip rate"}
    rows = []
    for label, paths in files.items():
        values = pd.DataFrame([load_json(p.with_suffix(".json")) for p in paths])[list(fields)].astype(float) * 100
        rows.append({"model": label, **{f"{name}_mean": values[f].mean() for f, name in fields.items()},
                     **{f"{name}_std": values[f].std(ddof=1) for f, name in fields.items()}, "n_seeds": len(paths)})
    return written + write_table(pd.DataFrame(rows), ["model"], list(fields.values()), r.path("_summary"),
                                 f"{r.title}: rotation robustness in %. Mean ± std over seeds.", decimals=1)


def equivariance_report(r: Report) -> list[Path]:
    """Experiment 3: error by depth for all models, one heatmap per model, and a table."""
    files = r.eval_files("equivariance.csv")
    if not files:
        return []
    r.warn_if_mixed()
    written, profiles, rows = [], {}, []
    for label, paths in files.items():
        runs = [pd.read_csv(p) for p in paths]
        slug = re.sub(r"\W+", "-", label).strip("-")
        written += plots.plot_equivariance_heatmap(pd.concat(runs), r.path(f"_heatmap_{slug}"), f"{label}, {r.title}",
                                                   r.formats, r.dpi)
        per_run = pd.DataFrame([run[run.angle % 360 != 0].groupby("stage").error_mean.mean() for run in runs])
        profiles[label] = pd.DataFrame({"stage": per_run.columns, "mean": per_run.mean().values,
                                        "std": per_run.std(ddof=1).values})
        rows.append({"model": label, **{f"{s}_{k}": getattr(per_run[s], k)() for s in per_run for k in ("mean", "std")},
                     "n_seeds": len(paths)})
    written += plots.plot_equivariance_profiles(profiles, r.path("_by_depth"), r.styles, r.title, r.formats, r.dpi)
    stages = ["stem", "stage1", "stage2", "stage3", "pooled", "logits"]
    return written + write_table(pd.DataFrame(rows), ["model"], stages, r.path("_by_depth"),
                                 f"{r.title}: relative equivariance error by layer, averaged over angles.")


def pareto_report(r: Report) -> list[Path]:
    """Experiment 4: accuracy against FLOPs, and against latency separately for every device."""
    r.warn_if_mixed()
    metric = r.spec.get("metric", "test_acc")
    label_of = r.aggregate([metric, "flops", "params"])
    points = pd.DataFrame({"label": label_of.model, metric: label_of[f"{metric}_mean"],
                           f"{metric}_std": label_of[f"{metric}_std"], "flops": label_of.flops_mean * 1e-9,
                           "params": label_of.params_mean}).dropna(subset=[metric, "flops"])
    written = []
    if len(points):
        written += plots.plot_pareto(points, "flops", "GFLOPs per image", metric, header(metric).replace(" (%)", ""),
                                     r.path("_flops"), r.styles, r.title, r.formats, r.dpi)
    # Latency comes from the cost files, grouped by the exact hardware: CPU and GPU never share an axis.
    rows = []
    for device in ("cpu", "cuda"):
        for label, paths in r.eval_files(f"cost_{device}.json").items():
            for path in paths:
                cost = load_json(path)
                timing = cost.get("tta_measured") or cost["latency"][-1]
                rows.append({"label": label, "device_name": cost["device_name"], "device": device,
                             "latency_ms": timing["ms_per_image"], "peak_memory_mb": timing["peak_memory_mb"],
                             "params": cost["params_trainable"], "epoch_time_s": cost["training"]["epoch_time_s"],
                             "macs": cost["macs"] * (timing.get("num_angles") or 1)})
    if not rows:
        return written
    for i, ((device, device_name), group) in enumerate(pd.DataFrame(rows).groupby(["device", "device_name"])):
        numeric = ["latency_ms", "peak_memory_mb", "params", "macs", "epoch_time_s"]
        means = group.groupby("label")[numeric].agg(["mean", "std"])
        means.columns = [f"{a}_{b}" for a, b in means.columns]
        suffix = f"_latency_{device}" + (f"_{i}" if i else "")
        merged = points.merge(means.reset_index(), on="label").rename(columns={"latency_ms_mean": "latency_ms"})
        if len(merged):
            written += plots.plot_pareto(merged, "latency_ms", "Latency in ms per image", metric,
                                         header(metric).replace(" (%)", ""), r.path(suffix), r.styles,
                                         f"{r.title}, {device_name}", r.formats, r.dpi)
        table = means.reset_index().rename(columns={"label": "model"})
        written += write_table(table, ["model"], ["params", "macs", "latency_ms", "epoch_time_s", "peak_memory_mb"],
                               r.path(suffix), f"{r.title}: computational cost measured on {device_name}.")
    return written


def gradcam_report(r: Report) -> list[Path]:
    """Experiment 5: the same test images explained by every model, and a consistency table."""
    files = r.eval_files("gradcam.npz")
    if not files:
        return []
    runs = {label: dict(np.load(paths[0], allow_pickle=False)) for label, paths in files.items()}
    reference = next(iter(runs.values()))
    # Images are comparable only if every run explained the same angles.
    runs = {k: v for k, v in runs.items() if np.array_equal(v["angles"], reference["angles"])}
    written = []
    for sample in range(min(len(v["images"]) for v in runs.values())):
        name = reference["class_names"][reference["labels"][sample]]
        written += plots.plot_cam_models(runs, sample, r.path(f"_sample{sample}"), f"{r.title}: {name}", r.formats, r.dpi)
    return written + write_table(r.aggregate(["cam_consistency"]), ["model"], ["cam_consistency"], r.path("_consistency"),
                                 f"{r.title}: correlation of Grad-CAM maps after undoing the rotation.")


def convergence_report(r: Report) -> list[Path]:
    """Experiment 6: learning curves with seed bands, and a table of final results."""
    r.warn_if_mixed()
    curves, groups = {}, {}
    for label, group in r.series.items():
        histories = [pd.read_csv(resolve_path(d) / "history.csv") for d in group.run_dir]
        shortest = min(len(h) for h in histories)  # average only over epochs that every seed reached
        stacked = pd.concat([h.iloc[:shortest] for h in histories]).groupby("epoch")
        metrics = ["train_loss", "val_loss", "val_acc", "grad_norm"]
        curve = stacked[metrics].agg(["mean", "std"])
        curve.columns = [f"{a}_{b}" for a, b in curve.columns]
        curves[label] = curve.reset_index()
        # Convergence speed: first epoch that reaches 95% of the run's own best validation accuracy.
        speed = [int(h.epoch[h.val_acc >= 0.95 * h.val_acc.max()].iloc[0]) for h in histories]
        groups[label] = group.assign(epochs_to_95=speed)
    written = plots.plot_convergence(curves, r.path(), r.styles, r.title, r.formats, r.dpi)
    metrics = ["best_val_acc", "test_acc", "test_f1", "best_epoch", "epochs_to_95"]
    return written + write_table(r.aggregate(metrics, groups), ["model"], metrics, r.path(),
                                 f"{r.title}. Mean ± std over seeds.")


REPORTS: dict[str, Callable[[Report], list[Path]]] = {
    "table": table_report, "data_efficiency": data_efficiency_report, "robustness": robustness_report,
    "equivariance": equivariance_report, "pareto": pareto_report, "gradcam": gradcam_report,
    "convergence": convergence_report}


def run_reports(spec: dict[str, Any], registry: pd.DataFrame) -> list[Path]:
    """Run every report of a comparison spec and return the files written."""
    log, out_dir = get_logger(), resolve_path(spec["output_dir"])
    written: list[Path] = []
    for report in spec["reports"]:
        if report["kind"] not in REPORTS:
            raise ValueError(f"Unknown report kind {report['kind']!r}. Choose from {sorted(REPORTS)}.")
        rows = select_rows(registry, spec, report)
        produced: list[Path] = []
        for split, group in _groups(rows, report.get("split_by", [])) if len(rows) else []:
            produced += REPORTS[report["kind"]](Report(report, group, split, out_dir, spec["formats"], spec["dpi"]))
        log.info("%-28s %s", report["name"], f"{len(produced)} files" if produced else "skipped: no matching results yet")
        written += produced
    return written
