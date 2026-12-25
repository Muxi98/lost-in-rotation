"""Experiment 4: parameters, MACs/FLOPs, latency, throughput and memory.

MACs are counted by PyTorch's dispatcher-level ``FlopCounterMode``. Module-based profilers such as
fvcore, ptflops or thop look up layer *types* and silently report 0 for escnn layers; counting the
convolutions and matrix products that are actually executed has no such blind spot. Element-wise work
(norms, activations, pooling) is not counted, for any model. FLOPs = 2 x MACs.
"""

from __future__ import annotations

import statistics
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator

import torch
from torch import Tensor, nn
from torch.utils.flop_counter import FlopCounterMode

from src.eval.context import EvalContext
from src.models.factory import count_parameters
from src.utils.device import Compute
from src.utils.io import save_json


@contextmanager
def _explicit_attention(model: nn.Module) -> Iterator[None]:
    """Run attention as plain matrix products: fused CPU kernels are invisible to the counter."""
    layers = [m for m in model.modules() if hasattr(m, "fused_attn")]
    saved = [m.fused_attn for m in layers]
    for layer in layers:
        layer.fused_attn = False
    try:
        yield
    finally:
        for layer, flag in zip(layers, saved):
            layer.fused_attn = flag


@torch.no_grad()
def count_macs(model: nn.Module, x: Tensor) -> int:
    """Multiply-accumulate operations of one inference pass on ``x`` (use batch size 1)."""
    model.eval()
    with _explicit_attention(model), FlopCounterMode(display=False) as counter:
        model(x)
    operations = counter.get_total_flops()
    if operations <= 0:
        raise RuntimeError("The operation counter returned 0; refusing to report a bogus cost.")
    return operations // 2  # FlopCounterMode counts a multiplication and an addition separately


@torch.no_grad()
def measure_latency(fn: Callable[[Tensor], Any], x: Tensor, compute: Compute, warmup: int, iterations: int,
                    max_seconds: float) -> dict[str, float | None]:
    """Time ``fn(x)`` after warm-up. The median is the headline number: it ignores OS hiccups."""
    for _ in range(warmup):
        fn(x)
    compute.synchronize()
    compute.reset_peak_memory()
    times: list[float] = []
    started = time.perf_counter()
    while len(times) < iterations and (len(times) < 3 or time.perf_counter() - started < max_seconds):
        begin = time.perf_counter()
        fn(x)
        compute.synchronize()  # GPU calls return before the work is done
        times.append(time.perf_counter() - begin)
    median = statistics.median(times)
    return {"batch_size": len(x), "iterations": len(times), "batch_ms_median": 1e3 * median,
            "batch_ms_std": 1e3 * statistics.pstdev(times), "ms_per_image": 1e3 * median / len(x),
            "images_per_s": len(x) / median, "peak_memory_mb": compute.peak_memory_mb()}


def run_cost(ctx: EvalContext) -> dict[str, Any]:
    """Benchmark the model on the current device and save ``cost_<device>.json``."""
    ev, model, compute = ctx.cfg.eval, ctx.model, ctx.compute
    model.eval()
    size = ctx.data.image_size
    macs = count_macs(model, torch.rand(1, 3, size, size, device=compute.device))
    timing_args = dict(compute=compute, warmup=ev.warmup, iterations=ev.iterations, max_seconds=ev.max_seconds)

    def infer(batch: Tensor) -> Tensor:
        with compute.autocast():
            return model(batch)

    inputs = [torch.rand(b, 3, size, size, device=compute.device) for b in ev.batch_sizes]
    single = [measure_latency(infer, x, **timing_args) for x in inputs]
    report: dict[str, Any] = {
        # Timings are meaningless without the hardware they were taken on.
        "device": compute.device.type, "device_name": compute.device_name, "amp": compute.amp,
        "params_total": count_parameters(model, trainable_only=False), "params_trainable": count_parameters(model),
        "macs": macs, "flops": 2 * macs, "input_resolution": model.input_size, "latency": single,
        "peak_memory_mb": single[-1]["peak_memory_mb"] if compute.is_cuda else "N/A",
        "training": {**{k: ctx.summary.get(k) for k in ("epoch_time_s", "train_time_s", "epochs_run", "train_peak_memory_mb")},
                     "device_name": ctx.summary.get("device_name")},
        "tta": [{"num_angles": n, "macs": n * macs, "ms_per_image": n * single[-1]["ms_per_image"]}
                for n in ev.tta_multipliers]}

    views = 1
    if ctx.cfg.rotation.tta:  # measured, including the cost of rotating the images
        predictor = ctx.predictor()
        views = len(predictor.angles)
        report["tta_measured"] = {"num_angles": views, **measure_latency(predictor, inputs[-1], **timing_args)}
    if ev.measure_export and model.family == "escnn":
        try:
            exported = model.export().to(compute.device)
            report["exported"] = {"params_total": count_parameters(exported, trainable_only=False),
                                  "macs": count_macs(exported, inputs[0][:1]),
                                  "latency": [measure_latency(exported, x, **timing_args) for x in inputs]}
        except NotImplementedError as reason:
            report["exported"] = f"N/A: {reason}"
    save_json(report, ctx.out_dir / f"cost_{compute.device.type}.json")

    latency = report["tta_measured"]["ms_per_image"] if views > 1 else single[-1]["ms_per_image"]
    return {f"latency_ms_{compute.device.type}": latency, "macs": views * macs, "flops": 2 * views * macs}
