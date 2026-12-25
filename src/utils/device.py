"""Device selection and the CPU/GPU differences the rest of the code should not care about."""

from __future__ import annotations

import platform
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, ContextManager

import torch

from src.utils.logging import get_logger


@dataclass(frozen=True)
class Compute:
    """Resolved hardware settings for a run."""

    device: torch.device
    device_name: str
    amp: bool
    pin_memory: bool

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    def autocast(self) -> ContextManager[Any]:
        """Mixed-precision context on CUDA when enabled; a no-op otherwise."""
        return torch.autocast("cuda", dtype=torch.float16) if self.amp else nullcontext()

    def synchronize(self) -> None:
        """Wait for queued GPU work, so timings are real. No-op on CPU."""
        if self.is_cuda:
            torch.cuda.synchronize(self.device)

    def reset_peak_memory(self) -> None:
        if self.is_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

    def peak_memory_mb(self) -> float | None:
        """Peak allocated GPU memory in MiB, or ``None`` on CPU (reported as N/A)."""
        return torch.cuda.max_memory_allocated(self.device) / 2**20 if self.is_cuda else None


def resolve_compute(cfg: Any, amp_safe: bool = True) -> Compute:
    """Turn ``device``/``amp``/``pin_memory`` settings into a consistent :class:`Compute`.

    ``auto`` picks CUDA when available. On CPU, AMP and pinned memory are switched off.
    ``amp_safe`` comes from the model config: models marked unsafe train in fp32.
    """
    log = get_logger()
    requested = cfg.device
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "device=cuda was requested but PyTorch cannot see a CUDA GPU. Install a CUDA build of "
            "PyTorch (README, 'Environment setup') or use device=auto / device=cpu."
        )
    use_cuda = requested == "cuda" or (requested == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        name = torch.cuda.get_device_name(device)
        if cfg.amp and not amp_safe:
            log.info("AMP disabled: this model needs fp32 (model.amp_safe=false).")
    else:
        name = platform.processor() or platform.machine() or "cpu"
    return Compute(device, name, bool(cfg.amp and amp_safe and use_cuda), bool(cfg.pin_memory and use_cuda))
