"""PyTorch hook-based instrumentation for training loop phases."""
from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone

import torch.nn as nn

from flytetorch.common.logging import get_logger

logger = get_logger(__name__)

VALID_PHASES = {"data_loading", "forward", "backward", "grad_sync", "checkpoint_io"}


@dataclass
class TimingSample:
    """A single timing measurement from the training loop."""

    phase: str  # "data_loading", "forward", "backward", "grad_sync", "checkpoint_io"
    duration_ms: float
    step: int
    timestamp: str


class TrainingProfiler:
    """Instruments PyTorch training loops to collect timing data."""

    def __init__(self) -> None:
        """Initialize the profiler with empty timing data."""
        self._samples: list[TimingSample] = []
        self._hook_handles: list = []

    def attach(self, model: nn.Module) -> None:
        """Attach forward/backward hooks to the model.

        Args:
            model: The PyTorch model to instrument.
        """
        self.detach()

        fwd_handle = model.register_forward_hook(self._forward_hook)
        self._hook_handles.append(fwd_handle)

        bwd_handle = model.register_full_backward_hook(self._backward_hook)
        self._hook_handles.append(bwd_handle)

        logger.info("Attached profiling hooks to model")

    def detach(self) -> None:
        """Remove all attached hooks from the model."""
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()

    def record_phase(self, phase: str, duration_ms: float, step: int) -> None:
        """Record a timing measurement for a training phase.

        Args:
            phase: One of "data_loading", "forward", "backward", "grad_sync", "checkpoint_io".
            duration_ms: Duration in milliseconds.
            step: Training step number.
        """
        sample = TimingSample(
            phase=phase,
            duration_ms=duration_ms,
            step=step,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self._samples.append(sample)

    def get_samples(self) -> list[TimingSample]:
        """Return all collected timing samples."""
        return list(self._samples)

    def get_phase_summary(self) -> dict[str, dict[str, float]]:
        """Return summary statistics per phase (mean, min, max, total).

        Returns:
            Dict mapping phase name to {"mean": ..., "min": ..., "max": ..., "total": ...}.
        """
        phase_durations: dict[str, list[float]] = defaultdict(list)
        for sample in self._samples:
            phase_durations[sample.phase].append(sample.duration_ms)

        summary: dict[str, dict[str, float]] = {}
        for phase, durations in phase_durations.items():
            total = sum(durations)
            count = len(durations)
            summary[phase] = {
                "mean": total / count,
                "min": min(durations),
                "max": max(durations),
                "total": total,
            }
        return summary

    def _forward_hook(self, module: nn.Module, input: tuple, output: object) -> None:
        """Hook called after each forward pass."""
        pass

    def _backward_hook(self, module: nn.Module, grad_input: tuple, grad_output: tuple) -> None:
        """Hook called after each backward pass."""
        pass
