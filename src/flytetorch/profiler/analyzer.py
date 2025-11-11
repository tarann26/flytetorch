"""Post-hoc bottleneck analysis for training profiling data."""
from __future__ import annotations

import json as _json
from dataclasses import asdict, dataclass

from flytetorch.common.logging import get_logger
from flytetorch.profiler.hooks import TrainingProfiler

logger = get_logger(__name__)

# Phases grouped by bottleneck category
IO_PHASES = {"data_loading", "checkpoint_io"}
COMPUTE_PHASES = {"forward", "backward"}
COMM_PHASES = {"grad_sync"}

# Classification thresholds (fraction of total time)
IO_THRESHOLD = 0.50
COMPUTE_THRESHOLD = 0.50
COMM_THRESHOLD = 0.40


@dataclass
class BottleneckAnalysis:
    """Result of bottleneck analysis."""

    classification: str  # "compute_bound", "io_bound", "communication_bound", "balanced"
    phase_percentages: dict[str, float]  # phase -> % of total time
    recommendations: list[str]
    total_time_ms: float


class ProfileAnalyzer:
    """Analyzes profiling data to identify training bottlenecks."""

    def __init__(self, profiler: TrainingProfiler) -> None:
        """Initialize with a profiler containing collected data."""
        self._profiler = profiler

    def analyze(self) -> BottleneckAnalysis:
        """Perform bottleneck analysis on collected profiling data.

        Returns:
            BottleneckAnalysis with classification and recommendations.
        """
        summary = self._profiler.get_phase_summary()

        # Compute total time across all phases
        total_time = sum(stats["total"] for stats in summary.values())
        if total_time == 0:
            return BottleneckAnalysis(
                classification="balanced",
                phase_percentages={},
                recommendations=["No profiling data collected."],
                total_time_ms=0.0,
            )

        # Calculate percentage of total time per phase
        phase_percentages: dict[str, float] = {}
        for phase, stats in summary.items():
            phase_percentages[phase] = stats["total"] / total_time

        # Sum percentages by category
        io_pct = sum(phase_percentages.get(p, 0.0) for p in IO_PHASES)
        compute_pct = sum(phase_percentages.get(p, 0.0) for p in COMPUTE_PHASES)
        comm_pct = sum(phase_percentages.get(p, 0.0) for p in COMM_PHASES)

        # Classify bottleneck
        classification = self._classify(io_pct, compute_pct, comm_pct)

        # Generate recommendations
        recommendations = self._recommend(classification, phase_percentages)

        return BottleneckAnalysis(
            classification=classification,
            phase_percentages=phase_percentages,
            recommendations=recommendations,
            total_time_ms=total_time,
        )

    def to_json(self, analysis: BottleneckAnalysis) -> str:
        """Serialize analysis results to JSON string."""
        return _json.dumps(asdict(analysis), indent=2)

    @staticmethod
    def _classify(io_pct: float, compute_pct: float, comm_pct: float) -> str:
        """Determine the bottleneck classification based on phase percentages."""
        if io_pct >= IO_THRESHOLD:
            return "io_bound"
        if compute_pct >= COMPUTE_THRESHOLD:
            return "compute_bound"
        if comm_pct >= COMM_THRESHOLD:
            return "communication_bound"
        return "balanced"

    @staticmethod
    def _recommend(classification: str, phase_percentages: dict[str, float]) -> list[str]:
        """Generate actionable recommendations based on bottleneck classification."""
        recommendations: list[str] = []

        if classification == "io_bound":
            recommendations.append(
                "Consider using more data loader workers or prefetching to reduce I/O wait."
            )
            if phase_percentages.get("checkpoint_io", 0) > 0.1:
                recommendations.append(
                    "Checkpoint I/O is significant; consider async checkpointing."
                )
        elif classification == "compute_bound":
            recommendations.append(
                "Training is compute-bound; consider mixed-precision training or a larger GPU."
            )
            if phase_percentages.get("backward", 0) > phase_percentages.get("forward", 0):
                recommendations.append(
                    "Backward pass dominates; gradient checkpointing may help memory but not speed."
                )
        elif classification == "communication_bound":
            recommendations.append(
                "Gradient sync is the bottleneck; consider gradient compression or reducing sync frequency."
            )
        else:
            recommendations.append(
                "Training is well-balanced across phases. No major bottleneck detected."
            )

        return recommendations
