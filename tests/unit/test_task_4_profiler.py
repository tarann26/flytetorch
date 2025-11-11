"""Unit tests for the training pipeline profiler (task-4).

Tests cover TrainingProfiler (hooks), PrometheusMetrics, and ProfileAnalyzer.
"""
import json
from unittest.mock import MagicMock, patch

import pytest

from flytetorch.profiler.hooks import TimingSample, TrainingProfiler
from flytetorch.profiler.metrics import PrometheusMetrics
from flytetorch.profiler.analyzer import BottleneckAnalysis, ProfileAnalyzer


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def profiler() -> TrainingProfiler:
    return TrainingProfiler()


@pytest.fixture
def simple_model() -> MagicMock:
    """A mock PyTorch model for hook attachment tests."""
    model = MagicMock()
    handle = MagicMock()
    model.register_forward_hook.return_value = handle
    model.register_full_backward_hook.return_value = handle
    return model


@pytest.fixture
def sample() -> TimingSample:
    return TimingSample(
        phase="forward", duration_ms=12.5, step=1, timestamp="2025-01-01T00:00:00"
    )


@pytest.fixture
def populated_profiler() -> TrainingProfiler:
    """Profiler pre-loaded with known timing data."""
    p = TrainingProfiler()
    p.record_phase("forward", 10.0, step=1)
    p.record_phase("forward", 20.0, step=2)
    p.record_phase("forward", 15.0, step=3)
    return p


def _make_profiler_with_distribution(**phase_durations: float) -> TrainingProfiler:
    """Helper: create a profiler with specific total durations per phase."""
    p = TrainingProfiler()
    for phase, duration in phase_durations.items():
        p.record_phase(phase, duration, step=1)
    return p


# ---------------------------------------------------------------------------
# TrainingProfiler tests
# ---------------------------------------------------------------------------

class TestTrainingProfiler:
    def test_profiler_init_empty(self, profiler: TrainingProfiler):
        samples = profiler.get_samples()
        assert isinstance(samples, list)
        assert len(samples) == 0

    def test_record_phase_adds_sample(self, profiler: TrainingProfiler):
        profiler.record_phase("forward", 12.5, step=1)
        samples = profiler.get_samples()
        assert len(samples) == 1
        s = samples[0]
        assert isinstance(s, TimingSample)
        assert s.phase == "forward"
        assert s.duration_ms == 12.5
        assert s.step == 1
        assert s.timestamp != ""

    def test_record_multiple_phases(self, profiler: TrainingProfiler):
        profiler.record_phase("forward", 10.0, step=1)
        profiler.record_phase("backward", 15.0, step=1)
        profiler.record_phase("data_loading", 5.0, step=1)
        samples = profiler.get_samples()
        assert len(samples) == 3

    def test_get_phase_summary_computes_stats(self, populated_profiler: TrainingProfiler):
        summary = populated_profiler.get_phase_summary()
        assert "forward" in summary
        fwd = summary["forward"]
        assert fwd["mean"] == pytest.approx(15.0)
        assert fwd["min"] == pytest.approx(10.0)
        assert fwd["max"] == pytest.approx(20.0)
        assert fwd["total"] == pytest.approx(45.0)

    def test_get_phase_summary_multiple_phases(self, profiler: TrainingProfiler):
        profiler.record_phase("forward", 10.0, step=1)
        profiler.record_phase("backward", 20.0, step=1)
        summary = profiler.get_phase_summary()
        assert "forward" in summary
        assert "backward" in summary

    def test_attach_registers_hooks(self, profiler: TrainingProfiler, simple_model: MagicMock):
        profiler.attach(simple_model)
        assert hasattr(profiler, "_hook_handles")
        assert len(profiler._hook_handles) > 0

    def test_detach_removes_hooks(self, profiler: TrainingProfiler, simple_model: MagicMock):
        profiler.attach(simple_model)
        assert len(profiler._hook_handles) > 0
        profiler.detach()
        assert len(profiler._hook_handles) == 0


# ---------------------------------------------------------------------------
# PrometheusMetrics tests
# ---------------------------------------------------------------------------

class TestPrometheusMetrics:
    @patch("flytetorch.profiler.metrics.Histogram")
    @patch("flytetorch.profiler.metrics.Gauge")
    def test_prometheus_metrics_init(self, mock_gauge, mock_histogram):
        metrics = PrometheusMetrics(port=9999)
        assert metrics is not None
        assert metrics._phase_histogram is not None
        assert metrics._gpu_gauge is not None

    @patch("flytetorch.profiler.metrics.Histogram")
    @patch("flytetorch.profiler.metrics.Gauge")
    def test_record_timing_updates_histogram(self, mock_gauge, mock_histogram):
        metrics = PrometheusMetrics(port=9999)
        sample = TimingSample(
            phase="forward", duration_ms=12.5, step=1, timestamp="2025-01-01T00:00:00"
        )
        metrics.record_timing(sample)
        metrics._phase_histogram.labels.assert_called()

    @patch("flytetorch.profiler.metrics.Histogram")
    @patch("flytetorch.profiler.metrics.Gauge")
    def test_record_gpu_utilization_updates_gauge(self, mock_gauge, mock_histogram):
        metrics = PrometheusMetrics(port=9999)
        metrics.record_gpu_utilization(85.0, device_id=0)
        metrics._gpu_gauge.labels.assert_called()


# ---------------------------------------------------------------------------
# ProfileAnalyzer tests
# ---------------------------------------------------------------------------

class TestProfileAnalyzer:
    def test_analyze_io_bound(self):
        profiler = _make_profiler_with_distribution(
            data_loading=70.0, forward=15.0, backward=10.0, grad_sync=5.0
        )
        analyzer = ProfileAnalyzer(profiler)
        result = analyzer.analyze()
        assert isinstance(result, BottleneckAnalysis)
        assert result.classification == "io_bound"

    def test_analyze_compute_bound(self):
        profiler = _make_profiler_with_distribution(
            data_loading=10.0, forward=40.0, backward=30.0, grad_sync=10.0, checkpoint_io=10.0
        )
        analyzer = ProfileAnalyzer(profiler)
        result = analyzer.analyze()
        assert result.classification == "compute_bound"

    def test_analyze_communication_bound(self):
        profiler = _make_profiler_with_distribution(
            data_loading=10.0, forward=15.0, backward=15.0, grad_sync=60.0
        )
        analyzer = ProfileAnalyzer(profiler)
        result = analyzer.analyze()
        assert result.classification == "communication_bound"

    def test_analyze_balanced(self):
        profiler = _make_profiler_with_distribution(
            data_loading=20.0, forward=20.0, backward=20.0, grad_sync=20.0, checkpoint_io=20.0
        )
        analyzer = ProfileAnalyzer(profiler)
        result = analyzer.analyze()
        assert result.classification == "balanced"

    def test_analyze_returns_recommendations(self):
        profiler = _make_profiler_with_distribution(
            data_loading=70.0, forward=15.0, backward=10.0, grad_sync=5.0
        )
        analyzer = ProfileAnalyzer(profiler)
        result = analyzer.analyze()
        assert isinstance(result.recommendations, list)
        assert len(result.recommendations) > 0

    def test_to_json_valid(self):
        profiler = _make_profiler_with_distribution(
            data_loading=50.0, forward=30.0, backward=20.0
        )
        analyzer = ProfileAnalyzer(profiler)
        result = analyzer.analyze()
        json_str = analyzer.to_json(result)
        parsed = json.loads(json_str)
        assert "classification" in parsed
        assert "phase_percentages" in parsed
        assert "recommendations" in parsed
        assert "total_time_ms" in parsed
