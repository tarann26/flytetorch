# Task 4: Training Pipeline Profiler

## System Overview

This task implements the training pipeline profiler, which instruments PyTorch training loops to identify performance bottlenecks. The hooks module attaches to PyTorch forward/backward passes and data loading to measure timing. The metrics module defines Prometheus-compatible metrics for external monitoring. The analyzer module provides post-hoc analysis that classifies a training run as compute-bound, I/O-bound, or communication-bound. Together, these modules give engineers visibility into where training time is spent, enabling targeted optimization of distributed training jobs.

## Files to Implement

### `src/flytetorch/profiler/hooks.py`

**Responsibilities:**
- Provide PyTorch hook-based instrumentation for training loop phases
- Measure time spent in: data loading, forward pass, backward pass, gradient sync, checkpoint I/O
- Collect timing samples into a structured format
- Support attaching/detaching hooks to a model dynamically

**Public Interface:**
```python
import torch.nn as nn
from dataclasses import dataclass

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
        ...

    def attach(self, model: nn.Module) -> None:
        """Attach forward/backward hooks to the model.

        Args:
            model: The PyTorch model to instrument.
        """
        ...

    def detach(self) -> None:
        """Remove all attached hooks from the model."""
        ...

    def record_phase(self, phase: str, duration_ms: float, step: int) -> None:
        """Record a timing measurement for a training phase.

        Args:
            phase: One of "data_loading", "forward", "backward", "grad_sync", "checkpoint_io".
            duration_ms: Duration in milliseconds.
            step: Training step number.
        """
        ...

    def get_samples(self) -> list[TimingSample]:
        """Return all collected timing samples."""
        ...

    def get_phase_summary(self) -> dict[str, dict[str, float]]:
        """Return summary statistics per phase (mean, min, max, total).

        Returns:
            Dict mapping phase name to {"mean": ..., "min": ..., "max": ..., "total": ...}.
        """
        ...
```

**Dependencies:**
- `torch`, `torch.nn` (external: PyTorch)
- `flytetorch.common.logging.get_logger` (internal: task-2)

**Example Usage:**
```python
profiler = TrainingProfiler()
profiler.attach(model)

# During training loop
import time
start = time.monotonic()
output = model(batch)
duration = (time.monotonic() - start) * 1000
profiler.record_phase("forward", duration, step=1)

summary = profiler.get_phase_summary()
# {"forward": {"mean": 12.5, "min": 10.0, "max": 15.0, "total": 125.0}, ...}
```

### `src/flytetorch/profiler/metrics.py`

**Responsibilities:**
- Define Prometheus metrics for training profiling (histograms, gauges, counters)
- Expose a function to update metrics from timing samples
- Provide a metrics HTTP server start/stop for Prometheus scraping

**Public Interface:**
```python
from flytetorch.profiler.hooks import TimingSample

class PrometheusMetrics:
    """Manages Prometheus metrics for training profiling."""

    def __init__(self, port: int = 9090) -> None:
        """Initialize Prometheus metrics and optional HTTP server.

        Args:
            port: Port for the Prometheus metrics HTTP server.
        """
        ...

    def record_timing(self, sample: TimingSample) -> None:
        """Update Prometheus metrics from a timing sample.

        Args:
            sample: The timing sample to record.
        """
        ...

    def record_gpu_utilization(self, utilization_percent: float, device_id: int) -> None:
        """Record GPU utilization metric.

        Args:
            utilization_percent: GPU utilization (0-100).
            device_id: GPU device ID.
        """
        ...

    def start_server(self) -> None:
        """Start the Prometheus metrics HTTP server."""
        ...

    def stop_server(self) -> None:
        """Stop the Prometheus metrics HTTP server."""
        ...
```

**Dependencies:**
- `prometheus_client` (external package)
- `flytetorch.profiler.hooks.TimingSample` (internal: this task)
- `flytetorch.common.logging.get_logger` (internal: task-2)

**Example Usage:**
```python
metrics = PrometheusMetrics(port=9090)
metrics.start_server()
metrics.record_timing(sample)
metrics.record_gpu_utilization(85.5, device_id=0)
```

### `src/flytetorch/profiler/analyzer.py`

**Responsibilities:**
- Analyze collected timing data to classify bottlenecks
- Determine if training is compute-bound, I/O-bound, or communication-bound
- Generate structured analysis reports as dictionaries
- Provide recommendations based on bottleneck classification

**Public Interface:**
```python
from flytetorch.profiler.hooks import TrainingProfiler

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
        ...

    def analyze(self) -> BottleneckAnalysis:
        """Perform bottleneck analysis on collected profiling data.

        Returns:
            BottleneckAnalysis with classification and recommendations.
        """
        ...

    def to_json(self, analysis: BottleneckAnalysis) -> str:
        """Serialize analysis results to JSON string."""
        ...
```

**Dependencies:**
- `flytetorch.profiler.hooks.TrainingProfiler` (internal: this task)
- `flytetorch.common.logging.get_logger` (internal: task-2)

**Example Usage:**
```python
analyzer = ProfileAnalyzer(profiler)
result = analyzer.analyze()
# BottleneckAnalysis(classification="io_bound", phase_percentages={"data_loading": 0.65, ...}, ...)
print(analyzer.to_json(result))
```

### `prometheus.yml`

**Responsibilities:**
- Define Prometheus scrape configuration for the profiler metrics endpoint

**Public Interface:**
```yaml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: "flytetorch-profiler"
    static_configs:
      - targets: ["localhost:9090"]
```

**Dependencies:**
- None (static configuration file)

## Dependency Contracts (Read-Only)

These interfaces are imported but NOT implemented by this task:

### From task-2: `src/flytetorch/common/logging.py`

```python
def get_logger(name: str) -> structlog.BoundLogger:
    """Return a structlog logger bound with the given name."""
    ...
```

## Test Expectations

### Unit Tests
Tests should verify:

#### TrainingProfiler (`test_profiler.py`)
- [ ] `test_profiler_init_empty`: New `TrainingProfiler()` has empty samples list
- [ ] `test_record_phase_adds_sample`: After `record_phase("forward", 12.5, step=1)`, `get_samples()` returns list with 1 `TimingSample`
- [ ] `test_record_multiple_phases`: Recording 3 different phases results in `get_samples()` returning 3 samples
- [ ] `test_get_phase_summary_computes_stats`: Given samples `[("forward", 10.0), ("forward", 20.0), ("forward", 15.0)]`, summary for "forward" has mean=15.0, min=10.0, max=20.0, total=45.0
- [ ] `test_get_phase_summary_multiple_phases`: Summary includes entries for each distinct phase
- [ ] `test_attach_registers_hooks`: `attach(model)` adds hooks to the model (verify hook handles are stored)
- [ ] `test_detach_removes_hooks`: After `attach()` then `detach()`, hooks are removed

#### PrometheusMetrics
- [ ] `test_prometheus_metrics_init`: `PrometheusMetrics()` creates histogram and gauge metrics without error
- [ ] `test_record_timing_updates_histogram`: `record_timing(sample)` updates the phase timing histogram
- [ ] `test_record_gpu_utilization_updates_gauge`: `record_gpu_utilization(85.0, 0)` updates the GPU gauge

#### ProfileAnalyzer
- [ ] `test_analyze_io_bound`: Given profiler where data_loading is 70% of total time, `analyze()` returns `classification="io_bound"`
- [ ] `test_analyze_compute_bound`: Given profiler where forward+backward is 70% of total time, returns `classification="compute_bound"`
- [ ] `test_analyze_communication_bound`: Given profiler where grad_sync is 60% of total time, returns `classification="communication_bound"`
- [ ] `test_analyze_balanced`: Given profiler with even time distribution, returns `classification="balanced"`
- [ ] `test_analyze_returns_recommendations`: Analysis result has non-empty `recommendations` list
- [ ] `test_to_json_valid`: `to_json(analysis)` returns valid JSON string with all analysis fields

### Test Data Requirements
- Mock `nn.Module` for hook attachment tests
- Pre-populated `TrainingProfiler` instances with known timing data for analyzer tests
- Sample `TimingSample` instances: `TimingSample(phase="forward", duration_ms=12.5, step=1, timestamp="2025-01-01T00:00:00")`

### Mocking Requirements
- `torch.nn.Module` — use a simple mock model for hook tests
- `prometheus_client` — mock to avoid starting real HTTP servers in tests
- No actual GPU or distributed runtime needed
