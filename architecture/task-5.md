# Task 5: Model Evaluation Pipeline

## System Overview

This task implements the model evaluation pipeline, which automatically benchmarks model checkpoints against configurable metrics suites. The runner executes benchmarks (latency, accuracy, memory footprint) against evaluation datasets. The comparator performs A/B comparison between model versions using statistical significance testing (scipy). The report generator produces structured pass/fail reports. This pipeline triggers when new checkpoints are saved, ensuring every model version is systematically validated before deployment — critical for safety in autonomous driving ML workflows.

## Files to Implement

### `src/flytetorch/evaluation/runner.py`

**Responsibilities:**
- Load model checkpoints and run configurable benchmark suites
- Execute individual benchmarks: latency, accuracy, memory footprint
- Collect benchmark results into a structured format
- Support loading benchmark configurations from YAML

**Public Interface:**
```python
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

@dataclass
class BenchmarkResult:
    """Result of a single benchmark run."""
    benchmark_name: str  # "latency", "accuracy", "memory"
    metric_value: float
    metric_unit: str  # "ms", "percent", "MB"
    passed: bool
    threshold: float
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass
class EvaluationResult:
    """Aggregate result of all benchmarks for a checkpoint."""
    checkpoint_path: str
    benchmark_results: list[BenchmarkResult]
    overall_passed: bool
    timestamp: str

class BenchmarkRunner:
    """Executes benchmark suites against model checkpoints."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Initialize with benchmark configuration.

        Args:
            config: Benchmark config dict with benchmark definitions and thresholds.
        """
        ...

    def run_benchmark(self, benchmark_name: str, checkpoint_path: Path, **kwargs: Any) -> BenchmarkResult:
        """Run a single named benchmark against a checkpoint.

        Args:
            benchmark_name: Name of the benchmark to run.
            checkpoint_path: Path to the model checkpoint.

        Returns:
            BenchmarkResult with metrics and pass/fail status.
        """
        ...

    def run_suite(self, checkpoint_path: Path) -> EvaluationResult:
        """Run the full benchmark suite against a checkpoint.

        Args:
            checkpoint_path: Path to the model checkpoint.

        Returns:
            EvaluationResult aggregating all benchmark results.
        """
        ...

    @staticmethod
    def load_config(config_path: Path) -> dict[str, Any]:
        """Load benchmark configuration from a YAML file."""
        ...
```

**Dependencies:**
- `torch` (external: PyTorch, for checkpoint loading)
- `flytetorch.common.config.load_config` (internal: task-2)
- `flytetorch.common.logging.get_logger` (internal: task-2)

**Example Usage:**
```python
config = BenchmarkRunner.load_config(Path("benchmarks/default.yaml"))
runner = BenchmarkRunner(config)
result = runner.run_suite(Path("checkpoints/model_v2.pt"))
print(result.overall_passed)  # True/False
```

### `src/flytetorch/evaluation/comparator.py`

**Responsibilities:**
- Compare benchmark results between two model versions (A/B testing)
- Perform statistical significance testing using scipy
- Determine if model B is a significant improvement over model A
- Support configurable confidence levels

**Public Interface:**
```python
from dataclasses import dataclass
from flytetorch.evaluation.runner import EvaluationResult

@dataclass
class ComparisonResult:
    """Result of an A/B comparison between two model versions."""
    benchmark_name: str
    model_a_value: float
    model_b_value: float
    improvement_percent: float
    p_value: float
    statistically_significant: bool
    confidence_level: float

class ModelComparator:
    """Performs A/B comparison between model checkpoint evaluations."""

    def __init__(self, confidence_level: float = 0.95) -> None:
        """Initialize with a confidence level for significance testing.

        Args:
            confidence_level: Confidence level for statistical tests (default 0.95).
        """
        ...

    def compare(
        self, result_a: EvaluationResult, result_b: EvaluationResult
    ) -> list[ComparisonResult]:
        """Compare two evaluation results across all shared benchmarks.

        Args:
            result_a: Baseline evaluation result.
            result_b: Candidate evaluation result.

        Returns:
            List of ComparisonResult for each benchmark.
        """
        ...

    def compute_significance(
        self, values_a: list[float], values_b: list[float]
    ) -> tuple[float, bool]:
        """Compute statistical significance between two sets of measurements.

        Args:
            values_a: Measurements from model A.
            values_b: Measurements from model B.

        Returns:
            Tuple of (p_value, is_significant).
        """
        ...
```

**Dependencies:**
- `scipy.stats` (external: scipy)
- `flytetorch.evaluation.runner.EvaluationResult` (internal: this task)
- `flytetorch.common.logging.get_logger` (internal: task-2)

**Example Usage:**
```python
comparator = ModelComparator(confidence_level=0.95)
comparisons = comparator.compare(result_v1, result_v2)
for c in comparisons:
    print(f"{c.benchmark_name}: {c.improvement_percent:.1f}% (p={c.p_value:.4f})")
```

### `src/flytetorch/evaluation/report.py`

**Responsibilities:**
- Generate structured evaluation reports from benchmark and comparison results
- Support multiple output formats (dict, JSON, text summary)
- Include pass/fail status, metric values, and comparison summaries

**Public Interface:**
```python
from flytetorch.evaluation.runner import EvaluationResult
from flytetorch.evaluation.comparator import ComparisonResult
from typing import Any

class EvaluationReport:
    """Generates evaluation reports from benchmark results."""

    def __init__(self, evaluation_result: EvaluationResult) -> None:
        """Initialize with an evaluation result."""
        ...

    def add_comparison(self, comparisons: list[ComparisonResult]) -> None:
        """Add A/B comparison results to the report."""
        ...

    def to_dict(self) -> dict[str, Any]:
        """Generate the report as a structured dictionary."""
        ...

    def to_json(self) -> str:
        """Generate the report as a JSON string."""
        ...

    def to_summary(self) -> str:
        """Generate a human-readable text summary.

        Returns:
            Multi-line string with formatted evaluation summary.
        """
        ...
```

**Dependencies:**
- `flytetorch.evaluation.runner.EvaluationResult` (internal: this task)
- `flytetorch.evaluation.comparator.ComparisonResult` (internal: this task)

**Example Usage:**
```python
report = EvaluationReport(evaluation_result)
report.add_comparison(comparisons)
print(report.to_summary())
print(report.to_json())
```

### `benchmarks/default.yaml`

**Responsibilities:**
- Define the default benchmark suite configuration
- Specify benchmark names, metric types, and pass/fail thresholds

**Public Interface:**
```yaml
benchmarks:
  - name: latency
    metric_unit: ms
    threshold: 100.0
    description: "Model inference latency (p95)"
  - name: accuracy
    metric_unit: percent
    threshold: 85.0
    description: "Model accuracy on evaluation dataset"
  - name: memory
    metric_unit: MB
    threshold: 2048.0
    description: "Peak GPU memory usage during inference"

evaluation:
  num_runs: 5
  warmup_runs: 2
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

### From task-2: `src/flytetorch/common/config.py`

```python
def load_config(path: Path, required_keys: list[str] | None = None) -> dict[str, Any]:
    """Load a YAML configuration file and validate required keys."""
    ...
```

## Test Expectations

### Unit Tests
Tests should verify:

#### BenchmarkRunner
- [ ] `test_runner_init_stores_config`: `BenchmarkRunner(config)` stores the benchmark configuration
- [ ] `test_run_benchmark_returns_result`: `run_benchmark("latency", checkpoint_path)` returns a `BenchmarkResult` with correct benchmark_name
- [ ] `test_run_benchmark_passes_threshold`: Given latency=50ms and threshold=100ms, `passed` is `True`
- [ ] `test_run_benchmark_fails_threshold`: Given latency=150ms and threshold=100ms, `passed` is `False`
- [ ] `test_run_suite_runs_all_benchmarks`: `run_suite(checkpoint_path)` returns an `EvaluationResult` with results for each configured benchmark
- [ ] `test_run_suite_overall_passed_all_pass`: When all benchmarks pass, `overall_passed` is `True`
- [ ] `test_run_suite_overall_failed_one_fails`: When one benchmark fails, `overall_passed` is `False`
- [ ] `test_load_config_parses_yaml`: `load_config(path)` returns a dict with `benchmarks` key

#### ModelComparator
- [ ] `test_compare_returns_comparison_per_benchmark`: Comparing two results with 3 shared benchmarks returns 3 `ComparisonResult` objects
- [ ] `test_compare_computes_improvement`: model_a=80%, model_b=90% yields positive `improvement_percent`
- [ ] `test_compute_significance_significant`: Given clearly different distributions, returns `(p_value < 0.05, True)`
- [ ] `test_compute_significance_not_significant`: Given similar distributions, returns `(p_value > 0.05, False)`
- [ ] `test_comparator_confidence_level`: `ModelComparator(confidence_level=0.99)` uses 0.99 for significance testing

#### EvaluationReport
- [ ] `test_report_to_dict_contains_results`: `to_dict()` includes `benchmark_results` and `overall_passed` keys
- [ ] `test_report_to_json_valid`: `to_json()` returns valid JSON string
- [ ] `test_report_to_summary_readable`: `to_summary()` returns a non-empty string with benchmark names
- [ ] `test_report_with_comparison`: After `add_comparison(comparisons)`, `to_dict()` includes comparison data

### Test Data Requirements
- Sample benchmark config dict: `{"benchmarks": [{"name": "latency", "threshold": 100.0, "metric_unit": "ms"}]}`
- Mock checkpoint paths (no actual model files needed)
- Sample `EvaluationResult` instances with known values
- Sample metric distributions for significance testing: `values_a = [80, 82, 81, 79, 83]`, `values_b = [90, 91, 89, 92, 88]`

### Mocking Requirements
- `torch.load` — mock to avoid needing real checkpoint files
- Model inference — mock model forward pass to return deterministic timing/accuracy
- File I/O for benchmark config — use `tmp_path` fixture
