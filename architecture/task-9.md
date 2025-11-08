# Task 9: CI Pipeline & Integration Tests

## System Overview

This task creates the GitHub Actions CI pipeline and integration test harness for FlyteTorch. The CI workflow automates linting (ruff, mypy), unit testing (pytest), and Docker image building on every push and pull request. The integration test harness uses a lightweight approach to verify that the orchestrator, profiler, evaluation, and dataset components work together correctly without requiring a full Kubernetes cluster. This ensures code quality and correctness are maintained as the project evolves.

## Files to Implement

### `.github/workflows/ci.yml`

**Responsibilities:**
- Trigger on push and pull request events
- Run linting with ruff and type checking with mypy
- Run the full unit test suite with pytest
- Build the Docker image to verify it compiles correctly
- Use matrix strategy for Python 3.11+ versions
- Cache pip dependencies for faster CI runs

**Public Interface:**
```yaml
name: CI
on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -e ".[dev]"
      - run: ruff check src/ tests/
      - run: mypy src/flytetorch/

  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ["3.11", "3.12"]
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
      - run: pip install -e ".[dev]"
      - run: pytest tests/unit/ -v --tb=short

  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: docker build -t flytetorch:ci .
```

**Dependencies:**
- `pyproject.toml` (task-1)
- `Dockerfile` (task-8)
- All source files from tasks 2-7

### `tests/integration/test_k8s_training.py`

**Responsibilities:**
- Verify end-to-end flow from TrainingSpec → job scheduling → profiling → evaluation
- Test component integration without requiring real Kubernetes/GPU resources
- Verify that modules communicate correctly through their interfaces
- Test error propagation across module boundaries

**Public Interface:**
```python
"""Integration tests for the FlyteTorch training pipeline.

These tests verify that the orchestrator, profiler, evaluation, and dataset
components integrate correctly through their public interfaces. All external
dependencies (K8s, Redis, GPU) are mocked.
"""

class TestTrainingPipelineIntegration:
    """Integration tests for the end-to-end training pipeline."""

    def test_spec_to_k8s_job_flow(self) -> None:
        """Verify TrainingSpec → K8sScheduler → job submission works end-to-end."""
        ...

    def test_training_with_profiling(self) -> None:
        """Verify training execution produces profiling data that can be analyzed."""
        ...

    def test_checkpoint_evaluation_flow(self) -> None:
        """Verify checkpoint → benchmark runner → report generation flow."""
        ...

    def test_evaluation_with_comparison(self) -> None:
        """Verify A/B comparison between two checkpoint evaluations."""
        ...

    def test_dataset_preparation_flow(self) -> None:
        """Verify dataset sharding → caching → versioning flow."""
        ...

    def test_fault_recovery_flow(self) -> None:
        """Verify fault detection → restart decision → re-submission flow."""
        ...
```

**Dependencies:**
- All FlyteTorch modules (tasks 2-6)
- `pytest` (dev dependency)

## Dependency Contracts (Read-Only)

These interfaces are imported but NOT implemented by this task:

### From task-1: `pyproject.toml`

```toml
[project.optional-dependencies]
dev = ["pytest>=7.4", "pytest-asyncio>=0.23", "ruff>=0.1", "mypy>=1.7"]
```

### From task-3: `src/flytetorch/orchestrator/spec.py`

```python
@dataclass
class TrainingSpec:
    job_name: str
    model_name: str
    ...
    def validate(self) -> None: ...
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingSpec": ...
```

### From task-3: `src/flytetorch/orchestrator/k8s.py`

```python
class K8sScheduler:
    def submit_job(self, spec: TrainingSpec) -> str: ...
    def get_job_status(self, job_name: str) -> str: ...
```

### From task-3: `src/flytetorch/orchestrator/fault.py`

```python
class FaultHandler:
    def detect_fault(self, exception: Exception) -> FaultEvent: ...
    def should_restart(self) -> bool: ...
```

### From task-4: `src/flytetorch/profiler/hooks.py`

```python
class TrainingProfiler:
    def record_phase(self, phase: str, duration_ms: float, step: int) -> None: ...
    def get_phase_summary(self) -> dict[str, dict[str, float]]: ...
```

### From task-4: `src/flytetorch/profiler/analyzer.py`

```python
class ProfileAnalyzer:
    def analyze(self) -> BottleneckAnalysis: ...
```

### From task-5: `src/flytetorch/evaluation/runner.py`

```python
class BenchmarkRunner:
    def run_suite(self, checkpoint_path: Path) -> EvaluationResult: ...
```

### From task-5: `src/flytetorch/evaluation/comparator.py`

```python
class ModelComparator:
    def compare(self, result_a: EvaluationResult, result_b: EvaluationResult) -> list[ComparisonResult]: ...
```

### From task-5: `src/flytetorch/evaluation/report.py`

```python
class EvaluationReport:
    def to_summary(self) -> str: ...
```

### From task-6: `src/flytetorch/dataset/sharding.py`

```python
class DatasetSharder:
    def compute_shards(self, dataset_size: int) -> list[ShardInfo]: ...
```

### From task-6: `src/flytetorch/dataset/cache.py`

```python
class DatasetCache:
    def set(self, key: str, value: bytes, ttl_seconds: int | None = None) -> bool: ...
    def get(self, key: str) -> bytes | None: ...
```

### From task-6: `src/flytetorch/dataset/versioning.py`

```python
class DatasetVersioner:
    def hash_directory(self, dir_path: Path) -> DatasetVersion: ...
```

### From task-8: `Dockerfile`

```dockerfile
# Multi-stage build producing flytetorch image
```

## Test Expectations

### Unit Tests
Tests should verify:
- [ ] `test_ci_yml_valid_yaml`: `.github/workflows/ci.yml` is valid YAML
- [ ] `test_ci_has_lint_job`: CI config includes a `lint` job with ruff and mypy steps
- [ ] `test_ci_has_test_job`: CI config includes a `test` job with pytest step
- [ ] `test_ci_has_build_job`: CI config includes a `build` job with Docker build step

### Integration Tests
- [ ] `test_spec_to_k8s_job_flow`: Create a `TrainingSpec`, pass to `K8sScheduler.create_job_manifest()`, verify manifest structure (with mocked K8s client)
- [ ] `test_training_with_profiling`: Simulate training phases via `TrainingProfiler.record_phase()`, pass to `ProfileAnalyzer.analyze()`, verify classification result
- [ ] `test_checkpoint_evaluation_flow`: Run `BenchmarkRunner.run_suite()` with mock checkpoint, pass result to `EvaluationReport`, verify report output
- [ ] `test_evaluation_with_comparison`: Run two evaluations, pass to `ModelComparator.compare()`, verify comparison results
- [ ] `test_dataset_preparation_flow`: Create shards via `DatasetSharder`, cache via `DatasetCache`, version via `DatasetVersioner` — verify all produce valid output
- [ ] `test_fault_recovery_flow`: Simulate OOM exception via `FaultHandler.detect_fault()`, verify `should_restart()` is `True`, simulate re-submission

### Test Data Requirements
- Sample `TrainingSpec` dicts for various configurations
- Mock K8s API responses (job created, job status)
- Mock profiling timing data
- Mock checkpoint files (empty files are sufficient with mocked evaluation)
- Temporary directories for dataset versioning

### Mocking Requirements
- `kubernetes.client.*` — mock all K8s API interactions
- `redis.Redis` — mock Redis for dataset cache
- `torch.distributed` — mock for DDP tests
- `torch.load` — mock for checkpoint loading
- No real K8s cluster, Redis server, or GPUs needed
