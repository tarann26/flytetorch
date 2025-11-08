# Task 8: Flyte Workflow Definitions & Docker

## System Overview

This task defines the Flyte workflows that compose training, profiling, and evaluation into an end-to-end ML pipeline, and creates the Docker/docker-compose configuration for containerized deployment and local development. The Flyte workflow defines tasks for distributed training, profiling analysis, and model evaluation as a directed acyclic graph (DAG). The Dockerfile provides a multi-stage GPU build for production training images. The docker-compose file sets up local development services (Redis for dataset caching, Prometheus for metrics).

## Files to Implement

### `workflows/training_pipeline.py`

**Responsibilities:**
- Define Flyte tasks for: training execution, profiling, evaluation
- Compose tasks into an end-to-end training pipeline workflow
- Pass checkpoints between tasks (training → evaluation)
- Define workflow input/output types

**Public Interface:**
```python
from flytekit import task, workflow
from flytekit.types.file import FlyteFile
from typing import Any

@task
def run_training(
    spec_path: str,
    num_workers: int = 4,
) -> str:
    """Execute a distributed training job.

    Args:
        spec_path: Path to training spec YAML.
        num_workers: Number of distributed workers.

    Returns:
        Path to the best checkpoint produced.
    """
    ...

@task
def run_profiling(
    job_id: str,
) -> dict[str, Any]:
    """Run profiling analysis on a completed training job.

    Args:
        job_id: ID of the completed training job.

    Returns:
        Profiling analysis results as a dict.
    """
    ...

@task
def run_evaluation(
    checkpoint_path: str,
    benchmark_config: str = "benchmarks/default.yaml",
) -> dict[str, Any]:
    """Evaluate a model checkpoint against benchmarks.

    Args:
        checkpoint_path: Path to the model checkpoint.
        benchmark_config: Path to benchmark configuration.

    Returns:
        Evaluation results as a dict.
    """
    ...

@workflow
def training_pipeline(
    spec_path: str,
    num_workers: int = 4,
    benchmark_config: str = "benchmarks/default.yaml",
) -> dict[str, Any]:
    """End-to-end training pipeline: train → profile → evaluate.

    Args:
        spec_path: Path to training spec YAML.
        num_workers: Number of distributed workers.
        benchmark_config: Path to benchmark suite config.

    Returns:
        Evaluation results from the pipeline.
    """
    ...
```

**Dependencies:**
- `flytekit` (external package)
- `flytetorch.orchestrator.spec.TrainingSpec` (internal: task-3)
- `flytetorch.orchestrator.k8s.K8sScheduler` (internal: task-3)
- `flytetorch.profiler.analyzer.ProfileAnalyzer` (internal: task-4)
- `flytetorch.evaluation.runner.BenchmarkRunner` (internal: task-5)
- `flytetorch.common.config.load_config` (internal: task-2)
- `flytetorch.common.logging.setup_logging, get_logger` (internal: task-2)

**Example Usage:**
```python
# Run via Flyte
from workflows.training_pipeline import training_pipeline

result = training_pipeline(
    spec_path="training_config.yaml",
    num_workers=8,
    benchmark_config="benchmarks/default.yaml",
)
```

### `Dockerfile`

**Responsibilities:**
- Multi-stage build: builder stage for dependencies, runtime stage for minimal image
- Base on NVIDIA CUDA runtime image for GPU support
- Install Python dependencies from `pyproject.toml`
- Copy source code and set entrypoint to `flytetorch`
- Cross-platform compatible (works on linux/amd64, linux/arm64)

**Public Interface:**
```dockerfile
# Stage 1: Builder
FROM python:3.11-slim AS builder
# Install build dependencies, copy pyproject.toml, install deps

# Stage 2: Runtime
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04
# Copy installed packages from builder, copy source, set entrypoint
ENTRYPOINT ["flytetorch"]
```

**Dependencies:**
- `pyproject.toml` (task-1)
- Source code from `src/flytetorch/`

### `docker-compose.yml`

**Responsibilities:**
- Define local development services: Redis (dataset cache) and Prometheus (metrics)
- Mount `prometheus.yml` for scrape configuration
- Expose standard ports (Redis: 6379, Prometheus: 9090)
- Cross-platform compatible

**Public Interface:**
```yaml
version: "3.8"
services:
  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9091:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml
```

**Dependencies:**
- `prometheus.yml` (task-4)

## Dependency Contracts (Read-Only)

These interfaces are imported but NOT implemented by this task:

### From task-2: `src/flytetorch/common/logging.py`

```python
def setup_logging(log_level: str = "INFO") -> None: ...
def get_logger(name: str) -> structlog.BoundLogger: ...
```

### From task-2: `src/flytetorch/common/config.py`

```python
def load_config(path: Path, required_keys: list[str] | None = None) -> dict[str, Any]: ...
```

### From task-3: `src/flytetorch/orchestrator/spec.py`

```python
@dataclass
class TrainingSpec:
    job_name: str
    model_name: str
    dataset_path: str
    num_workers: int
    ...
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingSpec": ...
```

### From task-3: `src/flytetorch/orchestrator/k8s.py`

```python
class K8sScheduler:
    def submit_job(self, spec: TrainingSpec) -> str: ...
    def get_job_status(self, job_name: str) -> str: ...
```

### From task-4: `src/flytetorch/profiler/analyzer.py`

```python
class ProfileAnalyzer:
    def analyze(self) -> BottleneckAnalysis: ...
    def to_json(self, analysis: BottleneckAnalysis) -> str: ...
```

### From task-5: `src/flytetorch/evaluation/runner.py`

```python
class BenchmarkRunner:
    def __init__(self, config: dict[str, Any]) -> None: ...
    def run_suite(self, checkpoint_path: Path) -> EvaluationResult: ...
```

## Test Expectations

### Unit Tests
Tests should verify:
- [ ] `test_run_training_task_callable`: `run_training` is a valid Flyte task that can be called with spec_path and num_workers
- [ ] `test_run_profiling_task_callable`: `run_profiling` is a valid Flyte task that accepts job_id
- [ ] `test_run_evaluation_task_callable`: `run_evaluation` is a valid Flyte task that accepts checkpoint_path and benchmark_config
- [ ] `test_training_pipeline_composes_tasks`: `training_pipeline` workflow calls training, then profiling and evaluation
- [ ] `test_dockerfile_valid_syntax`: Dockerfile can be parsed (no syntax errors)
- [ ] `test_docker_compose_valid_yaml`: `docker-compose.yml` is valid YAML with `services` key containing `redis` and `prometheus`

### Test Data Requirements
- Mock Flyte task execution (no actual Flyte backend needed)
- Temporary YAML spec files

### Mocking Requirements
- All FlyteTorch backend modules (orchestrator, profiler, evaluation)
- Flyte task execution context
- No actual Docker or Kubernetes runtime needed
