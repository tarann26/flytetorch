# Task 7: CLI Entrypoint

## System Overview

This task implements the Click-based CLI that serves as the single user-facing entrypoint to FlyteTorch. The CLI provides subcommands (`train`, `profile`, `evaluate`, `dataset`, `status`) that delegate to the corresponding backend modules. Each subcommand parses user arguments, loads configuration, and invokes the appropriate module. The CLI is registered as a console script (`flytetorch`) in `pyproject.toml`, allowing users to interact with the platform from the terminal.

## Files to Implement

### `src/flytetorch/cli/main.py`

**Responsibilities:**
- Define the top-level Click group (`cli`)
- Implement `train` subcommand: loads a `TrainingSpec` from YAML and submits a training job
- Implement `profile` subcommand: runs post-hoc bottleneck analysis on a job's profiling data
- Implement `evaluate` subcommand: runs benchmark suite against a model checkpoint
- Implement `dataset` subcommand: manages dataset preparation (sharding, caching, versioning)
- Implement `status` subcommand: queries the status of a submitted training job
- Wire up structured logging on CLI startup

**Public Interface:**
```python
import click

@click.group()
@click.option("--log-level", default="INFO", type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"]))
def cli(log_level: str) -> None:
    """FlyteTorch — Distributed ML Training Orchestration Platform."""
    ...

@cli.command()
@click.option("--spec", required=True, type=click.Path(exists=True), help="Path to training spec YAML")
@click.option("--namespace", default="default", help="Kubernetes namespace")
def train(spec: str, namespace: str) -> None:
    """Submit a distributed training job."""
    ...

@cli.command()
@click.argument("job_id")
@click.option("--output", default="text", type=click.Choice(["text", "json"]), help="Output format")
def profile(job_id: str, output: str) -> None:
    """Analyze profiling data for a training job."""
    ...

@cli.command()
@click.option("--checkpoint", required=True, type=click.Path(exists=True), help="Path to model checkpoint")
@click.option("--benchmark", required=True, type=click.Path(exists=True), help="Path to benchmark config YAML")
@click.option("--compare-to", default=None, type=click.Path(exists=True), help="Optional baseline checkpoint for A/B comparison")
def evaluate(checkpoint: str, benchmark: str, compare_to: str | None) -> None:
    """Evaluate a model checkpoint against benchmarks."""
    ...

@cli.command()
@click.option("--config", required=True, type=click.Path(exists=True), help="Dataset config YAML")
@click.option("--num-workers", default=1, type=int, help="Number of workers for sharding")
@click.option("--cache-url", default="redis://localhost:6379", help="Redis cache URL")
def dataset(config: str, num_workers: int, cache_url: str) -> None:
    """Prepare and manage training datasets."""
    ...

@cli.command()
@click.argument("job_name")
@click.option("--namespace", default="default", help="Kubernetes namespace")
def status(job_name: str, namespace: str) -> None:
    """Check the status of a training job."""
    ...
```

**Dependencies:**
- `click` (external package)
- `flytetorch.common.logging.setup_logging` (internal: task-2)
- `flytetorch.common.config.load_config` (internal: task-2)
- `flytetorch.orchestrator.spec.TrainingSpec` (internal: task-3)
- `flytetorch.orchestrator.k8s.K8sScheduler` (internal: task-3)
- `flytetorch.profiler.analyzer.ProfileAnalyzer` (internal: task-4)
- `flytetorch.evaluation.runner.BenchmarkRunner` (internal: task-5)
- `flytetorch.evaluation.comparator.ModelComparator` (internal: task-5)
- `flytetorch.evaluation.report.EvaluationReport` (internal: task-5)
- `flytetorch.dataset.sharding.DatasetSharder` (internal: task-6)
- `flytetorch.dataset.cache.DatasetCache` (internal: task-6)
- `flytetorch.dataset.versioning.DatasetVersioner` (internal: task-6)

**Example Usage:**
```bash
# Submit a training job
flytetorch train --spec training_config.yaml --namespace ml-training

# Profile a completed job
flytetorch profile job-12345 --output json

# Evaluate a checkpoint
flytetorch evaluate --checkpoint model.pt --benchmark benchmarks/default.yaml

# Compare two models
flytetorch evaluate --checkpoint model_v2.pt --benchmark benchmarks/default.yaml --compare-to model_v1.pt

# Prepare dataset
flytetorch dataset --config dataset_config.yaml --num-workers 4

# Check job status
flytetorch status resnet-training --namespace ml-training
```

## Dependency Contracts (Read-Only)

These interfaces are imported but NOT implemented by this task:

### From task-2: `src/flytetorch/common/logging.py`

```python
def setup_logging(log_level: str = "INFO") -> None:
    """Configure structlog with JSON output and standard processors."""
    ...
```

### From task-2: `src/flytetorch/common/config.py`

```python
def load_config(path: Path, required_keys: list[str] | None = None) -> dict[str, Any]:
    """Load a YAML configuration file and validate required keys."""
    ...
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
    def validate(self) -> None: ...
```

### From task-3: `src/flytetorch/orchestrator/k8s.py`

```python
class K8sScheduler:
    def __init__(self, namespace: str = "default", kubeconfig: str | None = None) -> None: ...
    def submit_job(self, spec: TrainingSpec) -> str: ...
    def get_job_status(self, job_name: str) -> str: ...
```

### From task-4: `src/flytetorch/profiler/analyzer.py`

```python
class ProfileAnalyzer:
    def __init__(self, profiler: TrainingProfiler) -> None: ...
    def analyze(self) -> BottleneckAnalysis: ...
    def to_json(self, analysis: BottleneckAnalysis) -> str: ...
```

### From task-5: `src/flytetorch/evaluation/runner.py`

```python
class BenchmarkRunner:
    def __init__(self, config: dict[str, Any]) -> None: ...
    def run_suite(self, checkpoint_path: Path) -> EvaluationResult: ...
    @staticmethod
    def load_config(config_path: Path) -> dict[str, Any]: ...
```

### From task-5: `src/flytetorch/evaluation/comparator.py`

```python
class ModelComparator:
    def __init__(self, confidence_level: float = 0.95) -> None: ...
    def compare(self, result_a: EvaluationResult, result_b: EvaluationResult) -> list[ComparisonResult]: ...
```

### From task-5: `src/flytetorch/evaluation/report.py`

```python
class EvaluationReport:
    def __init__(self, evaluation_result: EvaluationResult) -> None: ...
    def add_comparison(self, comparisons: list[ComparisonResult]) -> None: ...
    def to_summary(self) -> str: ...
    def to_json(self) -> str: ...
```

### From task-6: `src/flytetorch/dataset/sharding.py`

```python
class DatasetSharder:
    def __init__(self, num_workers: int) -> None: ...
    def compute_shards(self, dataset_size: int) -> list[ShardInfo]: ...
```

### From task-6: `src/flytetorch/dataset/cache.py`

```python
class DatasetCache:
    def __init__(self, redis_url: str = "redis://localhost:6379", namespace: str = "flytetorch") -> None: ...
```

### From task-6: `src/flytetorch/dataset/versioning.py`

```python
class DatasetVersioner:
    def __init__(self, algorithm: str = "sha256") -> None: ...
    def hash_directory(self, dir_path: Path) -> DatasetVersion: ...
```

## Test Expectations

### Unit Tests
Tests should verify:
- [ ] `test_cli_group_exists`: Invoking `cli` with `--help` exits with code 0 and shows subcommand list
- [ ] `test_train_command_exists`: `cli train --help` exits with code 0 and shows `--spec` option
- [ ] `test_profile_command_exists`: `cli profile --help` exits with code 0 and shows `JOB_ID` argument
- [ ] `test_evaluate_command_exists`: `cli evaluate --help` exits with code 0 and shows `--checkpoint` and `--benchmark` options
- [ ] `test_dataset_command_exists`: `cli dataset --help` exits with code 0 and shows `--config` option
- [ ] `test_status_command_exists`: `cli status --help` exits with code 0 and shows `JOB_NAME` argument
- [ ] `test_train_loads_spec_and_submits`: `train --spec spec.yaml` calls `TrainingSpec.from_dict()` and `K8sScheduler.submit_job()` (mocked)
- [ ] `test_evaluate_runs_benchmark_suite`: `evaluate --checkpoint model.pt --benchmark bench.yaml` calls `BenchmarkRunner.run_suite()` (mocked)
- [ ] `test_status_queries_k8s`: `status job-123` calls `K8sScheduler.get_job_status("job-123")` (mocked)
- [ ] `test_log_level_option`: `--log-level DEBUG` calls `setup_logging(log_level="DEBUG")`

### Test Data Requirements
- Temporary YAML files for spec and benchmark configs via `tmp_path`
- Click's `CliRunner` for invoking CLI commands in tests

### Mocking Requirements
- All backend modules (orchestrator, profiler, evaluation, dataset) must be mocked
- Use `unittest.mock.patch` to mock module-level imports
- `click.testing.CliRunner` for CLI invocation testing
