# FlyteTorch

Distributed ML Training Orchestration Platform

FlyteTorch manages the lifecycle of PyTorch distributed training jobs across Kubernetes clusters. It provides a Python SDK and CLI for defining training workflows, automatically handles distributed data-parallel (DDP) training setup, monitors GPU utilization and training metrics in real-time, and evaluates model checkpoints against configurable benchmarks.

## Features

- **Distributed Training Orchestrator** — Declarative `TrainingSpec` configuration that wraps PyTorch DDP setup. Manages process group initialization, rank assignment, NCCL backend configuration, and fault tolerance with automatic restart on OOM/NCCL errors.
- **Training Pipeline Profiler** — Instruments PyTorch training loops to identify bottlenecks in data loading, forward/backward pass, gradient sync, and checkpoint I/O. Emits structured JSON telemetry and Prometheus-compatible metrics.
- **Model Evaluation Pipeline** — Automated evaluation triggered on new checkpoints. Runs configurable benchmark suites (latency, accuracy, memory) and supports A/B comparison with statistical significance testing.
- **Dataset Pipeline Manager** — Handles dataset sharding, preprocessing, and caching across distributed workers. Content-addressable hashing for dataset versioning with a shared Redis-backed cache layer.

## Quick Start

```bash
# Clone the repository
git clone https://github.com/your-org/flytetorch.git
cd flytetorch

# Install in development mode
pip install -e ".[dev]"

# Start local services (Redis cache, Prometheus)
docker compose up -d

# Run the test suite
pytest tests/unit/
```

## Installation

### Requirements

- Python 3.11+
- Docker (for local development services)
- Kubernetes cluster (for production deployment)

### From source

```bash
pip install -e ".[dev]"
```

### Core dependencies

| Package | Purpose |
|---------|---------|
| `torch >= 2.1` | PyTorch distributed training (DDP) |
| `kubernetes >= 28.0` | Kubernetes job scheduling |
| `flytekit >= 1.10` | Workflow orchestration |
| `click >= 8.1` | CLI framework |
| `prometheus-client >= 0.19` | Metrics export |
| `structlog >= 23.2` | Structured JSON logging |
| `redis >= 5.0` | Dataset cache backend |
| `scipy >= 1.11` | Statistical significance testing |

## CLI Usage

FlyteTorch provides a single `flytetorch` entrypoint with the following subcommands:

### Train

Launch a distributed training job from a spec file:

```bash
flytetorch train --spec training_config.yaml
```

### Profile

Analyze a completed training job's performance profile:

```bash
flytetorch profile <job-id>
```

### Evaluate

Run benchmark evaluation against a model checkpoint:

```bash
flytetorch evaluate --checkpoint model.pt --benchmark benchmarks/default.yaml
```

### Dataset

Prepare and manage datasets for distributed training:

```bash
flytetorch dataset --config dataset_config.yaml
```

### Status

Check the status of a running or completed job:

```bash
flytetorch status <job-name>
```

## Architecture

```
TrainingSpec → DDPManager → K8sScheduler
                   ↓
              FaultHandler (OOM/NCCL recovery)

TrainingProfiler → PrometheusMetrics
ProfileAnalyzer (bottleneck classification)

BenchmarkRunner → ModelComparator → EvaluationReport

DatasetSharder → DatasetCache → DatasetVersioner
```

### Project Structure

```
src/flytetorch/
├── cli/              # Click CLI entrypoint
├── orchestrator/     # TrainingSpec, DDP setup, fault tolerance, K8s scheduling
├── profiler/         # PyTorch hook instrumentation, Prometheus metrics, analysis
├── evaluation/       # Benchmark runner, A/B comparison, report generation
├── dataset/          # Sharding, Redis cache, content-addressable versioning
└── common/           # Structured logging, YAML config loading
```

## Development

### Running tests

```bash
# Unit tests
pytest tests/unit/

# With verbose output
pytest tests/unit/ -v

# Integration tests (requires K8s cluster)
pytest tests/integration/
```

### Linting

```bash
ruff check src/
mypy src/
```

### Local services

```bash
# Start Redis and Prometheus
docker compose up -d

# Stop services
docker compose down
```

## Design Decisions

Key architectural decisions are documented as ADRs in [docs/decisions/](docs/decisions/):

- [ADR 001: Cloud Provider Selection](docs/decisions/001-cloud-provider.md) — Why GCP was chosen for TPU support and GKE integration
- [ADR 002: PyTorch Native DDP over Horovod](docs/decisions/002-ddp-over-horovod.md) — Why native DDP was preferred over Horovod
- [ADR 003: Python-Only Implementation](docs/decisions/003-python-only.md) — Trade-offs of avoiding C++ extensions
- [ADR 004: Dataset Format Considerations](docs/decisions/004-dataset-formats.md) — nuScenes, Waymo, and KITTI format support

## License

MIT
