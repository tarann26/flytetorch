# FlyteTorch — Technical Specification

## Tech Stack

| Component | Choice |
|-----------|--------|
| Language | Python 3.11+ |
| ML Framework | PyTorch (torch.distributed for DDP) |
| Container Runtime | Kubernetes (Python `kubernetes` client) |
| Containerization | Docker (multi-stage GPU builds) |
| Workflow Engine | Flyte (flytekit) |
| CLI | Click |
| Metrics | Prometheus client (`prometheus_client`) |
| Logging | structlog (JSON output) |
| Testing | pytest, pytest-asyncio |
| Linting | ruff, mypy |

## Features

### 1. Distributed Training Orchestrator
Declarative `TrainingSpec` dataclass that wraps PyTorch DDP setup. Manages `torch.distributed.init_process_group`, rank assignment, NCCL backend config, and fault tolerance (auto-restart on OOM/NCCL failures). Verifies gradient synchronization across workers.

### 2. Training Pipeline Profiler
Instruments PyTorch training loops via hooks to measure data loading, forward/backward pass, gradient sync, and checkpoint I/O times. Emits structured JSON telemetry and Prometheus-compatible metrics. CLI command: `flytetorch profile <job-id>`.

### 3. Model Evaluation Pipeline
Triggered on new checkpoint saves. Runs configurable benchmark suites (latency, accuracy, memory) against eval datasets. Compares to baselines, produces pass/fail reports. Supports A/B comparison with statistical significance testing.

### 4. Dataset Pipeline Manager
Handles dataset sharding, preprocessing, and caching across distributed workers. Content-addressable hashing for dataset versioning. Shared cache layer to avoid redundant preprocessing. Optimized for large perception datasets (images, point clouds).

### 5. CLI
Single entrypoint `flytetorch` with subcommands: `train`, `profile`, `evaluate`, `dataset`, `status`.

## File/Folder Structure

```
flytetorch/
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml              # Local dev: Redis cache, Prometheus
├── .github/
│   └── workflows/
│       └── ci.yml                   # Lint, test, build-image
├── prometheus.yml                   # Scrape config for profiler metrics
├── docs/
│   └── decisions/
│       ├── 001-cloud-provider.md        # Why GCP; how to adapt for AWS EKS
│       ├── 002-ddp-over-horovod.md      # PyTorch native DDP over Horovod
│       ├── 003-python-only.md           # No C++ extensions; trade-offs
│       └── 004-dataset-formats.md       # nuScenes, Waymo, KITTI considerations
├── src/
│   └── flytetorch/
│       ├── __init__.py
│       ├── cli/
│       │   ├── __init__.py
│       │   └── main.py              # Click CLI entrypoint
│       ├── orchestrator/
│       │   ├── __init__.py
│       │   ├── spec.py              # TrainingSpec dataclass
│       │   ├── ddp.py               # DDP setup, rank assignment, NCCL config
│       │   ├── fault.py             # OOM/NCCL error recovery
│       │   └── k8s.py              # K8s job scheduling via python client
│       ├── profiler/
│       │   ├── __init__.py
│       │   ├── hooks.py             # PyTorch hook instrumentation
│       │   ├── metrics.py           # Prometheus metric definitions
│       │   └── analyzer.py          # Post-hoc bottleneck analysis
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── runner.py            # Benchmark execution engine
│       │   ├── comparator.py        # A/B comparison, significance tests
│       │   └── report.py            # Pass/fail report generation
│       ├── dataset/
│       │   ├── __init__.py
│       │   ├── sharding.py          # Dataset partitioning across workers
│       │   ├── cache.py             # Shared cache layer (Redis-backed)
│       │   └── versioning.py        # Content-addressable hashing
│       └── common/
│           ├── __init__.py
│           ├── logging.py           # structlog JSON config
│           └── config.py            # YAML config loading
├── workflows/
│   └── training_pipeline.py         # Flyte task/workflow definitions
├── benchmarks/
│   └── default.yaml                 # Default benchmark suite config
├── tests/
│   ├── unit/
│   │   ├── test_spec.py
│   │   ├── test_ddp.py
│   │   ├── test_profiler.py
│   │   ├── test_evaluation.py
│   │   └── test_dataset.py
│   └── integration/
│       └── test_k8s_training.py     # K8s-in-Docker test harness
└── README.md
```

## Dependencies

### Core
```
torch >= 2.1
kubernetes >= 28.0
flytekit >= 1.10
click >= 8.1
prometheus-client >= 0.19
structlog >= 23.2
pyyaml >= 6.0
redis >= 5.0
scipy >= 1.11           # Statistical significance testing
```

### Dev
```
pytest >= 7.4
pytest-asyncio >= 0.23
ruff >= 0.1
mypy >= 1.7
```

## How to Run

```bash
# Install in dev mode
pip install -e ".[dev]"

# Run tests
pytest tests/unit/

# Local services (Redis, Prometheus)
docker compose up -d

# CLI usage
flytetorch train --spec training_config.yaml
flytetorch profile <job-id>
flytetorch evaluate --checkpoint model.pt --benchmark benchmarks/default.yaml
flytetorch dataset prepare --config dataset_config.yaml
```
