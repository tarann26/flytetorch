# FlyteTorch

**Distributed ML training orchestration for PyTorch on Kubernetes.**

FlyteTorch manages the full lifecycle of distributed PyTorch training jobs across Kubernetes clusters. It wraps the complexity of `torch.distributed`, NCCL backends, rank assignment, and fault recovery into a declarative `TrainingSpec` — letting ML engineers focus on model iteration instead of infrastructure plumbing.

## The Problem

Running distributed training at scale involves a surprising amount of undifferentiated infrastructure work:

- **Manual DDP boilerplate** — Every training job requires `init_process_group`, rank assignment, NCCL configuration, and graceful teardown. One misconfigured environment variable can silently corrupt gradients.
- **No fault tolerance** — A single OOM or NCCL timeout kills the entire job. Engineers restart manually, losing hours of compute.
- **Blind spot profiling** — "Training is slow" could mean I/O-bound data loading, communication-bound gradient sync, or compute-bound forward passes. Without instrumentation, teams guess.
- **Ad-hoc evaluation** — Model checkpoints ship without systematic benchmark comparison. Regressions slip through because there's no automated pass/fail gate.
- **Dataset pipeline chaos** — Large perception datasets (images, point clouds) get redundantly preprocessed across workers, wasting compute and storage.

FlyteTorch addresses each of these by providing a Python SDK and CLI that automates distributed training setup, adds structured observability, and gates deployments on benchmark results.

## Tech Stack

| Component | Choice | Why |
|-----------|--------|-----|
| **Language** | Python 3.11+ | Standard for ML infrastructure; type hints for maintainability |
| **ML Framework** | PyTorch (`torch.distributed`) | Native DDP preferred over Horovod for tighter PyTorch integration and simpler debugging ([ADR](docs/decisions/002-ddp-over-horovod.md)) |
| **Orchestration** | Kubernetes (Python client) | Industry standard for GPU workload scheduling; pod-level resource isolation |
| **Workflow Engine** | Flyte (`flytekit`) | Declarative DAGs with built-in caching, versioning, and lineage tracking |
| **CLI** | Click | Composable subcommands, type validation, automatic `--help` generation |
| **Metrics** | Prometheus (`prometheus_client`) | Pull-based metrics compatible with Grafana dashboards and alerting |
| **Logging** | `structlog` (JSON) | Machine-parseable structured logs for distributed system debugging |
| **Cache** | Redis | Low-latency shared cache for preprocessed dataset items across workers |
| **Statistics** | SciPy | Welch's t-test for A/B model comparison with proper significance testing |

## Features

### Distributed Training Orchestrator

Declarative `TrainingSpec` dataclass that handles the full DDP lifecycle:
- `torch.distributed.init_process_group` with configurable backends (NCCL, Gloo, MPI)
- Automatic rank assignment and environment variable management
- Gradient synchronization verification across workers
- Fault tolerance with auto-restart on OOM/NCCL failures (configurable retry count and backoff)
- Kubernetes Job scheduling with GPU resource requests

### Training Pipeline Profiler

Instruments PyTorch training loops via hooks to measure:
- Data loading latency
- Forward/backward pass duration
- Gradient synchronization overhead
- Checkpoint I/O time

Classifies workloads as **compute-bound**, **I/O-bound**, **communication-bound**, or **balanced**, and generates actionable recommendations. Exports Prometheus-compatible metrics for real-time dashboards.

### Model Evaluation Pipeline

Automated benchmark suite triggered on checkpoint saves:
- Latency (inference p95), accuracy, and memory footprint benchmarks
- Configurable pass/fail thresholds per metric
- A/B comparison between model versions with Welch's t-test for statistical significance
- Structured reports in text and JSON formats

### Dataset Pipeline Manager

Handles dataset preparation for distributed training:
- Even sharding across workers with remainder distribution
- Redis-backed shared cache to avoid redundant preprocessing
- Content-addressable hashing (SHA-256) for dataset versioning
- Diff detection between dataset versions

## Quick Start

```bash
# Clone and install
git clone https://github.com/tarantino19/flytetorch.git
cd flytetorch
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Start local services (Redis cache, Prometheus)
docker compose up -d

# Run the test suite
pytest tests/unit/ -v

# CLI help
flytetorch --help
```

## Installation

### Requirements

- Python 3.11+
- Docker and Docker Compose (for local Redis and Prometheus)
- Kubernetes cluster (for production deployment)
- NVIDIA GPU + CUDA drivers (for GPU training; CPU-only works for development)

### From Source

```bash
pip install -e ".[dev]"
```

### Dependencies

**Core:**
```
torch>=2.1  kubernetes>=28.0  flytekit>=1.10  click>=8.1
prometheus-client>=0.19  structlog>=23.2  pyyaml>=6.0
redis>=5.0  scipy>=1.11
```

**Dev:**
```
pytest>=7.4  pytest-asyncio>=0.23  ruff>=0.1  mypy>=1.7
```

## CLI Usage

FlyteTorch provides a single `flytetorch` entrypoint with five subcommands:

### Train — Submit a distributed training job

```bash
flytetorch train --spec training_config.yaml --namespace ml-jobs
```

The spec file defines the job declaratively:
```yaml
job_name: resnet50-imagenet
model_name: resnet50
dataset_path: /data/imagenet
num_workers: 8
backend: nccl
batch_size: 64
learning_rate: 0.001
max_epochs: 90
resources:
  gpus: 2
  cpus: 8
  memory_gb: 32.0
```

### Profile — Analyze training performance

```bash
flytetorch profile <job-id> --output json
```

Identifies whether training is compute-bound, I/O-bound, or communication-bound and suggests optimizations.

### Evaluate — Benchmark model checkpoints

```bash
# Single evaluation
flytetorch evaluate --checkpoint model.pt --benchmark benchmarks/default.yaml

# A/B comparison against baseline
flytetorch evaluate --checkpoint new_model.pt --benchmark benchmarks/default.yaml \
    --compare-to baseline_model.pt
```

### Dataset — Prepare training data

```bash
flytetorch dataset --config dataset_config.yaml --num-workers 8 --cache-url redis://localhost:6379
```

### Status — Check job progress

```bash
flytetorch status <job-name> --namespace ml-jobs
```

## Architecture

```
                    ┌─────────────────────────────────────────────┐
                    │              Training Pipeline               │
                    └─────────────────────────────────────────────┘
                                        │
              ┌─────────────────────────┼─────────────────────────┐
              ▼                         ▼                         ▼
    ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
    │   Orchestrator    │    │     Profiler      │    │    Evaluation    │
    │                  │    │                  │    │                  │
    │  TrainingSpec    │    │  TrainingProfiler│    │  BenchmarkRunner │
    │  DDPManager      │    │  PrometheusMetrics│   │  ModelComparator │
    │  FaultHandler    │    │  ProfileAnalyzer │    │  EvaluationReport│
    │  K8sScheduler    │    │                  │    │                  │
    └──────────────────┘    └──────────────────┘    └──────────────────┘
              │                                               │
              ▼                                               ▼
    ┌──────────────────┐                            ┌──────────────────┐
    │    Kubernetes     │                            │  Dataset Manager │
    │    Cluster        │                            │                  │
    │  (GPU Pods)       │                            │  DatasetSharder  │
    └──────────────────┘                            │  DatasetCache    │
                                                    │  DatasetVersioner│
                                                    └──────────────────┘
```

### Project Structure

```
flytetorch/
├── src/flytetorch/
│   ├── cli/                  # Click CLI entrypoint with 5 subcommands
│   │   └── main.py
│   ├── orchestrator/         # Distributed training core
│   │   ├── spec.py           # TrainingSpec dataclass (declarative config)
│   │   ├── ddp.py            # DDP setup, rank assignment, NCCL config
│   │   ├── fault.py          # OOM/NCCL error recovery with retry logic
│   │   └── k8s.py            # Kubernetes job scheduling
│   ├── profiler/             # Training performance analysis
│   │   ├── hooks.py          # PyTorch forward/backward hook instrumentation
│   │   ├── metrics.py        # Prometheus histogram/gauge definitions
│   │   └── analyzer.py       # Bottleneck classification and recommendations
│   ├── evaluation/           # Model benchmark pipeline
│   │   ├── runner.py         # Benchmark execution (latency, accuracy, memory)
│   │   ├── comparator.py     # A/B comparison with Welch's t-test
│   │   └── report.py         # Pass/fail report generation (text + JSON)
│   ├── dataset/              # Data pipeline management
│   │   ├── sharding.py       # Even dataset partitioning across workers
│   │   ├── cache.py          # Redis-backed shared preprocessing cache
│   │   └── versioning.py     # Content-addressable SHA-256 hashing
│   └── common/               # Shared utilities
│       ├── logging.py        # structlog JSON configuration
│       └── config.py         # YAML config loading with validation
├── workflows/
│   └── training_pipeline.py  # Flyte task/workflow definitions (train → profile → evaluate)
├── tests/
│   ├── unit/                 # 162 unit tests across all modules
│   └── integration/          # K8s-in-Docker test harness
├── benchmarks/
│   └── default.yaml          # Default benchmark suite (latency, accuracy, memory)
├── docs/decisions/           # Architectural Decision Records (ADRs)
├── Dockerfile                # Multi-stage GPU build (nvidia/cuda base)
├── docker-compose.yml        # Local dev: Redis + Prometheus
├── prometheus.yml            # Scrape config for profiler metrics
├── .github/workflows/ci.yml  # Lint, test, build-image CI pipeline
└── pyproject.toml            # Package config, dependencies, CLI entrypoint
```

## Development

### Running Tests

```bash
# All unit tests (162 tests)
pytest tests/unit/ -v

# Specific module
pytest tests/unit/test_task_3_orchestrator.py -v

# Integration tests (requires K8s cluster)
pytest tests/integration/ -v
```

### Linting and Type Checking

```bash
ruff check src/ tests/
mypy src/flytetorch/
```

### Local Services

```bash
# Start Redis (cache) and Prometheus (metrics)
docker compose up -d

# View Prometheus dashboard at http://localhost:9091
# Redis available at localhost:6379

# Stop services
docker compose down
```

## Design Decisions

Architectural decisions are documented as ADRs in [`docs/decisions/`](docs/decisions/):

| ADR | Decision | Key Rationale |
|-----|----------|---------------|
| [001](docs/decisions/001-cloud-provider.md) | GCP with GKE | TPU support, GKE Autopilot for GPU scheduling; adaptable to AWS EKS |
| [002](docs/decisions/002-ddp-over-horovod.md) | PyTorch Native DDP | Simpler debugging, no MPI dependency, native `torch.distributed` integration |
| [003](docs/decisions/003-python-only.md) | Python-Only | Faster iteration, easier packaging; C++ extensions not needed for orchestration layer |
| [004](docs/decisions/004-dataset-formats.md) | Multi-Format Support | nuScenes, Waymo, KITTI — common autonomous driving perception datasets |

## Troubleshooting

### Dependency Installation Issues

**PyTorch installation fails or version conflicts:**
```bash
# PyTorch has platform-specific builds. Install separately first:
pip install torch>=2.1 --index-url https://download.pytorch.org/whl/cpu  # CPU-only
pip install torch>=2.1 --index-url https://download.pytorch.org/whl/cu121  # CUDA 12.1

# Then install FlyteTorch:
pip install -e ".[dev]"
```

**SciPy build fails on Apple Silicon (M1/M2/M3):**
```bash
# Ensure you're using Python from a universal2 build:
brew install python@3.11
# Or use conda which handles native ARM builds:
conda install scipy
```

**`flytekit` dependency resolution is slow or conflicts:**
```bash
# flytekit has many transitive dependencies. Pin it if conflicts arise:
pip install "flytekit==1.10.0" && pip install -e ".[dev]"
```

### Environment & Configuration

**`ConfigError: Configuration file not found`**
- Ensure YAML config paths are relative to your working directory or absolute
- Check that the file exists: `ls -la training_config.yaml`

**`MASTER_ADDR` / `MASTER_PORT` errors in distributed training:**
- These are set automatically by `DDPManager.setup()`, but K8s deployments need them in the pod spec
- The K8s job manifest sets them via environment variables — verify with `kubectl describe job <name>`

**Redis connection refused:**
```bash
# Verify Redis is running:
docker compose ps
# Expected: redis service in "running" state

# Test connectivity:
redis-cli -h localhost -p 6379 ping
# Expected: PONG

# If port 6379 is taken, override in docker-compose.yml:
# ports: ["6380:6379"]
# Then use: flytetorch dataset --cache-url redis://localhost:6380
```

### Platform-Specific Issues

**macOS: `kubernetes` package install fails:**
```bash
# Ensure Xcode command-line tools are installed:
xcode-select --install
pip install kubernetes>=28.0
```

**Linux: NVIDIA driver / CUDA mismatch:**
```bash
# Check driver version:
nvidia-smi
# Check PyTorch CUDA version:
python -c "import torch; print(torch.version.cuda)"
# These must be compatible — see https://pytorch.org/get-started/locally/
```

**Windows: `torch.distributed` limitations:**
- NCCL backend is not supported on Windows. Use `gloo` backend instead:
  ```yaml
  backend: gloo  # in your training spec
  ```
- For full NCCL support, use WSL2 with Ubuntu

### Port Conflicts

**Prometheus metrics port (9090) already in use:**
```bash
# Check what's using the port:
lsof -i :9090

# Change the profiler port in code:
metrics = PrometheusMetrics(port=9091)

# Or change the docker-compose Prometheus mapping:
# ports: ["9092:9090"]
```

**Kubernetes API port conflicts:**
```bash
# If running local K8s (minikube/kind), verify the cluster is accessible:
kubectl cluster-info
# If using a custom kubeconfig:
flytetorch train --spec config.yaml --namespace default
# Set KUBECONFIG env var if needed:
export KUBECONFIG=~/.kube/custom-config
```

### Common Error Messages

| Error | Cause | Fix |
|-------|-------|-----|
| `ValueError: backend must be one of {'nccl', 'gloo', 'mpi'}` | Invalid backend in training spec | Use `nccl` (GPU), `gloo` (CPU/GPU), or `mpi` |
| `ValueError: num_workers must be >= 1` | Zero or negative workers in spec | Set `num_workers` to at least 1 |
| `ConfigError: Missing required config keys` | YAML file missing expected fields | Check the error message for which keys are missing |
| `CUDA out of memory` | GPU memory exhausted | Reduce `batch_size`, enable gradient checkpointing, or use a larger GPU |
| `NCCL error: unhandled system error` | Network issue between workers | Check inter-node connectivity and firewall rules |
| `FileNotFoundError` in dataset versioning | Invalid path to dataset directory | Verify the path exists and is accessible |

## License

MIT
