# FlyteTorch

## Concept

FlyteTorch is a distributed ML training orchestration platform that manages the lifecycle of PyTorch training jobs across Kubernetes clusters. It provides a Python SDK and CLI for defining training workflows, automatically handles distributed data-parallel training setup, monitors GPU utilization and training metrics in real-time, and evaluates model checkpoints against configurable benchmarks. The system addresses the exact bottlenecks described in autonomous driving ML pipelines: slow dataset preparation, unreliable distributed training, and manual model evaluation.

## Why This Fits the Role

This project directly mirrors the Woven by Toyota Behavior team's work: building ML infrastructure that accelerates model iteration for autonomous driving engineers. It demonstrates:

- **Python + PyTorch systems engineering** — not training models, but orchestrating their training at scale
- **Kubernetes-native design** — training jobs are scheduled as K8s pods with proper resource management
- **Pipeline observability** — built-in profiling, structured logging, and telemetry for debugging distributed training failures
- **MLOps tooling** — the exact category of tools the team builds for Autonomy ML engineers
- **Benchmarking focus** — systematic validation of training improvements, a core responsibility listed in the JD

## Key Features

### 1. Distributed Training Orchestrator
A Python library that wraps PyTorch DistributedDataParallel (DDP) setup into a declarative configuration. Instead of manually managing `torch.distributed.init_process_group`, rank assignment, and NCCL backends, users define a `TrainingSpec` dataclass and the orchestrator handles worker coordination, fault tolerance (automatic restart on OOM/NCCL errors), and gradient synchronization verification.

### 2. Training Pipeline Profiler
A lightweight profiler that instruments PyTorch training loops to identify bottlenecks in data loading, forward/backward pass, gradient sync, and checkpoint I/O. Produces structured telemetry (JSON + Prometheus-compatible metrics) that pinpoints whether a training job is compute-bound, I/O-bound, or communication-bound. Includes a CLI command (`flytetorch profile <job-id>`) for post-hoc analysis.

### 3. Model Evaluation Pipeline
An automated evaluation system that triggers when a new checkpoint is saved. Runs configurable benchmark suites (latency, accuracy, memory footprint) against evaluation datasets, compares results to baseline metrics, and produces pass/fail reports. Supports A/B comparison between model versions with statistical significance testing.

### 4. Dataset Pipeline Manager
Handles dataset sharding, preprocessing, and caching for distributed training. Automatically partitions datasets across workers, manages a shared cache layer to avoid redundant preprocessing, and tracks dataset versions with content-addressable hashing. Optimized for the large-scale perception datasets (images, point clouds) common in autonomous driving.

## Keyword Coverage Report

### Tier 1 — Core Architecture
| Keyword | Integration | Justification |
|---------|------------|---------------|
| Python | Primary language | Entire codebase is Python; SDK, CLI, and orchestration logic |
| PyTorch | Core dependency | Training orchestration wraps PyTorch DDP, profiler instruments PyTorch hooks |
| PyTorch Distributed | Deep integration | Orchestrator manages `torch.distributed` process groups, NCCL backends, rank assignment |
| Kubernetes | Runtime target | Training jobs deploy as K8s Jobs/Pods; uses Python K8s client for scheduling |
| Docker | Containerization | Training images built with Docker; multi-stage builds for minimal GPU images |

### Tier 2 — Surface Integration
| Keyword | Integration | File/Config Type |
|---------|------------|-----------------|
| Airflow/Flyte | Workflow DAGs | `workflows/` directory with Flyte task definitions for pipeline orchestration |
| Git | Version control | `.gitignore`, branching strategy, dataset version tracking |
| Benchmarking | Evaluation suite | `benchmarks/` directory with configurable benchmark configs (YAML) |
| Logging/Telemetry | Observability | Structured JSON logging, Prometheus metrics endpoint in profiler |
| CI/CD | GitHub Actions | `.github/workflows/` with test, lint, build-image pipelines |
| Integration tests | Platform stability | `tests/integration/` with K8s-in-Docker test harness |

### Tier 3 — Documentation Only (ADRs)
| Keyword | ADR Topic |
|---------|-----------|
| AWS/GCP/Azure | ADR: Cloud provider selection — why GCP chosen for TPU support, how to adapt for AWS EKS |
| Horovod | ADR: Distributed training framework — why PyTorch native DDP chosen over Horovod for simplicity |
| C++ | ADR: Performance-critical components — where C++ extensions would improve data loading, current Python-only trade-offs |
| Autonomous driving datasets | ADR: Dataset format support — nuScenes, Waymo Open Dataset, KITTI format considerations |

### Not Covered
| Keyword | Reason |
|---------|--------|
| Arene (Toyota platform) | Proprietary internal platform; cannot meaningfully replicate |
| Woven City | Physical test facility; not relevant to software demonstration |
| AD/ADAS algorithms | Role is infrastructure, not algorithm development; intentionally excluded |
