# FlyteTorch — Implementation Plan

## Task 1: Project Scaffolding & Dev Environment
**Depends on:** None
**Description:** Create the full directory structure from the spec. Set up `pyproject.toml` with all core and dev dependencies. Create virtual environment, install deps, and verify `pytest` and `ruff` run cleanly. Add `__init__.py` files for all packages.
**Deliverables:**
- Complete directory tree (`src/flytetorch/`, `tests/`, `workflows/`, `benchmarks/`, `docs/decisions/`)
- `pyproject.toml` with all dependencies and `[project.scripts]` entrypoint
- All `__init__.py` files
- Working virtualenv with deps installed

## Task 2: Common Utilities — Logging & Config
**Depends on:** Task 1
**Description:** Implement `common/logging.py` (structlog JSON configuration) and `common/config.py` (YAML config loading with validation). These are foundational utilities used by every other module.
**Deliverables:**
- `src/flytetorch/common/logging.py` — structlog setup with JSON output
- `src/flytetorch/common/config.py` — YAML config loader
- `tests/unit/test_common.py` — unit tests for both modules

## Task 3: TrainingSpec & Distributed Training Orchestrator
**Depends on:** Task 2
**Description:** Build the `TrainingSpec` dataclass in `orchestrator/spec.py`. Implement DDP setup logic in `orchestrator/ddp.py` (process group init, rank assignment, NCCL backend config). Implement fault tolerance in `orchestrator/fault.py` (OOM/NCCL error detection and auto-restart). Add K8s job scheduling in `orchestrator/k8s.py`.
**Deliverables:**
- `src/flytetorch/orchestrator/spec.py` — TrainingSpec dataclass
- `src/flytetorch/orchestrator/ddp.py` — DDP setup, rank assignment, NCCL config
- `src/flytetorch/orchestrator/fault.py` — fault tolerance / auto-restart logic
- `src/flytetorch/orchestrator/k8s.py` — Kubernetes job scheduling
- `tests/unit/test_spec.py`, `tests/unit/test_ddp.py`

## Task 4: Training Pipeline Profiler
**Depends on:** Task 2
**Description:** Implement PyTorch hook instrumentation in `profiler/hooks.py` to measure data loading, forward/backward pass, gradient sync, and checkpoint I/O. Define Prometheus metrics in `profiler/metrics.py`. Build post-hoc bottleneck analyzer in `profiler/analyzer.py`. Create `prometheus.yml` scrape config.
**Deliverables:**
- `src/flytetorch/profiler/hooks.py` — PyTorch hook instrumentation
- `src/flytetorch/profiler/metrics.py` — Prometheus metric definitions
- `src/flytetorch/profiler/analyzer.py` — bottleneck analysis
- `prometheus.yml` — Prometheus scrape configuration
- `tests/unit/test_profiler.py`

## Task 5: Model Evaluation Pipeline
**Depends on:** Task 2
**Description:** Build the benchmark execution engine in `evaluation/runner.py`. Implement A/B comparison with statistical significance testing (scipy) in `evaluation/comparator.py`. Add pass/fail report generation in `evaluation/report.py`. Create default benchmark config in `benchmarks/default.yaml`.
**Deliverables:**
- `src/flytetorch/evaluation/runner.py` — benchmark execution engine
- `src/flytetorch/evaluation/comparator.py` — A/B comparison with significance tests
- `src/flytetorch/evaluation/report.py` — report generation
- `benchmarks/default.yaml` — default benchmark suite config
- `tests/unit/test_evaluation.py`

## Task 6: Dataset Pipeline Manager
**Depends on:** Task 2
**Description:** Implement dataset sharding across distributed workers in `dataset/sharding.py`. Build Redis-backed shared cache layer in `dataset/cache.py`. Add content-addressable hashing for dataset versioning in `dataset/versioning.py`.
**Deliverables:**
- `src/flytetorch/dataset/sharding.py` — dataset partitioning
- `src/flytetorch/dataset/cache.py` — Redis-backed shared cache
- `src/flytetorch/dataset/versioning.py` — content-addressable hashing
- `tests/unit/test_dataset.py`

## Task 7: CLI Entrypoint
**Depends on:** Tasks 3, 4, 5, 6
**Description:** Wire up the Click CLI in `cli/main.py` with subcommands: `train`, `profile`, `evaluate`, `dataset`, `status`. Each subcommand delegates to the corresponding module. Register the `flytetorch` entrypoint in `pyproject.toml`.
**Deliverables:**
- `src/flytetorch/cli/main.py` — Click CLI with all subcommands
- Updated `pyproject.toml` `[project.scripts]` if needed
- CLI smoke tests

## Task 8: Flyte Workflow Definitions & Docker
**Depends on:** Tasks 3, 4, 5
**Description:** Define Flyte tasks and workflows in `workflows/training_pipeline.py` that compose training, profiling, and evaluation into an end-to-end pipeline. Create `Dockerfile` (multi-stage GPU build) and `docker-compose.yml` (local dev: Redis, Prometheus).
**Deliverables:**
- `workflows/training_pipeline.py` — Flyte task/workflow definitions
- `Dockerfile` — multi-stage GPU build
- `docker-compose.yml` — local dev services

## Task 9: CI Pipeline & Integration Tests
**Depends on:** Tasks 7, 8
**Description:** Create GitHub Actions CI workflow (`.github/workflows/ci.yml`) for linting (ruff, mypy), unit tests, and Docker image build. Add K8s-in-Docker integration test harness in `tests/integration/test_k8s_training.py`.
**Deliverables:**
- `.github/workflows/ci.yml` — CI pipeline
- `tests/integration/test_k8s_training.py` — integration test harness

## Task 10: Documentation & ADRs
**Depends on:** Tasks 3, 6
**Description:** Write architectural decision records covering cloud provider choice (GCP), DDP over Horovod rationale, Python-only approach, and dataset format considerations. Add project README with setup instructions, CLI usage, and architecture overview.
**Deliverables:**
- `docs/decisions/001-cloud-provider.md`
- `docs/decisions/002-ddp-over-horovod.md`
- `docs/decisions/003-python-only.md`
- `docs/decisions/004-dataset-formats.md`
- `README.md`
