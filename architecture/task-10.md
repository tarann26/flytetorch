# Task 10: Documentation & ADRs

## System Overview

This task creates the project documentation, including architectural decision records (ADRs) and the main README. The ADRs document key technical choices made in the project: why GCP was chosen as the target cloud, why PyTorch native DDP was chosen over Horovod, why the project uses Python-only without C++ extensions, and considerations for autonomous driving dataset formats. The README provides setup instructions, CLI usage examples, architecture overview, and contribution guidelines. These documents make the project accessible and explain the reasoning behind design decisions.

## Files to Implement

### `docs/decisions/001-cloud-provider.md`

**Responsibilities:**
- Document the decision to target GCP as primary cloud provider
- Explain TPU support advantages and GKE for Kubernetes
- Discuss how to adapt for AWS EKS or Azure AKS
- Follow ADR format (Context, Decision, Consequences)

**Public Interface:**
```markdown
# ADR 001: Cloud Provider Selection

## Status
Accepted

## Context
{Why a cloud provider choice was needed}

## Decision
{GCP chosen for TPU support and GKE integration}

## Consequences
{What this means for deployment, how to adapt for other clouds}
```

**Dependencies:**
- Knowledge of orchestrator architecture (task-3)

### `docs/decisions/002-ddp-over-horovod.md`

**Responsibilities:**
- Document choice of PyTorch native DDP over Horovod
- Compare DDP and Horovod on complexity, performance, community support
- Explain when Horovod might still be preferable

**Public Interface:**
```markdown
# ADR 002: PyTorch Native DDP over Horovod

## Status
Accepted

## Context
## Decision
## Consequences
```

**Dependencies:**
- Knowledge of DDP implementation (task-3)

### `docs/decisions/003-python-only.md`

**Responsibilities:**
- Document the decision to avoid C++ extensions
- Discuss Python-only trade-offs for data loading performance
- Explain when C++ extensions would be justified

**Public Interface:**
```markdown
# ADR 003: Python-Only Implementation

## Status
Accepted

## Context
## Decision
## Consequences
```

**Dependencies:**
- Knowledge of dataset pipeline performance (task-6)

### `docs/decisions/004-dataset-formats.md`

**Responsibilities:**
- Document considerations for autonomous driving dataset formats
- Cover nuScenes, Waymo Open Dataset, and KITTI formats
- Explain the current generic approach and format-specific extensions

**Public Interface:**
```markdown
# ADR 004: Dataset Format Considerations

## Status
Accepted

## Context
## Decision
## Consequences
```

**Dependencies:**
- Knowledge of dataset versioning and sharding (task-6)

### `README.md`

**Responsibilities:**
- Provide project overview and motivation
- Document installation and setup instructions
- Show CLI usage examples for all subcommands
- Include architecture diagram or overview
- List dependencies and requirements
- Link to ADRs for design decisions

**Public Interface:**
```markdown
# FlyteTorch

Distributed ML Training Orchestration Platform

## Features
## Quick Start
## Installation
## CLI Usage
## Architecture
## Development
## Design Decisions
## License
```

**Dependencies:**
- All modules (tasks 1-8) for accurate documentation

## Dependency Contracts (Read-Only)

These interfaces are referenced but NOT implemented by this task:

### From task-3: Orchestrator architecture

```
TrainingSpec → DDPManager → K8sScheduler
FaultHandler monitors for OOM/NCCL errors
```

### From task-4: Profiler architecture

```
TrainingProfiler → PrometheusMetrics
ProfileAnalyzer classifies bottlenecks
```

### From task-5: Evaluation architecture

```
BenchmarkRunner → ModelComparator → EvaluationReport
```

### From task-6: Dataset architecture

```
DatasetSharder → DatasetCache → DatasetVersioner
```

### From task-7: CLI interface

```bash
flytetorch train --spec config.yaml
flytetorch profile <job-id>
flytetorch evaluate --checkpoint model.pt --benchmark bench.yaml
flytetorch dataset --config dataset.yaml
flytetorch status <job-name>
```

## Test Expectations

### Unit Tests
Tests should verify:
- [ ] `test_readme_exists`: `README.md` exists and is non-empty
- [ ] `test_readme_has_installation`: README contains "Installation" or "Quick Start" section
- [ ] `test_readme_has_cli_usage`: README contains CLI usage examples for each subcommand
- [ ] `test_adr_001_exists`: `docs/decisions/001-cloud-provider.md` exists with Status, Context, Decision, Consequences sections
- [ ] `test_adr_002_exists`: `docs/decisions/002-ddp-over-horovod.md` exists with ADR sections
- [ ] `test_adr_003_exists`: `docs/decisions/003-python-only.md` exists with ADR sections
- [ ] `test_adr_004_exists`: `docs/decisions/004-dataset-formats.md` exists with ADR sections
- [ ] `test_adrs_follow_format`: Each ADR has ## Status, ## Context, ## Decision, ## Consequences headers

### Test Data Requirements
- No external test data — tests verify file existence and content structure

### Mocking Requirements
- No mocking needed — pure file content validation
