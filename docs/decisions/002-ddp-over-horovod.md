# ADR 002: PyTorch Native DDP over Horovod

## Status

Accepted

## Context

FlyteTorch needs a distributed training strategy to coordinate gradient synchronization across multiple GPUs and nodes. The two leading approaches for PyTorch distributed training are:

1. **PyTorch DistributedDataParallel (DDP)** — PyTorch's built-in module that wraps a model and handles all-reduce gradient synchronization using the NCCL backend.
2. **Horovod** — Uber's distributed training framework that provides a higher-level API on top of MPI/NCCL for gradient averaging, supporting PyTorch, TensorFlow, and other frameworks.

Key evaluation criteria: integration complexity, performance, community support, fault tolerance extensibility, and long-term maintenance burden.

## Decision

We chose **PyTorch native DDP** (`torch.nn.parallel.DistributedDataParallel`) with the NCCL backend as the distributed training strategy.

Rationale:

- **Native integration** — DDP is part of PyTorch itself, meaning it evolves in lockstep with PyTorch releases. There is no risk of version incompatibility between the distributed layer and the core framework.
- **NCCL backend** — DDP uses NCCL directly for GPU-to-GPU communication. Horovod also uses NCCL under the hood, so the raw communication performance is equivalent, but DDP avoids an additional abstraction layer.
- **No MPI dependency** — Horovod requires MPI (typically OpenMPI) to be installed and correctly configured on every node. DDP uses `torch.distributed` rendezvous (TCP or etcd-based), which is simpler to manage in Kubernetes environments where MPI daemon sets add operational complexity.
- **Overlap of computation and communication** — DDP's bucketed all-reduce overlaps gradient communication with backward pass computation by default. This is a built-in optimization that requires no additional configuration.
- **Community momentum** — PyTorch's distributed training documentation and tutorials focus on DDP. Most new distributed features (FSDP, tensor parallelism) build on top of DDP's communication primitives.

## Consequences

### Positive

- Simpler dependency graph: no MPI installation required in training containers.
- The `orchestrator/ddp.py` module directly calls `torch.distributed.init_process_group` and wraps models with `DistributedDataParallel`, keeping the codebase close to standard PyTorch patterns.
- Easier onboarding for engineers familiar with PyTorch but not Horovod's `hvd.init()` / `hvd.DistributedOptimizer` API.
- Fault tolerance hooks (detecting NCCL timeouts, OOM errors) integrate naturally with PyTorch's process group error handling.

### Negative

- **Multi-framework support** — If FlyteTorch ever needs to orchestrate TensorFlow or JAX training alongside PyTorch, Horovod's framework-agnostic API would have been advantageous. This is unlikely given the project's PyTorch-only scope.
- **Elastic training** — Horovod supports elastic training (adding/removing workers mid-job) via `horovodrun --elastic`. PyTorch's `torch.distributed.elastic` (torchrun) provides similar functionality but is less mature. FlyteTorch's fault tolerance currently restarts the full job rather than elastically resizing.

### When to reconsider

Horovod may be preferable if:
- The project expands to support TensorFlow or mixed-framework pipelines
- Elastic training (dynamic worker scaling) becomes a hard requirement
- An existing infrastructure already has MPI configured and teams are familiar with Horovod patterns
