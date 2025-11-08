# Task 3: TrainingSpec & Distributed Training Orchestrator

## System Overview

This task implements the core distributed training orchestration layer. The `TrainingSpec` dataclass provides a declarative interface for defining training jobs (model, dataset, hyperparameters, resource requirements). The DDP module handles PyTorch DistributedDataParallel setup including process group initialization, rank assignment, and NCCL backend configuration. The fault tolerance module detects OOM and NCCL errors and manages automatic restart logic. The Kubernetes module schedules training jobs as K8s pods with proper GPU resource requests. Together, these components transform a user's training specification into a running distributed training job.

## Files to Implement

### `src/flytetorch/orchestrator/spec.py`

**Responsibilities:**
- Define the `TrainingSpec` dataclass for declarative training job configuration
- Validate spec fields (e.g., num_workers > 0, valid backend choices)
- Serialize/deserialize specs to/from dictionaries (for YAML config loading)

**Public Interface:**
```python
from dataclasses import dataclass, field
from typing import Any

@dataclass
class ResourceRequirements:
    """Resource requirements for each training worker."""
    gpus: int = 1
    cpus: int = 4
    memory_gb: float = 16.0

@dataclass
class TrainingSpec:
    """Declarative specification for a distributed training job."""
    job_name: str
    model_name: str
    dataset_path: str
    num_workers: int
    backend: str = "nccl"  # "nccl", "gloo", or "mpi"
    batch_size: int = 32
    learning_rate: float = 0.001
    max_epochs: int = 100
    checkpoint_dir: str = "./checkpoints"
    resources: ResourceRequirements = field(default_factory=ResourceRequirements)
    extra_config: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate the training spec fields.

        Raises:
            ValueError: If any field has an invalid value.
        """
        ...

    def to_dict(self) -> dict[str, Any]:
        """Serialize the spec to a dictionary."""
        ...

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingSpec":
        """Create a TrainingSpec from a dictionary.

        Raises:
            ValueError: If required fields are missing or invalid.
        """
        ...
```

**Dependencies:**
- None (stdlib only)

**Example Usage:**
```python
spec = TrainingSpec(
    job_name="resnet-training",
    model_name="resnet50",
    dataset_path="/data/imagenet",
    num_workers=4,
    backend="nccl",
    batch_size=64,
)
spec.validate()
```

### `src/flytetorch/orchestrator/ddp.py`

**Responsibilities:**
- Initialize PyTorch distributed process groups
- Assign ranks to workers and configure NCCL backend
- Wrap a model with `DistributedDataParallel`
- Verify gradient synchronization across workers
- Clean up distributed resources on shutdown

**Public Interface:**
```python
import torch
import torch.nn as nn
from flytetorch.orchestrator.spec import TrainingSpec

class DDPManager:
    """Manages PyTorch DistributedDataParallel setup and lifecycle."""

    def __init__(self, spec: TrainingSpec) -> None:
        """Initialize DDP manager with a training spec."""
        ...

    def setup(self, rank: int, world_size: int) -> None:
        """Initialize the distributed process group for a given rank.

        Args:
            rank: The rank of the current process.
            world_size: Total number of processes.
        """
        ...

    def wrap_model(self, model: nn.Module, device_id: int) -> nn.parallel.DistributedDataParallel:
        """Wrap a model with DistributedDataParallel.

        Args:
            model: The PyTorch model to wrap.
            device_id: The local GPU device ID.

        Returns:
            The DDP-wrapped model.
        """
        ...

    def verify_gradient_sync(self, model: nn.parallel.DistributedDataParallel) -> bool:
        """Verify that gradients are synchronized across all workers.

        Returns:
            True if gradients are in sync, False otherwise.
        """
        ...

    def cleanup(self) -> None:
        """Destroy the distributed process group and free resources."""
        ...
```

**Dependencies:**
- `torch`, `torch.distributed`, `torch.nn` (external: PyTorch)
- `flytetorch.orchestrator.spec.TrainingSpec` (internal: this task)
- `flytetorch.common.logging.get_logger` (internal: task-2)

**Example Usage:**
```python
manager = DDPManager(spec)
manager.setup(rank=0, world_size=4)
ddp_model = manager.wrap_model(model, device_id=0)
synced = manager.verify_gradient_sync(ddp_model)
manager.cleanup()
```

### `src/flytetorch/orchestrator/fault.py`

**Responsibilities:**
- Detect OOM errors from CUDA and NCCL communication failures
- Implement automatic restart logic with configurable retry count and backoff
- Log fault events with structured context for debugging
- Track fault history for a given job

**Public Interface:**
```python
from dataclasses import dataclass
from flytetorch.orchestrator.spec import TrainingSpec

@dataclass
class FaultEvent:
    """Record of a fault occurrence."""
    fault_type: str  # "oom", "nccl", "timeout", "unknown"
    worker_rank: int
    timestamp: str
    message: str
    recoverable: bool

class FaultHandler:
    """Handles fault detection and automatic restart for training jobs."""

    def __init__(self, spec: TrainingSpec, max_retries: int = 3, backoff_seconds: float = 10.0) -> None:
        ...

    def detect_fault(self, exception: Exception) -> FaultEvent:
        """Classify an exception as a fault event.

        Args:
            exception: The caught exception to classify.

        Returns:
            A FaultEvent describing the fault.
        """
        ...

    def should_restart(self) -> bool:
        """Determine if the job should be restarted based on fault history.

        Returns:
            True if retries remain and last fault was recoverable.
        """
        ...

    def record_fault(self, event: FaultEvent) -> None:
        """Record a fault event to the history."""
        ...

    def get_fault_history(self) -> list[FaultEvent]:
        """Return all recorded fault events."""
        ...

    @property
    def retry_count(self) -> int:
        """Number of restarts attempted so far."""
        ...
```

**Dependencies:**
- `flytetorch.orchestrator.spec.TrainingSpec` (internal: this task)
- `flytetorch.common.logging.get_logger` (internal: task-2)

**Example Usage:**
```python
handler = FaultHandler(spec, max_retries=3)
try:
    train()
except Exception as e:
    event = handler.detect_fault(e)
    handler.record_fault(event)
    if handler.should_restart():
        restart_training()
```

### `src/flytetorch/orchestrator/k8s.py`

**Responsibilities:**
- Create Kubernetes Job manifests from a `TrainingSpec`
- Submit training jobs to a K8s cluster via the Python `kubernetes` client
- Monitor job status (running, succeeded, failed)
- Delete/clean up completed or failed jobs

**Public Interface:**
```python
from flytetorch.orchestrator.spec import TrainingSpec

class K8sScheduler:
    """Schedules and manages training jobs on Kubernetes."""

    def __init__(self, namespace: str = "default", kubeconfig: str | None = None) -> None:
        """Initialize the K8s scheduler.

        Args:
            namespace: Kubernetes namespace for training jobs.
            kubeconfig: Path to kubeconfig file. Uses in-cluster config if None.
        """
        ...

    def create_job_manifest(self, spec: TrainingSpec) -> dict:
        """Generate a Kubernetes Job manifest from a TrainingSpec.

        Args:
            spec: The training specification.

        Returns:
            A K8s Job manifest as a dictionary.
        """
        ...

    def submit_job(self, spec: TrainingSpec) -> str:
        """Submit a training job to the K8s cluster.

        Args:
            spec: The training specification.

        Returns:
            The job name/ID.
        """
        ...

    def get_job_status(self, job_name: str) -> str:
        """Get the current status of a submitted job.

        Args:
            job_name: The Kubernetes job name.

        Returns:
            Status string: "pending", "running", "succeeded", "failed", "unknown".
        """
        ...

    def delete_job(self, job_name: str) -> None:
        """Delete a job and its pods from the cluster."""
        ...
```

**Dependencies:**
- `kubernetes` (external package)
- `flytetorch.orchestrator.spec.TrainingSpec` (internal: this task)
- `flytetorch.common.logging.get_logger` (internal: task-2)

**Example Usage:**
```python
scheduler = K8sScheduler(namespace="ml-training")
job_name = scheduler.submit_job(spec)
status = scheduler.get_job_status(job_name)
```

## Dependency Contracts (Read-Only)

These interfaces are imported but NOT implemented by this task:

### From task-2: `src/flytetorch/common/logging.py`

```python
def get_logger(name: str) -> structlog.BoundLogger:
    """Return a structlog logger bound with the given name."""
    ...
```

### From task-2: `src/flytetorch/common/config.py`

```python
def load_config(path: Path, required_keys: list[str] | None = None) -> dict[str, Any]:
    """Load a YAML configuration file and validate required keys."""
    ...
```

## Test Expectations

### Unit Tests
Tests should verify:

#### TrainingSpec (`test_spec.py`)
- [ ] `test_training_spec_defaults`: Creating a `TrainingSpec` with only required fields uses correct defaults (backend="nccl", batch_size=32, etc.)
- [ ] `test_training_spec_validate_valid`: A valid spec passes `validate()` without raising
- [ ] `test_training_spec_validate_invalid_workers`: `num_workers=0` raises `ValueError`
- [ ] `test_training_spec_validate_invalid_backend`: `backend="invalid"` raises `ValueError`
- [ ] `test_training_spec_to_dict`: `to_dict()` returns a dict with all fields including nested `resources`
- [ ] `test_training_spec_from_dict`: `from_dict()` reconstructs a `TrainingSpec` from a dict
- [ ] `test_training_spec_from_dict_missing_required`: Missing `job_name` in dict raises `ValueError`
- [ ] `test_resource_requirements_defaults`: Default `ResourceRequirements` has gpus=1, cpus=4, memory_gb=16.0

#### DDPManager (`test_ddp.py`)
- [ ] `test_ddp_manager_init`: `DDPManager(spec)` stores the spec and initializes in non-setup state
- [ ] `test_ddp_manager_setup_calls_init_process_group`: `setup(rank=0, world_size=4)` calls `torch.distributed.init_process_group` with correct args
- [ ] `test_ddp_manager_wrap_model`: `wrap_model(model, device_id=0)` returns a `DistributedDataParallel` instance
- [ ] `test_ddp_manager_cleanup_destroys_process_group`: `cleanup()` calls `torch.distributed.destroy_process_group()`
- [ ] `test_fault_detect_oom`: `detect_fault(RuntimeError("CUDA out of memory"))` returns a FaultEvent with `fault_type="oom"`
- [ ] `test_fault_detect_nccl`: `detect_fault(RuntimeError("NCCL error"))` returns FaultEvent with `fault_type="nccl"`
- [ ] `test_fault_detect_unknown`: `detect_fault(ValueError("something"))` returns FaultEvent with `fault_type="unknown"`
- [ ] `test_fault_should_restart_within_retries`: After 1 fault with max_retries=3, `should_restart()` returns `True`
- [ ] `test_fault_should_not_restart_exceeded`: After 3 faults with max_retries=3, `should_restart()` returns `False`
- [ ] `test_fault_history_tracking`: Recording 2 faults results in `get_fault_history()` returning list of length 2
- [ ] `test_k8s_create_job_manifest`: `create_job_manifest(spec)` returns a dict with kind="Job", correct metadata, and GPU resource requests
- [ ] `test_k8s_submit_job`: `submit_job(spec)` calls the K8s batch API to create a job (mocked)
- [ ] `test_k8s_get_job_status`: `get_job_status("job-123")` returns a valid status string (mocked)

### Test Data Requirements
- Sample `TrainingSpec` instances with various configurations
- Mock PyTorch distributed calls (no actual GPU needed)
- Mock Kubernetes API client responses

### Mocking Requirements
- `torch.distributed.init_process_group` — mock to avoid needing actual distributed runtime
- `torch.distributed.destroy_process_group` — mock cleanup
- `torch.nn.parallel.DistributedDataParallel` — mock wrapping
- `kubernetes.client.BatchV1Api` — mock all K8s API calls
- `kubernetes.config.load_kube_config` / `load_incluster_config` — mock config loading
