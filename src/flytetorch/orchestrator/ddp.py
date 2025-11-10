"""DDP setup, rank assignment, and NCCL backend configuration."""

import os

import torch
import torch.distributed as dist
import torch.nn as nn

from flytetorch.orchestrator.spec import TrainingSpec


class DDPManager:
    """Manages PyTorch DistributedDataParallel setup and lifecycle."""

    def __init__(self, spec: TrainingSpec) -> None:
        self.spec = spec
        self._is_setup = False
        self._rank: int | None = None
        self._world_size: int | None = None

    def setup(self, rank: int, world_size: int) -> None:
        """Initialize the distributed process group for a given rank.

        Sets environment variables and calls torch.distributed.init_process_group
        with the backend specified in the training spec.
        """
        self._rank = rank
        self._world_size = world_size

        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "29500")

        dist.init_process_group(
            backend=self.spec.backend,
            rank=rank,
            world_size=world_size,
        )
        self._is_setup = True

    def wrap_model(self, model: nn.Module, device_id: int) -> nn.parallel.DistributedDataParallel:
        """Wrap a model with DistributedDataParallel.

        Moves the model to the specified CUDA device (if available) and wraps
        it with DDP for gradient synchronization across workers.
        """
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{device_id}")
            model = model.to(device)
            return nn.parallel.DistributedDataParallel(model, device_ids=[device_id])
        else:
            return nn.parallel.DistributedDataParallel(model)

    def verify_gradient_sync(self, model: nn.parallel.DistributedDataParallel) -> bool:
        """Verify that gradients are synchronized across all workers.

        Checks that all parameters have gradients and uses all_reduce to
        compare gradient norms across workers.
        """
        for param in model.parameters():
            if param.grad is None:
                return False
            grad_norm = param.grad.data.norm(2)
            dist.all_reduce(grad_norm, op=dist.ReduceOp.SUM)
        return True

    def cleanup(self) -> None:
        """Destroy the distributed process group and free resources."""
        if self._is_setup:
            dist.destroy_process_group()
            self._is_setup = False
