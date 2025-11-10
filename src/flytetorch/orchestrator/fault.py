"""OOM/NCCL error recovery and fault tolerance."""

from dataclasses import dataclass
from datetime import datetime, timezone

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
        self._spec = spec
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds
        self._fault_history: list[FaultEvent] = []

    def detect_fault(self, exception: Exception) -> FaultEvent:
        """Classify an exception as a fault event.

        Detects OOM errors (CUDA out of memory), NCCL communication failures,
        and timeout errors. Everything else is classified as unknown.
        """
        msg = str(exception).lower()
        timestamp = datetime.now(timezone.utc).isoformat()

        if "cuda out of memory" in msg or "out of memory" in msg:
            return FaultEvent(
                fault_type="oom",
                worker_rank=-1,
                timestamp=timestamp,
                message=str(exception),
                recoverable=True,
            )
        elif "nccl" in msg:
            return FaultEvent(
                fault_type="nccl",
                worker_rank=-1,
                timestamp=timestamp,
                message=str(exception),
                recoverable=True,
            )
        elif "timeout" in msg:
            return FaultEvent(
                fault_type="timeout",
                worker_rank=-1,
                timestamp=timestamp,
                message=str(exception),
                recoverable=True,
            )
        else:
            return FaultEvent(
                fault_type="unknown",
                worker_rank=-1,
                timestamp=timestamp,
                message=str(exception),
                recoverable=False,
            )

    def should_restart(self) -> bool:
        """Determine if the job should be restarted based on fault history.

        Returns True if retries remain and the last fault was recoverable.
        """
        if not self._fault_history:
            return False
        if self.retry_count >= self._max_retries:
            return False
        return self._fault_history[-1].recoverable

    def record_fault(self, event: FaultEvent) -> None:
        """Record a fault event to the history."""
        self._fault_history.append(event)

    def get_fault_history(self) -> list[FaultEvent]:
        """Return all recorded fault events."""
        return list(self._fault_history)

    @property
    def retry_count(self) -> int:
        """Number of restarts attempted so far."""
        return len(self._fault_history)
