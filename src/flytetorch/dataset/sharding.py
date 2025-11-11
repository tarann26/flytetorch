"""Dataset sharding for distributing data across workers."""
from dataclasses import dataclass

from flytetorch.common.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ShardInfo:
    """Metadata for a single data shard assigned to a worker."""

    worker_rank: int
    total_workers: int
    start_index: int
    end_index: int
    shard_size: int


class DatasetSharder:
    """Partitions datasets across distributed workers."""

    def __init__(self, num_workers: int) -> None:
        """Initialize the sharder for a given number of workers.

        Args:
            num_workers: Total number of distributed workers.

        Raises:
            ValueError: If num_workers < 1.
        """
        if num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        self._num_workers = num_workers

    def compute_shards(self, dataset_size: int) -> list[ShardInfo]:
        """Compute shard assignments for all workers.

        Distributes dataset_size items as evenly as possible. The first
        (dataset_size % num_workers) workers each get one extra item.

        Args:
            dataset_size: Total number of items in the dataset.

        Returns:
            List of ShardInfo, one per worker, covering all indices.
        """
        base_size = dataset_size // self._num_workers
        remainder = dataset_size % self._num_workers

        shards = []
        offset = 0
        for rank in range(self._num_workers):
            shard_size = base_size + (1 if rank < remainder else 0)
            shards.append(
                ShardInfo(
                    worker_rank=rank,
                    total_workers=self._num_workers,
                    start_index=offset,
                    end_index=offset + shard_size,
                    shard_size=shard_size,
                )
            )
            offset += shard_size

        return shards

    def get_shard_for_worker(self, dataset_size: int, worker_rank: int) -> ShardInfo:
        """Get the shard assignment for a specific worker.

        Args:
            dataset_size: Total number of items in the dataset.
            worker_rank: The rank of the worker (0-indexed).

        Returns:
            ShardInfo for the given worker.

        Raises:
            ValueError: If worker_rank >= num_workers or < 0.
        """
        if worker_rank < 0 or worker_rank >= self._num_workers:
            raise ValueError(
                f"worker_rank must be in [0, {self._num_workers}), got {worker_rank}"
            )
        return self.compute_shards(dataset_size)[worker_rank]

    def shard_file_list(self, file_paths: list[str]) -> list[list[str]]:
        """Partition a list of file paths across workers.

        Args:
            file_paths: List of file paths to distribute.

        Returns:
            List of lists, where index i contains files for worker i.
        """
        shards = self.compute_shards(len(file_paths))
        return [
            file_paths[shard.start_index : shard.end_index]
            for shard in shards
        ]
