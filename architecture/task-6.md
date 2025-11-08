# Task 6: Dataset Pipeline Manager

## System Overview

This task implements the dataset pipeline manager, which handles dataset sharding, caching, and versioning for distributed training. The sharding module partitions datasets across distributed workers to ensure even distribution and no data overlap. The cache module provides a Redis-backed shared cache layer that eliminates redundant preprocessing across workers. The versioning module implements content-addressable hashing for tracking dataset versions, ensuring reproducibility and efficient storage. These components are essential for managing the large-scale perception datasets (images, point clouds) used in autonomous driving training pipelines.

## Files to Implement

### `src/flytetorch/dataset/sharding.py`

**Responsibilities:**
- Partition datasets evenly across distributed training workers
- Support index-based and file-based sharding strategies
- Handle uneven division (remainder distribution)
- Provide shard metadata (indices, counts, offsets)

**Public Interface:**
```python
from dataclasses import dataclass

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
        ...

    def compute_shards(self, dataset_size: int) -> list[ShardInfo]:
        """Compute shard assignments for all workers.

        Args:
            dataset_size: Total number of items in the dataset.

        Returns:
            List of ShardInfo, one per worker, covering all indices.
        """
        ...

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
        ...

    def shard_file_list(self, file_paths: list[str]) -> list[list[str]]:
        """Partition a list of file paths across workers.

        Args:
            file_paths: List of file paths to distribute.

        Returns:
            List of lists, where index i contains files for worker i.
        """
        ...
```

**Dependencies:**
- `flytetorch.common.logging.get_logger` (internal: task-2)

**Example Usage:**
```python
sharder = DatasetSharder(num_workers=4)
shards = sharder.compute_shards(dataset_size=1000)
# [ShardInfo(rank=0, start=0, end=250, size=250), ShardInfo(rank=1, start=250, end=500, size=250), ...]

worker_shard = sharder.get_shard_for_worker(dataset_size=1000, worker_rank=2)
```

### `src/flytetorch/dataset/cache.py`

**Responsibilities:**
- Provide a Redis-backed shared cache for preprocessed data
- Support get/set/delete operations with optional TTL
- Handle connection failures gracefully (log and bypass cache)
- Support cache key namespacing for different datasets

**Public Interface:**
```python
from typing import Any

class DatasetCache:
    """Redis-backed shared cache for preprocessed dataset items."""

    def __init__(self, redis_url: str = "redis://localhost:6379", namespace: str = "flytetorch") -> None:
        """Initialize the cache with a Redis connection.

        Args:
            redis_url: Redis connection URL.
            namespace: Key namespace prefix for cache isolation.
        """
        ...

    def get(self, key: str) -> bytes | None:
        """Retrieve a cached item by key.

        Args:
            key: Cache key (will be prefixed with namespace).

        Returns:
            Cached bytes or None if not found/cache unavailable.
        """
        ...

    def set(self, key: str, value: bytes, ttl_seconds: int | None = None) -> bool:
        """Store an item in the cache.

        Args:
            key: Cache key.
            value: Bytes to cache.
            ttl_seconds: Optional time-to-live in seconds.

        Returns:
            True if stored successfully, False on failure.
        """
        ...

    def delete(self, key: str) -> bool:
        """Delete an item from the cache.

        Returns:
            True if deleted, False if not found or failure.
        """
        ...

    def exists(self, key: str) -> bool:
        """Check if a key exists in the cache."""
        ...

    def clear_namespace(self) -> int:
        """Delete all keys in the current namespace.

        Returns:
            Number of keys deleted.
        """
        ...
```

**Dependencies:**
- `redis` (external package)
- `flytetorch.common.logging.get_logger` (internal: task-2)

**Example Usage:**
```python
cache = DatasetCache(redis_url="redis://localhost:6379", namespace="imagenet-v2")
cache.set("sample-0001", preprocessed_bytes, ttl_seconds=3600)
data = cache.get("sample-0001")
```

### `src/flytetorch/dataset/versioning.py`

**Responsibilities:**
- Compute content-addressable hashes for dataset files and directories
- Track dataset versions based on content hashes
- Compare versions to detect changes
- Generate version manifests listing all files and their hashes

**Public Interface:**
```python
from dataclasses import dataclass
from pathlib import Path

@dataclass
class FileHash:
    """Hash information for a single file."""
    path: str
    hash: str  # SHA-256 hex digest
    size_bytes: int

@dataclass
class DatasetVersion:
    """Version information for a dataset."""
    version_hash: str  # Combined hash of all file hashes
    file_hashes: list[FileHash]
    total_size_bytes: int
    num_files: int

class DatasetVersioner:
    """Content-addressable hashing for dataset versioning."""

    def __init__(self, algorithm: str = "sha256") -> None:
        """Initialize with a hash algorithm.

        Args:
            algorithm: Hash algorithm name (default "sha256").
        """
        ...

    def hash_file(self, file_path: Path) -> FileHash:
        """Compute the content hash of a single file.

        Args:
            file_path: Path to the file.

        Returns:
            FileHash with path, hash, and size.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        ...

    def hash_directory(self, dir_path: Path) -> DatasetVersion:
        """Compute a version hash for an entire directory.

        Args:
            dir_path: Path to the dataset directory.

        Returns:
            DatasetVersion with combined hash and per-file details.
        """
        ...

    def versions_match(self, version_a: DatasetVersion, version_b: DatasetVersion) -> bool:
        """Check if two dataset versions have the same content.

        Returns:
            True if version hashes match.
        """
        ...

    def get_changed_files(self, version_a: DatasetVersion, version_b: DatasetVersion) -> list[str]:
        """List files that differ between two versions.

        Returns:
            List of file paths that have different hashes.
        """
        ...
```

**Dependencies:**
- `hashlib` (stdlib)
- `pathlib` (stdlib)
- `flytetorch.common.logging.get_logger` (internal: task-2)

**Example Usage:**
```python
versioner = DatasetVersioner()
version = versioner.hash_directory(Path("/data/imagenet"))
print(version.version_hash)  # "a3f2b1c..."
print(version.num_files)  # 1281167

# Check if dataset changed
new_version = versioner.hash_directory(Path("/data/imagenet"))
if not versioner.versions_match(version, new_version):
    changed = versioner.get_changed_files(version, new_version)
    print(f"Changed files: {changed}")
```

## Dependency Contracts (Read-Only)

These interfaces are imported but NOT implemented by this task:

### From task-2: `src/flytetorch/common/logging.py`

```python
def get_logger(name: str) -> structlog.BoundLogger:
    """Return a structlog logger bound with the given name."""
    ...
```

## Test Expectations

### Unit Tests
Tests should verify:

#### DatasetSharder
- [ ] `test_sharder_init_valid`: `DatasetSharder(num_workers=4)` creates sharder without error
- [ ] `test_sharder_init_invalid`: `DatasetSharder(num_workers=0)` raises `ValueError`
- [ ] `test_compute_shards_even_split`: 1000 items across 4 workers → 4 shards of size 250 each
- [ ] `test_compute_shards_uneven_split`: 10 items across 3 workers → shards of size 4, 3, 3 (remainder distributed)
- [ ] `test_compute_shards_covers_all_indices`: All indices 0..dataset_size-1 are covered exactly once across all shards
- [ ] `test_get_shard_for_worker_valid`: `get_shard_for_worker(1000, 2)` returns shard for rank 2
- [ ] `test_get_shard_for_worker_invalid_rank`: `get_shard_for_worker(1000, 5)` with 4 workers raises `ValueError`
- [ ] `test_shard_file_list`: 10 files across 3 workers → 3 lists with combined length of 10
- [ ] `test_shard_file_list_empty`: Empty file list → all empty sublists

#### DatasetCache
- [ ] `test_cache_set_and_get`: After `set("key", b"data")`, `get("key")` returns `b"data"`
- [ ] `test_cache_get_missing_key`: `get("nonexistent")` returns `None`
- [ ] `test_cache_delete`: After `set("key", b"data")` then `delete("key")`, `get("key")` returns `None`
- [ ] `test_cache_exists`: After `set("key", b"data")`, `exists("key")` returns `True`
- [ ] `test_cache_exists_missing`: `exists("nonexistent")` returns `False`
- [ ] `test_cache_namespace_isolation`: Two caches with different namespaces don't share keys
- [ ] `test_cache_connection_failure_graceful`: When Redis is unavailable, `get()` returns `None` and `set()` returns `False` (no exception raised)

#### DatasetVersioner
- [ ] `test_hash_file_returns_filehash`: `hash_file(path)` returns `FileHash` with non-empty hash string and correct size
- [ ] `test_hash_file_deterministic`: Same file content → same hash on repeated calls
- [ ] `test_hash_file_not_found`: `hash_file(Path("nonexistent"))` raises `FileNotFoundError`
- [ ] `test_hash_directory_returns_version`: `hash_directory(dir_path)` returns `DatasetVersion` with correct `num_files`
- [ ] `test_hash_directory_deterministic`: Same directory content → same `version_hash`
- [ ] `test_versions_match_same_content`: Two versions of identical directories return `True`
- [ ] `test_versions_match_different_content`: Two versions of different directories return `False`
- [ ] `test_get_changed_files_detects_changes`: After modifying one file, `get_changed_files()` returns that file's path
- [ ] `test_get_changed_files_no_changes`: Identical versions → empty list

### Test Data Requirements
- Temporary files and directories via `tmp_path` fixture
- Small test files with known content (e.g., `b"hello world"`) for deterministic hash verification
- Known SHA-256 hash of `b"hello world"` = `"b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"`

### Mocking Requirements
- `redis.Redis` — mock Redis client for cache tests (use `unittest.mock` or `fakeredis`)
- No actual Redis server needed for unit tests
- File system tests use real `tmp_path` directories — no mocking needed
