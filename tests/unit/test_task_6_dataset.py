"""Tests for dataset pipeline manager: sharding, cache, and versioning."""
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from flytetorch.dataset.sharding import DatasetSharder, ShardInfo
from flytetorch.dataset.cache import DatasetCache
from flytetorch.dataset.versioning import DatasetVersioner, FileHash, DatasetVersion


# ─────────────────────────────────────────────────────────
# DatasetSharder Tests
# ─────────────────────────────────────────────────────────


class TestDatasetSharder:
    def test_sharder_init_valid(self):
        """DatasetSharder(num_workers=4) creates sharder without error."""
        sharder = DatasetSharder(num_workers=4)
        assert sharder is not None

    def test_sharder_init_invalid(self):
        """DatasetSharder(num_workers=0) raises ValueError."""
        with pytest.raises(ValueError):
            DatasetSharder(num_workers=0)

    def test_compute_shards_even_split(self):
        """1000 items across 4 workers -> 4 shards of size 250 each."""
        sharder = DatasetSharder(num_workers=4)
        shards = sharder.compute_shards(dataset_size=1000)
        assert len(shards) == 4
        for shard in shards:
            assert isinstance(shard, ShardInfo)
            assert shard.shard_size == 250

    def test_compute_shards_uneven_split(self):
        """10 items across 3 workers -> shards of size 4, 3, 3 (remainder distributed)."""
        sharder = DatasetSharder(num_workers=3)
        shards = sharder.compute_shards(dataset_size=10)
        assert len(shards) == 3
        sizes = sorted([s.shard_size for s in shards], reverse=True)
        assert sizes == [4, 3, 3]

    def test_compute_shards_covers_all_indices(self):
        """All indices 0..dataset_size-1 are covered exactly once across all shards."""
        sharder = DatasetSharder(num_workers=4)
        shards = sharder.compute_shards(dataset_size=1000)
        all_indices = set()
        for shard in shards:
            shard_indices = set(range(shard.start_index, shard.end_index))
            assert len(all_indices & shard_indices) == 0
            all_indices.update(shard_indices)
        assert all_indices == set(range(1000))

    def test_get_shard_for_worker_valid(self):
        """get_shard_for_worker(1000, 2) returns shard for rank 2."""
        sharder = DatasetSharder(num_workers=4)
        shard = sharder.get_shard_for_worker(dataset_size=1000, worker_rank=2)
        assert isinstance(shard, ShardInfo)
        assert shard.worker_rank == 2
        assert shard.total_workers == 4
        assert shard.shard_size > 0

    def test_get_shard_for_worker_invalid_rank(self):
        """get_shard_for_worker(1000, 5) with 4 workers raises ValueError."""
        sharder = DatasetSharder(num_workers=4)
        with pytest.raises(ValueError):
            sharder.get_shard_for_worker(dataset_size=1000, worker_rank=5)

    def test_shard_file_list(self):
        """10 files across 3 workers -> 3 lists with combined length of 10."""
        sharder = DatasetSharder(num_workers=3)
        files = [f"file_{i}.txt" for i in range(10)]
        result = sharder.shard_file_list(files)
        assert len(result) == 3
        total_files = sum(len(sublist) for sublist in result)
        assert total_files == 10
        all_files = []
        for sublist in result:
            all_files.extend(sublist)
        assert sorted(all_files) == sorted(files)

    def test_shard_file_list_empty(self):
        """Empty file list -> all empty sublists."""
        sharder = DatasetSharder(num_workers=3)
        result = sharder.shard_file_list([])
        assert len(result) == 3
        for sublist in result:
            assert len(sublist) == 0


# ─────────────────────────────────────────────────────────
# DatasetCache Tests
# ─────────────────────────────────────────────────────────


def _make_mock_redis_client():
    """Create a mock Redis client backed by an in-memory dict."""
    store = {}
    client = MagicMock()

    def mock_get(key):
        return store.get(key)

    def mock_set(key, value, ex=None):
        store[key] = value
        return True

    def mock_delete(key):
        if key in store:
            del store[key]
            return 1
        return 0

    def mock_exists(key):
        return 1 if key in store else 0

    def mock_scan_iter(match=None):
        if match:
            import fnmatch
            return [k for k in store.keys() if fnmatch.fnmatch(k, match)]
        return list(store.keys())

    client.get = mock_get
    client.set = mock_set
    client.delete = mock_delete
    client.exists = mock_exists
    client.scan_iter = mock_scan_iter
    client.ping.return_value = True

    return client, store


class TestDatasetCache:
    """Tests for Redis-backed dataset cache.

    All tests inject a mock Redis client so no actual Redis server is needed.
    """

    def test_cache_set_and_get(self):
        """After set("key", b"data"), get("key") returns b"data"."""
        mock_client, _ = _make_mock_redis_client()
        cache = DatasetCache(namespace="test", _client=mock_client)
        cache.set("key", b"data")
        result = cache.get("key")
        assert result == b"data"

    def test_cache_get_missing_key(self):
        """get("nonexistent") returns None."""
        mock_client, _ = _make_mock_redis_client()
        cache = DatasetCache(namespace="test", _client=mock_client)
        result = cache.get("nonexistent")
        assert result is None

    def test_cache_delete(self):
        """After set("key", b"data") then delete("key"), get("key") returns None."""
        mock_client, _ = _make_mock_redis_client()
        cache = DatasetCache(namespace="test", _client=mock_client)
        cache.set("key", b"data")
        cache.delete("key")
        result = cache.get("key")
        assert result is None

    def test_cache_exists(self):
        """After set("key", b"data"), exists("key") returns True."""
        mock_client, _ = _make_mock_redis_client()
        cache = DatasetCache(namespace="test", _client=mock_client)
        cache.set("key", b"data")
        assert cache.exists("key") is True

    def test_cache_exists_missing(self):
        """exists("nonexistent") returns False."""
        mock_client, _ = _make_mock_redis_client()
        cache = DatasetCache(namespace="test", _client=mock_client)
        assert cache.exists("nonexistent") is False

    def test_cache_namespace_isolation(self):
        """Two caches with different namespaces don't share keys."""
        # Both caches share the same underlying mock store
        combined_store = {}
        client = MagicMock()

        def mock_get(key):
            return combined_store.get(key)

        def mock_set(key, value, ex=None):
            combined_store[key] = value
            return True

        def mock_exists(key):
            return 1 if key in combined_store else 0

        client.get = mock_get
        client.set = mock_set
        client.exists = mock_exists

        cache_a = DatasetCache(namespace="ns_a", _client=client)
        cache_b = DatasetCache(namespace="ns_b", _client=client)

        cache_a.set("key", b"data_a")
        cache_b.set("key", b"data_b")

        # Namespace prefixing keeps them separate
        assert cache_a.get("key") == b"data_a"
        assert cache_b.get("key") == b"data_b"

    def test_cache_connection_failure_graceful(self):
        """When Redis is unavailable, get() returns None and set() returns False."""
        mock_client = MagicMock()
        mock_client.get.side_effect = ConnectionError("Redis unavailable")
        mock_client.set.side_effect = ConnectionError("Redis unavailable")

        cache = DatasetCache(namespace="test", _client=mock_client)
        assert cache.get("key") is None
        assert cache.set("key", b"data") is False


# ─────────────────────────────────────────────────────────
# DatasetVersioner Tests
# ─────────────────────────────────────────────────────────


class TestDatasetVersioner:

    def test_hash_file_returns_filehash(self, tmp_path):
        """hash_file(path) returns FileHash with non-empty hash string and correct size."""
        test_file = tmp_path / "test.txt"
        test_file.write_bytes(b"hello world")

        versioner = DatasetVersioner()
        result = versioner.hash_file(test_file)
        assert isinstance(result, FileHash)
        assert len(result.hash) > 0
        assert result.size_bytes == 11
        assert result.hash == "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"

    def test_hash_file_deterministic(self, tmp_path):
        """Same file content -> same hash on repeated calls."""
        test_file = tmp_path / "test.txt"
        test_file.write_bytes(b"deterministic content")

        versioner = DatasetVersioner()
        hash1 = versioner.hash_file(test_file)
        hash2 = versioner.hash_file(test_file)
        assert hash1.hash == hash2.hash

    def test_hash_file_not_found(self):
        """hash_file(Path("nonexistent")) raises FileNotFoundError."""
        versioner = DatasetVersioner()
        with pytest.raises(FileNotFoundError):
            versioner.hash_file(Path("nonexistent_file_that_does_not_exist.txt"))

    def test_hash_directory_returns_version(self, tmp_path):
        """hash_directory(dir_path) returns DatasetVersion with correct num_files."""
        (tmp_path / "a.txt").write_bytes(b"file a")
        (tmp_path / "b.txt").write_bytes(b"file b")
        (tmp_path / "c.txt").write_bytes(b"file c")

        versioner = DatasetVersioner()
        version = versioner.hash_directory(tmp_path)
        assert isinstance(version, DatasetVersion)
        assert version.num_files == 3
        assert len(version.version_hash) > 0
        assert version.total_size_bytes == len(b"file a") + len(b"file b") + len(b"file c")

    def test_hash_directory_deterministic(self, tmp_path):
        """Same directory content -> same version_hash."""
        (tmp_path / "a.txt").write_bytes(b"file a")
        (tmp_path / "b.txt").write_bytes(b"file b")

        versioner = DatasetVersioner()
        version1 = versioner.hash_directory(tmp_path)
        version2 = versioner.hash_directory(tmp_path)
        assert version1.version_hash == version2.version_hash

    def test_versions_match_same_content(self, tmp_path):
        """Two versions of identical directories return True."""
        dir_a = tmp_path / "dir_a"
        dir_b = tmp_path / "dir_b"
        dir_a.mkdir()
        dir_b.mkdir()

        (dir_a / "data.txt").write_bytes(b"same content")
        (dir_b / "data.txt").write_bytes(b"same content")

        versioner = DatasetVersioner()
        version_a = versioner.hash_directory(dir_a)
        version_b = versioner.hash_directory(dir_b)
        assert versioner.versions_match(version_a, version_b) is True

    def test_versions_match_different_content(self, tmp_path):
        """Two versions of different directories return False."""
        dir_a = tmp_path / "dir_a"
        dir_b = tmp_path / "dir_b"
        dir_a.mkdir()
        dir_b.mkdir()

        (dir_a / "data.txt").write_bytes(b"content a")
        (dir_b / "data.txt").write_bytes(b"content b")

        versioner = DatasetVersioner()
        version_a = versioner.hash_directory(dir_a)
        version_b = versioner.hash_directory(dir_b)
        assert versioner.versions_match(version_a, version_b) is False

    def test_get_changed_files_detects_changes(self, tmp_path):
        """After modifying one file, get_changed_files() returns that file's path."""
        dir_path = tmp_path / "dataset"
        dir_path.mkdir()
        (dir_path / "unchanged.txt").write_bytes(b"same")
        (dir_path / "changing.txt").write_bytes(b"original")

        versioner = DatasetVersioner()
        version_a = versioner.hash_directory(dir_path)

        (dir_path / "changing.txt").write_bytes(b"modified")
        version_b = versioner.hash_directory(dir_path)

        changed = versioner.get_changed_files(version_a, version_b)
        assert len(changed) == 1
        assert "changing.txt" in changed[0]

    def test_get_changed_files_no_changes(self, tmp_path):
        """Identical versions -> empty list."""
        dir_path = tmp_path / "dataset"
        dir_path.mkdir()
        (dir_path / "file.txt").write_bytes(b"content")

        versioner = DatasetVersioner()
        version_a = versioner.hash_directory(dir_path)
        version_b = versioner.hash_directory(dir_path)

        changed = versioner.get_changed_files(version_a, version_b)
        assert changed == []
