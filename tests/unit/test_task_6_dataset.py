"""Tests for Task 6: Dataset pipeline — sharding, Redis-backed cache, content-addressable versioning."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from flytetorch.dataset.sharding import DatasetSharder, ShardInfo
from flytetorch.dataset.cache import DatasetCache
from flytetorch.dataset.versioning import DatasetVersioner, DatasetVersion, FileHash


# ---------------------------------------------------------------------------
# DatasetSharder tests
# ---------------------------------------------------------------------------


class TestDatasetSharder:
    def test_init_valid(self):
        sharder = DatasetSharder(num_workers=4)
        assert sharder._num_workers == 4

    def test_init_invalid_zero(self):
        with pytest.raises(ValueError, match="num_workers must be >= 1"):
            DatasetSharder(num_workers=0)

    def test_init_invalid_negative(self):
        with pytest.raises(ValueError):
            DatasetSharder(num_workers=-1)

    def test_compute_shards_even_split(self):
        sharder = DatasetSharder(num_workers=4)
        shards = sharder.compute_shards(100)
        assert len(shards) == 4
        assert all(isinstance(s, ShardInfo) for s in shards)
        assert all(s.shard_size == 25 for s in shards)
        # Verify coverage: union of all ranges = [0, 100)
        total = sum(s.shard_size for s in shards)
        assert total == 100

    def test_compute_shards_uneven_split(self):
        sharder = DatasetSharder(num_workers=3)
        shards = sharder.compute_shards(10)
        assert len(shards) == 3
        sizes = [s.shard_size for s in shards]
        assert sum(sizes) == 10
        # First worker gets extra item: 4, 3, 3
        assert sizes[0] == 4
        assert sizes[1] == 3
        assert sizes[2] == 3

    def test_compute_shards_single_worker(self):
        sharder = DatasetSharder(num_workers=1)
        shards = sharder.compute_shards(50)
        assert len(shards) == 1
        assert shards[0].shard_size == 50
        assert shards[0].start_index == 0
        assert shards[0].end_index == 50

    def test_compute_shards_empty_dataset(self):
        sharder = DatasetSharder(num_workers=4)
        shards = sharder.compute_shards(0)
        assert len(shards) == 4
        assert all(s.shard_size == 0 for s in shards)

    def test_get_shard_for_worker(self):
        sharder = DatasetSharder(num_workers=4)
        shard = sharder.get_shard_for_worker(100, worker_rank=2)
        assert isinstance(shard, ShardInfo)
        assert shard.worker_rank == 2
        assert shard.shard_size == 25

    def test_get_shard_for_worker_invalid_rank(self):
        sharder = DatasetSharder(num_workers=4)
        with pytest.raises(ValueError, match="worker_rank"):
            sharder.get_shard_for_worker(100, worker_rank=4)

    def test_get_shard_for_worker_negative_rank(self):
        sharder = DatasetSharder(num_workers=4)
        with pytest.raises(ValueError):
            sharder.get_shard_for_worker(100, worker_rank=-1)

    def test_shard_file_list(self):
        sharder = DatasetSharder(num_workers=3)
        files = ["a.jpg", "b.jpg", "c.jpg", "d.jpg", "e.jpg"]
        result = sharder.shard_file_list(files)
        assert len(result) == 3
        flat = [f for group in result for f in group]
        assert sorted(flat) == sorted(files)

    def test_shard_file_list_contiguous_indices(self):
        sharder = DatasetSharder(num_workers=2)
        files = ["f1", "f2", "f3", "f4"]
        result = sharder.shard_file_list(files)
        assert result[0] == ["f1", "f2"]
        assert result[1] == ["f3", "f4"]


# ---------------------------------------------------------------------------
# DatasetCache tests (with mock Redis)
# ---------------------------------------------------------------------------


class TestDatasetCache:
    def _make_cache(self) -> tuple[DatasetCache, MagicMock]:
        mock_client = MagicMock()
        cache = DatasetCache(namespace="test", _client=mock_client)
        return cache, mock_client

    def test_make_key(self):
        cache, _ = self._make_cache()
        assert cache._make_key("foo") == "test:foo"

    def test_get_hit(self):
        cache, client = self._make_cache()
        client.get.return_value = b"data"
        result = cache.get("my_key")
        assert result == b"data"
        client.get.assert_called_once_with("test:my_key")

    def test_get_miss(self):
        cache, client = self._make_cache()
        client.get.return_value = None
        result = cache.get("missing")
        assert result is None

    def test_set_without_ttl(self):
        cache, client = self._make_cache()
        result = cache.set("k", b"v")
        assert result is True
        client.set.assert_called_once_with("test:k", b"v")

    def test_set_with_ttl(self):
        cache, client = self._make_cache()
        result = cache.set("k", b"v", ttl_seconds=300)
        assert result is True
        client.set.assert_called_once_with("test:k", b"v", ex=300)

    def test_delete_existing(self):
        cache, client = self._make_cache()
        client.delete.return_value = 1
        assert cache.delete("k") is True

    def test_delete_missing(self):
        cache, client = self._make_cache()
        client.delete.return_value = 0
        assert cache.delete("k") is False

    def test_exists_true(self):
        cache, client = self._make_cache()
        client.exists.return_value = 1
        assert cache.exists("k") is True

    def test_exists_false(self):
        cache, client = self._make_cache()
        client.exists.return_value = 0
        assert cache.exists("k") is False

    def test_no_client_returns_defaults(self):
        cache = DatasetCache(namespace="test", _client=None)
        assert cache.get("k") is None
        assert cache.set("k", b"v") is False
        assert cache.delete("k") is False
        assert cache.exists("k") is False
        assert cache.clear_namespace() == 0


# ---------------------------------------------------------------------------
# DatasetVersioner tests
# ---------------------------------------------------------------------------


class TestDatasetVersioner:
    def test_hash_file(self, tmp_path):
        f = tmp_path / "data.txt"
        f.write_text("hello world")
        versioner = DatasetVersioner()
        fh = versioner.hash_file(f)
        assert isinstance(fh, FileHash)
        assert fh.size_bytes == len(b"hello world")
        assert len(fh.hash) == 64  # SHA-256 hex digest

    def test_hash_file_not_found(self, tmp_path):
        versioner = DatasetVersioner()
        with pytest.raises(FileNotFoundError):
            versioner.hash_file(tmp_path / "missing.txt")

    def test_hash_directory(self, tmp_path):
        (tmp_path / "a.txt").write_text("aaa")
        (tmp_path / "b.txt").write_text("bbb")
        versioner = DatasetVersioner()
        version = versioner.hash_directory(tmp_path)
        assert isinstance(version, DatasetVersion)
        assert version.num_files == 2
        assert version.total_size_bytes == 6
        assert len(version.version_hash) == 64

    def test_hash_directory_deterministic(self, tmp_path):
        (tmp_path / "x.txt").write_text("xxx")
        (tmp_path / "y.txt").write_text("yyy")
        versioner = DatasetVersioner()
        v1 = versioner.hash_directory(tmp_path)
        v2 = versioner.hash_directory(tmp_path)
        assert v1.version_hash == v2.version_hash

    def test_versions_match_true(self, tmp_path):
        (tmp_path / "f.txt").write_text("content")
        versioner = DatasetVersioner()
        v1 = versioner.hash_directory(tmp_path)
        v2 = versioner.hash_directory(tmp_path)
        assert versioner.versions_match(v1, v2) is True

    def test_versions_match_false(self, tmp_path):
        (tmp_path / "f.txt").write_text("original")
        versioner = DatasetVersioner()
        v1 = versioner.hash_directory(tmp_path)
        (tmp_path / "f.txt").write_text("modified")
        v2 = versioner.hash_directory(tmp_path)
        assert versioner.versions_match(v1, v2) is False

    def test_get_changed_files(self, tmp_path):
        (tmp_path / "same.txt").write_text("same")
        (tmp_path / "changed.txt").write_text("before")
        versioner = DatasetVersioner()
        v1 = versioner.hash_directory(tmp_path)
        (tmp_path / "changed.txt").write_text("after")
        v2 = versioner.hash_directory(tmp_path)
        changed = versioner.get_changed_files(v1, v2)
        assert "changed.txt" in changed
        assert "same.txt" not in changed

    def test_get_changed_files_added(self, tmp_path):
        (tmp_path / "a.txt").write_text("a")
        versioner = DatasetVersioner()
        v1 = versioner.hash_directory(tmp_path)
        (tmp_path / "b.txt").write_text("b")
        v2 = versioner.hash_directory(tmp_path)
        changed = versioner.get_changed_files(v1, v2)
        assert "b.txt" in changed
