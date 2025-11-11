"""Content-addressable hashing for dataset versioning."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from flytetorch.common.logging import get_logger

logger = get_logger(__name__)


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
        self._algorithm = algorithm

    def hash_file(self, file_path: Path) -> FileHash:
        """Compute the content hash of a single file.

        Args:
            file_path: Path to the file.

        Returns:
            FileHash with path, hash, and size.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        hasher = hashlib.new(self._algorithm)
        size = 0
        with open(file_path, "rb") as f:
            while True:
                chunk = f.read(8192)
                if not chunk:
                    break
                hasher.update(chunk)
                size += len(chunk)

        return FileHash(
            path=str(file_path),
            hash=hasher.hexdigest(),
            size_bytes=size,
        )

    def hash_directory(self, dir_path: Path) -> DatasetVersion:
        """Compute a version hash for an entire directory.

        Recursively hashes all files, sorted by relative path for
        deterministic ordering. The version hash is a hash of all
        individual file hashes concatenated in sorted order.

        Args:
            dir_path: Path to the dataset directory.

        Returns:
            DatasetVersion with combined hash and per-file details.
        """
        dir_path = Path(dir_path)
        file_hashes: list[FileHash] = []

        for file_path in sorted(dir_path.rglob("*")):
            if file_path.is_file():
                fh = self.hash_file(file_path)
                # Store relative path for portability across directories
                fh = FileHash(
                    path=str(file_path.relative_to(dir_path)),
                    hash=fh.hash,
                    size_bytes=fh.size_bytes,
                )
                file_hashes.append(fh)

        # Combine all file hashes into a single version hash
        combined_hasher = hashlib.new(self._algorithm)
        for fh in file_hashes:
            combined_hasher.update(f"{fh.path}:{fh.hash}".encode())

        total_size = sum(fh.size_bytes for fh in file_hashes)

        return DatasetVersion(
            version_hash=combined_hasher.hexdigest(),
            file_hashes=file_hashes,
            total_size_bytes=total_size,
            num_files=len(file_hashes),
        )

    def versions_match(self, version_a: DatasetVersion, version_b: DatasetVersion) -> bool:
        """Check if two dataset versions have the same content.

        Returns:
            True if version hashes match.
        """
        return version_a.version_hash == version_b.version_hash

    def get_changed_files(
        self, version_a: DatasetVersion, version_b: DatasetVersion
    ) -> list[str]:
        """List files that differ between two versions.

        Returns:
            List of file paths that have different hashes, or are
            present in one version but not the other.
        """
        hashes_a = {fh.path: fh.hash for fh in version_a.file_hashes}
        hashes_b = {fh.path: fh.hash for fh in version_b.file_hashes}

        all_paths = set(hashes_a.keys()) | set(hashes_b.keys())
        changed = []
        for path in sorted(all_paths):
            if hashes_a.get(path) != hashes_b.get(path):
                changed.append(path)

        return changed
