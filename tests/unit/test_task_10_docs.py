"""Tests for Task 10: Documentation & ADRs.

Validates that README.md and all architectural decision records exist,
are non-empty, and follow the expected ADR format with required sections.
"""

import os
from pathlib import Path

import pytest

# Project root is two levels up from tests/unit/
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

ADR_DIR = PROJECT_ROOT / "docs" / "decisions"

ADR_FILES = {
    "001-cloud-provider.md": "ADR 001",
    "002-ddp-over-horovod.md": "ADR 002",
    "003-python-only.md": "ADR 003",
    "004-dataset-formats.md": "ADR 004",
}

ADR_REQUIRED_SECTIONS = ["## Status", "## Context", "## Decision", "## Consequences"]


class TestReadme:
    """Tests for README.md."""

    def test_readme_exists(self) -> None:
        """README.md exists and is non-empty."""
        readme_path = PROJECT_ROOT / "README.md"
        assert readme_path.exists(), "README.md does not exist"
        content = readme_path.read_text()
        assert len(content.strip()) > 100, "README.md is empty or too short"

    def test_readme_has_installation(self) -> None:
        """README contains 'Installation' or 'Quick Start' section."""
        readme_path = PROJECT_ROOT / "README.md"
        content = readme_path.read_text()
        has_install = "## Installation" in content or "## Quick Start" in content
        assert has_install, "README must contain an '## Installation' or '## Quick Start' section"

    def test_readme_has_cli_usage(self) -> None:
        """README contains CLI usage examples for each subcommand."""
        readme_path = PROJECT_ROOT / "README.md"
        content = readme_path.read_text()
        subcommands = ["flytetorch train", "flytetorch profile", "flytetorch evaluate", "flytetorch dataset", "flytetorch status"]
        for cmd in subcommands:
            assert cmd in content, f"README must contain CLI usage example for '{cmd}'"

    def test_readme_has_features(self) -> None:
        """README contains a Features section."""
        readme_path = PROJECT_ROOT / "README.md"
        content = readme_path.read_text()
        assert "## Features" in content, "README must contain a '## Features' section"

    def test_readme_has_architecture(self) -> None:
        """README contains an Architecture section."""
        readme_path = PROJECT_ROOT / "README.md"
        content = readme_path.read_text()
        assert "## Architecture" in content, "README must contain an '## Architecture' section"

    def test_readme_links_to_adrs(self) -> None:
        """README links to the architectural decision records."""
        readme_path = PROJECT_ROOT / "README.md"
        content = readme_path.read_text()
        assert "docs/decisions/" in content, "README must link to ADR documents in docs/decisions/"


class TestADR001:
    """Tests for ADR 001: Cloud Provider Selection."""

    def test_adr_001_exists(self) -> None:
        """ADR 001 file exists and has required sections."""
        adr_path = ADR_DIR / "001-cloud-provider.md"
        assert adr_path.exists(), "docs/decisions/001-cloud-provider.md does not exist"
        content = adr_path.read_text()
        for section in ADR_REQUIRED_SECTIONS:
            assert section in content, f"ADR 001 missing required section: {section}"

    def test_adr_001_content(self) -> None:
        """ADR 001 discusses GCP, TPU, and cloud adaptation."""
        adr_path = ADR_DIR / "001-cloud-provider.md"
        content = adr_path.read_text()
        assert "GCP" in content, "ADR 001 must discuss GCP"
        assert "GKE" in content or "Google Kubernetes Engine" in content, "ADR 001 must mention GKE"
        assert "AWS" in content, "ADR 001 must discuss AWS adaptation"


class TestADR002:
    """Tests for ADR 002: DDP over Horovod."""

    def test_adr_002_exists(self) -> None:
        """ADR 002 file exists and has required sections."""
        adr_path = ADR_DIR / "002-ddp-over-horovod.md"
        assert adr_path.exists(), "docs/decisions/002-ddp-over-horovod.md does not exist"
        content = adr_path.read_text()
        for section in ADR_REQUIRED_SECTIONS:
            assert section in content, f"ADR 002 missing required section: {section}"

    def test_adr_002_content(self) -> None:
        """ADR 002 compares DDP and Horovod."""
        adr_path = ADR_DIR / "002-ddp-over-horovod.md"
        content = adr_path.read_text()
        assert "DDP" in content, "ADR 002 must discuss DDP"
        assert "Horovod" in content, "ADR 002 must discuss Horovod"
        assert "NCCL" in content or "DistributedDataParallel" in content, "ADR 002 must discuss the technical comparison"


class TestADR003:
    """Tests for ADR 003: Python-Only Implementation."""

    def test_adr_003_exists(self) -> None:
        """ADR 003 file exists and has required sections."""
        adr_path = ADR_DIR / "003-python-only.md"
        assert adr_path.exists(), "docs/decisions/003-python-only.md does not exist"
        content = adr_path.read_text()
        for section in ADR_REQUIRED_SECTIONS:
            assert section in content, f"ADR 003 missing required section: {section}"

    def test_adr_003_content(self) -> None:
        """ADR 003 discusses Python-only vs C++ extension trade-offs."""
        adr_path = ADR_DIR / "003-python-only.md"
        content = adr_path.read_text()
        assert "C++" in content, "ADR 003 must discuss C++ extensions"
        assert "Python" in content, "ADR 003 must discuss Python"


class TestADR004:
    """Tests for ADR 004: Dataset Format Considerations."""

    def test_adr_004_exists(self) -> None:
        """ADR 004 file exists and has required sections."""
        adr_path = ADR_DIR / "004-dataset-formats.md"
        assert adr_path.exists(), "docs/decisions/004-dataset-formats.md does not exist"
        content = adr_path.read_text()
        for section in ADR_REQUIRED_SECTIONS:
            assert section in content, f"ADR 004 missing required section: {section}"

    def test_adr_004_content(self) -> None:
        """ADR 004 covers nuScenes, Waymo, and KITTI formats."""
        adr_path = ADR_DIR / "004-dataset-formats.md"
        content = adr_path.read_text()
        assert "nuScenes" in content, "ADR 004 must discuss nuScenes format"
        assert "Waymo" in content, "ADR 004 must discuss Waymo Open Dataset"
        assert "KITTI" in content, "ADR 004 must discuss KITTI format"


class TestADRsFollowFormat:
    """Cross-cutting test that all ADRs follow the standard format."""

    @pytest.mark.parametrize("filename", list(ADR_FILES.keys()))
    def test_adrs_follow_format(self, filename: str) -> None:
        """Each ADR has Status, Context, Decision, Consequences headers."""
        adr_path = ADR_DIR / filename
        assert adr_path.exists(), f"ADR file {filename} does not exist"
        content = adr_path.read_text()
        for section in ADR_REQUIRED_SECTIONS:
            assert section in content, f"{filename} missing required section: {section}"

    @pytest.mark.parametrize("filename", list(ADR_FILES.keys()))
    def test_adrs_have_accepted_status(self, filename: str) -> None:
        """Each ADR has 'Accepted' status."""
        adr_path = ADR_DIR / filename
        content = adr_path.read_text()
        assert "Accepted" in content, f"{filename} must have 'Accepted' status"

    @pytest.mark.parametrize("filename", list(ADR_FILES.keys()))
    def test_adrs_have_substantial_content(self, filename: str) -> None:
        """Each ADR has substantial content (not just headers)."""
        adr_path = ADR_DIR / filename
        content = adr_path.read_text()
        # Each ADR should have meaningful content — at least 300 chars
        assert len(content) > 300, f"{filename} is too short — ADRs must have substantial content"
