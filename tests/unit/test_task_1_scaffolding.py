"""Tests for Task 1: Project scaffolding — directory structure, pyproject.toml, __init__.py files."""

import importlib
from pathlib import Path

import tomllib


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class TestPackageImportable:
    """Verify the root flytetorch package is importable and exposes __version__."""

    def test_package_importable(self):
        import flytetorch

        assert flytetorch.__version__ == "0.1.0"


class TestSubpackagesImportable:
    """Verify all subpackages can be imported without errors."""

    def test_cli_importable(self):
        mod = importlib.import_module("flytetorch.cli")
        assert mod is not None

    def test_orchestrator_importable(self):
        mod = importlib.import_module("flytetorch.orchestrator")
        assert mod is not None

    def test_profiler_importable(self):
        mod = importlib.import_module("flytetorch.profiler")
        assert mod is not None

    def test_evaluation_importable(self):
        mod = importlib.import_module("flytetorch.evaluation")
        assert mod is not None

    def test_dataset_importable(self):
        mod = importlib.import_module("flytetorch.dataset")
        assert mod is not None

    def test_common_importable(self):
        mod = importlib.import_module("flytetorch.common")
        assert mod is not None


class TestPyprojectValid:
    """Verify pyproject.toml is valid TOML with required fields."""

    def _load_pyproject(self) -> dict:
        pyproject_path = PROJECT_ROOT / "pyproject.toml"
        with open(pyproject_path, "rb") as f:
            return tomllib.load(f)

    def test_pyproject_is_valid_toml(self):
        data = self._load_pyproject()
        assert isinstance(data, dict)

    def test_pyproject_has_project_name(self):
        data = self._load_pyproject()
        assert data["project"]["name"] == "flytetorch"

    def test_pyproject_has_version(self):
        data = self._load_pyproject()
        assert data["project"]["version"] == "0.1.0"

    def test_pyproject_has_dependencies(self):
        data = self._load_pyproject()
        deps = data["project"]["dependencies"]
        assert isinstance(deps, list)
        assert len(deps) > 0
        # Verify key dependencies are present
        dep_names = [d.split(">")[0].split("=")[0].strip() for d in deps]
        for required in ["torch", "kubernetes", "flytekit", "click", "prometheus-client",
                         "structlog", "pyyaml", "redis", "scipy"]:
            assert required in dep_names, f"Missing dependency: {required}"


class TestCliEntrypointDefined:
    """Verify the CLI entrypoint is properly defined in pyproject.toml."""

    def test_cli_entrypoint_defined(self):
        pyproject_path = PROJECT_ROOT / "pyproject.toml"
        with open(pyproject_path, "rb") as f:
            data = tomllib.load(f)
        scripts = data["project"]["scripts"]
        assert "flytetorch" in scripts
        assert scripts["flytetorch"] == "flytetorch.cli.main:cli"
