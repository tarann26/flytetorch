# Task 1: Project Scaffolding & Dev Environment

## System Overview

This task creates the foundational project structure for FlyteTorch, a distributed ML training orchestration platform. It establishes the directory tree, package configuration (`pyproject.toml`), and all `__init__.py` files so that subsequent tasks can immediately start implementing modules. The `pyproject.toml` defines all core and dev dependencies, the CLI entrypoint, and build metadata. This task produces no application logic — only the skeleton that all other tasks build upon.

## Files to Implement

### `pyproject.toml`

**Responsibilities:**
- Define project metadata (name, version, description, Python version requirement)
- List all core dependencies (torch, kubernetes, flytekit, click, prometheus-client, structlog, pyyaml, redis, scipy)
- List all dev dependencies (pytest, pytest-asyncio, ruff, mypy)
- Register the `flytetorch` CLI entrypoint under `[project.scripts]`
- Configure ruff and mypy settings

**Public Interface:**
```toml
[project]
name = "flytetorch"
version = "0.1.0"
requires-python = ">=3.11"

[project.scripts]
flytetorch = "flytetorch.cli.main:cli"

[project.optional-dependencies]
dev = ["pytest>=7.4", "pytest-asyncio>=0.23", "ruff>=0.1", "mypy>=1.7"]
```

**Dependencies:**
- None (root configuration file)

**Example Usage:**
```bash
pip install -e ".[dev]"
flytetorch --help
```

### `src/flytetorch/__init__.py`

**Responsibilities:**
- Define package version (`__version__`)
- Serve as the root package marker

**Public Interface:**
```python
__version__: str = "0.1.0"
```

**Dependencies:**
- None

### Package `__init__.py` files

**Responsibilities:**
- Mark each subpackage as a Python package
- Files: `src/flytetorch/cli/__init__.py`, `src/flytetorch/orchestrator/__init__.py`, `src/flytetorch/profiler/__init__.py`, `src/flytetorch/evaluation/__init__.py`, `src/flytetorch/dataset/__init__.py`, `src/flytetorch/common/__init__.py`

**Public Interface:**
```python
# Each file is empty or contains minimal re-exports
```

**Dependencies:**
- None

### Directory Structure

**Responsibilities:**
- Create all directories from the spec:
  - `src/flytetorch/cli/`
  - `src/flytetorch/orchestrator/`
  - `src/flytetorch/profiler/`
  - `src/flytetorch/evaluation/`
  - `src/flytetorch/dataset/`
  - `src/flytetorch/common/`
  - `tests/unit/`
  - `tests/integration/`
  - `workflows/`
  - `benchmarks/`
  - `docs/decisions/`
  - `.github/workflows/`

## Dependency Contracts (Read-Only)

None — this is the root task with no dependencies on other tasks.

## Test Expectations

### Unit Tests
Tests should verify:
- [ ] `test_package_importable`: `import flytetorch` succeeds and `flytetorch.__version__` returns `"0.1.0"`
- [ ] `test_subpackages_importable`: All subpackages (`flytetorch.cli`, `flytetorch.orchestrator`, `flytetorch.profiler`, `flytetorch.evaluation`, `flytetorch.dataset`, `flytetorch.common`) can be imported without errors
- [ ] `test_pyproject_valid`: `pyproject.toml` is valid TOML and contains required fields (`name`, `version`, `dependencies`)
- [ ] `test_cli_entrypoint_defined`: The `[project.scripts]` section in `pyproject.toml` maps `flytetorch` to `flytetorch.cli.main:cli`

### Test Data Requirements
- No external test data required
- Tests operate on project structure and import system

### Mocking Requirements
- No mocking needed — tests verify static project structure
