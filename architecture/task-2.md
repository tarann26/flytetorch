# Task 2: Common Utilities — Logging & Config

## System Overview

This task implements the two foundational utility modules used by every other component in FlyteTorch. The logging module (`common/logging.py`) configures structlog for consistent JSON-formatted log output across the entire platform. The config module (`common/config.py`) provides YAML configuration file loading with schema validation, used by the orchestrator, profiler, evaluation, and dataset modules to parse their respective config files. These are the lowest-level application modules in the dependency chain.

## Files to Implement

### `src/flytetorch/common/logging.py`

**Responsibilities:**
- Configure structlog for JSON-formatted log output
- Provide a `get_logger(name: str)` factory function that returns a bound structlog logger
- Set up shared processors (timestamp, log level, caller info)
- Support configurable log level via environment variable or programmatic override

**Public Interface:**
```python
import structlog

def setup_logging(log_level: str = "INFO") -> None:
    """Configure structlog with JSON output and standard processors.

    Args:
        log_level: Minimum log level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    """
    ...

def get_logger(name: str) -> structlog.BoundLogger:
    """Return a structlog logger bound with the given name.

    Args:
        name: Logger name, typically the module's __name__.

    Returns:
        A configured structlog BoundLogger instance.
    """
    ...
```

**Dependencies:**
- `structlog` (external package)

**Example Usage:**
```python
from flytetorch.common.logging import setup_logging, get_logger

setup_logging(log_level="DEBUG")
logger = get_logger(__name__)
logger.info("training_started", job_id="job-123", num_workers=4)
# Output: {"event": "training_started", "job_id": "job-123", "num_workers": 4, "level": "info", "timestamp": "..."}
```

### `src/flytetorch/common/config.py`

**Responsibilities:**
- Load YAML configuration files from disk
- Validate required keys exist in the loaded config
- Merge config values with defaults
- Raise clear errors for missing files or invalid config

**Public Interface:**
```python
from pathlib import Path
from typing import Any

class ConfigError(Exception):
    """Raised when configuration loading or validation fails."""
    ...

def load_config(path: Path, required_keys: list[str] | None = None) -> dict[str, Any]:
    """Load a YAML configuration file and validate required keys.

    Args:
        path: Path to the YAML config file.
        required_keys: Optional list of top-level keys that must be present.

    Returns:
        Parsed configuration as a dictionary.

    Raises:
        ConfigError: If file not found, YAML is invalid, or required keys missing.
    """
    ...

def merge_configs(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Deep merge two config dicts, with override taking precedence.

    Args:
        base: Base configuration dictionary.
        override: Override values that take precedence over base.

    Returns:
        Merged configuration dictionary.
    """
    ...
```

**Dependencies:**
- `pyyaml` (external package)
- `pathlib` (stdlib)

**Example Usage:**
```python
from pathlib import Path
from flytetorch.common.config import load_config, merge_configs, ConfigError

# Load a training config
config = load_config(Path("training_config.yaml"), required_keys=["model", "dataset"])

# Merge with defaults
defaults = {"batch_size": 32, "learning_rate": 0.001}
final_config = merge_configs(defaults, config)
```

## Dependency Contracts (Read-Only)

### From task-1: Package structure

```python
# Task 2 depends on the flytetorch package being importable
import flytetorch.common
```

## Test Expectations

### Unit Tests
Tests should verify:
- [ ] `test_setup_logging_configures_structlog`: After calling `setup_logging()`, structlog is configured with JSON output processors
- [ ] `test_get_logger_returns_bound_logger`: `get_logger("test")` returns a `structlog.BoundLogger` with the name bound
- [ ] `test_logger_outputs_json`: Logging an event produces valid JSON output with `event`, `level`, and `timestamp` keys
- [ ] `test_setup_logging_accepts_log_level`: `setup_logging(log_level="DEBUG")` sets the minimum level to DEBUG
- [ ] `test_load_config_valid_yaml`: Given a valid YAML file with keys `{"model": "resnet", "epochs": 10}`, returns the dict correctly
- [ ] `test_load_config_file_not_found`: Given a nonexistent path, raises `ConfigError` with descriptive message
- [ ] `test_load_config_invalid_yaml`: Given a file with invalid YAML syntax, raises `ConfigError`
- [ ] `test_load_config_missing_required_keys`: Given a valid YAML missing a required key, raises `ConfigError` listing the missing key
- [ ] `test_load_config_all_required_keys_present`: Given YAML with all required keys, returns successfully
- [ ] `test_merge_configs_override_wins`: `merge_configs({"a": 1, "b": 2}, {"b": 3})` returns `{"a": 1, "b": 3}`
- [ ] `test_merge_configs_deep_merge`: `merge_configs({"a": {"x": 1, "y": 2}}, {"a": {"y": 3}})` returns `{"a": {"x": 1, "y": 3}}`
- [ ] `test_merge_configs_adds_new_keys`: `merge_configs({"a": 1}, {"b": 2})` returns `{"a": 1, "b": 2}`

### Test Data Requirements
- Temporary YAML files created via `tmp_path` pytest fixture
- Sample valid YAML: `model: resnet\nepochs: 10\n`
- Sample invalid YAML: `model: [invalid\n`

### Mocking Requirements
- No external services to mock — all tests use filesystem via `tmp_path`
- structlog output can be captured via `structlog.testing.capture_logs()`
