"""YAML configuration loading and validation for FlyteTorch."""

from pathlib import Path
from typing import Any

import yaml


class ConfigError(Exception):
    """Raised when configuration loading or validation fails."""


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
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")

    try:
        with open(path) as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc

    if not isinstance(config, dict):
        raise ConfigError(f"Expected a YAML mapping in {path}, got {type(config).__name__}")

    if required_keys:
        missing = [key for key in required_keys if key not in config]
        if missing:
            raise ConfigError(f"Missing required config keys in {path}: {', '.join(missing)}")

    return config


def merge_configs(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Deep merge two config dicts, with override taking precedence.

    Args:
        base: Base configuration dictionary.
        override: Override values that take precedence over base.

    Returns:
        Merged configuration dictionary.
    """
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
    return merged
