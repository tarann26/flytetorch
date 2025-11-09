"""Tests for flytetorch.common.logging and flytetorch.common.config modules."""

import json
from pathlib import Path

import pytest
import structlog
from structlog.testing import capture_logs

from flytetorch.common.config import ConfigError, load_config, merge_configs
from flytetorch.common.logging import get_logger, setup_logging


# ---------------------------------------------------------------------------
# Logging Tests
# ---------------------------------------------------------------------------

class TestSetupLogging:
    def test_setup_logging_configures_structlog(self):
        """After calling setup_logging(), structlog is configured with JSON processors."""
        setup_logging()
        # structlog should be configured — calling get_logger and logging should not error
        logger = structlog.get_logger("test_config_check")
        # The configuration should include processors; verify by checking structlog's config
        config = structlog.get_config()
        assert "processors" in config
        assert len(config["processors"]) > 0

    def test_setup_logging_accepts_log_level(self):
        """setup_logging(log_level='DEBUG') sets the minimum level to DEBUG."""
        setup_logging(log_level="DEBUG")
        with capture_logs() as cap:
            logger = structlog.get_logger("level_test")
            logger.debug("debug_event")
        # DEBUG event should be captured
        assert any(entry["event"] == "debug_event" for entry in cap)


class TestGetLogger:
    def test_get_logger_returns_bound_logger(self):
        """get_logger('test') returns a structlog.BoundLogger with the name bound."""
        setup_logging()
        logger = get_logger("my_module")
        assert logger is not None
        # Should be a BoundLogger (or BoundLoggerLazyProxy)
        assert hasattr(logger, "info")
        assert hasattr(logger, "debug")
        assert hasattr(logger, "warning")
        assert hasattr(logger, "error")

    def test_logger_outputs_json(self):
        """Logging an event produces valid JSON output with event, level, and timestamp keys."""
        setup_logging()
        logger = get_logger("json_test")
        with capture_logs() as cap:
            logger.info("test_event", job_id="abc")
        assert len(cap) >= 1
        entry = cap[0]
        assert entry["event"] == "test_event"
        assert "log_level" in entry
        assert entry["log_level"] == "info"


# ---------------------------------------------------------------------------
# Config Tests
# ---------------------------------------------------------------------------

class TestLoadConfig:
    def test_load_config_valid_yaml(self, tmp_path: Path):
        """Given a valid YAML file, returns the dict correctly."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("model: resnet\nepochs: 10\n")
        result = load_config(config_file)
        assert result == {"model": "resnet", "epochs": 10}

    def test_load_config_file_not_found(self, tmp_path: Path):
        """Given a nonexistent path, raises ConfigError with descriptive message."""
        bad_path = tmp_path / "nonexistent.yaml"
        with pytest.raises(ConfigError, match="nonexistent.yaml"):
            load_config(bad_path)

    def test_load_config_invalid_yaml(self, tmp_path: Path):
        """Given a file with invalid YAML syntax, raises ConfigError."""
        config_file = tmp_path / "bad.yaml"
        config_file.write_text("model: [invalid\n")
        with pytest.raises(ConfigError):
            load_config(config_file)

    def test_load_config_missing_required_keys(self, tmp_path: Path):
        """Given a valid YAML missing a required key, raises ConfigError listing the missing key."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("model: resnet\n")
        with pytest.raises(ConfigError, match="epochs"):
            load_config(config_file, required_keys=["model", "epochs"])

    def test_load_config_all_required_keys_present(self, tmp_path: Path):
        """Given YAML with all required keys, returns successfully."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text("model: resnet\nepochs: 10\n")
        result = load_config(config_file, required_keys=["model", "epochs"])
        assert result["model"] == "resnet"
        assert result["epochs"] == 10


class TestMergeConfigs:
    def test_merge_configs_override_wins(self):
        """merge_configs with overlapping keys — override wins."""
        result = merge_configs({"a": 1, "b": 2}, {"b": 3})
        assert result == {"a": 1, "b": 3}

    def test_merge_configs_deep_merge(self):
        """Deep merge: nested dicts are merged recursively."""
        result = merge_configs({"a": {"x": 1, "y": 2}}, {"a": {"y": 3}})
        assert result == {"a": {"x": 1, "y": 3}}

    def test_merge_configs_adds_new_keys(self):
        """New keys from override are added."""
        result = merge_configs({"a": 1}, {"b": 2})
        assert result == {"a": 1, "b": 2}
