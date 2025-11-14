"""Tests for Task 7: CLI entrypoint — Click-based CLI with subcommands."""

from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from flytetorch.cli.main import cli


@pytest.fixture
def runner():
    return CliRunner()


class TestCliGroup:
    def test_cli_help(self, runner):
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "FlyteTorch" in result.output

    def test_cli_has_subcommands(self, runner):
        result = runner.invoke(cli, ["--help"])
        assert "train" in result.output
        assert "profile" in result.output
        assert "evaluate" in result.output
        assert "dataset" in result.output
        assert "status" in result.output

    def test_cli_log_level_option(self, runner):
        result = runner.invoke(cli, ["--help"])
        assert "--log-level" in result.output


class TestTrainCommand:
    def test_train_help(self, runner):
        result = runner.invoke(cli, ["train", "--help"])
        assert result.exit_code == 0
        assert "--spec" in result.output
        assert "--namespace" in result.output


class TestProfileCommand:
    def test_profile_invocation(self, runner):
        result = runner.invoke(cli, ["profile", "test-job-123"])
        assert result.exit_code == 0
        assert "Profiling job: test-job-123" in result.output

    def test_profile_output_format(self, runner):
        result = runner.invoke(cli, ["profile", "job-1", "--output", "json"])
        assert result.exit_code == 0
        assert "output=json" in result.output


class TestDatasetCommand:
    def test_dataset_help(self, runner):
        result = runner.invoke(cli, ["dataset", "--help"])
        assert result.exit_code == 0
        assert "--config" in result.output
        assert "--num-workers" in result.output
        assert "--cache-url" in result.output


class TestStatusCommand:
    def test_status_help(self, runner):
        result = runner.invoke(cli, ["status", "--help"])
        assert result.exit_code == 0
        assert "--namespace" in result.output

    @patch("flytetorch.cli.main.K8sScheduler")
    def test_status_invocation(self, mock_scheduler_cls, runner):
        mock_scheduler = MagicMock()
        mock_scheduler.get_job_status.return_value = "succeeded"
        mock_scheduler_cls.return_value = mock_scheduler
        # Ensure imports have been loaded
        import flytetorch.cli.main as cli_mod
        cli_mod.K8sScheduler = mock_scheduler_cls
        result = runner.invoke(cli, ["status", "my-job"])
        assert result.exit_code == 0
        assert "my-job" in result.output
        assert "succeeded" in result.output


class TestEvaluateCommand:
    def test_evaluate_help(self, runner):
        result = runner.invoke(cli, ["evaluate", "--help"])
        assert result.exit_code == 0
        assert "--checkpoint" in result.output
        assert "--benchmark" in result.output
        assert "--compare-to" in result.output
