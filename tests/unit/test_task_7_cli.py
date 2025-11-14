"""Tests for flytetorch.cli.main CLI entrypoint."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

import flytetorch.cli.main as cli_mod
from flytetorch.cli.main import cli


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture(autouse=True)
def _mock_ensure_imports():
    """Prevent _ensure_imports from doing real imports; set all globals to MagicMocks."""
    cli_mod.setup_logging = MagicMock()
    cli_mod.load_config = MagicMock()
    cli_mod.TrainingSpec = MagicMock()
    cli_mod.K8sScheduler = MagicMock()
    cli_mod.ProfileAnalyzer = MagicMock()
    cli_mod.BenchmarkRunner = MagicMock()
    cli_mod.ModelComparator = MagicMock()
    cli_mod.EvaluationReport = MagicMock()
    cli_mod.DatasetSharder = MagicMock()
    cli_mod.DatasetCache = MagicMock()
    cli_mod.DatasetVersioner = MagicMock()
    yield
    # Reset to None after test to avoid cross-test contamination
    cli_mod.setup_logging = None
    cli_mod.load_config = None
    cli_mod.TrainingSpec = None
    cli_mod.K8sScheduler = None
    cli_mod.ProfileAnalyzer = None
    cli_mod.BenchmarkRunner = None
    cli_mod.ModelComparator = None
    cli_mod.EvaluationReport = None
    cli_mod.DatasetSharder = None
    cli_mod.DatasetCache = None
    cli_mod.DatasetVersioner = None


# ─────────────────────────────────────────────────────────
# CLI Group & Subcommand Existence Tests
# ─────────────────────────────────────────────────────────


class TestCLICommands:
    def test_cli_group_exists(self, runner):
        """Invoking cli with --help exits with code 0 and shows subcommand list."""
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "train" in result.output
        assert "profile" in result.output
        assert "evaluate" in result.output
        assert "dataset" in result.output
        assert "status" in result.output

    def test_train_command_exists(self, runner):
        """cli train --help exits with code 0 and shows --spec option."""
        result = runner.invoke(cli, ["train", "--help"])
        assert result.exit_code == 0
        assert "--spec" in result.output

    def test_profile_command_exists(self, runner):
        """cli profile --help exits with code 0 and shows JOB_ID argument."""
        result = runner.invoke(cli, ["profile", "--help"])
        assert result.exit_code == 0
        assert "JOB_ID" in result.output

    def test_evaluate_command_exists(self, runner):
        """cli evaluate --help exits with code 0 and shows --checkpoint and --benchmark."""
        result = runner.invoke(cli, ["evaluate", "--help"])
        assert result.exit_code == 0
        assert "--checkpoint" in result.output
        assert "--benchmark" in result.output

    def test_dataset_command_exists(self, runner):
        """cli dataset --help exits with code 0 and shows --config option."""
        result = runner.invoke(cli, ["dataset", "--help"])
        assert result.exit_code == 0
        assert "--config" in result.output

    def test_status_command_exists(self, runner):
        """cli status --help exits with code 0 and shows JOB_NAME argument."""
        result = runner.invoke(cli, ["status", "--help"])
        assert result.exit_code == 0
        assert "JOB_NAME" in result.output


# ─────────────────────────────────────────────────────────
# Integration Tests (mocked backends)
# ─────────────────────────────────────────────────────────


class TestCLIIntegration:

    def test_train_loads_spec_and_submits(self, runner, tmp_path):
        """train --spec spec.yaml calls TrainingSpec.from_dict() and K8sScheduler.submit_job()."""
        spec_file = tmp_path / "spec.yaml"
        spec_file.write_text("model: resnet\n")

        mock_load_config = MagicMock(return_value={"model": "resnet"})
        mock_spec_cls = MagicMock()
        mock_spec = MagicMock()
        mock_spec_cls.from_dict.return_value = mock_spec
        mock_scheduler_cls = MagicMock()
        mock_scheduler = MagicMock()
        mock_scheduler.submit_job.return_value = "job-123"
        mock_scheduler_cls.return_value = mock_scheduler

        cli_mod.load_config = mock_load_config
        cli_mod.TrainingSpec = mock_spec_cls
        cli_mod.K8sScheduler = mock_scheduler_cls

        result = runner.invoke(cli, ["train", "--spec", str(spec_file)])
        assert result.exit_code == 0
        mock_spec_cls.from_dict.assert_called_once()
        mock_scheduler.submit_job.assert_called_once()

    def test_evaluate_runs_benchmark_suite(self, runner, tmp_path):
        """evaluate --checkpoint model.pt --benchmark bench.yaml calls run_suite()."""
        checkpoint = tmp_path / "model.pt"
        checkpoint.write_bytes(b"fake model")
        bench = tmp_path / "bench.yaml"
        bench.write_text("benchmarks: []\n")

        mock_runner_cls = MagicMock()
        mock_runner = MagicMock()
        mock_runner_cls.return_value = mock_runner
        mock_runner_cls.load_config.return_value = {"benchmarks": []}
        mock_eval_result = MagicMock()
        mock_runner.run_suite.return_value = mock_eval_result

        mock_report_cls = MagicMock()
        mock_report = MagicMock()
        mock_report.to_summary.return_value = "Summary"
        mock_report_cls.return_value = mock_report

        cli_mod.BenchmarkRunner = mock_runner_cls
        cli_mod.EvaluationReport = mock_report_cls

        result = runner.invoke(cli, [
            "evaluate", "--checkpoint", str(checkpoint), "--benchmark", str(bench)
        ])
        assert result.exit_code == 0
        mock_runner.run_suite.assert_called_once()

    def test_status_queries_k8s(self, runner):
        """status job-123 calls K8sScheduler.get_job_status("job-123")."""
        mock_scheduler_cls = MagicMock()
        mock_scheduler = MagicMock()
        mock_scheduler.get_job_status.return_value = "Running"
        mock_scheduler_cls.return_value = mock_scheduler

        cli_mod.K8sScheduler = mock_scheduler_cls

        result = runner.invoke(cli, ["status", "job-123"])
        assert result.exit_code == 0
        mock_scheduler.get_job_status.assert_called_once_with("job-123")

    def test_log_level_option(self, runner):
        """--log-level DEBUG calls setup_logging(log_level='DEBUG')."""
        mock_setup_logging = MagicMock()
        cli_mod.setup_logging = mock_setup_logging

        result = runner.invoke(cli, ["--log-level", "DEBUG", "dataset", "--help"])
        assert result.exit_code == 0
        mock_setup_logging.assert_called_with(log_level="DEBUG")
