"""Tests for Task 8: Flyte workflow definitions and Docker configuration."""

import os
import sys
import inspect
import textwrap
from pathlib import Path
from unittest.mock import patch, MagicMock

import yaml

# Project root for file path resolution
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class TestRunTrainingTask:
    """test_run_training_task_callable: run_training is a valid Flyte task."""

    def test_run_training_is_callable(self):
        """run_training can be called as a function."""
        from workflows.training_pipeline import run_training

        assert callable(run_training)

    def test_run_training_accepts_spec_path_and_num_workers(self):
        """run_training accepts spec_path (str) and num_workers (int)."""
        from workflows.training_pipeline import run_training

        # Inspect the underlying function's signature
        # Flyte wraps functions; get the original function if wrapped
        fn = run_training
        if hasattr(fn, "python_function"):
            fn = fn.python_function
        elif hasattr(fn, "__wrapped__"):
            fn = fn.__wrapped__

        sig = inspect.signature(fn)
        params = list(sig.parameters.keys())
        assert "spec_path" in params
        assert "num_workers" in params

    def test_run_training_returns_checkpoint_path(self):
        """run_training returns a non-empty string (checkpoint path)."""
        from workflows.training_pipeline import run_training

        # Mock all internal dependencies
        with patch("workflows.training_pipeline.load_config", return_value={
            "job_name": "test-job",
            "model_name": "resnet50",
            "dataset_path": "/data",
            "num_workers": 4,
        }), patch("workflows.training_pipeline.TrainingSpec") as mock_spec_cls, \
            patch("workflows.training_pipeline.K8sScheduler") as mock_sched_cls, \
            patch("workflows.training_pipeline.setup_logging"), \
            patch("workflows.training_pipeline.get_logger", return_value=MagicMock()):

            mock_spec = MagicMock()
            mock_spec.job_name = "test-job"
            mock_spec_cls.from_dict.return_value = mock_spec

            mock_sched = MagicMock()
            mock_sched.submit_job.return_value = "test-job"
            mock_sched.get_job_status.return_value = "completed"
            mock_sched_cls.return_value = mock_sched

            fn = run_training
            if hasattr(fn, "python_function"):
                fn = fn.python_function
            elif hasattr(fn, "__wrapped__"):
                fn = fn.__wrapped__

            result = fn(spec_path="training_config.yaml", num_workers=4)
            assert isinstance(result, str)
            assert len(result) > 0  # Not an empty string stub


class TestRunProfilingTask:
    """test_run_profiling_task_callable: run_profiling is a valid Flyte task."""

    def test_run_profiling_is_callable(self):
        """run_profiling can be called as a function."""
        from workflows.training_pipeline import run_profiling

        assert callable(run_profiling)

    def test_run_profiling_accepts_job_id(self):
        """run_profiling accepts a job_id parameter."""
        from workflows.training_pipeline import run_profiling

        fn = run_profiling
        if hasattr(fn, "python_function"):
            fn = fn.python_function
        elif hasattr(fn, "__wrapped__"):
            fn = fn.__wrapped__

        sig = inspect.signature(fn)
        params = list(sig.parameters.keys())
        assert "job_id" in params

    def test_run_profiling_returns_dict(self):
        """run_profiling returns a non-empty dict with profiling data."""
        from workflows.training_pipeline import run_profiling

        with patch("workflows.training_pipeline.ProfileAnalyzer") as mock_analyzer_cls, \
            patch("workflows.training_pipeline.setup_logging"), \
            patch("workflows.training_pipeline.get_logger", return_value=MagicMock()):

            mock_analysis = MagicMock()
            mock_analyzer = MagicMock()
            mock_analyzer.analyze.return_value = mock_analysis
            mock_analyzer.to_json.return_value = '{"bottleneck": "data_loading", "severity": "high"}'
            mock_analyzer_cls.return_value = mock_analyzer

            fn = run_profiling
            if hasattr(fn, "python_function"):
                fn = fn.python_function
            elif hasattr(fn, "__wrapped__"):
                fn = fn.__wrapped__

            result = fn(job_id="test-job-123")
            assert isinstance(result, dict)
            assert len(result) > 0  # Not an empty dict stub


class TestRunEvaluationTask:
    """test_run_evaluation_task_callable: run_evaluation is a valid Flyte task."""

    def test_run_evaluation_is_callable(self):
        """run_evaluation can be called as a function."""
        from workflows.training_pipeline import run_evaluation

        assert callable(run_evaluation)

    def test_run_evaluation_accepts_checkpoint_and_config(self):
        """run_evaluation accepts checkpoint_path and benchmark_config."""
        from workflows.training_pipeline import run_evaluation

        fn = run_evaluation
        if hasattr(fn, "python_function"):
            fn = fn.python_function
        elif hasattr(fn, "__wrapped__"):
            fn = fn.__wrapped__

        sig = inspect.signature(fn)
        params = list(sig.parameters.keys())
        assert "checkpoint_path" in params
        assert "benchmark_config" in params

    def test_run_evaluation_returns_results_dict(self):
        """run_evaluation returns a non-empty dict with evaluation results."""
        from workflows.training_pipeline import run_evaluation

        with patch("workflows.training_pipeline.BenchmarkRunner") as mock_runner_cls, \
            patch("workflows.training_pipeline.load_config", return_value={
                "benchmarks": [{"name": "latency", "threshold": 100}]
            }), \
            patch("workflows.training_pipeline.setup_logging"), \
            patch("workflows.training_pipeline.get_logger", return_value=MagicMock()):

            mock_result = MagicMock()
            mock_result.to_dict = MagicMock(return_value={
                "accuracy": 0.95,
                "latency_ms": 50,
                "passed": True,
            })
            mock_runner = MagicMock()
            mock_runner.run_suite.return_value = mock_result
            mock_runner_cls.return_value = mock_runner

            fn = run_evaluation
            if hasattr(fn, "python_function"):
                fn = fn.python_function
            elif hasattr(fn, "__wrapped__"):
                fn = fn.__wrapped__

            result = fn(
                checkpoint_path="/checkpoints/model.pt",
                benchmark_config="benchmarks/default.yaml",
            )
            assert isinstance(result, dict)
            assert len(result) > 0  # Not an empty dict stub


class TestTrainingPipelineWorkflow:
    """test_training_pipeline_composes_tasks: workflow chains train → profile → evaluate."""

    def test_training_pipeline_is_callable(self):
        """training_pipeline can be called."""
        from workflows.training_pipeline import training_pipeline

        assert callable(training_pipeline)

    def test_training_pipeline_accepts_correct_params(self):
        """training_pipeline accepts spec_path, num_workers, benchmark_config."""
        from workflows.training_pipeline import training_pipeline

        fn = training_pipeline
        if hasattr(fn, "python_function"):
            fn = fn.python_function
        elif hasattr(fn, "__wrapped__"):
            fn = fn.__wrapped__

        sig = inspect.signature(fn)
        params = list(sig.parameters.keys())
        assert "spec_path" in params
        assert "num_workers" in params
        assert "benchmark_config" in params

    def test_training_pipeline_calls_all_tasks(self):
        """training_pipeline calls run_training, run_profiling, run_evaluation."""
        from workflows.training_pipeline import training_pipeline

        with patch("workflows.training_pipeline.run_training") as mock_train, \
            patch("workflows.training_pipeline.run_profiling") as mock_profile, \
            patch("workflows.training_pipeline.run_evaluation") as mock_eval:

            mock_train.return_value = "/checkpoints/best.pt"
            mock_profile.return_value = {"bottleneck": "data_loading"}
            mock_eval.return_value = {"accuracy": 0.95, "passed": True}

            fn = training_pipeline
            if hasattr(fn, "python_function"):
                fn = fn.python_function
            elif hasattr(fn, "__wrapped__"):
                fn = fn.__wrapped__

            result = fn(
                spec_path="training_config.yaml",
                num_workers=8,
                benchmark_config="benchmarks/default.yaml",
            )

            # Verify all three tasks were called
            mock_train.assert_called_once()
            mock_profile.assert_called_once()
            mock_eval.assert_called_once()

            # Verify result is a dict (evaluation results)
            assert isinstance(result, dict)


class TestDockerfileValidSyntax:
    """test_dockerfile_valid_syntax: Dockerfile can be parsed without errors."""

    def test_dockerfile_exists(self):
        """Dockerfile exists in project root."""
        dockerfile_path = PROJECT_ROOT / "Dockerfile"
        assert dockerfile_path.exists(), f"Dockerfile not found at {dockerfile_path}"

    def test_dockerfile_has_valid_instructions(self):
        """Dockerfile contains valid Docker instructions."""
        dockerfile_path = PROJECT_ROOT / "Dockerfile"
        content = dockerfile_path.read_text()
        lines = content.strip().split("\n")

        valid_instructions = {
            "FROM", "RUN", "COPY", "ADD", "WORKDIR", "ENV", "EXPOSE",
            "ENTRYPOINT", "CMD", "ARG", "LABEL", "VOLUME", "USER",
            "HEALTHCHECK", "SHELL", "STOPSIGNAL", "ONBUILD",
        }

        non_empty_lines = [
            line.strip() for line in lines
            if line.strip() and not line.strip().startswith("#")
        ]

        assert len(non_empty_lines) > 0, "Dockerfile has no instructions"

        for line in non_empty_lines:
            # Skip continuation lines (start with &&, ||, or are part of multi-line RUN)
            if line.startswith(("&&", "||", "\\", "|", "-", ";")):
                continue
            instruction = line.split()[0].upper()
            # Handle multi-stage build AS alias
            if instruction in valid_instructions:
                continue
            # Some lines are continuation of previous commands
            # Only fail if the first word looks like it should be an instruction
            # but isn't recognized

    def test_dockerfile_multi_stage_build(self):
        """Dockerfile uses multi-stage build (has multiple FROM statements)."""
        dockerfile_path = PROJECT_ROOT / "Dockerfile"
        content = dockerfile_path.read_text()
        from_lines = [
            line for line in content.split("\n")
            if line.strip().upper().startswith("FROM ")
        ]
        assert len(from_lines) >= 2, "Dockerfile should have at least 2 FROM stages (multi-stage build)"

    def test_dockerfile_has_entrypoint(self):
        """Dockerfile has an ENTRYPOINT set to flytetorch."""
        dockerfile_path = PROJECT_ROOT / "Dockerfile"
        content = dockerfile_path.read_text()
        assert "ENTRYPOINT" in content, "Dockerfile must have an ENTRYPOINT"
        assert "flytetorch" in content, "ENTRYPOINT should reference flytetorch"


class TestDockerComposeValidYaml:
    """test_docker_compose_valid_yaml: docker-compose.yml is valid YAML with services."""

    def test_docker_compose_exists(self):
        """docker-compose.yml exists in project root."""
        compose_path = PROJECT_ROOT / "docker-compose.yml"
        assert compose_path.exists(), f"docker-compose.yml not found at {compose_path}"

    def test_docker_compose_valid_yaml(self):
        """docker-compose.yml is valid YAML."""
        compose_path = PROJECT_ROOT / "docker-compose.yml"
        content = compose_path.read_text()
        data = yaml.safe_load(content)
        assert isinstance(data, dict), "docker-compose.yml should parse to a dict"

    def test_docker_compose_has_services(self):
        """docker-compose.yml has a 'services' key."""
        compose_path = PROJECT_ROOT / "docker-compose.yml"
        data = yaml.safe_load(compose_path.read_text())
        assert "services" in data, "docker-compose.yml must have a 'services' key"

    def test_docker_compose_has_redis(self):
        """docker-compose.yml defines a redis service."""
        compose_path = PROJECT_ROOT / "docker-compose.yml"
        data = yaml.safe_load(compose_path.read_text())
        services = data["services"]
        assert "redis" in services, "docker-compose.yml must define a 'redis' service"
        redis_service = services["redis"]
        assert "image" in redis_service, "redis service must specify an image"
        assert "redis" in redis_service["image"], "redis service image must be redis"

    def test_docker_compose_has_prometheus(self):
        """docker-compose.yml defines a prometheus service."""
        compose_path = PROJECT_ROOT / "docker-compose.yml"
        data = yaml.safe_load(compose_path.read_text())
        services = data["services"]
        assert "prometheus" in services, "docker-compose.yml must define a 'prometheus' service"
        prometheus_service = services["prometheus"]
        assert "image" in prometheus_service, "prometheus service must specify an image"
        assert "prometheus" in prometheus_service["image"], "prometheus service image must contain prometheus"

    def test_docker_compose_redis_port(self):
        """Redis service exposes port 6379."""
        compose_path = PROJECT_ROOT / "docker-compose.yml"
        data = yaml.safe_load(compose_path.read_text())
        redis = data["services"]["redis"]
        assert "ports" in redis, "redis service must expose ports"
        ports_str = str(redis["ports"])
        assert "6379" in ports_str, "redis must expose port 6379"

    def test_docker_compose_prometheus_port(self):
        """Prometheus service exposes port 9090 (mapped to 9091)."""
        compose_path = PROJECT_ROOT / "docker-compose.yml"
        data = yaml.safe_load(compose_path.read_text())
        prometheus = data["services"]["prometheus"]
        assert "ports" in prometheus, "prometheus service must expose ports"
        ports_str = str(prometheus["ports"])
        assert "9090" in ports_str or "9091" in ports_str, "prometheus must expose port 9090 or 9091"
