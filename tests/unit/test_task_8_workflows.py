"""Tests for Task 8: Flyte workflow definitions, Dockerfile, and docker-compose."""

from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Workflow module tests
# ---------------------------------------------------------------------------


class TestWorkflowModule:
    def test_workflow_module_importable(self):
        from workflows import training_pipeline
        assert training_pipeline is not None

    def test_run_training_defined(self):
        from workflows.training_pipeline import run_training
        assert callable(run_training)

    def test_run_profiling_defined(self):
        from workflows.training_pipeline import run_profiling
        assert callable(run_profiling)

    def test_run_evaluation_defined(self):
        from workflows.training_pipeline import run_evaluation
        assert callable(run_evaluation)

    def test_training_pipeline_defined(self):
        from workflows.training_pipeline import training_pipeline
        assert callable(training_pipeline)


# ---------------------------------------------------------------------------
# Dockerfile tests
# ---------------------------------------------------------------------------


class TestDockerfile:
    def test_dockerfile_exists(self):
        dockerfile = PROJECT_ROOT / "Dockerfile"
        assert dockerfile.exists(), "Dockerfile does not exist"

    def test_dockerfile_multi_stage(self):
        content = (PROJECT_ROOT / "Dockerfile").read_text()
        assert "FROM" in content
        # Multi-stage build: should have at least two FROM directives
        from_count = content.count("FROM ")
        assert from_count >= 2, "Dockerfile should use multi-stage build"

    def test_dockerfile_has_gpu_base(self):
        content = (PROJECT_ROOT / "Dockerfile").read_text()
        assert "nvidia/cuda" in content or "cuda" in content.lower(), \
            "Dockerfile should use a GPU-enabled base image"

    def test_dockerfile_has_entrypoint(self):
        content = (PROJECT_ROOT / "Dockerfile").read_text()
        assert "ENTRYPOINT" in content or "CMD" in content, \
            "Dockerfile should define an ENTRYPOINT or CMD"

    def test_dockerfile_copies_source(self):
        content = (PROJECT_ROOT / "Dockerfile").read_text()
        assert "COPY" in content
        assert "src/" in content


# ---------------------------------------------------------------------------
# docker-compose tests
# ---------------------------------------------------------------------------


class TestDockerCompose:
    def test_docker_compose_exists(self):
        compose_file = PROJECT_ROOT / "docker-compose.yml"
        assert compose_file.exists(), "docker-compose.yml does not exist"

    def test_docker_compose_has_redis(self):
        content = (PROJECT_ROOT / "docker-compose.yml").read_text()
        assert "redis" in content, "docker-compose.yml must define a Redis service"

    def test_docker_compose_has_prometheus(self):
        content = (PROJECT_ROOT / "docker-compose.yml").read_text()
        assert "prometheus" in content, "docker-compose.yml must define a Prometheus service"

    def test_docker_compose_redis_port(self):
        content = (PROJECT_ROOT / "docker-compose.yml").read_text()
        assert "6379" in content, "Redis service should expose port 6379"
