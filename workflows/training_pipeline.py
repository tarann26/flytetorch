"""Flyte workflow definitions for the FlyteTorch training pipeline.

Defines Flyte tasks for training execution, profiling, and evaluation,
composed into an end-to-end training pipeline workflow.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Flyte imports — these are optional at import time for testability
try:
    from flytekit import task, workflow
except ImportError:
    # Allow running without flytekit installed (for unit testing).
    # These no-op decorators simply return the original function unchanged.
    def task(fn=None, **kwargs):  # type: ignore[misc]
        if fn is not None:
            return fn
        def wrapper(f):
            return f
        return wrapper

    def workflow(fn=None, **kwargs):  # type: ignore[misc]
        if fn is not None:
            return fn
        def wrapper(f):
            return f
        return wrapper

# Internal dependency imports — guarded so the module can be imported
# even when the full flytetorch package isn't installed (e.g. in tests).
try:
    from flytetorch.orchestrator.spec import TrainingSpec
except ImportError:
    TrainingSpec = None  # type: ignore[assignment, misc]

try:
    from flytetorch.orchestrator.k8s import K8sScheduler
except ImportError:
    K8sScheduler = None  # type: ignore[assignment, misc]

try:
    from flytetorch.profiler.analyzer import ProfileAnalyzer
except ImportError:
    ProfileAnalyzer = None  # type: ignore[assignment, misc]

try:
    from flytetorch.evaluation.runner import BenchmarkRunner
except ImportError:
    BenchmarkRunner = None  # type: ignore[assignment, misc]

try:
    from flytetorch.common.config import load_config
except ImportError:
    load_config = None  # type: ignore[assignment]

try:
    from flytetorch.common.logging import setup_logging, get_logger
except ImportError:
    setup_logging = None  # type: ignore[assignment]
    get_logger = None  # type: ignore[assignment]


@task
def run_training(
    spec_path: str,
    num_workers: int = 4,
) -> str:
    """Execute a distributed training job.

    Args:
        spec_path: Path to training spec YAML.
        num_workers: Number of distributed workers.

    Returns:
        Path to the best checkpoint produced.
    """
    if setup_logging is not None:
        setup_logging()
    logger = get_logger("run_training") if get_logger is not None else None

    # Load the training spec from YAML
    config_data = load_config(Path(spec_path))
    config_data["num_workers"] = num_workers

    # Build a TrainingSpec from config
    spec = TrainingSpec.from_dict(config_data)

    if logger:
        logger.info("submitting_training_job", job_name=spec.job_name)

    # Schedule the training job on Kubernetes
    scheduler = K8sScheduler()
    job_id = scheduler.submit_job(spec)

    # Wait for completion — in a real workflow this would be async/polling
    status = scheduler.get_job_status(job_id)
    if logger:
        logger.info("training_complete", job_id=job_id, status=status)

    # Return the checkpoint path convention
    checkpoint_path = f"/checkpoints/{job_id}/best.pt"
    return checkpoint_path


@task
def run_profiling(
    job_id: str,
) -> dict[str, Any]:
    """Run profiling analysis on a completed training job.

    Args:
        job_id: ID of the completed training job.

    Returns:
        Profiling analysis results as a dict.
    """
    if setup_logging is not None:
        setup_logging()
    logger = get_logger("run_profiling") if get_logger is not None else None

    if logger:
        logger.info("starting_profiling", job_id=job_id)

    analyzer = ProfileAnalyzer()
    analysis = analyzer.analyze()
    analysis_json = analyzer.to_json(analysis)

    if logger:
        logger.info("profiling_complete", job_id=job_id)

    return json.loads(analysis_json)


@task
def run_evaluation(
    checkpoint_path: str,
    benchmark_config: str = "benchmarks/default.yaml",
) -> dict[str, Any]:
    """Evaluate a model checkpoint against benchmarks.

    Args:
        checkpoint_path: Path to the model checkpoint.
        benchmark_config: Path to benchmark configuration.

    Returns:
        Evaluation results as a dict.
    """
    if setup_logging is not None:
        setup_logging()
    logger = get_logger("run_evaluation") if get_logger is not None else None

    if logger:
        logger.info("starting_evaluation", checkpoint_path=checkpoint_path)

    # Load benchmark config
    config = load_config(Path(benchmark_config))

    # Run benchmarks
    runner = BenchmarkRunner(config)
    result = runner.run_suite(Path(checkpoint_path))

    if logger:
        logger.info("evaluation_complete", checkpoint_path=checkpoint_path)

    return result.to_dict()


@workflow
def training_pipeline(
    spec_path: str,
    num_workers: int = 4,
    benchmark_config: str = "benchmarks/default.yaml",
) -> dict[str, Any]:
    """End-to-end training pipeline: train → profile → evaluate.

    Args:
        spec_path: Path to training spec YAML.
        num_workers: Number of distributed workers.
        benchmark_config: Path to benchmark suite config.

    Returns:
        Evaluation results from the pipeline.
    """
    # Step 1: Run distributed training
    checkpoint_path = run_training(spec_path=spec_path, num_workers=num_workers)

    # Step 2: Profile the completed training job (uses spec_path as job reference)
    run_profiling(job_id=spec_path)

    # Step 3: Evaluate the resulting checkpoint
    eval_results = run_evaluation(
        checkpoint_path=checkpoint_path,
        benchmark_config=benchmark_config,
    )

    return eval_results
