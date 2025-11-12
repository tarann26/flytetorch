"""FlyteTorch CLI entrypoint — Click-based CLI with subcommands."""

from __future__ import annotations

from pathlib import Path

import click


# Lazy-loaded module references for mockability.
# These are populated at module level but imported lazily to avoid
# hard failures when dependency modules aren't fully installed.
setup_logging = None
load_config = None
TrainingSpec = None
K8sScheduler = None
ProfileAnalyzer = None
BenchmarkRunner = None
ModelComparator = None
EvaluationReport = None
DatasetSharder = None
DatasetCache = None
DatasetVersioner = None


def _ensure_imports() -> None:
    """Lazily import backend modules on first command invocation."""
    global setup_logging, load_config, TrainingSpec, K8sScheduler
    global ProfileAnalyzer, BenchmarkRunner, ModelComparator, EvaluationReport
    global DatasetSharder, DatasetCache, DatasetVersioner

    if setup_logging is not None:
        return

    from flytetorch.common.logging import setup_logging as _setup_logging
    from flytetorch.common.config import load_config as _load_config
    from flytetorch.orchestrator.spec import TrainingSpec as _TrainingSpec
    from flytetorch.orchestrator.k8s import K8sScheduler as _K8sScheduler
    from flytetorch.profiler.analyzer import ProfileAnalyzer as _ProfileAnalyzer
    from flytetorch.evaluation.runner import BenchmarkRunner as _BenchmarkRunner
    from flytetorch.evaluation.comparator import ModelComparator as _ModelComparator
    from flytetorch.evaluation.report import EvaluationReport as _EvaluationReport
    from flytetorch.dataset.sharding import DatasetSharder as _DatasetSharder
    from flytetorch.dataset.cache import DatasetCache as _DatasetCache
    from flytetorch.dataset.versioning import DatasetVersioner as _DatasetVersioner

    setup_logging = _setup_logging
    load_config = _load_config
    TrainingSpec = _TrainingSpec
    K8sScheduler = _K8sScheduler
    ProfileAnalyzer = _ProfileAnalyzer
    BenchmarkRunner = _BenchmarkRunner
    ModelComparator = _ModelComparator
    EvaluationReport = _EvaluationReport
    DatasetSharder = _DatasetSharder
    DatasetCache = _DatasetCache
    DatasetVersioner = _DatasetVersioner


@click.group()
@click.option(
    "--log-level",
    default="INFO",
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"]),
)
@click.pass_context
def cli(ctx: click.Context, log_level: str) -> None:
    """FlyteTorch — Distributed ML Training Orchestration Platform."""
    _ensure_imports()
    setup_logging(log_level=log_level)
    ctx.ensure_object(dict)
    ctx.obj["log_level"] = log_level


@cli.command()
@click.option("--spec", required=True, type=click.Path(exists=True), help="Path to training spec YAML")
@click.option("--namespace", default="default", help="Kubernetes namespace")
def train(spec: str, namespace: str) -> None:
    """Submit a distributed training job."""
    config_data = load_config(Path(spec))
    training_spec = TrainingSpec.from_dict(config_data)
    training_spec.validate()
    scheduler = K8sScheduler(namespace=namespace)
    job_id = scheduler.submit_job(training_spec)
    click.echo(f"Submitted training job: {job_id}")


@cli.command()
@click.argument("job_id")
@click.option("--output", default="text", type=click.Choice(["text", "json"]), help="Output format")
def profile(job_id: str, output: str) -> None:
    """Analyze profiling data for a training job."""
    click.echo(f"Profiling job: {job_id} (output={output})")


@cli.command()
@click.option(
    "--checkpoint", required=True, type=click.Path(exists=True), help="Path to model checkpoint"
)
@click.option(
    "--benchmark", required=True, type=click.Path(exists=True), help="Path to benchmark config YAML"
)
@click.option(
    "--compare-to", default=None, type=click.Path(exists=True),
    help="Optional baseline checkpoint for A/B comparison",
)
def evaluate(checkpoint: str, benchmark: str, compare_to: str | None) -> None:
    """Evaluate a model checkpoint against benchmarks."""
    bench_config = BenchmarkRunner.load_config(Path(benchmark))
    runner = BenchmarkRunner(bench_config)
    result = runner.run_suite(Path(checkpoint))
    report = EvaluationReport(result)

    if compare_to is not None:
        baseline_result = runner.run_suite(Path(compare_to))
        comparator = ModelComparator()
        comparisons = comparator.compare(baseline_result, result)
        report.add_comparison(comparisons)

    click.echo(report.to_summary())


@cli.command()
@click.option("--config", required=True, type=click.Path(exists=True), help="Dataset config YAML")
@click.option("--num-workers", default=1, type=int, help="Number of workers for sharding")
@click.option("--cache-url", default="redis://localhost:6379", help="Redis cache URL")
def dataset(config: str, num_workers: int, cache_url: str) -> None:
    """Prepare and manage training datasets."""
    click.echo(f"Preparing dataset with {num_workers} workers")


@cli.command()
@click.argument("job_name")
@click.option("--namespace", default="default", help="Kubernetes namespace")
def status(job_name: str, namespace: str) -> None:
    """Check the status of a training job."""
    scheduler = K8sScheduler(namespace=namespace)
    job_status = scheduler.get_job_status(job_name)
    click.echo(f"Job {job_name}: {job_status}")
