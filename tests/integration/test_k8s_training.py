"""Integration tests for the FlyteTorch training pipeline.

These tests verify that the orchestrator, profiler, evaluation, and dataset
components integrate correctly through their public interfaces. All external
dependencies (K8s, Redis, GPU) are mocked.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from flytetorch.orchestrator.spec import ResourceRequirements, TrainingSpec
from flytetorch.orchestrator.k8s import K8sScheduler
from flytetorch.orchestrator.fault import FaultEvent, FaultHandler
from flytetorch.profiler.hooks import TrainingProfiler
from flytetorch.profiler.analyzer import ProfileAnalyzer
from flytetorch.evaluation.runner import BenchmarkRunner, EvaluationResult, BenchmarkResult
from flytetorch.evaluation.comparator import ModelComparator
from flytetorch.evaluation.report import EvaluationReport
from flytetorch.dataset.sharding import DatasetSharder
from flytetorch.dataset.cache import DatasetCache
from flytetorch.dataset.versioning import DatasetVersioner


def _make_spec(**overrides: object) -> TrainingSpec:
    """Create a sample TrainingSpec with sensible defaults for testing."""
    defaults: dict = dict(
        job_name="integration-test-job",
        model_name="resnet50",
        dataset_path="/data/imagenet",
        num_workers=4,
        backend="nccl",
        batch_size=64,
        learning_rate=0.001,
        max_epochs=10,
        checkpoint_dir="./checkpoints",
        resources=ResourceRequirements(gpus=2, cpus=8, memory_gb=32.0),
    )
    defaults.update(overrides)
    return TrainingSpec(**defaults)


class TestTrainingPipelineIntegration:
    """Integration tests for the end-to-end training pipeline."""

    def test_spec_to_k8s_job_flow(self) -> None:
        """Verify TrainingSpec -> K8sScheduler -> job submission works end-to-end.

        Creates a TrainingSpec, passes it to K8sScheduler.create_job_manifest(),
        and verifies the manifest has the correct structure including metadata,
        container spec, and GPU resource requests.
        """
        spec = _make_spec()
        spec.validate()

        scheduler = K8sScheduler(namespace="ml-training")
        manifest = scheduler.create_job_manifest(spec)

        # Manifest should be a dict with Kubernetes Job structure
        assert isinstance(manifest, dict), "Manifest must be a dictionary"
        assert manifest.get("kind") == "Job", "Manifest kind must be 'Job'"

        # Metadata should contain the job name
        metadata = manifest.get("metadata", {})
        assert metadata.get("name") == spec.job_name, (
            "Manifest metadata.name must match spec.job_name"
        )

        # Verify GPU resource requests exist in the container spec
        pod_spec = manifest.get("spec", {}).get("template", {}).get("spec", {})
        containers = pod_spec.get("containers", [])
        assert len(containers) > 0, "Must have at least one container"

        # Check that GPU resources are requested
        resources = containers[0].get("resources", {})
        limits = resources.get("limits", {})
        assert "nvidia.com/gpu" in limits, "Must request GPU resources"
        assert int(limits["nvidia.com/gpu"]) == spec.resources.gpus

    def test_training_with_profiling(self) -> None:
        """Verify training execution produces profiling data that can be analyzed.

        Simulates training phases via TrainingProfiler.record_phase(), then passes
        the profiler to ProfileAnalyzer.analyze() and verifies the bottleneck
        classification result.
        """
        profiler = TrainingProfiler()

        # Simulate an I/O-bound training run: data loading dominates
        for step in range(10):
            profiler.record_phase("data_loading", 70.0, step=step)
            profiler.record_phase("forward", 10.0, step=step)
            profiler.record_phase("backward", 12.0, step=step)
            profiler.record_phase("grad_sync", 8.0, step=step)

        # Verify profiler collected data
        summary = profiler.get_phase_summary()
        assert "data_loading" in summary, "Phase summary must include data_loading"
        assert summary["data_loading"]["mean"] == pytest.approx(70.0)
        assert summary["forward"]["mean"] == pytest.approx(10.0)

        # Analyze the profiling data
        analyzer = ProfileAnalyzer(profiler)
        analysis = analyzer.analyze()

        # Should be classified as I/O-bound since data_loading dominates (70%)
        assert analysis.classification == "io_bound", (
            f"Expected io_bound classification, got {analysis.classification}"
        )
        assert analysis.total_time_ms > 0, "Total time must be positive"
        assert len(analysis.recommendations) > 0, "Should have recommendations"

    def test_checkpoint_evaluation_flow(self) -> None:
        """Verify checkpoint -> benchmark runner -> report generation flow.

        Runs BenchmarkRunner.run_suite() with a mock checkpoint, passes the result
        to EvaluationReport, and verifies the report contains meaningful output.
        """
        # Create a mock model that behaves like a PyTorch model
        mock_model = MagicMock()
        mock_output = MagicMock()
        mock_output.item.return_value = 90.0
        mock_model.return_value = mock_output
        mock_model.parameters.return_value = []

        config = {
            "benchmarks": [
                {"name": "latency", "threshold": 100.0, "metric_unit": "ms"},
                {"name": "accuracy", "threshold": 85.0, "metric_unit": "percent"},
                {"name": "memory", "threshold": 2048.0, "metric_unit": "MB"},
            ],
            "evaluation": {"num_runs": 5, "warmup_runs": 2},
        }

        runner = BenchmarkRunner(config)
        checkpoint_path = Path("/tmp/mock_checkpoint.pt")

        # Patch torch.load to return our mock model, and torch.randn to return
        # a MagicMock that works with the runner internals
        import sys
        torch_mock = sys.modules["torch"]
        torch_mock.load.return_value = mock_model
        torch_mock.randn.return_value = MagicMock()
        torch_mock.cuda.is_available.return_value = False

        result = runner.run_suite(checkpoint_path)

        # Verify evaluation result structure
        assert isinstance(result, EvaluationResult)
        assert len(result.benchmark_results) == 3, "Should run all 3 benchmarks"
        assert result.checkpoint_path == str(checkpoint_path)
        assert isinstance(result.overall_passed, bool)

        # Generate report from the evaluation result
        report = EvaluationReport(result)
        summary = report.to_summary()

        assert isinstance(summary, str), "Summary must be a string"
        assert len(summary) > 0, "Summary must not be empty"
        # Summary should mention benchmark names
        assert "latency" in summary.lower() or "accuracy" in summary.lower(), (
            "Summary should reference benchmark names"
        )

    def test_evaluation_with_comparison(self) -> None:
        """Verify A/B comparison between two checkpoint evaluations.

        Runs two evaluations, passes both to ModelComparator.compare(), and verifies
        comparison results contain improvement metrics.
        """
        # Create two evaluation results to compare
        result_a = EvaluationResult(
            checkpoint_path="/checkpoints/v1.pt",
            benchmark_results=[
                BenchmarkResult(
                    benchmark_name="latency",
                    metric_value=80.0,
                    metric_unit="ms",
                    passed=True,
                    threshold=100.0,
                ),
                BenchmarkResult(
                    benchmark_name="accuracy",
                    metric_value=88.0,
                    metric_unit="percent",
                    passed=True,
                    threshold=85.0,
                ),
            ],
            overall_passed=True,
            timestamp="2025-01-01T00:00:00",
        )

        result_b = EvaluationResult(
            checkpoint_path="/checkpoints/v2.pt",
            benchmark_results=[
                BenchmarkResult(
                    benchmark_name="latency",
                    metric_value=65.0,
                    metric_unit="ms",
                    passed=True,
                    threshold=100.0,
                ),
                BenchmarkResult(
                    benchmark_name="accuracy",
                    metric_value=92.0,
                    metric_unit="percent",
                    passed=True,
                    threshold=85.0,
                ),
            ],
            overall_passed=True,
            timestamp="2025-01-01T01:00:00",
        )

        comparator = ModelComparator(confidence_level=0.95)
        comparisons = comparator.compare(result_a, result_b)

        assert len(comparisons) == 2, "Should compare both shared benchmarks"

        # Find accuracy comparison
        accuracy_cmp = next(
            (c for c in comparisons if c.benchmark_name == "accuracy"), None
        )
        assert accuracy_cmp is not None, "Must include accuracy comparison"
        assert accuracy_cmp.model_a_value == pytest.approx(88.0)
        assert accuracy_cmp.model_b_value == pytest.approx(92.0)
        assert accuracy_cmp.improvement_percent > 0, (
            "Model B accuracy is higher, improvement should be positive"
        )

    def test_dataset_preparation_flow(self) -> None:
        """Verify dataset sharding -> caching -> versioning flow.

        Creates shards via DatasetSharder, caches data via DatasetCache (mocked Redis),
        and versions a directory via DatasetVersioner. Verifies all produce valid output.
        """
        # Step 1: Shard a dataset across 4 workers
        sharder = DatasetSharder(num_workers=4)
        shards = sharder.compute_shards(dataset_size=1000)

        assert len(shards) == 4, "Must produce one shard per worker"
        total_items = sum(s.shard_size for s in shards)
        assert total_items == 1000, "Shards must cover all dataset items"

        # Verify no overlap between shards
        all_indices = set()
        for shard in shards:
            shard_indices = set(range(shard.start_index, shard.end_index))
            assert len(shard_indices & all_indices) == 0, "Shards must not overlap"
            all_indices |= shard_indices
        assert len(all_indices) == 1000, "All indices must be covered"

        # Step 2: Cache preprocessed data using injected mock client
        mock_redis_client = MagicMock()
        mock_redis_client.get.return_value = None
        mock_redis_client.set.return_value = True
        mock_redis_client.ping.return_value = True

        cache = DatasetCache(
            redis_url="redis://localhost:6379",
            namespace="test",
            _client=mock_redis_client,
        )
        set_result = cache.set("shard-0-item-0", b"preprocessed_data")
        assert set_result is True, "Cache set should succeed"

        mock_redis_client.get.return_value = b"preprocessed_data"
        get_result = cache.get("shard-0-item-0")
        assert get_result == b"preprocessed_data", "Cache get should return stored data"

        # Step 3: Version a dataset directory
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            (tmppath / "train.csv").write_text("col1,col2\n1,2\n3,4")
            (tmppath / "val.csv").write_text("col1,col2\n5,6")

            versioner = DatasetVersioner()
            version = versioner.hash_directory(tmppath)

            assert version is not None, "hash_directory must not return None"
            assert version.num_files == 2, "Should hash 2 files"
            assert len(version.version_hash) > 0, "Version hash must not be empty"
            assert version.total_size_bytes > 0, "Total size must be positive"

    def test_fault_recovery_flow(self) -> None:
        """Verify fault detection -> restart decision -> re-submission flow.

        Simulates an OOM exception via FaultHandler.detect_fault(), verifies
        should_restart() returns True, and simulates re-submission via K8sScheduler.
        """
        spec = _make_spec()

        handler = FaultHandler(spec, max_retries=3, backoff_seconds=1.0)

        # Simulate an OOM error
        oom_error = RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        fault_event = handler.detect_fault(oom_error)

        assert isinstance(fault_event, FaultEvent)
        assert fault_event.fault_type == "oom", (
            f"Expected fault_type='oom', got '{fault_event.fault_type}'"
        )
        assert fault_event.recoverable is True, "OOM should be recoverable"

        # Record the fault and check restart decision
        handler.record_fault(fault_event)
        assert handler.should_restart() is True, (
            "Should restart: only 1 fault with max_retries=3"
        )
        assert handler.retry_count == 1

        # Simulate another fault
        nccl_error = RuntimeError("NCCL error: unhandled system error")
        fault_event2 = handler.detect_fault(nccl_error)
        assert fault_event2.fault_type == "nccl"
        handler.record_fault(fault_event2)

        # Still within retry budget
        assert handler.should_restart() is True
        assert handler.retry_count == 2

        # Verify fault history
        history = handler.get_fault_history()
        assert len(history) == 2, "Should have 2 recorded faults"
        assert history[0].fault_type == "oom"
        assert history[1].fault_type == "nccl"
