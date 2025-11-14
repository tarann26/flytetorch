"""Tests for Task 5: Model evaluation pipeline — benchmark runner, A/B comparator, report generator."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from flytetorch.evaluation.runner import BenchmarkResult, BenchmarkRunner, EvaluationResult
from flytetorch.evaluation.comparator import ComparisonResult, ModelComparator
from flytetorch.evaluation.report import EvaluationReport


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_CONFIG = {
    "benchmarks": [
        {"name": "latency", "metric_unit": "ms", "threshold": 100.0},
        {"name": "accuracy", "metric_unit": "percent", "threshold": 85.0},
        {"name": "memory", "metric_unit": "MB", "threshold": 2048.0},
    ],
    "evaluation": {"num_runs": 5, "warmup_runs": 2},
}


def _make_evaluation_result(
    checkpoint: str = "/ckpt/model.pt",
    results: list[BenchmarkResult] | None = None,
    overall_passed: bool = True,
) -> EvaluationResult:
    if results is None:
        results = [
            BenchmarkResult("latency", 50.0, "ms", True, 100.0),
            BenchmarkResult("accuracy", 90.0, "percent", True, 85.0),
        ]
    return EvaluationResult(
        checkpoint_path=checkpoint,
        benchmark_results=results,
        overall_passed=overall_passed,
        timestamp="2025-01-01T00:00:00",
    )


# ---------------------------------------------------------------------------
# BenchmarkRunner tests
# ---------------------------------------------------------------------------


class TestBenchmarkRunner:
    def test_init_parses_config(self):
        runner = BenchmarkRunner(SAMPLE_CONFIG)
        assert "latency" in runner._benchmarks
        assert "accuracy" in runner._benchmarks
        assert "memory" in runner._benchmarks
        assert runner._num_runs == 5
        assert runner._warmup_runs == 2

    def test_init_empty_config(self):
        runner = BenchmarkRunner({})
        assert runner._benchmarks == {}
        assert runner._num_runs == 5
        assert runner._warmup_runs == 2

    def test_run_benchmark_unknown_raises(self):
        runner = BenchmarkRunner(SAMPLE_CONFIG)
        with pytest.raises(ValueError, match="Unknown benchmark"):
            runner.run_benchmark("nonexistent", Path("/ckpt"))

    @patch.object(BenchmarkRunner, "_load_model")
    @patch.object(BenchmarkRunner, "_run_latency", return_value=50.0)
    def test_run_benchmark_latency_pass(self, mock_latency, mock_load):
        mock_load.return_value = MagicMock()
        runner = BenchmarkRunner(SAMPLE_CONFIG)
        result = runner.run_benchmark("latency", Path("/ckpt"))
        assert isinstance(result, BenchmarkResult)
        assert result.benchmark_name == "latency"
        assert result.metric_value == 50.0
        assert result.passed is True

    @patch.object(BenchmarkRunner, "_load_model")
    @patch.object(BenchmarkRunner, "_run_latency", return_value=150.0)
    def test_run_benchmark_latency_fail(self, mock_latency, mock_load):
        mock_load.return_value = MagicMock()
        runner = BenchmarkRunner(SAMPLE_CONFIG)
        result = runner.run_benchmark("latency", Path("/ckpt"))
        assert result.passed is False

    @patch.object(BenchmarkRunner, "_load_model")
    @patch.object(BenchmarkRunner, "_run_accuracy", return_value=90.0)
    def test_run_benchmark_accuracy_pass(self, mock_accuracy, mock_load):
        mock_load.return_value = MagicMock()
        runner = BenchmarkRunner(SAMPLE_CONFIG)
        result = runner.run_benchmark("accuracy", Path("/ckpt"))
        assert result.passed is True

    @patch.object(BenchmarkRunner, "_load_model")
    @patch.object(BenchmarkRunner, "_run_accuracy", return_value=70.0)
    def test_run_benchmark_accuracy_fail(self, mock_accuracy, mock_load):
        mock_load.return_value = MagicMock()
        runner = BenchmarkRunner(SAMPLE_CONFIG)
        result = runner.run_benchmark("accuracy", Path("/ckpt"))
        assert result.passed is False

    @patch.object(BenchmarkRunner, "_load_model")
    @patch.object(BenchmarkRunner, "_run_latency", return_value=50.0)
    @patch.object(BenchmarkRunner, "_run_accuracy", return_value=90.0)
    @patch.object(BenchmarkRunner, "_run_memory", return_value=1024.0)
    def test_run_suite_all_pass(self, mock_mem, mock_acc, mock_lat, mock_load):
        mock_load.return_value = MagicMock()
        runner = BenchmarkRunner(SAMPLE_CONFIG)
        result = runner.run_suite(Path("/ckpt"))
        assert isinstance(result, EvaluationResult)
        assert result.overall_passed is True
        assert len(result.benchmark_results) == 3

    @patch.object(BenchmarkRunner, "_load_model")
    @patch.object(BenchmarkRunner, "_run_latency", return_value=150.0)
    @patch.object(BenchmarkRunner, "_run_accuracy", return_value=90.0)
    @patch.object(BenchmarkRunner, "_run_memory", return_value=1024.0)
    def test_run_suite_partial_fail(self, mock_mem, mock_acc, mock_lat, mock_load):
        mock_load.return_value = MagicMock()
        runner = BenchmarkRunner(SAMPLE_CONFIG)
        result = runner.run_suite(Path("/ckpt"))
        assert result.overall_passed is False

    def test_load_config_reads_yaml(self, tmp_path):
        cfg_file = tmp_path / "bench.yaml"
        cfg_file.write_text("benchmarks:\n  - name: latency\n    threshold: 100\n")
        config = BenchmarkRunner.load_config(cfg_file)
        assert "benchmarks" in config


# ---------------------------------------------------------------------------
# ModelComparator tests
# ---------------------------------------------------------------------------


class TestModelComparator:
    def test_compare_shared_benchmarks(self):
        result_a = _make_evaluation_result(results=[
            BenchmarkResult("latency", 100.0, "ms", True, 100.0),
            BenchmarkResult("accuracy", 80.0, "percent", False, 85.0),
        ])
        result_b = _make_evaluation_result(results=[
            BenchmarkResult("latency", 80.0, "ms", True, 100.0),
            BenchmarkResult("accuracy", 90.0, "percent", True, 85.0),
        ])
        comparator = ModelComparator(confidence_level=0.95)
        comparisons = comparator.compare(result_a, result_b)
        assert len(comparisons) == 2
        assert all(isinstance(c, ComparisonResult) for c in comparisons)

    def test_compare_improvement_percent(self):
        result_a = _make_evaluation_result(results=[
            BenchmarkResult("latency", 100.0, "ms", True, 100.0),
        ])
        result_b = _make_evaluation_result(results=[
            BenchmarkResult("latency", 80.0, "ms", True, 100.0),
        ])
        comparator = ModelComparator()
        comparisons = comparator.compare(result_a, result_b)
        assert len(comparisons) == 1
        assert comparisons[0].improvement_percent == pytest.approx(-20.0)

    def test_compare_no_shared_benchmarks(self):
        result_a = _make_evaluation_result(results=[
            BenchmarkResult("latency", 100.0, "ms", True, 100.0),
        ])
        result_b = _make_evaluation_result(results=[
            BenchmarkResult("memory", 1024.0, "MB", True, 2048.0),
        ])
        comparator = ModelComparator()
        comparisons = comparator.compare(result_a, result_b)
        assert len(comparisons) == 0

    def test_compute_significance_identical(self):
        comparator = ModelComparator(confidence_level=0.95)
        p_value, is_sig = comparator.compute_significance(
            [1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0, 1.0]
        )
        assert is_sig is False

    def test_compute_significance_different(self):
        comparator = ModelComparator(confidence_level=0.95)
        p_value, is_sig = comparator.compute_significance(
            [1.0, 1.1, 0.9, 1.0, 1.1], [100.0, 99.5, 100.5, 100.0, 99.8]
        )
        assert is_sig is True


# ---------------------------------------------------------------------------
# EvaluationReport tests
# ---------------------------------------------------------------------------


class TestEvaluationReport:
    def test_to_dict_basic(self):
        eval_result = _make_evaluation_result()
        report = EvaluationReport(eval_result)
        d = report.to_dict()
        assert d["checkpoint_path"] == "/ckpt/model.pt"
        assert d["overall_passed"] is True
        assert len(d["benchmark_results"]) == 2
        assert "comparisons" not in d

    def test_to_dict_with_comparisons(self):
        eval_result = _make_evaluation_result()
        report = EvaluationReport(eval_result)
        comparisons = [
            ComparisonResult("latency", 100.0, 80.0, -20.0, 0.01, True, 0.95),
        ]
        report.add_comparison(comparisons)
        d = report.to_dict()
        assert "comparisons" in d
        assert len(d["comparisons"]) == 1

    def test_to_json_valid(self):
        import json
        eval_result = _make_evaluation_result()
        report = EvaluationReport(eval_result)
        json_str = report.to_json()
        parsed = json.loads(json_str)
        assert "checkpoint_path" in parsed

    def test_to_summary_passed(self):
        eval_result = _make_evaluation_result()
        report = EvaluationReport(eval_result)
        summary = report.to_summary()
        assert "PASSED" in summary
        assert "latency" in summary
        assert "accuracy" in summary

    def test_to_summary_failed(self):
        eval_result = _make_evaluation_result(
            overall_passed=False,
            results=[BenchmarkResult("latency", 150.0, "ms", False, 100.0)],
        )
        report = EvaluationReport(eval_result)
        summary = report.to_summary()
        assert "FAILED" in summary
        assert "FAIL" in summary

    def test_to_summary_with_comparisons(self):
        eval_result = _make_evaluation_result()
        report = EvaluationReport(eval_result)
        comparisons = [
            ComparisonResult("latency", 100.0, 80.0, -20.0, 0.01, True, 0.95),
        ]
        report.add_comparison(comparisons)
        summary = report.to_summary()
        assert "Comparisons:" in summary
        assert "significant" in summary
