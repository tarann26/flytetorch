"""Tests for flytetorch.evaluation: runner, comparator, and report modules."""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from flytetorch.evaluation.runner import BenchmarkResult, BenchmarkRunner, EvaluationResult
from flytetorch.evaluation.comparator import ComparisonResult, ModelComparator
from flytetorch.evaluation.report import EvaluationReport


# ─────────────────────────────────────────────────────────
# BenchmarkRunner Tests
# ─────────────────────────────────────────────────────────

SAMPLE_CONFIG = {
    "benchmarks": [
        {"name": "latency", "threshold": 100.0, "metric_unit": "ms"},
        {"name": "accuracy", "threshold": 85.0, "metric_unit": "percent"},
        {"name": "memory", "threshold": 2048.0, "metric_unit": "MB"},
    ],
    "evaluation": {"num_runs": 5, "warmup_runs": 2},
}


class TestBenchmarkRunner:
    def test_runner_init_stores_config(self):
        """BenchmarkRunner(config) stores the benchmark configuration."""
        runner = BenchmarkRunner(SAMPLE_CONFIG)
        assert runner.config is SAMPLE_CONFIG

    @patch.object(BenchmarkRunner, "_load_model")
    @patch.object(BenchmarkRunner, "_run_latency", return_value=50.0)
    def test_run_benchmark_returns_result(self, mock_latency, mock_load):
        """run_benchmark("latency", ...) returns a BenchmarkResult with correct name."""
        mock_load.return_value = MagicMock()
        runner = BenchmarkRunner(SAMPLE_CONFIG)
        result = runner.run_benchmark("latency", Path("/fake/checkpoint.pt"))
        assert isinstance(result, BenchmarkResult)
        assert result.benchmark_name == "latency"

    @patch.object(BenchmarkRunner, "_load_model")
    @patch.object(BenchmarkRunner, "_run_latency", return_value=50.0)
    def test_run_benchmark_passes_threshold(self, mock_latency, mock_load):
        """Given latency=50ms and threshold=100ms, passed is True."""
        mock_load.return_value = MagicMock()
        runner = BenchmarkRunner(SAMPLE_CONFIG)
        result = runner.run_benchmark("latency", Path("/fake/checkpoint.pt"))
        assert result.passed is True
        assert result.metric_value == 50.0
        assert result.threshold == 100.0

    @patch.object(BenchmarkRunner, "_load_model")
    @patch.object(BenchmarkRunner, "_run_latency", return_value=150.0)
    def test_run_benchmark_fails_threshold(self, mock_latency, mock_load):
        """Given latency=150ms and threshold=100ms, passed is False."""
        mock_load.return_value = MagicMock()
        runner = BenchmarkRunner(SAMPLE_CONFIG)
        result = runner.run_benchmark("latency", Path("/fake/checkpoint.pt"))
        assert result.passed is False
        assert result.metric_value == 150.0

    @patch.object(BenchmarkRunner, "_load_model")
    @patch.object(BenchmarkRunner, "_run_latency", return_value=50.0)
    @patch.object(BenchmarkRunner, "_run_accuracy", return_value=90.0)
    @patch.object(BenchmarkRunner, "_run_memory", return_value=512.0)
    def test_run_suite_runs_all_benchmarks(self, mock_mem, mock_acc, mock_lat, mock_load):
        """run_suite returns EvaluationResult with results for each configured benchmark."""
        mock_load.return_value = MagicMock()
        runner = BenchmarkRunner(SAMPLE_CONFIG)
        result = runner.run_suite(Path("/fake/checkpoint.pt"))
        assert isinstance(result, EvaluationResult)
        assert len(result.benchmark_results) == 3
        names = {r.benchmark_name for r in result.benchmark_results}
        assert names == {"latency", "accuracy", "memory"}

    @patch.object(BenchmarkRunner, "_load_model")
    @patch.object(BenchmarkRunner, "_run_latency", return_value=50.0)
    @patch.object(BenchmarkRunner, "_run_accuracy", return_value=90.0)
    @patch.object(BenchmarkRunner, "_run_memory", return_value=512.0)
    def test_run_suite_overall_passed_all_pass(self, mock_mem, mock_acc, mock_lat, mock_load):
        """When all benchmarks pass, overall_passed is True."""
        mock_load.return_value = MagicMock()
        runner = BenchmarkRunner(SAMPLE_CONFIG)
        result = runner.run_suite(Path("/fake/checkpoint.pt"))
        assert result.overall_passed is True

    @patch.object(BenchmarkRunner, "_load_model")
    @patch.object(BenchmarkRunner, "_run_latency", return_value=50.0)
    @patch.object(BenchmarkRunner, "_run_accuracy", return_value=50.0)  # below 85 threshold
    @patch.object(BenchmarkRunner, "_run_memory", return_value=512.0)
    def test_run_suite_overall_failed_one_fails(self, mock_mem, mock_acc, mock_lat, mock_load):
        """When one benchmark fails, overall_passed is False."""
        mock_load.return_value = MagicMock()
        runner = BenchmarkRunner(SAMPLE_CONFIG)
        result = runner.run_suite(Path("/fake/checkpoint.pt"))
        assert result.overall_passed is False

    def test_load_config_parses_yaml(self, tmp_path):
        """load_config(path) returns a dict with benchmarks key."""
        config_file = tmp_path / "bench.yaml"
        config_file.write_text(
            "benchmarks:\n  - name: latency\n    threshold: 100.0\n    metric_unit: ms\n"
        )
        result = BenchmarkRunner.load_config(config_file)
        assert "benchmarks" in result
        assert result["benchmarks"][0]["name"] == "latency"


# ─────────────────────────────────────────────────────────
# ModelComparator Tests
# ─────────────────────────────────────────────────────────

def _make_eval_result(benchmarks: list[tuple[str, float, str, float]], passed: bool = True):
    """Helper to create EvaluationResult with given benchmarks."""
    results = [
        BenchmarkResult(
            benchmark_name=name,
            metric_value=value,
            metric_unit=unit,
            passed=True,
            threshold=threshold,
        )
        for name, value, unit, threshold in benchmarks
    ]
    return EvaluationResult(
        checkpoint_path="/fake/model.pt",
        benchmark_results=results,
        overall_passed=passed,
        timestamp="2025-01-01T00:00:00Z",
    )


class TestModelComparator:
    def test_compare_returns_comparison_per_benchmark(self):
        """Comparing two results with 3 shared benchmarks returns 3 ComparisonResult."""
        result_a = _make_eval_result([
            ("latency", 80.0, "ms", 100.0),
            ("accuracy", 80.0, "percent", 85.0),
            ("memory", 1000.0, "MB", 2048.0),
        ])
        result_b = _make_eval_result([
            ("latency", 70.0, "ms", 100.0),
            ("accuracy", 90.0, "percent", 85.0),
            ("memory", 900.0, "MB", 2048.0),
        ])
        comparator = ModelComparator(confidence_level=0.95)
        comparisons = comparator.compare(result_a, result_b)
        assert len(comparisons) == 3
        assert all(isinstance(c, ComparisonResult) for c in comparisons)

    def test_compare_computes_improvement(self):
        """model_a=80%, model_b=90% yields positive improvement_percent."""
        result_a = _make_eval_result([("accuracy", 80.0, "percent", 85.0)])
        result_b = _make_eval_result([("accuracy", 90.0, "percent", 85.0)])
        comparator = ModelComparator()
        comparisons = comparator.compare(result_a, result_b)
        assert len(comparisons) == 1
        assert comparisons[0].improvement_percent > 0

    def test_compute_significance_significant(self):
        """Given clearly different distributions, returns (p_value < 0.05, True)."""
        comparator = ModelComparator(confidence_level=0.95)
        values_a = [80, 82, 81, 79, 83]
        values_b = [90, 91, 89, 92, 88]
        p_value, is_significant = comparator.compute_significance(values_a, values_b)
        assert p_value < 0.05
        assert is_significant is True

    def test_compute_significance_not_significant(self):
        """Given similar distributions, returns (p_value > 0.05, False)."""
        comparator = ModelComparator(confidence_level=0.95)
        values_a = [80.0, 80.1, 79.9, 80.2, 79.8]
        values_b = [80.1, 80.0, 80.2, 79.9, 80.1]
        p_value, is_significant = comparator.compute_significance(values_a, values_b)
        assert p_value > 0.05
        assert is_significant is False

    def test_comparator_confidence_level(self):
        """ModelComparator(confidence_level=0.99) uses 0.99 for significance testing."""
        comparator = ModelComparator(confidence_level=0.99)
        assert comparator.confidence_level == 0.99


# ─────────────────────────────────────────────────────────
# EvaluationReport Tests
# ─────────────────────────────────────────────────────────

class TestEvaluationReport:
    def _sample_eval_result(self):
        return _make_eval_result([
            ("latency", 50.0, "ms", 100.0),
            ("accuracy", 90.0, "percent", 85.0),
        ])

    def test_report_to_dict_contains_results(self):
        """to_dict() includes benchmark_results and overall_passed keys."""
        report = EvaluationReport(self._sample_eval_result())
        d = report.to_dict()
        assert "benchmark_results" in d
        assert "overall_passed" in d
        assert len(d["benchmark_results"]) == 2

    def test_report_to_json_valid(self):
        """to_json() returns valid JSON string."""
        report = EvaluationReport(self._sample_eval_result())
        j = report.to_json()
        parsed = json.loads(j)
        assert "benchmark_results" in parsed

    def test_report_to_summary_readable(self):
        """to_summary() returns a non-empty string with benchmark names."""
        report = EvaluationReport(self._sample_eval_result())
        summary = report.to_summary()
        assert len(summary) > 0
        assert "latency" in summary
        assert "accuracy" in summary

    def test_report_with_comparison(self):
        """After add_comparison, to_dict() includes comparison data."""
        report = EvaluationReport(self._sample_eval_result())
        comparisons = [
            ComparisonResult(
                benchmark_name="latency",
                model_a_value=80.0,
                model_b_value=50.0,
                improvement_percent=-37.5,
                p_value=0.01,
                statistically_significant=True,
                confidence_level=0.95,
            )
        ]
        report.add_comparison(comparisons)
        d = report.to_dict()
        assert "comparisons" in d
        assert len(d["comparisons"]) == 1
