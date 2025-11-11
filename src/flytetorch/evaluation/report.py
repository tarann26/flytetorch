"""Evaluation report generation."""
import json
from dataclasses import asdict
from typing import Any

from flytetorch.evaluation.runner import EvaluationResult
from flytetorch.evaluation.comparator import ComparisonResult


class EvaluationReport:
    """Generates evaluation reports from benchmark results."""

    def __init__(self, evaluation_result: EvaluationResult) -> None:
        self.evaluation_result = evaluation_result
        self._comparisons: list[ComparisonResult] = []

    def add_comparison(self, comparisons: list[ComparisonResult]) -> None:
        self._comparisons = comparisons

    def to_dict(self) -> dict[str, Any]:
        result = {
            "checkpoint_path": self.evaluation_result.checkpoint_path,
            "overall_passed": self.evaluation_result.overall_passed,
            "timestamp": self.evaluation_result.timestamp,
            "benchmark_results": [
                asdict(br) for br in self.evaluation_result.benchmark_results
            ],
        }
        if self._comparisons:
            result["comparisons"] = [asdict(c) for c in self._comparisons]
        return result

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def to_summary(self) -> str:
        lines = []
        status = "PASSED" if self.evaluation_result.overall_passed else "FAILED"
        lines.append(f"Evaluation Report: {status}")
        lines.append(f"Checkpoint: {self.evaluation_result.checkpoint_path}")
        lines.append(f"Timestamp: {self.evaluation_result.timestamp}")
        lines.append("")
        lines.append("Benchmarks:")
        for br in self.evaluation_result.benchmark_results:
            mark = "PASS" if br.passed else "FAIL"
            lines.append(
                f"  [{mark}] {br.benchmark_name}: "
                f"{br.metric_value:.2f} {br.metric_unit} "
                f"(threshold: {br.threshold:.2f})"
            )

        if self._comparisons:
            lines.append("")
            lines.append("Comparisons:")
            for c in self._comparisons:
                sig = "significant" if c.statistically_significant else "not significant"
                lines.append(
                    f"  {c.benchmark_name}: "
                    f"{c.model_a_value:.2f} -> {c.model_b_value:.2f} "
                    f"({c.improvement_percent:+.1f}%, p={c.p_value:.4f}, {sig})"
                )

        return "\n".join(lines)
