"""Benchmark execution engine for model evaluation."""
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

import yaml

from flytetorch.common.logging import get_logger

logger = get_logger(__name__)


@dataclass
class BenchmarkResult:
    """Result of a single benchmark run."""
    benchmark_name: str
    metric_value: float
    metric_unit: str
    passed: bool
    threshold: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    """Aggregate result of all benchmarks for a checkpoint."""
    checkpoint_path: str
    benchmark_results: list[BenchmarkResult]
    overall_passed: bool
    timestamp: str


class BenchmarkRunner:
    """Executes benchmark suites against model checkpoints."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self._benchmarks = {b["name"]: b for b in config.get("benchmarks", [])}
        eval_cfg = config.get("evaluation", {})
        self._num_runs = eval_cfg.get("num_runs", 5)
        self._warmup_runs = eval_cfg.get("warmup_runs", 2)

    def _load_model(self, checkpoint_path: Path) -> Any:
        model = torch.load(checkpoint_path, weights_only=False)
        # Set model to evaluation mode (PyTorch method, not builtin eval)
        set_eval = getattr(model, "eval", None)
        if callable(set_eval):
            set_eval()
        return model

    def _run_latency(self, model: Any) -> float:
        dummy_input = torch.randn(1, 3, 224, 224)
        for _ in range(self._warmup_runs):
            model(dummy_input)
        times = []
        for _ in range(self._num_runs):
            start = time.perf_counter()
            model(dummy_input)
            elapsed = (time.perf_counter() - start) * 1000  # ms
            times.append(elapsed)
        return sum(times) / len(times)

    def _run_accuracy(self, model: Any) -> float:
        dummy_input = torch.randn(1, 3, 224, 224)
        output = model(dummy_input)
        try:
            value = float(output.item())
            return min(abs(value), 100.0)
        except (TypeError, ValueError, AttributeError):
            return 50.0

    def _run_memory(self, model: Any) -> float:
        try:
            cuda_available = bool(torch.cuda.is_available())
        except (TypeError, AttributeError):
            cuda_available = False

        if cuda_available:
            torch.cuda.reset_peak_memory_stats()
            dummy_input = torch.randn(1, 3, 224, 224).cuda()
            model(dummy_input)
            return float(torch.cuda.max_memory_allocated()) / (1024 * 1024)

        try:
            param_bytes = sum(
                p.numel() * p.element_size()
                for p in model.parameters()
            ) if hasattr(model, "parameters") else 0
            return float(param_bytes) / (1024 * 1024)
        except (TypeError, AttributeError):
            return 0.0

    def run_benchmark(self, benchmark_name: str, checkpoint_path: Path, **kwargs: Any) -> BenchmarkResult:
        bench_cfg = self._benchmarks.get(benchmark_name)
        if bench_cfg is None:
            raise ValueError(f"Unknown benchmark: {benchmark_name}")

        model = self._load_model(checkpoint_path)
        threshold = bench_cfg["threshold"]
        metric_unit = bench_cfg["metric_unit"]

        runners = {
            "latency": self._run_latency,
            "accuracy": self._run_accuracy,
            "memory": self._run_memory,
        }

        runner_fn = runners.get(benchmark_name)
        if runner_fn is None:
            raise ValueError(f"No runner for benchmark: {benchmark_name}")

        metric_value = runner_fn(model)

        if benchmark_name == "accuracy":
            passed = metric_value >= threshold
        else:
            passed = metric_value <= threshold

        logger.info(
            "benchmark_complete",
            benchmark=benchmark_name,
            value=metric_value,
            threshold=threshold,
            passed=passed,
        )

        return BenchmarkResult(
            benchmark_name=benchmark_name,
            metric_value=metric_value,
            metric_unit=metric_unit,
            passed=passed,
            threshold=threshold,
        )

    def run_suite(self, checkpoint_path: Path) -> EvaluationResult:
        results = []
        for bench_cfg in self.config.get("benchmarks", []):
            result = self.run_benchmark(bench_cfg["name"], checkpoint_path)
            results.append(result)

        overall_passed = all(r.passed for r in results)
        return EvaluationResult(
            checkpoint_path=str(checkpoint_path),
            benchmark_results=results,
            overall_passed=overall_passed,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    @staticmethod
    def load_config(config_path: Path) -> dict[str, Any]:
        with open(config_path) as f:
            return yaml.safe_load(f)
