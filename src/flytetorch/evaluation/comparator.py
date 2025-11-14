"""A/B comparison with statistical significance testing."""
import math
from dataclasses import dataclass

from flytetorch.evaluation.runner import EvaluationResult
from flytetorch.common.logging import get_logger

try:
    from scipy import stats as _scipy_stats
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

logger = get_logger(__name__)


@dataclass
class ComparisonResult:
    """Result of an A/B comparison between two model versions."""
    benchmark_name: str
    model_a_value: float
    model_b_value: float
    improvement_percent: float
    p_value: float
    statistically_significant: bool
    confidence_level: float


def _welch_ttest(values_a: list[float], values_b: list[float]) -> float:
    """Pure-Python Welch's t-test returning a two-sided p-value."""
    n_a = len(values_a)
    n_b = len(values_b)
    mean_a = sum(values_a) / n_a
    mean_b = sum(values_b) / n_b
    var_a = sum((x - mean_a) ** 2 for x in values_a) / (n_a - 1)
    var_b = sum((x - mean_b) ** 2 for x in values_b) / (n_b - 1)

    se = math.sqrt(var_a / n_a + var_b / n_b)
    if se == 0:
        return 1.0

    t_stat = abs(mean_a - mean_b) / se

    # Welch-Satterthwaite degrees of freedom
    num = (var_a / n_a + var_b / n_b) ** 2
    denom = (var_a / n_a) ** 2 / (n_a - 1) + (var_b / n_b) ** 2 / (n_b - 1)
    df = num / denom if denom > 0 else 1.0

    # Approximate p-value using the regularized incomplete beta function
    p_value = _t_distribution_two_tail_p(t_stat, df)
    return p_value


def _t_distribution_two_tail_p(t: float, df: float) -> float:
    """Approximate two-tailed p-value from t-distribution using beta regularization."""
    x = df / (df + t * t)
    p = _regularized_incomplete_beta(df / 2.0, 0.5, x)
    return p


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Compute regularized incomplete beta function I_x(a,b) using continued fraction."""
    if x < 0 or x > 1:
        return 0.0
    if x == 0 or x == 1:
        return x

    # Use continued fraction (Lentz's algorithm)
    ln_prefix = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )

    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(ln_prefix) * _beta_cf(a, b, x) / a
    else:
        return 1.0 - math.exp(ln_prefix) * _beta_cf(b, a, 1.0 - x) / b


def _beta_cf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for incomplete beta function."""
    max_iter = 200
    eps = 1e-10
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < eps:
        d = eps
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        # Even step
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < eps:
            d = eps
        c = 1.0 + aa / c
        if abs(c) < eps:
            c = eps
        d = 1.0 / d
        h *= d * c
        # Odd step
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < eps:
            d = eps
        c = 1.0 + aa / c
        if abs(c) < eps:
            c = eps
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


class ModelComparator:
    """Performs A/B comparison between model checkpoint evaluations."""

    def __init__(self, confidence_level: float = 0.95) -> None:
        self.confidence_level = confidence_level

    def compare(
        self, result_a: EvaluationResult, result_b: EvaluationResult
    ) -> list[ComparisonResult]:
        results_a_by_name = {r.benchmark_name: r for r in result_a.benchmark_results}
        results_b_by_name = {r.benchmark_name: r for r in result_b.benchmark_results}

        shared_benchmarks = set(results_a_by_name.keys()) & set(results_b_by_name.keys())
        comparisons = []

        for name in sorted(shared_benchmarks):
            val_a = results_a_by_name[name].metric_value
            val_b = results_b_by_name[name].metric_value

            if val_a != 0:
                improvement_percent = ((val_b - val_a) / abs(val_a)) * 100.0
            else:
                improvement_percent = 0.0 if val_b == 0 else 100.0

            p_value, is_significant = self.compute_significance(
                [val_a], [val_b]
            )

            comparisons.append(ComparisonResult(
                benchmark_name=name,
                model_a_value=val_a,
                model_b_value=val_b,
                improvement_percent=improvement_percent,
                p_value=p_value,
                statistically_significant=is_significant,
                confidence_level=self.confidence_level,
            ))

        return comparisons

    def compute_significance(
        self, values_a: list[float], values_b: list[float]
    ) -> tuple[float, bool]:
        alpha = 1.0 - self.confidence_level

        if _HAS_SCIPY:
            if len(values_a) < 2 or len(values_b) < 2:
                _, p_value = _scipy_stats.mannwhitneyu(
                    values_a, values_b, alternative="two-sided"
                )
            else:
                _, p_value = _scipy_stats.ttest_ind(
                    values_a, values_b, equal_var=False
                )
        else:
            if len(values_a) >= 2 and len(values_b) >= 2:
                p_value = _welch_ttest(values_a, values_b)
            else:
                # Single-value comparison: can't compute variance, use heuristic
                if values_a == values_b:
                    p_value = 1.0
                else:
                    p_value = 0.0

        is_significant = bool(p_value < alpha)
        return (float(p_value), is_significant)
