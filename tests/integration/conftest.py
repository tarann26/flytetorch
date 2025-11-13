"""Conftest for integration tests.

Mocks heavy external dependencies that may not be installed in the test environment
(torch, kubernetes, redis, scipy, prometheus_client) at the sys.modules level so
that source modules can be imported without errors.
"""

import sys
from unittest.mock import MagicMock

# Create properly configured mock modules for external dependencies.
# These need to be set up BEFORE any source module is imported.

# --- torch mock ---
_torch_mock = MagicMock()
_torch_mock.cuda.is_available.return_value = False

# --- scipy mock ---
_scipy_mock = MagicMock()
_scipy_stats_mock = MagicMock()
# mannwhitneyu and ttest_ind should return (statistic, p_value) tuples
_scipy_stats_mock.mannwhitneyu.return_value = (0.5, 0.5)
_scipy_stats_mock.ttest_ind.return_value = (0.5, 0.5)
_scipy_mock.stats = _scipy_stats_mock

# --- redis mock ---
_redis_mock = MagicMock()

# --- kubernetes mock ---
_k8s_mock = MagicMock()

_MOCK_MODULES = {
    "torch": _torch_mock,
    "torch.nn": _torch_mock.nn,
    "torch.nn.parallel": _torch_mock.nn.parallel,
    "torch.distributed": _torch_mock.distributed,
    "torch.cuda": _torch_mock.cuda,
    "torch.utils": _torch_mock.utils,
    "torch.utils.data": _torch_mock.utils.data,
    "kubernetes": _k8s_mock,
    "kubernetes.client": _k8s_mock.client,
    "kubernetes.config": _k8s_mock.config,
    "redis": _redis_mock,
    "prometheus_client": MagicMock(),
    "scipy": _scipy_mock,
    "scipy.stats": _scipy_stats_mock,
    "click": MagicMock(),
    "flytekit": MagicMock(),
}

for mod_name, mock_obj in _MOCK_MODULES.items():
    if mod_name not in sys.modules:
        sys.modules[mod_name] = mock_obj
