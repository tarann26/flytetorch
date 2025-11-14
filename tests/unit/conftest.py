"""Conftest: mock unavailable heavy dependencies before any test imports."""
import sys
from unittest.mock import MagicMock

# Mock torch if not available
if "torch" not in sys.modules:
    torch_mock = MagicMock()
    # Make nn.Module usable as a base class
    torch_mock.nn.Module = type("Module", (), {
        "register_forward_hook": lambda self, fn: MagicMock(),
        "register_full_backward_hook": lambda self, fn: MagicMock(),
    })
    # Make Tensor a real class so issubclass() checks (e.g. from scipy) work
    torch_mock.Tensor = type("Tensor", (), {})
    sys.modules["torch"] = torch_mock
    sys.modules["torch.nn"] = torch_mock.nn

# Mock prometheus_client if not available
if "prometheus_client" not in sys.modules:
    prom_mock = MagicMock()
    sys.modules["prometheus_client"] = prom_mock
    sys.modules["prometheus_client.exposition"] = prom_mock.exposition

# Mock kubernetes if not available
if "kubernetes" not in sys.modules:
    k8s_mock = MagicMock()
    sys.modules["kubernetes"] = k8s_mock
    sys.modules["kubernetes.client"] = k8s_mock.client
    sys.modules["kubernetes.config"] = k8s_mock.config

# Mock flytekit if not available
if "flytekit" not in sys.modules:
    flytekit_mock = MagicMock()
    sys.modules["flytekit"] = flytekit_mock
