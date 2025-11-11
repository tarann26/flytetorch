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
    sys.modules["torch"] = torch_mock
    sys.modules["torch.nn"] = torch_mock.nn

# Mock prometheus_client if not available
if "prometheus_client" not in sys.modules:
    prom_mock = MagicMock()
    sys.modules["prometheus_client"] = prom_mock
    sys.modules["prometheus_client.exposition"] = prom_mock.exposition
