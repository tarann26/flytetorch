"""Prometheus metric definitions for training profiling."""
from __future__ import annotations

import threading

from prometheus_client import Gauge, Histogram, start_http_server

from flytetorch.common.logging import get_logger
from flytetorch.profiler.hooks import TimingSample

logger = get_logger(__name__)


class PrometheusMetrics:
    """Manages Prometheus metrics for training profiling."""

    def __init__(self, port: int = 9090) -> None:
        """Initialize Prometheus metrics and optional HTTP server.

        Args:
            port: Port for the Prometheus metrics HTTP server.
        """
        self._port = port
        self._server_thread: threading.Thread | None = None

        self._phase_histogram = Histogram(
            "flytetorch_phase_duration_ms",
            "Duration of training phases in milliseconds",
            labelnames=["phase"],
        )
        self._gpu_gauge = Gauge(
            "flytetorch_gpu_utilization_percent",
            "GPU utilization percentage",
            labelnames=["device_id"],
        )

    def record_timing(self, sample: TimingSample) -> None:
        """Update Prometheus metrics from a timing sample.

        Args:
            sample: The timing sample to record.
        """
        self._phase_histogram.labels(phase=sample.phase).observe(sample.duration_ms)

    def record_gpu_utilization(self, utilization_percent: float, device_id: int) -> None:
        """Record GPU utilization metric.

        Args:
            utilization_percent: GPU utilization (0-100).
            device_id: GPU device ID.
        """
        self._gpu_gauge.labels(device_id=str(device_id)).set(utilization_percent)

    def start_server(self) -> None:
        """Start the Prometheus metrics HTTP server."""
        start_http_server(self._port)
        logger.info("Prometheus metrics server started", port=self._port)

    def stop_server(self) -> None:
        """Stop the Prometheus metrics HTTP server."""
        logger.info("Prometheus metrics server stop requested")
