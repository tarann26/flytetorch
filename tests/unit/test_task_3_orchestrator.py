"""Unit tests for Task 3: TrainingSpec & Distributed Training Orchestrator."""

import sys
import pytest
from unittest.mock import patch, MagicMock

# ─── Mock torch and kubernetes at sys.modules level ───
# These packages may not be installed in the test environment,
# so we inject mocks before any module tries to import them.

_mock_torch = MagicMock()
_mock_torch_distributed = MagicMock()
_mock_torch_nn = MagicMock()
_mock_torch_nn_parallel = MagicMock()
_mock_torch_cuda = MagicMock()

_mock_torch.distributed = _mock_torch_distributed
_mock_torch.nn = _mock_torch_nn
_mock_torch.nn.parallel = _mock_torch_nn_parallel
_mock_torch.cuda = _mock_torch_cuda
_mock_torch.device = MagicMock(side_effect=lambda x: x)

_mock_kubernetes = MagicMock()
_mock_kubernetes_client = MagicMock()
_mock_kubernetes_config = MagicMock()

sys.modules.setdefault("torch", _mock_torch)
sys.modules.setdefault("torch.distributed", _mock_torch_distributed)
sys.modules.setdefault("torch.nn", _mock_torch_nn)
sys.modules.setdefault("torch.nn.parallel", _mock_torch_nn_parallel)
sys.modules.setdefault("torch.cuda", _mock_torch_cuda)
sys.modules.setdefault("kubernetes", _mock_kubernetes)
sys.modules.setdefault("kubernetes.client", _mock_kubernetes_client)
sys.modules.setdefault("kubernetes.config", _mock_kubernetes_config)


# ─── TrainingSpec Tests ───


class TestResourceRequirements:
    """Tests for ResourceRequirements dataclass."""

    def test_resource_requirements_defaults(self):
        from flytetorch.orchestrator.spec import ResourceRequirements

        res = ResourceRequirements()
        assert res.gpus == 1
        assert res.cpus == 4
        assert res.memory_gb == 16.0


class TestTrainingSpec:
    """Tests for TrainingSpec dataclass."""

    def _make_spec(self, **overrides):
        from flytetorch.orchestrator.spec import TrainingSpec

        defaults = {
            "job_name": "test-job",
            "model_name": "resnet50",
            "dataset_path": "/data/imagenet",
            "num_workers": 4,
        }
        defaults.update(overrides)
        return TrainingSpec(**defaults)

    def test_training_spec_defaults(self):
        spec = self._make_spec()
        assert spec.backend == "nccl"
        assert spec.batch_size == 32
        assert spec.learning_rate == 0.001
        assert spec.max_epochs == 100
        assert spec.checkpoint_dir == "./checkpoints"
        assert spec.resources.gpus == 1
        assert spec.extra_config == {}

    def test_training_spec_validate_valid(self):
        spec = self._make_spec()
        spec.validate()

    def test_training_spec_validate_invalid_workers(self):
        spec = self._make_spec(num_workers=0)
        with pytest.raises(ValueError):
            spec.validate()

    def test_training_spec_validate_invalid_backend(self):
        spec = self._make_spec(backend="invalid")
        with pytest.raises(ValueError):
            spec.validate()

    def test_training_spec_to_dict(self):
        spec = self._make_spec()
        d = spec.to_dict()
        assert isinstance(d, dict)
        assert d["job_name"] == "test-job"
        assert d["model_name"] == "resnet50"
        assert d["dataset_path"] == "/data/imagenet"
        assert d["num_workers"] == 4
        assert d["backend"] == "nccl"
        assert d["batch_size"] == 32
        assert isinstance(d["resources"], dict)
        assert d["resources"]["gpus"] == 1
        assert d["resources"]["cpus"] == 4
        assert d["resources"]["memory_gb"] == 16.0

    def test_training_spec_from_dict(self):
        from flytetorch.orchestrator.spec import TrainingSpec

        d = {
            "job_name": "from-dict-job",
            "model_name": "bert",
            "dataset_path": "/data/text",
            "num_workers": 2,
            "backend": "gloo",
            "batch_size": 16,
            "learning_rate": 0.01,
            "max_epochs": 50,
            "checkpoint_dir": "/ckpt",
            "resources": {"gpus": 2, "cpus": 8, "memory_gb": 32.0},
            "extra_config": {"key": "value"},
        }
        spec = TrainingSpec.from_dict(d)
        assert spec.job_name == "from-dict-job"
        assert spec.model_name == "bert"
        assert spec.num_workers == 2
        assert spec.backend == "gloo"
        assert spec.batch_size == 16
        assert spec.resources.gpus == 2
        assert spec.resources.memory_gb == 32.0
        assert spec.extra_config == {"key": "value"}

    def test_training_spec_from_dict_missing_required(self):
        from flytetorch.orchestrator.spec import TrainingSpec

        d = {
            "model_name": "resnet50",
            "dataset_path": "/data",
            "num_workers": 4,
        }
        with pytest.raises(ValueError):
            TrainingSpec.from_dict(d)


# ─── DDPManager Tests ───


class TestDDPManager:
    """Tests for DDPManager."""

    def _make_spec(self):
        from flytetorch.orchestrator.spec import TrainingSpec

        return TrainingSpec(
            job_name="ddp-test",
            model_name="resnet18",
            dataset_path="/data",
            num_workers=4,
            backend="nccl",
        )

    def test_ddp_manager_init(self):
        from flytetorch.orchestrator.ddp import DDPManager

        spec = self._make_spec()
        mgr = DDPManager(spec)
        assert mgr.spec is spec
        assert mgr._is_setup is False

    def test_ddp_manager_setup_calls_init_process_group(self):
        from flytetorch.orchestrator.ddp import DDPManager
        import torch.distributed as dist

        dist.init_process_group.reset_mock()
        spec = self._make_spec()
        mgr = DDPManager(spec)
        mgr.setup(rank=0, world_size=4)
        dist.init_process_group.assert_called_once_with(
            backend="nccl",
            rank=0,
            world_size=4,
        )

    def test_ddp_manager_wrap_model(self):
        from flytetorch.orchestrator.ddp import DDPManager
        import torch
        import torch.nn as nn

        torch.cuda.is_available.return_value = True
        mock_ddp_instance = MagicMock()
        nn.parallel.DistributedDataParallel.return_value = mock_ddp_instance

        spec = self._make_spec()
        mgr = DDPManager(spec)
        mgr._is_setup = True

        model = MagicMock()
        result = mgr.wrap_model(model, device_id=0)
        nn.parallel.DistributedDataParallel.assert_called()
        assert result is mock_ddp_instance

    def test_ddp_manager_cleanup_destroys_process_group(self):
        from flytetorch.orchestrator.ddp import DDPManager
        import torch.distributed as dist

        dist.init_process_group.reset_mock()
        dist.destroy_process_group.reset_mock()

        spec = self._make_spec()
        mgr = DDPManager(spec)
        mgr.setup(rank=0, world_size=4)
        mgr.cleanup()
        dist.destroy_process_group.assert_called_once()


# ─── FaultHandler Tests ───


class TestFaultHandler:
    """Tests for FaultHandler and FaultEvent."""

    def _make_spec(self):
        from flytetorch.orchestrator.spec import TrainingSpec

        return TrainingSpec(
            job_name="fault-test",
            model_name="resnet18",
            dataset_path="/data",
            num_workers=4,
        )

    def test_fault_detect_oom(self):
        from flytetorch.orchestrator.fault import FaultHandler

        handler = FaultHandler(self._make_spec(), max_retries=3)
        event = handler.detect_fault(RuntimeError("CUDA out of memory"))
        assert event.fault_type == "oom"
        assert event.recoverable is True

    def test_fault_detect_nccl(self):
        from flytetorch.orchestrator.fault import FaultHandler

        handler = FaultHandler(self._make_spec(), max_retries=3)
        event = handler.detect_fault(RuntimeError("NCCL error"))
        assert event.fault_type == "nccl"
        assert event.recoverable is True

    def test_fault_detect_unknown(self):
        from flytetorch.orchestrator.fault import FaultHandler

        handler = FaultHandler(self._make_spec(), max_retries=3)
        event = handler.detect_fault(ValueError("something"))
        assert event.fault_type == "unknown"
        assert event.recoverable is False

    def test_fault_should_restart_within_retries(self):
        from flytetorch.orchestrator.fault import FaultHandler

        handler = FaultHandler(self._make_spec(), max_retries=3)
        event = handler.detect_fault(RuntimeError("CUDA out of memory"))
        handler.record_fault(event)
        assert handler.should_restart() is True

    def test_fault_should_not_restart_exceeded(self):
        from flytetorch.orchestrator.fault import FaultHandler

        handler = FaultHandler(self._make_spec(), max_retries=3)
        for _ in range(3):
            event = handler.detect_fault(RuntimeError("CUDA out of memory"))
            handler.record_fault(event)
        assert handler.should_restart() is False

    def test_fault_history_tracking(self):
        from flytetorch.orchestrator.fault import FaultHandler

        handler = FaultHandler(self._make_spec(), max_retries=5)
        e1 = handler.detect_fault(RuntimeError("CUDA out of memory"))
        e2 = handler.detect_fault(RuntimeError("NCCL error"))
        handler.record_fault(e1)
        handler.record_fault(e2)
        history = handler.get_fault_history()
        assert len(history) == 2
        assert history[0].fault_type == "oom"
        assert history[1].fault_type == "nccl"


# ─── K8sScheduler Tests ───


class TestK8sScheduler:
    """Tests for K8sScheduler."""

    def _make_spec(self):
        from flytetorch.orchestrator.spec import TrainingSpec, ResourceRequirements

        return TrainingSpec(
            job_name="k8s-test",
            model_name="resnet50",
            dataset_path="/data/imagenet",
            num_workers=4,
            resources=ResourceRequirements(gpus=2, cpus=8, memory_gb=32.0),
        )

    def test_k8s_create_job_manifest(self):
        from flytetorch.orchestrator.k8s import K8sScheduler

        scheduler = K8sScheduler(namespace="ml-training", kubeconfig="/path/to/config")
        spec = self._make_spec()
        manifest = scheduler.create_job_manifest(spec)

        assert isinstance(manifest, dict)
        assert manifest["kind"] == "Job"
        assert manifest["apiVersion"] == "batch/v1"
        assert manifest["metadata"]["name"] == "k8s-test"
        assert manifest["metadata"]["namespace"] == "ml-training"

        containers = manifest["spec"]["template"]["spec"]["containers"]
        assert len(containers) >= 1
        resources = containers[0]["resources"]
        assert resources["limits"]["nvidia.com/gpu"] == 2

    def test_k8s_submit_job(self):
        from flytetorch.orchestrator.k8s import K8sScheduler
        import kubernetes.client as k8s_client

        mock_api = MagicMock()
        k8s_client.BatchV1Api.return_value = mock_api
        mock_metadata = MagicMock()
        mock_metadata.name = "k8s-test"
        mock_response = MagicMock()
        mock_response.metadata = mock_metadata
        mock_api.create_namespaced_job.return_value = mock_response

        scheduler = K8sScheduler(namespace="ml-training", kubeconfig="/path/config")
        spec = self._make_spec()
        job_name = scheduler.submit_job(spec)

        mock_api.create_namespaced_job.assert_called_once()
        assert job_name == "k8s-test"

    def test_k8s_get_job_status(self):
        from flytetorch.orchestrator.k8s import K8sScheduler
        import kubernetes.client as k8s_client

        mock_api = MagicMock()
        k8s_client.BatchV1Api.return_value = mock_api

        mock_job = MagicMock()
        mock_job.status.succeeded = 1
        mock_job.status.failed = None
        mock_job.status.active = None
        mock_api.read_namespaced_job_status.return_value = mock_job

        scheduler = K8sScheduler(namespace="ml-training", kubeconfig="/path/config")
        status = scheduler.get_job_status("k8s-test")
        assert status == "succeeded"
