"""K8s job scheduling via Python kubernetes client."""

from typing import Any

import kubernetes.client as k8s_client
import kubernetes.config as k8s_config

from flytetorch.orchestrator.spec import TrainingSpec


class K8sScheduler:
    """Schedules and manages training jobs on Kubernetes."""

    def __init__(self, namespace: str = "default", kubeconfig: str | None = None) -> None:
        self._namespace = namespace
        self._kubeconfig = kubeconfig

        if kubeconfig:
            k8s_config.load_kube_config(config_file=kubeconfig)
        else:
            k8s_config.load_incluster_config()

    def create_job_manifest(self, spec: TrainingSpec) -> dict[str, Any]:
        """Generate a Kubernetes Job manifest from a TrainingSpec.

        Produces a batch/v1 Job manifest with GPU resource requests,
        environment variables for distributed training, and proper
        parallelism settings matching the spec's num_workers.
        """
        container: dict[str, Any] = {
            "name": spec.job_name,
            "image": f"flytetorch/{spec.model_name}:latest",
            "resources": {
                "requests": {
                    "cpu": str(spec.resources.cpus),
                    "memory": f"{spec.resources.memory_gb}Gi",
                    "nvidia.com/gpu": spec.resources.gpus,
                },
                "limits": {
                    "cpu": str(spec.resources.cpus),
                    "memory": f"{spec.resources.memory_gb}Gi",
                    "nvidia.com/gpu": spec.resources.gpus,
                },
            },
            "env": [
                {"name": "MASTER_ADDR", "value": "localhost"},
                {"name": "MASTER_PORT", "value": "29500"},
                {"name": "WORLD_SIZE", "value": str(spec.num_workers)},
                {"name": "BACKEND", "value": spec.backend},
            ],
            "command": [
                "python", "-m", "flytetorch.cli.main", "train",
                "--spec-name", spec.job_name,
            ],
        }

        manifest: dict[str, Any] = {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {
                "name": spec.job_name,
                "namespace": self._namespace,
                "labels": {
                    "app": "flytetorch",
                    "job-name": spec.job_name,
                },
            },
            "spec": {
                "parallelism": spec.num_workers,
                "completions": spec.num_workers,
                "backoffLimit": 3,
                "template": {
                    "metadata": {
                        "labels": {
                            "app": "flytetorch",
                            "job-name": spec.job_name,
                        },
                    },
                    "spec": {
                        "restartPolicy": "OnFailure",
                        "containers": [container],
                    },
                },
            },
        }

        return manifest

    def submit_job(self, spec: TrainingSpec) -> str:
        """Submit a training job to the K8s cluster.

        Creates a Job manifest and submits it to the Kubernetes batch API.
        Returns the job name as assigned by the cluster.
        """
        manifest = self.create_job_manifest(spec)
        api = k8s_client.BatchV1Api()
        response = api.create_namespaced_job(
            namespace=self._namespace,
            body=manifest,
        )
        return response.metadata.name

    def get_job_status(self, job_name: str) -> str:
        """Get the current status of a submitted job.

        Returns one of: "pending", "running", "succeeded", "failed", "unknown".
        """
        api = k8s_client.BatchV1Api()
        job = api.read_namespaced_job_status(
            name=job_name,
            namespace=self._namespace,
        )

        status = job.status
        if status.succeeded and status.succeeded > 0:
            return "succeeded"
        if status.failed and status.failed > 0:
            return "failed"
        if status.active and status.active > 0:
            return "running"
        return "pending"

    def delete_job(self, job_name: str) -> None:
        """Delete a job and its pods from the cluster."""
        api = k8s_client.BatchV1Api()
        api.delete_namespaced_job(
            name=job_name,
            namespace=self._namespace,
            propagation_policy="Foreground",
        )
