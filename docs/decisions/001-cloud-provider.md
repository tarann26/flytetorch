# ADR 001: Cloud Provider Selection

## Status

Accepted

## Context

FlyteTorch requires a cloud provider for running distributed PyTorch training jobs on Kubernetes. The primary requirements are:

- Managed Kubernetes service with GPU node pool support
- Access to high-performance GPU instances (A100, H100) and optionally TPUs
- Integration with object storage for dataset and checkpoint management
- Competitive pricing for sustained GPU workloads

The main candidates evaluated were GCP (Google Cloud Platform), AWS (Amazon Web Services), and Azure (Microsoft Azure).

## Decision

We chose **GCP** as the primary target cloud provider, specifically leveraging:

- **Google Kubernetes Engine (GKE)** for managed Kubernetes with GPU and TPU node pools. GKE provides native support for multi-instance GPU (MIG) partitioning and NVIDIA GPU Operator integration.
- **Cloud TPU support** — GCP is the only provider offering TPU v4/v5 accelerators, which provide an alternative to NVIDIA GPUs for large-scale training. While FlyteTorch currently targets PyTorch DDP on GPUs, the option to leverage `torch_xla` for TPU training is a future advantage.
- **GCS (Google Cloud Storage)** for dataset storage, with strong consistency guarantees and high-throughput parallel reads.
- **Artifact Registry** for storing training container images close to the compute.

## Consequences

### Positive

- GKE Autopilot can scale GPU node pools to zero when idle, reducing costs for intermittent training workloads.
- Native TPU access provides a future path for XLA-accelerated training without infrastructure changes.
- GCP's network fabric (Andromeda) provides high-bandwidth inter-node communication critical for gradient synchronization in DDP.

### Negative

- Teams using AWS must adapt the K8s scheduling layer to target EKS with the NVIDIA device plugin and Karpenter for GPU autoscaling. The `orchestrator/k8s.py` module uses standard Kubernetes APIs, so the primary changes are cluster configuration, not application code.
- Teams using Azure can target AKS with GPU-enabled node pools. The same standard K8s APIs apply.
- GCP TPU-specific features (Cloud TPU VMs, `torch_xla`) are not portable; any future TPU integration would be GCP-locked.

### Migration path for other clouds

The orchestrator uses the standard `kubernetes` Python client. Adapting to another cloud requires:

1. Updating cluster connection config (kubeconfig or in-cluster service account)
2. Adjusting GPU resource requests (e.g., `nvidia.com/gpu` vs cloud-specific resource types)
3. Swapping GCS references in dataset/cache modules with S3 or Azure Blob equivalents
