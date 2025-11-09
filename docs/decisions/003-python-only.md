# ADR 003: Python-Only Implementation

## Status

Accepted

## Context

FlyteTorch's dataset pipeline manager handles large-scale data loading, preprocessing, and sharding for distributed training. Autonomous driving datasets (images, point clouds, video) are I/O-intensive and often require format-specific parsing that can become a bottleneck in the training pipeline.

Performance-critical data loading systems in production ML pipelines sometimes use C++ extensions (via `pybind11` or PyTorch's C++ extension API) to bypass Python's GIL and achieve higher throughput for CPU-bound preprocessing operations.

The question is whether FlyteTorch should include C++ extensions for data loading and preprocessing, or remain a pure Python project.

## Decision

We chose a **Python-only implementation** with no C++ extensions. All data loading, preprocessing, sharding, and caching logic is implemented in pure Python, leveraging:

- **PyTorch DataLoader** with `num_workers > 0` for multi-process data loading (bypasses the GIL via separate processes)
- **NumPy and Pillow** for image/array operations (both backed by optimized C libraries but called from Python)
- **Redis** for the shared cache layer (network I/O, not CPU-bound)
- **`multiprocessing`** for CPU-bound preprocessing when needed

## Consequences

### Positive

- **Lower build complexity** — No C++ compiler toolchain required. The project installs with `pip install` on any platform without needing `cmake`, `gcc`, or platform-specific build configurations.
- **Easier contribution** — Contributors only need Python expertise. C++ extensions raise the barrier to entry significantly.
- **Simpler CI/CD** — No need for multi-platform C++ compilation in the Docker build. The training container image uses a standard Python base.
- **Debugging** — Pure Python stack traces are easier to debug than mixed Python/C++ traces. This is especially important for a platform tool where users need to diagnose training pipeline failures.

### Negative

- **CPU-bound preprocessing** — For certain operations (e.g., point cloud voxelization, complex image augmentation pipelines), pure Python can be 2-10x slower than equivalent C++ implementations. PyTorch's multi-process DataLoader mitigates this for embarrassingly parallel workloads, but serial preprocessing chains will hit this limit.
- **Memory overhead** — Python's memory overhead per object is higher than C++ structures. For very large in-memory datasets, this can matter, though FlyteTorch's cache layer offloads most data to Redis.

### When C++ extensions would be justified

Consider adding C++ extensions if:

1. **Profiling shows** that data loading is the bottleneck (not GPU compute or network I/O) and multi-process workers cannot saturate the GPU pipeline.
2. **Format-specific parsers** for proprietary binary formats require byte-level manipulation that is prohibitively slow in Python.
3. **Custom CUDA kernels** are needed for on-GPU preprocessing (e.g., GPU-accelerated image decoding with NVIDIA DALI). This would be a separate dependency rather than a project extension.

The profiler module (`profiler/analyzer.py`) can identify data-loading bottlenecks, at which point the team can make a targeted decision about where C++ extensions would provide the most value.
