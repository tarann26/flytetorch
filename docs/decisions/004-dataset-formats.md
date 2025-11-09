# ADR 004: Dataset Format Considerations

## Status

Accepted

## Context

FlyteTorch targets distributed training for autonomous driving ML models. The three most widely used public autonomous driving datasets each use different storage formats and directory structures:

- **nuScenes** — JSON-based scene metadata with sensor data stored as individual files (images as JPEG, LiDAR as binary point cloud `.pcd.bin`). Uses a relational database-style schema linking scenes → samples → annotations.
- **Waymo Open Dataset** — TFRecord-based format (Protocol Buffers serialized into TensorFlow's record format). Contains camera images, LiDAR range images, and 3D bounding box labels in a single container format.
- **KITTI** — Simple flat directory structure with numbered files. Images as PNG, LiDAR as `.bin` point clouds, labels as space-delimited text files. No container format; data is organized by sequence ID.

The dataset pipeline manager needs to shard, cache, and version these datasets for distributed training. The question is how tightly to couple format-specific parsing into the core pipeline.

## Decision

We chose a **generic, format-agnostic core** with a plugin pattern for format-specific loaders:

1. **Core pipeline** (`dataset/sharding.py`, `dataset/cache.py`, `dataset/versioning.py`) operates on abstract dataset entries. A dataset entry is a key-value pair where the key is a content-addressable hash and the value is a byte blob. The core does not interpret the contents of entries.

2. **Format adapters** are responsible for translating dataset-specific structures into the generic entry format. Each adapter implements:
   - **Discovery** — enumerating samples from the dataset's native index (JSON for nuScenes, TFRecord index for Waymo, directory listing for KITTI)
   - **Loading** — reading raw sensor data and annotations into a unified tensor format
   - **Serialization** — converting loaded data into the byte blob format used by the cache layer

3. **Current scope** — FlyteTorch ships with the generic core pipeline. Format-specific adapters are documented but not included in the initial release. Users provide a loader function that returns `(key, bytes)` pairs, and the pipeline handles distribution, caching, and versioning from there.

## Consequences

### Positive

- **Extensibility** — New dataset formats can be supported by implementing a loader function without modifying the core pipeline. This is critical as the autonomous driving ecosystem evolves (e.g., Argoverse 2, ONCE dataset).
- **Testability** — Core pipeline tests use synthetic data, not real dataset files. This keeps the test suite fast and avoids requiring multi-GB dataset downloads in CI.
- **Separation of concerns** — Sharding and caching logic is independent of data format, reducing the surface area for bugs.

### Negative

- **No built-in format support** — Users working with nuScenes, Waymo, or KITTI must write their own loader function or wait for community adapters. This increases the initial setup cost.
- **Performance gap** — A generic byte-blob approach may miss format-specific optimizations. For example, Waymo's TFRecord format supports efficient sequential reads that a generic approach might not exploit optimally.

### Format-specific considerations

| Format | Key challenge | Recommended adapter approach |
|--------|--------------|------------------------------|
| **nuScenes** | Relational metadata across multiple JSON files | Pre-build a flat index mapping sample tokens to file paths; load in parallel per sensor modality |
| **Waymo** | TFRecord dependency on TensorFlow | Use `waymo-open-dataset-tf-2` package for parsing, or implement a standalone protobuf reader to avoid TF dependency |
| **KITTI** | Simple but no built-in train/val split metadata | Parse sequence-level split files; map frame IDs to file paths with zero-padded formatting |

### Future work

Once the profiler identifies data loading as a bottleneck for specific formats, targeted adapters can be added to `dataset/adapters/` with format-specific optimizations (e.g., parallel TFRecord reading for Waymo, memory-mapped point cloud loading for KITTI).
