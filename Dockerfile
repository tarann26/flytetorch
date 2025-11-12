# Stage 1: Builder — install Python dependencies in a clean layer
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build tools needed for native extensions
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

# Copy dependency manifest and install into a virtualenv
COPY pyproject.toml .
RUN python -m venv /opt/venv && \
    /opt/venv/bin/pip install --no-cache-dir --upgrade pip && \
    /opt/venv/bin/pip install --no-cache-dir .

# Stage 2: Runtime — minimal GPU image with only what's needed
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# Install Python runtime (no dev headers)
RUN apt-get update && \
    apt-get install -y --no-install-recommends python3.11 python3.11-venv && \
    rm -rf /var/lib/apt/lists/* && \
    ln -sf /usr/bin/python3.11 /usr/bin/python

# Copy installed virtualenv from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# Copy source code
COPY src/ src/
COPY workflows/ workflows/
COPY benchmarks/ benchmarks/
COPY pyproject.toml .

# Install the project itself (source only, deps already in venv)
RUN /opt/venv/bin/pip install --no-cache-dir --no-deps -e .

EXPOSE 8080

ENTRYPOINT ["flytetorch"]
