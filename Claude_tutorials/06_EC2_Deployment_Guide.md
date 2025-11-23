# TGI Deployment Patterns on EC2: Complete Guide

## Table of Contents
1. [Overview](#overview)
2. [Deployment Strategy Decision Tree](#deployment-strategy-decision-tree)
3. [Method 1: Docker Deployment (Recommended)](#method-1-docker-deployment-recommended)
4. [Method 2: Bare-Metal Python/Pip Installation](#method-2-bare-metal-pythonpip-installation)
5. [Advanced: Multi-GPU Tensor Parallelism](#advanced-multi-gpu-tensor-parallelism)
6. [Performance Tuning](#performance-tuning)
7. [Monitoring and Operations](#monitoring-and-operations)
8. [Troubleshooting](#troubleshooting)

---

## Overview

Text Generation Inference (TGI) can be deployed on AWS EC2 instances using two primary methods:

1. **Docker Container** (Recommended): Pre-built image with all dependencies
2. **Bare-Metal**: Native installation for maximum control

This guide provides step-by-step instructions for both deployment patterns, with a focus on bare-metal EC2 environments without managed services like EKS or SageMaker.

---

## Deployment Strategy Decision Tree

```
Do you need to modify TGI source code?
├─ YES → Bare-Metal Deployment
│   └─ Build time: ~2 hours, Full control
│
└─ NO → Docker Deployment (Recommended)
    ├─ Are you using standard NVIDIA GPUs?
    │   └─ YES → Use ghcr.io/huggingface/text-generation-inference:latest
    ├─ Are you using AMD GPUs (ROCm)?
    │   └─ YES → Use AMD-specific Dockerfile
    ├─ Are you using AWS Inferentia/Trainium?
    │   └─ YES → Use Neuron-specific Dockerfile
    └─ Do you need TensorRT-LLM for maximum performance?
        └─ YES → Use TensorRT-LLM Dockerfile
```

**Key Decision Factors:**

| Factor | Docker | Bare-Metal |
|--------|--------|------------|
| Setup Time | ~10 minutes | ~2-3 hours |
| Dependency Management | Automatic | Manual |
| Performance | 98-99% of native | 100% (native) |
| Reproducibility | Excellent | Variable |
| Debugging | Moderate | Easier |
| Custom Modifications | Difficult | Easy |

---

## Method 1: Docker Deployment (Recommended)

### Prerequisites

**EC2 Instance Requirements:**
- **Instance Type**: GPU instances (g4dn, g5, p3, p4d, p5)
  - **g4dn.xlarge**: 1x T4 GPU (16GB VRAM) - Small models (≤7B)
  - **g5.xlarge**: 1x A10G GPU (24GB VRAM) - Medium models (7B-13B)
  - **g5.12xlarge**: 4x A10G GPU (96GB total) - Large models (30B-70B)
  - **p4d.24xlarge**: 8x A100 GPU (320GB total) - Largest models (70B+)
- **AMI**: Deep Learning AMI (Ubuntu 22.04) or Ubuntu 22.04 LTS
- **Storage**: 200GB+ EBS volume (for model cache)
- **Security Group**: Inbound TCP 8080 (or your chosen port)

### Step 1: Install Docker and NVIDIA Container Toolkit

```bash
# Update package list
sudo apt-get update

# Install Docker
sudo apt-get install -y docker.io
sudo systemctl enable docker
sudo systemctl start docker
sudo usermod -aG docker $USER

# Log out and back in for group changes to take effect
# Or run: newgrp docker

# Install NVIDIA Container Toolkit
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
    sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Verify installation
docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi
```

### Step 2: Pull TGI Docker Image

```bash
# Pull latest TGI image (NVIDIA CUDA)
docker pull ghcr.io/huggingface/text-generation-inference:latest

# Alternative: Pull specific version for reproducibility
docker pull ghcr.io/huggingface/text-generation-inference:2.4.1
```

**Image Variants:**
- `latest`: Latest stable release (NVIDIA CUDA)
- `2.4.1`: Specific version tag
- `sha-<commit>`: Build from specific commit

### Step 3: Run TGI Container

#### Basic Single-GPU Deployment

```bash
# Create data directory for model cache
mkdir -p $HOME/tgi-data

# Run TGI container
docker run -d \
  --name tgi \
  --gpus all \
  -p 8080:80 \
  -v $HOME/tgi-data:/data \
  -e HF_TOKEN=$(cat ~/.huggingface/token) \
  ghcr.io/huggingface/text-generation-inference:latest \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --num-shard 1 \
  --max-concurrent-requests 128 \
  --max-batch-prefill-tokens 4096 \
  --max-batch-total-tokens 8192
```

**Explanation:**
- `--gpus all`: Pass all GPUs to container
- `-p 8080:80`: Map container port 80 to host port 8080
- `-v $HOME/tgi-data:/data`: Persistent volume for model cache
- `-e HF_TOKEN=...`: HuggingFace token for gated models
- `--model-id`: HuggingFace model ID
- `--num-shard 1`: Single GPU (no tensor parallelism)

#### Multi-GPU Deployment (4 GPUs)

```bash
docker run -d \
  --name tgi \
  --gpus all \
  -p 8080:80 \
  -v $HOME/tgi-data:/data \
  -e HF_TOKEN=$(cat ~/.huggingface/token) \
  ghcr.io/huggingface/text-generation-inference:latest \
  --model-id meta-llama/Llama-3.1-70B-Instruct \
  --num-shard 4 \
  --max-concurrent-requests 256 \
  --max-batch-prefill-tokens 16384 \
  --max-batch-total-tokens 32768
```

### Step 4: Verify Deployment

```bash
# Check container logs
docker logs -f tgi

# Wait for "Connected" message (model loading can take 5-10 minutes)
# Expected output:
# 2024-01-15T10:30:45.123Z INFO text_generation_launcher: Server started at unix:///tmp/text-generation-server-0
# 2024-01-15T10:30:45.456Z INFO text_generation_router: Connected

# Test health endpoint
curl http://localhost:8080/health

# Test generation
curl http://localhost:8080/generate \
  -X POST \
  -H 'Content-Type: application/json' \
  -d '{
    "inputs": "What is the capital of France?",
    "parameters": {
      "max_new_tokens": 50,
      "temperature": 0.7
    }
  }'
```

### Step 5: Production Deployment with docker-compose

Create `docker-compose.yml`:

```yaml
version: '3.8'

services:
  tgi:
    image: ghcr.io/huggingface/text-generation-inference:latest
    container_name: tgi
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    ports:
      - "8080:80"
    volumes:
      - ${HOME}/tgi-data:/data
    environment:
      - HF_TOKEN=${HF_TOKEN}
      - LOG_LEVEL=INFO
      - OTLP_ENDPOINT=http://localhost:4317  # Optional: OpenTelemetry
    command:
      - --model-id=meta-llama/Llama-3.1-8B-Instruct
      - --num-shard=1
      - --max-concurrent-requests=128
      - --max-batch-prefill-tokens=4096
      - --max-batch-total-tokens=8192
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:80/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 120s  # Model loading takes time
```

**Launch:**

```bash
# Set HuggingFace token
export HF_TOKEN=$(cat ~/.huggingface/token)

# Start service
docker-compose up -d

# View logs
docker-compose logs -f

# Stop service
docker-compose down
```

---

## Method 2: Bare-Metal Python/Pip Installation

### Prerequisites

**System Requirements:**
- Ubuntu 22.04 LTS
- NVIDIA Driver 550+ (CUDA 12.4 compatible)
- CUDA Toolkit 12.4+
- Python 3.11
- Rust 1.85.1+
- 50GB+ free disk space (for compilation artifacts)

### Step 1: Install System Dependencies

```bash
# Update system
sudo apt-get update
sudo apt-get upgrade -y

# Install build tools
sudo apt-get install -y \
  build-essential \
  git \
  curl \
  wget \
  ca-certificates \
  gnupg \
  lsb-release \
  ninja-build \
  cmake \
  pkg-config \
  libssl-dev \
  python3.11 \
  python3.11-dev \
  python3-pip

# Install NVIDIA Driver (if not already installed)
ubuntu-drivers devices
sudo ubuntu-drivers autoinstall
sudo reboot

# After reboot, verify NVIDIA driver
nvidia-smi
```

### Step 2: Install CUDA Toolkit 12.4

```bash
# Add NVIDIA CUDA repository
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update

# Install CUDA Toolkit
sudo apt-get install -y cuda-toolkit-12-4

# Set environment variables
echo 'export PATH=/usr/local/cuda-12.4/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda-12.4/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc

# Verify CUDA installation
nvcc --version
```

### Step 3: Install Rust Toolchain

```bash
# Install Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source $HOME/.cargo/env

# Install specific Rust version (TGI uses 1.85.1)
rustup install 1.85.1
rustup default 1.85.1

# Verify installation
rustc --version  # Should show: rustc 1.85.1
```

### Step 4: Clone TGI Repository

```bash
# Clone TGI
cd $HOME
git clone https://github.com/huggingface/text-generation-inference.git
cd text-generation-inference

# Checkout specific version (optional, for reproducibility)
git checkout v2.4.1
```

### Step 5: Install Python Dependencies and Build Python Server

```bash
# Install uv (fast Python package manager)
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.cargo/env

# Create virtual environment
cd server
uv venv --python 3.11
source .venv/bin/activate

# Install PyTorch 2.7
uv pip install torch==2.7 torchvision

# Install TGI Python dependencies
uv sync --frozen \
  --extra gen \
  --extra bnb \
  --extra accelerate \
  --extra compressed-tensors \
  --extra quantize \
  --extra peft \
  --extra outlines \
  --extra torch

# Install NCCL (for multi-GPU)
uv pip install nvidia-nccl-cu12==2.25.1

# Verify installation
text-generation-server --help
```

### Step 6: Build CUDA Kernels

```bash
# Set environment variables for kernel compilation
export MAX_JOBS=8
export TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0"  # A100, L40S, H100

# Build Flash Attention v2
cd $HOME/text-generation-inference/server
make build-flash-attention-v2-cuda

# Build custom kernels
cd $HOME/text-generation-inference/server/custom_kernels
python setup.py build
python setup.py install

# Build AWQ kernels
cd $HOME/text-generation-inference/server
make build-awq

# Build ExLlamaV2 kernels (for GPTQ/ExL2)
make build-exllamav2

# Build Mamba kernels (for Mamba models)
make build-all

# Optional: Build FlashInfer
make install-flashinfer
```

### Step 7: Build Rust Components

```bash
cd $HOME/text-generation-inference

# Build launcher and router (release mode with optimizations)
cargo build --release --bin text-generation-launcher
cargo build --release --bin text-generation-router

# Install binaries to PATH
sudo cp target/release/text-generation-launcher /usr/local/bin/
sudo cp target/release/text-generation-router /usr/local/bin/

# Verify installation
text-generation-launcher --help
```

### Step 8: Launch TGI

```bash
# Set HuggingFace token
export HF_TOKEN=<your_hf_token>

# Launch TGI
text-generation-launcher \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --num-shard 1 \
  --port 8080 \
  --max-concurrent-requests 128 \
  --max-batch-prefill-tokens 4096 \
  --max-batch-total-tokens 8192
```

### Step 9: Create Systemd Service (Production)

Create `/etc/systemd/system/tgi.service`:

```ini
[Unit]
Description=Text Generation Inference
After=network.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/home/ubuntu
Environment="HF_TOKEN=<your_token>"
Environment="PATH=/home/ubuntu/.cargo/bin:/usr/local/cuda-12.4/bin:/usr/bin:/bin"
Environment="LD_LIBRARY_PATH=/usr/local/cuda-12.4/lib64"
ExecStart=/usr/local/bin/text-generation-launcher \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --num-shard 1 \
  --port 8080 \
  --max-concurrent-requests 128 \
  --max-batch-prefill-tokens 4096 \
  --max-batch-total-tokens 8192
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
```

**Enable and start service:**

```bash
sudo systemctl daemon-reload
sudo systemctl enable tgi
sudo systemctl start tgi

# Check status
sudo systemctl status tgi

# View logs
sudo journalctl -u tgi -f
```

---

## Advanced: Multi-GPU Tensor Parallelism

### 4-GPU Deployment Example (Llama 70B)

**Docker:**

```bash
docker run -d \
  --name tgi \
  --gpus '"device=0,1,2,3"' \
  -p 8080:80 \
  -v $HOME/tgi-data:/data \
  -e HF_TOKEN=$(cat ~/.huggingface/token) \
  ghcr.io/huggingface/text-generation-inference:latest \
  --model-id meta-llama/Llama-3.1-70B-Instruct \
  --num-shard 4 \
  --max-concurrent-requests 256 \
  --max-batch-prefill-tokens 16384 \
  --max-batch-total-tokens 32768
```

**Bare-Metal:**

```bash
text-generation-launcher \
  --model-id meta-llama/Llama-3.1-70B-Instruct \
  --num-shard 4 \
  --port 8080 \
  --max-concurrent-requests 256 \
  --max-batch-prefill-tokens 16384 \
  --max-batch-total-tokens 32768
```

**GPU Selection:**

If you have 8 GPUs but only want to use 4:

```bash
# Docker
docker run -d --gpus '"device=0,1,2,3"' ...

# Bare-Metal
CUDA_VISIBLE_DEVICES=0,1,2,3 text-generation-launcher ...
```

---

## Performance Tuning

### Memory Optimization

**Calculate Optimal Batch Size:**

```python
# Rough estimate (for FP16 models)
gpu_memory_gb = 80  # A100
model_size_gb = 50  # Llama 70B in FP16
kv_cache_per_token_mb = 0.5  # Depends on model
max_batch_total_tokens = (gpu_memory_gb - model_size_gb) * 1024 / kv_cache_per_token_mb
print(f"Max batch total tokens: {max_batch_total_tokens}")
```

**Key Parameters:**

| Parameter | Description | Typical Value | Impact |
|-----------|-------------|---------------|--------|
| `--max-batch-prefill-tokens` | Max tokens in prefill phase | 4096-16384 | TTFT, throughput |
| `--max-batch-total-tokens` | Max total tokens in batch | 8192-65536 | Throughput, VRAM |
| `--max-concurrent-requests` | Max parallel requests | 128-512 | Concurrency |
| `--max-waiting-tokens` | Max tokens from waiting requests | 20 | Latency |
| `--waiting-served-ratio` | New vs. served request ratio | 1.2 | Balance |

**Example: High Throughput (Batch-Oriented)**

```bash
text-generation-launcher \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --max-batch-prefill-tokens 16384 \
  --max-batch-total-tokens 65536 \
  --max-concurrent-requests 512 \
  --waiting-served-ratio 1.5
```

**Example: Low Latency (Interactive)**

```bash
text-generation-launcher \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --max-batch-prefill-tokens 2048 \
  --max-batch-total-tokens 8192 \
  --max-concurrent-requests 64 \
  --waiting-served-ratio 1.0
```

### Quantization for Larger Models

**GPTQ (4-bit):**

```bash
text-generation-launcher \
  --model-id TheBloke/Llama-2-70B-GPTQ \
  --quantize gptq \
  --num-shard 2  # 70B GPTQ fits on 2x A100
```

**AWQ (4-bit):**

```bash
text-generation-launcher \
  --model-id TheBloke/Llama-2-70B-AWQ \
  --quantize awq \
  --num-shard 2
```

**bitsandbytes (4-bit):**

```bash
text-generation-launcher \
  --model-id meta-llama/Llama-3.1-70B-Instruct \
  --quantize bitsandbytes-nf4 \
  --num-shard 2
```

---

## Monitoring and Operations

### Prometheus Metrics

**Scrape Configuration** (`prometheus.yml`):

```yaml
scrape_configs:
  - job_name: 'tgi'
    static_configs:
      - targets: ['localhost:8080']
    metrics_path: '/metrics'
```

**Key Metrics:**

- `tgi_request_duration`: Request latency histogram
- `tgi_batch_current_size`: Current batch size
- `tgi_batch_inference_duration`: Inference time
- `tgi_request_failure`: Failed request count

### OpenTelemetry Tracing

**Enable Tracing:**

```bash
# Docker
docker run -d \
  -e OTLP_ENDPOINT=http://jaeger:4317 \
  ghcr.io/huggingface/text-generation-inference:latest \
  --model-id ...

# Bare-Metal
export OTLP_ENDPOINT=http://localhost:4317
text-generation-launcher --model-id ...
```

**Jaeger Setup:**

```bash
docker run -d \
  --name jaeger \
  -p 4317:4317 \
  -p 16686:16686 \
  jaegertracing/all-in-one:latest
```

Access Jaeger UI at `http://localhost:16686`

---

## Troubleshooting

### Common Issues

#### 1. OOM (Out of Memory)

**Symptoms:** `CUDA out of memory` error

**Solutions:**
```bash
# Reduce batch size
--max-batch-total-tokens 4096

# Enable quantization
--quantize bitsandbytes-nf4

# Reduce CUDA memory fraction
--cuda-memory-fraction 0.90
```

#### 2. Slow TTFT (Time to First Token)

**Symptoms:** High latency for first token

**Solutions:**
```bash
# Reduce max prefill tokens
--max-batch-prefill-tokens 2048

# Disable prefix caching (if causing issues)
export PREFIX_CACHING=0
```

#### 3. Model Download Failures

**Symptoms:** `HTTPError: 401 Unauthorized`

**Solutions:**
```bash
# Set HuggingFace token
export HF_TOKEN=<your_token>

# Or login via CLI
huggingface-cli login
```

#### 4. Multi-GPU Communication Errors

**Symptoms:** `NCCL error` or `distributed init failed`

**Solutions:**
```bash
# Verify GPUs visible
nvidia-smi

# Check NCCL installation
python -c "import torch; print(torch.cuda.nccl.version())"

# Set NCCL debug
export NCCL_DEBUG=INFO
```

---

## Comparison: Docker vs. Bare-Metal

| Aspect | Docker | Bare-Metal |
|--------|--------|------------|
| **Setup Time** | 10-15 minutes | 2-3 hours |
| **Complexity** | Low | High |
| **Dependencies** | Self-contained | Manual installation |
| **Performance** | 98-99% native | 100% native |
| **Debugging** | Moderate (container logs) | Easier (direct access) |
| **Updates** | Pull new image | Rebuild from source |
| **Customization** | Difficult (rebuild image) | Easy (modify source) |
| **Resource Isolation** | Yes (container) | No |
| **Production Ready** | Yes | Yes (with systemd) |
| **Best For** | Standard deployments | Research, customization |

---

## Summary

- **For Production**: Use Docker deployment with docker-compose
- **For Development**: Use bare-metal for easy source code modifications
- **For Maximum Performance**: Bare-metal with custom kernel optimizations
- **For Rapid Prototyping**: Docker with pre-built images

Both methods provide enterprise-grade LLM serving capabilities on EC2. Choose based on your specific requirements for control, performance, and operational complexity.
