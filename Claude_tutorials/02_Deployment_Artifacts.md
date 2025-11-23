# Phase 1.2: TGI Deployment Artifacts for Bare-Metal EC2

## Overview

This document identifies the **primary deployment artifacts** for running Text Generation Inference (TGI) on bare-metal EC2 instances or similar environments without managed platforms like EKS or SageMaker.

---

## 1. DOCKERFILES - Container Build Definitions

### 1.1 **Main Dockerfile** (NVIDIA CUDA)
- **File**: `Dockerfile`
- **Target Platform**: NVIDIA GPUs (CUDA 12.4)
- **Purpose**: Production-ready container for NVIDIA GPUs
- **Build Strategy**: Multi-stage build with separate stages for:
  1. **Rust Builder** (`lukemathwalker/cargo-chef:latest-rust-1.85.1`)
     - Compiles `text-generation-launcher`
     - Compiles `text-generation-router`
     - Compiles backend libraries (v3/v2)
  2. **PyTorch Installer** (`nvidia/cuda:12.4.1-devel-ubuntu22.04`)
     - Installs PyTorch 2.7 and Python 3.11
     - Uses `uv` for fast dependency management
  3. **Kernel Builders** (parallel stages):
     - **Flash Attention v1**: Custom CUDA kernels for efficient attention
     - **Flash Attention v2**: Optimized attention kernels
     - **ExLlama Kernels**: GPTQ quantization kernels
     - **ExLlamaV2 Kernels**: ExL2 quantization kernels
     - **AWQ Kernels**: Activation-aware quantization
     - **Custom Kernels**: TGI-specific CUDA operations
     - **Mamba Kernels**: Selective scan for state space models
     - **FlashInfer**: Optimized inference kernels
  4. **Final Stage** (`nvidia/cuda:12.4.0-base-ubuntu22.04`)
     - Combines all compiled artifacts
     - Installs Python server and dependencies
     - Sets up environment variables

**Key Environment Variables**:
```dockerfile
ENV HF_HOME=/data                    # HuggingFace cache directory
ENV HF_HUB_ENABLE_HF_TRANSFER=1     # Fast downloads
ENV PORT=80                          # Default HTTP port
ENV VIRTUAL_ENV=/usr/src/.venv/     # Python virtual environment
ENV HF_KERNELS_CACHE=/kernels       # Compiled kernel cache
```

**Compilation Flags**:
```dockerfile
ENV TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0+PTX"  # A100, L40S, H100
```

**Build Command**:
```bash
docker build -t text-generation-inference:latest -f Dockerfile .
```

**Image Size**: ~15-20GB (includes all CUDA kernels and PyTorch)

---

### 1.2 **Dockerfile_amd** (AMD ROCm)
- **File**: `Dockerfile_amd`
- **Target Platform**: AMD GPUs (ROCm)
- **Key Differences**:
  - Uses ROCm base images instead of CUDA
  - Compiles AMD-specific kernels
  - Different attention implementation (ROCm Flash Attention)

---

### 1.3 **Dockerfile_intel** (Intel GPUs)
- **File**: `Dockerfile_intel`
- **Target Platform**: Intel GPUs (oneAPI)
- **Key Differences**:
  - Uses Intel oneAPI base images
  - IPEX (Intel Extension for PyTorch) integration
  - Different kernel implementations

---

### 1.4 **Dockerfile_gaudi** (Intel Gaudi Accelerators)
- **File**: `Dockerfile_gaudi`
- **Target Platform**: Intel Gaudi AI accelerators
- **Backend**: Separate Gaudi-specific backend in `backends/gaudi/`

---

### 1.5 **Dockerfile.neuron** (AWS Inferentia/Trainium)
- **File**: `Dockerfile.neuron`
- **Target Platform**: AWS Neuron (Inferentia/Trainium chips)
- **Backend**: Neuron-specific backend in `backends/neuron/`

---

### 1.6 **Dockerfile_trtllm** (TensorRT-LLM)
- **File**: `Dockerfile_trtllm`
- **Target Platform**: NVIDIA GPUs with TensorRT-LLM backend
- **Purpose**: Maximum performance using NVIDIA's TensorRT-LLM library

---

### 1.7 **Dockerfile_llamacpp** (llama.cpp)
- **File**: `Dockerfile_llamacpp`
- **Target Platform**: CPU or various accelerators via llama.cpp
- **Purpose**: Lightweight deployment using llama.cpp backend

---

## 2. ENTRYPOINT SCRIPTS - Container Startup

### 2.1 **tgi-entrypoint.sh** (Standard Entrypoint)
- **File**: `tgi-entrypoint.sh`
- **Purpose**: Main entrypoint for Docker containers
- **Logic**:
  ```bash
  #!/bin/bash
  # Refresh dynamic linker cache (handles custom CUDA libraries)
  ldconfig 2>/dev/null || echo 'unable to refresh ld cache, not a big deal in most cases'

  # Activate Python virtual environment
  source /usr/src/.venv/bin/activate

  # Execute launcher with all arguments passed to container
  exec text-generation-launcher $@
  ```

**Usage Example**:
```bash
docker run --gpus all -p 8080:80 \
  -v $PWD/data:/data \
  ghcr.io/huggingface/text-generation-inference:latest \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --num-shard 1
```

---

### 2.2 **sagemaker-entrypoint.sh** (SageMaker Adapter)
- **File**: `sagemaker-entrypoint.sh`
- **Purpose**: Adapter for AWS SageMaker deployment
- **Logic**:
  - Maps SageMaker environment variables to TGI format:
    - `HF_MODEL_ID` → `--model-id`
    - `SM_NUM_GPUS` → `--num-shard`
    - `HF_MODEL_REVISION` → `--revision`
    - etc.
  - Sets default port to 8080 (SageMaker standard)
  - Activates virtual environment
  - Launches `text-generation-launcher`

**Key Differences from Standard**:
- Environment variable mapping for SageMaker conventions
- Different default port (8080 vs 80)
- SageMaker-specific health check paths

---

### 2.3 **backends/gaudi/tgi-entrypoint.sh** (Gaudi-Specific)
- **File**: `backends/gaudi/tgi-entrypoint.sh`
- **Purpose**: Entrypoint for Intel Gaudi deployments
- **Special Setup**:
  - Configures Gaudi-specific environment variables
  - Sets up Habana runtime paths
  - Launches with Gaudi backend

---

### 2.4 **backends/neuron/tgi-entrypoint.sh** (Neuron-Specific)
- **File**: `backends/neuron/tgi-entrypoint.sh`
- **Purpose**: Entrypoint for AWS Neuron deployments
- **Special Setup**:
  - Configures Neuron runtime
  - Sets up NeuronCore allocation
  - Launches with Neuron backend

---

## 3. LAUNCHER - Process Orchestrator

### 3.1 **text-generation-launcher** (Main Launcher Binary)
- **Source**: `launcher/src/main.rs`
- **Binary**: `/usr/local/bin/text-generation-launcher` (built from Rust)
- **Purpose**: Orchestrates the entire TGI deployment
- **Responsibilities**:
  1. **Argument Parsing**: CLI arguments and environment variables
  2. **Model Configuration**: Downloads and parses model config from HuggingFace Hub
  3. **Compute Optimization**: Auto-detects GPU capabilities and calculates optimal batch sizes
  4. **Distributed Setup**: Configures multi-GPU tensor parallelism
  5. **Process Management**: Spawns and monitors child processes
  6. **Signal Handling**: Graceful shutdown propagation

**Key Functions**:

#### 3.1.1 `get_config()` - Model Config Loader
- **File**: `launcher/src/main.rs:91`
- **Purpose**: Loads `config.json` from HuggingFace Hub or local path
- **Workflow**:
  1. Check if `model_id` is a local path
  2. If not, download from HuggingFace Hub using `hf_hub` crate
  3. Parse JSON into `Config` struct
  4. Extract model architecture, dimensions, layers, etc.

#### 3.1.2 `resolve_attention()` - Attention Strategy Selector
- **File**: `launcher/src/main.rs:131`
- **Purpose**: Auto-selects optimal attention implementation
- **Logic**:
  - Detects CUDA compute capability
  - Checks model head dimension (64, 128, 256 supported by FlashInfer)
  - Decides between:
    - **flashinfer**: Default for modern GPUs (SM 8.0+) with supported head dims
    - **flashdecoding**: Fallback for older GPUs
    - **paged**: Compatibility mode (disables prefix caching)
  - Auto-configures `PREFIX_CACHING` based on model type (disabled for VLM/seq2seq)

#### 3.1.3 `compute_optimal()` - Batch Size Calculation
- **File**: `launcher/src/main.rs:28`
- **Purpose**: Calculates optimal batch size based on GPU FLOPs
- **Algorithm**:
  - Get max FP16 FLOP/s of GPU
  - Calculate model FLOP/s requirements
  - Compute optimal batch size: `optimal = max_flops / model_flops`
  - Sanity check: ignore if result < 100 (likely error)

#### 3.1.4 `vram_maximum()` - VRAM Allocation
- **File**: `launcher/src/main.rs:62`
- **Purpose**: Calculates maximum concurrent tokens based on VRAM
- **Algorithm**:
  ```
  available_vram = gpu_vram * memory_fraction
  model_vram = model parameters * bytes_per_param
  token_vram = kv_cache_size_per_token
  max_tokens = (available_vram - model_vram) / token_vram
  ```

**Process Lifecycle**:
```
1. text-generation-launcher (PID 1)
   ├─> Spawns Python Server(s) [sharded if multi-GPU]
   │   └─> text-generation-server serve --model-id ... --shard-uds-path /tmp/...
   └─> Spawns Rust Router
       └─> text-generation-router --uds-path /tmp/... --port 80
```

**Launch Arguments** (passed to launcher):
- `--model-id <HF_MODEL_ID>`: Model to load
- `--num-shard <N>`: Number of GPUs for tensor parallelism
- `--quantize <METHOD>`: Quantization (gptq, awq, bitsandbytes, etc.)
- `--dtype <DTYPE>`: Data type (float16, bfloat16)
- `--max-concurrent-requests <N>`: Max parallel requests
- `--max-batch-prefill-tokens <N>`: Max tokens in prefill batch
- `--max-batch-total-tokens <N>`: Max total tokens across batch
- `--port <PORT>`: HTTP port (default: 80)

---

## 4. PYTHON SERVER - Inference Engine

### 4.1 **text-generation-server** (Python CLI)
- **Source**: `server/text_generation_server/cli.py`
- **Binary**: `/usr/src/.venv/bin/text-generation-server` (Python entry point)
- **Purpose**: gRPC server that loads model and handles inference

**Command**: `text-generation-server serve`

**Key Arguments**:
- `--model-id <MODEL_ID>`: HuggingFace model ID
- `--revision <REV>`: Git revision/branch
- `--sharded <BOOL>`: Enable tensor parallelism
- `--quantize <METHOD>`: Quantization method
- `--dtype <DTYPE>`: Model dtype
- `--uds-path <PATH>`: Unix domain socket for gRPC
- `--logger-level <LEVEL>`: Log level (INFO, DEBUG, etc.)
- `--otlp-endpoint <URL>`: OpenTelemetry endpoint

**Launch Process**:
```
text-generation-server serve \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --sharded true \
  --num-shard 2 \
  --uds-path /tmp/text-generation-server-0
```

**Startup Sequence**:
1. Parse CLI arguments
2. Load model class via `get_model_with_lora_adapters()`
3. Initialize gRPC server on Unix domain socket
4. Register `TextGenerationService`
5. Wait for `Warmup` RPC from router
6. Handle `Prefill` and `Decode` RPCs

---

### 4.2 **text-generation-server server.py** (gRPC Service)
- **File**: `server/text_generation_server/server.py`
- **Class**: `TextGenerationService`
- **Purpose**: Implements gRPC service interface

**gRPC Methods**:
- `Info()`: Returns model capabilities (max tokens, dtype, device, etc.)
- `ServiceDiscovery()`: Returns shard URLs for multi-GPU
- `Warmup()`: Calibrates memory and determines max batch size
- `Prefill()`: Processes input tokens and generates first token
- `Decode()`: Continues generation for batched requests
- `FilterBatch()`: Removes completed requests from batch
- `ClearCache()`: Clears cached batches
- `Health()`: GPU health check

---

## 5. RUST ROUTER - HTTP API Server

### 5.1 **text-generation-router** (HTTP Server Binary)
- **Source**: `router/src/lib.rs`, `router/src/server.rs`
- **Binary**: `/usr/local/bin/text-generation-router` (built from Rust)
- **Purpose**: High-performance HTTP/gRPC frontend

**Launch Process**:
```
text-generation-router \
  --uds-path /tmp/text-generation-server-0 \
  --port 80 \
  --max-concurrent-requests 128 \
  --max-batch-prefill-tokens 4096
```

**HTTP Endpoints**:
- `/generate`: Single-shot generation (JSON)
- `/generate_stream`: Streaming generation (SSE)
- `/v1/chat/completions`: OpenAI Chat API
- `/v1/completions`: OpenAI Completions API
- `/tokenize`: Tokenization endpoint
- `/health`: Health check
- `/metrics`: Prometheus metrics
- `/info`: Model information

**Architecture**:
- **Framework**: Axum (async Rust web framework)
- **Streaming**: Server-Sent Events (SSE)
- **Metrics**: Prometheus
- **Tracing**: OpenTelemetry

---

## 6. DEPLOYMENT WORKFLOWS

### 6.1 **Docker Deployment** (Recommended for EC2)

#### **Step 1: Build or Pull Image**
```bash
# Option A: Pull pre-built image
docker pull ghcr.io/huggingface/text-generation-inference:latest

# Option B: Build locally (slow, requires NVIDIA Docker)
docker build -t tgi:local -f Dockerfile .
```

#### **Step 2: Launch Container**
```bash
docker run --gpus all \
  -p 8080:80 \
  -v $PWD/data:/data \
  -e HF_TOKEN=<your_hf_token> \
  ghcr.io/huggingface/text-generation-inference:latest \
  --model-id meta-llama/Llama-3.1-70B-Instruct \
  --num-shard 4 \
  --max-concurrent-requests 256 \
  --max-batch-prefill-tokens 8192 \
  --max-batch-total-tokens 16384
```

**Key Docker Arguments**:
- `--gpus all`: Pass all GPUs to container
- `-p 8080:80`: Map container port 80 to host port 8080
- `-v $PWD/data:/data`: Persistent volume for model cache
- `-e HF_TOKEN=...`: HuggingFace token for gated models

---

### 6.2 **Bare-Metal Deployment** (Native Installation)

#### **Step 1: Install System Dependencies**
```bash
# Ubuntu 22.04
sudo apt-get update
sudo apt-get install -y \
  build-essential \
  git \
  curl \
  python3.11 \
  python3.11-dev \
  nvidia-cuda-toolkit  # CUDA 12.4+
```

#### **Step 2: Install Rust Toolchain**
```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source $HOME/.cargo/env
rustup install 1.85.1
```

#### **Step 3: Clone and Build TGI**
```bash
git clone https://github.com/huggingface/text-generation-inference.git
cd text-generation-inference

# Build Rust components
cargo build --release --bin text-generation-launcher
cargo build --release --bin text-generation-router

# Build Python server
cd server
pip install -e . --extra gen --extra bnb --extra quantize
```

#### **Step 4: Build CUDA Kernels**
```bash
cd server
make build-flash-attention
make build-flash-attention-v2-cuda
make build-custom-kernels
make build-awq
make build-exllamav2
```

#### **Step 5: Launch TGI**
```bash
text-generation-launcher \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --num-shard 1 \
  --port 8080
```

---

### 6.3 **Environment Variables** (Configuration)

**Essential**:
- `MODEL_ID`: HuggingFace model ID or local path
- `NUM_SHARD`: Number of GPUs for tensor parallelism (default: 1)
- `QUANTIZE`: Quantization method (gptq, awq, bitsandbytes, eetq, exl2, fp8)
- `DTYPE`: Model dtype (float16, bfloat16)
- `HF_TOKEN`: HuggingFace token for gated models

**Performance Tuning**:
- `MAX_CONCURRENT_REQUESTS`: Max parallel requests (default: 128)
- `MAX_BATCH_PREFILL_TOKENS`: Max tokens in prefill batch (default: 4096)
- `MAX_BATCH_TOTAL_TOKENS`: Max total tokens across all requests (default: 16384)
- `MAX_WAITING_TOKENS`: Max tokens from waiting requests to batch (default: 20)
- `WAITING_SERVED_RATIO`: Ratio of new vs. served requests (default: 1.2)

**Advanced**:
- `ATTENTION`: Attention implementation (flashinfer, flashdecoding, paged)
- `PREFIX_CACHING`: Enable prefix caching (true, false)
- `CUDA_MEMORY_FRACTION`: GPU memory allocation fraction (default: 0.95)
- `ROPE_SCALING`: RoPE scaling for long context (linear, dynamic)
- `ROPE_FACTOR`: RoPE scaling factor
- `TRUST_REMOTE_CODE`: Allow custom modeling code (true, false)

**Monitoring**:
- `OTLP_ENDPOINT`: OpenTelemetry endpoint for traces
- `LOG_LEVEL`: Logging level (INFO, DEBUG, WARN, ERROR)

---

## 7. DEPLOYMENT PATTERNS COMPARISON

| Aspect | Docker Deployment | Bare-Metal Deployment |
|--------|-------------------|----------------------|
| **Setup Complexity** | Low (pre-built image) | High (manual compilation) |
| **Build Time** | ~5min (pull image) | ~2 hours (compile all kernels) |
| **Dependency Management** | Fully containerized | Manual (apt, pip, cargo) |
| **Performance** | Near-native (~98%) | Maximum (100%) |
| **Flexibility** | Limited (image rebuild needed) | High (modify source easily) |
| **Reproducibility** | Excellent (frozen deps) | Variable (system-dependent) |
| **GPU Driver Compat** | Requires NVIDIA Container Toolkit | Direct CUDA access |
| **Updates** | Pull new image | Rebuild from source |
| **Best For** | Production deployments | Development, customization |

**Recommendation for EC2**:
- **Production**: Docker deployment with pre-built images
- **Development/Research**: Bare-metal for flexibility

---

## 8. FILE LOCATIONS SUMMARY

**Dockerfiles**:
- `Dockerfile` - Main NVIDIA CUDA image
- `Dockerfile_amd` - AMD ROCm
- `Dockerfile_intel` - Intel GPU
- `Dockerfile_gaudi` - Intel Gaudi
- `Dockerfile.neuron` - AWS Neuron
- `Dockerfile_trtllm` - TensorRT-LLM
- `Dockerfile_llamacpp` - llama.cpp

**Entrypoints**:
- `tgi-entrypoint.sh` - Standard container entrypoint
- `sagemaker-entrypoint.sh` - SageMaker adapter
- `backends/gaudi/tgi-entrypoint.sh` - Gaudi entrypoint
- `backends/neuron/tgi-entrypoint.sh` - Neuron entrypoint

**Binaries** (compiled from source):
- `launcher/src/main.rs` → `text-generation-launcher`
- `router/src/lib.rs` → `text-generation-router`
- `server/text_generation_server/cli.py` → `text-generation-server`

**Core Scripts**:
- `launcher/src/main.rs:91` - `get_config()` model loader
- `launcher/src/main.rs:131` - `resolve_attention()` strategy selector
- `launcher/src/main.rs:28` - `compute_optimal()` batch calculator
- `launcher/src/main.rs:62` - `vram_maximum()` memory calculator

---

## Summary

TGI provides **flexible deployment options** for bare-metal EC2 instances:

1. **Docker (Recommended)**: Pre-built containers with all dependencies
2. **Bare-Metal**: Native compilation for maximum control

**Key Deployment Artifacts**:
- **Dockerfile**: Multi-stage build with optimized CUDA kernels
- **tgi-entrypoint.sh**: Container startup orchestration
- **text-generation-launcher**: Process manager and optimizer
- **text-generation-server**: Python gRPC inference engine
- **text-generation-router**: Rust HTTP API server

All three binaries work together to provide high-throughput, low-latency LLM serving on EC2 instances.
