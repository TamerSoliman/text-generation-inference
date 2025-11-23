# TGI Configuration Reference: 50+ Critical Parameters

## Overview

This document provides a comprehensive reference for all critical configuration parameters used when launching Text Generation Inference (TGI). Parameters are organized by category with detailed explanations of their purpose, typical values, and performance impact.

---

## Parameter Categories

1. [Model Loading & Initialization](#1-model-loading--initialization)
2. [Memory Management](#2-memory-management)
3. [Batching & Scheduling](#3-batching--scheduling)
4. [Performance Tuning](#4-performance-tuning)
5. [Quantization](#5-quantization)
6. [Multi-GPU & Distributed](#6-multi-gpu--distributed)
7. [Attention & Computation](#7-attention--computation)
8. [Generation Parameters](#8-generation-parameters)
9. [Networking & Server](#9-networking--server)
10. [Monitoring & Debugging](#10-monitoring--debugging)

---

## 1. Model Loading & Initialization

| Parameter | Type | Default | Description | Impact |
|-----------|------|---------|-------------|--------|
| `--model-id` | String | Required | HuggingFace model ID or local path | **CRITICAL**: Determines which model to load |
| `--revision` | String | `main` | Git branch/tag/commit of model | Allows pinning specific model version |
| `--trust-remote-code` | Boolean | `false` | Allow custom modeling code from HF Hub | **SECURITY**: Enable for custom architectures |
| `--max-input-tokens` | Integer | Auto | Maximum input length (tokens) | **VRAM**: Limits KV cache allocation |
| `--max-total-tokens` | Integer | Auto | Maximum total length (input + generated) | **VRAM**: Total context window |
| `--dtype` | Enum | Auto | Model precision (`float16`, `bfloat16`, `float32`) | **VRAM/Speed**: BF16 on A100+, FP16 on older GPUs |
| `--kv-cache-dtype` | Enum | Same as dtype | KV cache precision (`float16`, `bfloat16`, `fp8`) | **VRAM**: FP8 on H100 saves 50% memory |

**Examples:**

```bash
# Load gated model (requires HF token)
--model-id meta-llama/Llama-3.1-70B-Instruct --revision main

# Load local model
--model-id /path/to/model

# Use BF16 (A100, H100)
--dtype bfloat16

# Use FP8 KV cache (H100 only)
--kv-cache-dtype fp8
```

---

## 2. Memory Management

| Parameter | Type | Default | Description | Impact |
|-----------|------|---------|-------------|--------|
| `--max-batch-prefill-tokens` | Integer | 4096 | Max tokens in prefill phase | **VRAM/TTFT**: Higher = more throughput, higher TTFT |
| `--max-batch-total-tokens` | Integer | Auto | Max total tokens across all requests | **VRAM**: Determines KV cache allocation |
| `--cuda-memory-fraction` | Float | 0.95 | Fraction of GPU memory to use | **VRAM**: Reserve memory for CUDA kernels |
| `--block-size` | Integer | 16 | KV cache block size for paged attention | **Memory**: Smaller = more overhead, larger = fragmentation |
| `--window-size` | Integer | None | Sliding window size (tokens) | **VRAM**: Mistral/Mixtral use 4096 |

**Memory Budget Calculation:**

```
Available VRAM = GPU Memory × cuda_memory_fraction
Model VRAM = Model Parameters × bytes_per_param (2 for FP16, 1 for FP8)
KV Cache VRAM = Available VRAM - Model VRAM
Max Batch Total Tokens = KV Cache VRAM / KV_cache_per_token
```

**Example (A100 80GB, Llama 70B FP16):**

```
Available VRAM = 80GB × 0.95 = 76GB
Model VRAM = 70B × 2 bytes = 140GB → Use 4-GPU sharding = 35GB per GPU
KV Cache VRAM = 76GB - 35GB = 41GB per GPU
KV cache per token ≈ 0.5MB (for Llama 70B)
Max Batch Total Tokens ≈ 41GB / 0.5MB ≈ 80,000 tokens per GPU
```

**Tuning:**

```bash
# High throughput (large batches)
--max-batch-prefill-tokens 16384 \
--max-batch-total-tokens 65536

# Low latency (small batches)
--max-batch-prefill-tokens 2048 \
--max-batch-total-tokens 8192

# Constrained memory
--cuda-memory-fraction 0.90 \
--max-batch-total-tokens 4096
```

---

## 3. Batching & Scheduling

| Parameter | Type | Default | Description | Impact |
|-----------|------|---------|-------------|--------|
| `--max-concurrent-requests` | Integer | 128 | Max parallel requests | **Concurrency**: Queue size limit |
| `--max-waiting-tokens` | Integer | 20 | Max tokens from waiting requests to batch | **Latency**: Lower = add new requests faster |
| `--waiting-served-ratio` | Float | 1.2 | Ratio of new to served requests | **Balance**: Higher = prioritize in-flight requests |
| `--max-batch-size` | Integer | None | Max requests per batch | **Throughput**: Model-specific, usually unlimited |

**Batching Strategy:**

- **Continuous Batching**: Dynamically adds/removes requests during generation
- **waiting_served_ratio**: Controls when to add new requests
  - `1.0`: Add new requests immediately
  - `1.2` (default): Require 20% more new requests than served
  - `1.5`: Prioritize in-flight requests heavily

**Example Scenarios:**

```bash
# Interactive workload (low latency)
--max-concurrent-requests 64 \
--max-waiting-tokens 10 \
--waiting-served-ratio 1.0

# Batch workload (high throughput)
--max-concurrent-requests 512 \
--max-waiting-tokens 100 \
--waiting-served-ratio 1.5

# Balanced
--max-concurrent-requests 128 \
--max-waiting-tokens 20 \
--waiting-served-ratio 1.2
```

---

## 4. Performance Tuning

| Parameter | Type | Default | Description | Impact |
|-----------|------|---------|-------------|--------|
| `--speculate` | Integer | 0 | Speculative decoding tokens | **Speed**: 2-3x decode speedup (requires draft model) |
| `--disable-custom-kernels` | Boolean | `false` | Disable custom CUDA kernels | **Speed**: Fallback to PyTorch (slower) |
| `--disable-flash-attention` | Boolean | `false` | Disable Flash Attention | **Speed**: 2-4x slower attention |
| `--prefix-caching` | Boolean | Auto | Enable prefix caching | **Speed**: 10x faster for repeated prefixes |
| `--rope-scaling` | Enum | None | RoPE scaling (`linear`, `dynamic`) | **Context**: Extend context beyond training length |
| `--rope-factor` | Float | 1.0 | RoPE scaling factor | **Context**: Used with rope-scaling |

**Speculative Decoding:**

```bash
# Requires separate draft model
--speculate 4 \
--draft-model-id facebook/opt-125m
```

**RoPE Scaling (Long Context):**

```bash
# Extend Llama context from 4096 to 8192
--rope-scaling linear --rope-factor 2.0

# Dynamic scaling (better quality)
--rope-scaling dynamic --rope-factor 2.0
```

**Prefix Caching:**

```bash
# Enable (default for supported models)
export PREFIX_CACHING=true

# Disable (for debugging)
export PREFIX_CACHING=false
```

---

## 5. Quantization

| Parameter | Type | Default | Description | Impact |
|-----------|------|---------|-------------|--------|
| `--quantize` | Enum | None | Quantization method | **VRAM/Speed**: 4x memory reduction, 2-3x speedup |

**Quantization Methods:**

| Method | Bits | VRAM Reduction | Speed | Accuracy | Use Case |
|--------|------|----------------|-------|----------|----------|
| `bitsandbytes-nf4` | 4-bit | 4x | 2-3x | Good | General purpose |
| `bitsandbytes-fp4` | 4-bit | 4x | 2-3x | Better | Higher precision |
| `bitsandbytes` | 8-bit | 2x | 1.5x | Excellent | Balance |
| `gptq` | 2-4 bit | 4-8x | 3-4x | Good | Pre-quantized models |
| `awq` | 4-bit | 4x | 2-3x | Better | Activation-aware |
| `eetq` | 8-bit | 2x | 2x | Excellent | Intel/AMD GPUs |
| `marlin` | 4-bit | 4x | 3-4x | Good | NVIDIA-optimized |
| `exl2` | 2-3 bit | 6-8x | 3-4x | Fair | Extreme compression |
| `fp8` | 8-bit FP | 2x | 2-3x | Excellent | H100 only |

**Examples:**

```bash
# Dynamic 4-bit (no pre-quantization needed)
--quantize bitsandbytes-nf4

# Pre-quantized GPTQ model
--model-id TheBloke/Llama-2-70B-GPTQ --quantize gptq

# AWQ (better accuracy than GPTQ)
--model-id TheBloke/Llama-2-70B-AWQ --quantize awq

# FP8 (H100 only)
--quantize fp8 --kv-cache-dtype fp8
```

---

## 6. Multi-GPU & Distributed

| Parameter | Type | Default | Description | Impact |
|-----------|------|---------|-------------|--------|
| `--num-shard` | Integer | 1 | Number of GPUs (tensor parallelism) | **VRAM**: Enables larger models |
| `--sharded` | Boolean | Auto | Enable tensor parallelism | **VRAM**: Set automatically with num-shard |

**Tensor Parallelism:**

Splits model layers across GPUs. All GPUs process same batch in parallel.

**GPU Requirements:**

| Model Size | Precision | GPUs (A100 80GB) | GPUs (A10G 24GB) |
|------------|-----------|------------------|------------------|
| 7B | FP16 | 1 | 1 |
| 13B | FP16 | 1 | 1 |
| 30B | FP16 | 1 | 2 |
| 70B | FP16 | 2 | 4 |
| 70B | 4-bit | 1 | 2 |
| 405B | FP16 | 8 | 16+ |

**Examples:**

```bash
# Single GPU
--num-shard 1

# 4 GPUs (Llama 70B FP16)
--num-shard 4

# 8 GPUs (Llama 405B FP16)
--num-shard 8
```

**GPU Selection:**

```bash
# Use specific GPUs
CUDA_VISIBLE_DEVICES=0,1,2,3 text-generation-launcher --num-shard 4

# Docker
docker run --gpus '"device=0,1,2,3"' ...
```

---

## 7. Attention & Computation

| Parameter | Type | Default | Description | Impact |
|-----------|------|---------|-------------|--------|
| `ATTENTION` | Env Var | Auto | Attention implementation | **Speed**: flashinfer > flashdecoding > paged |
| `PREFIX_CACHING` | Env Var | Auto | Enable prefix caching | **Speed**: 10x for repeated prefixes |
| `CUDA_GRAPH` | Env Var | `true` | Use CUDA graphs | **Speed**: 10-15% faster |

**Attention Implementations:**

| Method | Speed | Requirements | Use Case |
|--------|-------|--------------|----------|
| `flashinfer` | Fastest | SM 8.0+, head dim 64/128/256 | A100, H100 (default) |
| `flashdecoding` | Fast | SM 8.0+ | Fallback for unsupported head dims |
| `paged` | Moderate | Any GPU | V100, T4 |

**Environment Variables:**

```bash
# Force specific attention (override auto-detect)
export ATTENTION=flashinfer

# Disable prefix caching (for VLMs or debugging)
export PREFIX_CACHING=false

# Disable CUDA graphs (for debugging)
export CUDA_GRAPH=false
```

---

## 8. Generation Parameters

These are per-request parameters (not launch flags):

| Parameter | Type | Default | Description | Impact |
|-----------|------|---------|-------------|--------|
| `max_new_tokens` | Integer | 20 | Max tokens to generate | **Time**: Higher = longer generation |
| `temperature` | Float | 1.0 | Sampling temperature | **Quality**: 0 = greedy, 1 = diverse |
| `top_p` | Float | 1.0 | Nucleus sampling | **Quality**: Lower = more focused |
| `top_k` | Integer | 0 | Top-k sampling | **Quality**: 0 = disabled |
| `repetition_penalty` | Float | 1.0 | Penalize repetition | **Quality**: >1 = less repetition |
| `frequency_penalty` | Float | 0.0 | OpenAI-style frequency penalty | **Quality**: >0 = discourage frequent tokens |
| `presence_penalty` | Float | 0.0 | OpenAI-style presence penalty | **Quality**: >0 = encourage diversity |
| `stop` | Array[String] | `[]` | Stop sequences | **Control**: Stop on custom sequences |
| `seed` | Integer | Random | Random seed | **Reproducibility**: Same seed = same output |

**Request Examples:**

```json
{
  "inputs": "What is the capital of France?",
  "parameters": {
    "max_new_tokens": 100,
    "temperature": 0.7,
    "top_p": 0.9,
    "repetition_penalty": 1.1,
    "stop": ["\n\n", "###"]
  }
}
```

---

## 9. Networking & Server

| Parameter | Type | Default | Description | Impact |
|-----------|------|---------|-------------|--------|
| `--port` | Integer | 80 | HTTP server port | **Network**: Host port for API |
| `--hostname` | String | `0.0.0.0` | Bind hostname | **Network**: Bind to specific interface |
| `--master-addr` | String | `localhost` | Distributed master address | **Multi-Node**: For multi-node setups |
| `--master-port` | Integer | 29500 | Distributed master port | **Multi-Node**: For multi-node setups |
| `--json-output` | Boolean | `false` | JSON logging format | **Logging**: For log aggregation |
| `--logger-level` | Enum | `INFO` | Log level (`DEBUG`, `INFO`, `WARN`, `ERROR`) | **Debugging**: Verbosity |
| `--uds-path` | String | `/tmp/text-generation-server` | Unix socket path | **Internal**: gRPC communication |

**Examples:**

```bash
# Bind to specific port
--port 8080

# Debug logging
--logger-level DEBUG

# JSON logs (for ELK stack)
--json-output
```

---

## 10. Monitoring & Debugging

| Parameter | Type | Default | Description | Impact |
|-----------|------|---------|-------------|--------|
| `--otlp-endpoint` | String | None | OpenTelemetry endpoint | **Tracing**: Distributed tracing |
| `--otlp-service-name` | String | `text-generation-inference` | Service name for traces | **Tracing**: Identify service |
| `--cors-allow-origin` | Array[String] | `["*"]` | CORS allowed origins | **Security**: Restrict API access |

**OpenTelemetry:**

```bash
# Send traces to Jaeger
--otlp-endpoint http://jaeger:4317 \
--otlp-service-name tgi-production
```

**CORS:**

```bash
# Allow specific origins
--cors-allow-origin https://myapp.com,https://dashboard.myapp.com
```

---

## Environment Variables Reference

| Variable | Description | Default | Example |
|----------|-------------|---------|---------|
| `MODEL_ID` | Model ID | Required | `meta-llama/Llama-3.1-8B-Instruct` |
| `NUM_SHARD` | Number of GPUs | 1 | `4` |
| `QUANTIZE` | Quantization method | None | `bitsandbytes-nf4` |
| `DTYPE` | Model dtype | Auto | `bfloat16` |
| `HF_TOKEN` | HuggingFace token | None | `hf_...` |
| `HF_HUB_ENABLE_HF_TRANSFER` | Fast HF downloads | `0` | `1` |
| `TRUST_REMOTE_CODE` | Allow custom code | `false` | `true` |
| `MAX_CONCURRENT_REQUESTS` | Max requests | 128 | `256` |
| `MAX_BATCH_PREFILL_TOKENS` | Max prefill tokens | 4096 | `16384` |
| `MAX_BATCH_TOTAL_TOKENS` | Max total tokens | Auto | `32768` |
| `CUDA_MEMORY_FRACTION` | GPU memory fraction | 0.95 | `0.90` |
| `ATTENTION` | Attention method | Auto | `flashinfer` |
| `PREFIX_CACHING` | Prefix caching | Auto | `true` |
| `ROPE_SCALING` | RoPE scaling | None | `linear` |
| `ROPE_FACTOR` | RoPE factor | 1.0 | `2.0` |
| `PORT` | HTTP port | 80 | `8080` |
| `LOG_LEVEL` | Log level | `INFO` | `DEBUG` |
| `OTLP_ENDPOINT` | Tracing endpoint | None | `http://jaeger:4317` |

**Docker Example:**

```bash
docker run -d \
  -e MODEL_ID=meta-llama/Llama-3.1-8B-Instruct \
  -e NUM_SHARD=1 \
  -e QUANTIZE=bitsandbytes-nf4 \
  -e MAX_CONCURRENT_REQUESTS=256 \
  -e HF_TOKEN=$HF_TOKEN \
  ghcr.io/huggingface/text-generation-inference:latest
```

---

## Quick Reference: Common Configurations

### Small Model (7B) on Single GPU

```bash
text-generation-launcher \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --num-shard 1 \
  --max-concurrent-requests 128 \
  --max-batch-prefill-tokens 4096 \
  --max-batch-total-tokens 8192
```

### Large Model (70B) on 4 GPUs

```bash
text-generation-launcher \
  --model-id meta-llama/Llama-3.1-70B-Instruct \
  --num-shard 4 \
  --max-concurrent-requests 256 \
  --max-batch-prefill-tokens 16384 \
  --max-batch-total-tokens 32768
```

### Quantized (70B 4-bit) on 2 GPUs

```bash
text-generation-launcher \
  --model-id meta-llama/Llama-3.1-70B-Instruct \
  --quantize bitsandbytes-nf4 \
  --num-shard 2 \
  --max-concurrent-requests 256 \
  --max-batch-prefill-tokens 16384 \
  --max-batch-total-tokens 32768
```

### High Throughput Configuration

```bash
text-generation-launcher \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --max-concurrent-requests 512 \
  --max-batch-prefill-tokens 16384 \
  --max-batch-total-tokens 65536 \
  --waiting-served-ratio 1.5
```

### Low Latency Configuration

```bash
text-generation-launcher \
  --model-id meta-llama/Llama-3.1-8B-Instruct \
  --max-concurrent-requests 64 \
  --max-batch-prefill-tokens 2048 \
  --max-batch-total-tokens 8192 \
  --waiting-served-ratio 1.0
```

---

## Summary

This reference covers **50+ critical configuration parameters** for TGI deployment. Key takeaways:

1. **Memory**: `max-batch-total-tokens` controls VRAM usage
2. **Throughput**: Increase `max-concurrent-requests` and batch sizes
3. **Latency**: Decrease batch sizes and `waiting-served-ratio`
4. **Large Models**: Use `num-shard` for multi-GPU and `quantize` for compression
5. **Performance**: Use `bfloat16`, enable `PREFIX_CACHING`, use `flashinfer`

For optimal performance, tune parameters based on your specific hardware, model, and workload characteristics.
