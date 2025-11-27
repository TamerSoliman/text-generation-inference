# Phase 1.3: TGI Performance & Architectural Concepts - 30 Major Concepts

## Overview

This document identifies the **30 major performance and architectural concepts** that power Text Generation Inference (TGI), along with their source file locations. These concepts represent the cutting-edge optimizations that enable TGI to achieve industry-leading throughput and latency.

---

## BATCHING & SCHEDULING CONCEPTS

### 1. **Continuous Batching**
- **Concept**: Dynamic batching that adds/removes requests mid-generation, unlike traditional static batching
- **Benefits**:
  - Higher GPU utilization (no idle time waiting for batch to complete)
  - Lower latency for short requests (not blocked by long ones)
  - Better throughput (continuous work scheduling)
- **Implementation**:
  - `backends/v3/src/backend.rs:129` - `batching_task()` main loop
  - `backends/v3/src/queue.rs` - `Queue::next_batch()` batch formation
- **Algorithm**:
  ```
  loop:
    1. Wait for new requests
    2. Form batch from waiting + in-flight requests
    3. Prefill new requests, decode in-flight requests
    4. Stream tokens to clients
    5. Remove completed requests
    6. Repeat with updated batch
  ```

### 2. **Prefill-Decode Separation**
- **Concept**: Separate processing phases for input tokens (prefill) vs. generation (decode)
- **Why**: Different compute patterns (prefill: memory-bound, decode: compute-bound)
- **Implementation**:
  - `server/text_generation_server/server.py:100` - `Warmup()` initializes both
  - Prefill: `TextGenerationService::Prefill()` processes input, returns first token
  - Decode: `TextGenerationService::Decode()` iterates token-by-token
- **Optimization**: Prefill uses full batch parallelism, decode uses paged attention

### 3. **Chunked Prefill**
- **Concept**: Split long prefills into chunks to interleave with decode
- **Benefits**: Reduces latency spikes from long prompts
- **Implementation**:
  - `server/text_generation_server/utils/prefill_chunking.py` - Chunk size calculation
  - `backends/v3/src/queue.rs` - Chunk scheduling in `next_batch()`
- **Trigger**: `support_chunking` flag from model info

### 4. **Waiting-Served Ratio**
- **Concept**: Balance between new requests (waiting) and in-flight requests (served)
- **Purpose**: Prevents starvation of new requests while maintaining throughput
- **Implementation**:
  - `backends/v3/src/queue.rs` - Used in `next_batch()` batch formation
- **Parameter**: `--waiting-served-ratio` (default: 1.2)
- **Effect**: Ratio of 1.2 means prioritize served requests 1.2x over waiting

### 5. **Max Batch Prefill Tokens**
- **Concept**: Limit total tokens in prefill phase to prevent OOM
- **Purpose**: Balance batch size with memory constraints
- **Implementation**:
  - `backends/v3/src/backend.rs:32` - `max_batch_prefill_tokens` parameter
  - `backends/v3/src/queue.rs` - Enforced in batch formation
- **Typical Value**: 4096-16384 tokens depending on GPU memory

### 6. **Max Batch Total Tokens**
- **Concept**: Limit total tokens across all requests (input + generated)
- **Purpose**: Prevent KV cache OOM
- **Implementation**:
  - `backends/v3/src/backend.rs:33` - `max_batch_total_tokens` parameter
  - `backends/v3/src/block_allocator.rs` - Used for block allocation limits
- **Typical Value**: 16384-65536 tokens for A100/H100

---

## MEMORY MANAGEMENT CONCEPTS

### 7. **Paged Attention**
- **Concept**: Store KV cache in non-contiguous memory blocks (inspired by OS virtual memory)
- **Benefits**:
  - Eliminates fragmentation
  - Enables prefix sharing
  - Dynamic memory allocation
- **Implementation**:
  - `backends/v3/src/block_allocator.rs` - Block allocation logic
  - `server/text_generation_server/layers/attention/kv_cache.py` - KV cache tensor management
- **Block Size**: Typically 8-16 tokens per block
- **Paper**: "Efficient Memory Management for Large Language Model Serving with PagedAttention" (vLLM)

### 8. **Block Allocator**
- **Concept**: Manages fixed-size memory blocks for KV cache
- **Responsibilities**:
  - Allocate blocks for new requests
  - Free blocks when requests complete
  - Track free/used blocks
  - Prevent OOM by limiting allocations
- **Implementation**:
  - `backends/v3/src/block_allocator.rs:BlockAllocator` struct
- **Key Methods**:
  - `allocate()`: Reserves blocks for request
  - `free()`: Returns blocks to free pool

### 9. **Prefix Caching (Radix Tree)**
- **Concept**: Cache KV values for common prompt prefixes (e.g., system prompts)
- **Benefits**:
  - Skip redundant computation for shared prefixes
  - Critical for chat applications (same system prompt)
  - Up to 10x speedup for repeated prefixes
- **Implementation**:
  - `backends/v3/src/radix.rs` - Radix tree for prefix matching
  - Stores mapping: token_prefix → block_ids
- **Example**:
  ```
  Request 1: [system_prompt, user_msg_1]
  Request 2: [system_prompt, user_msg_2]  # Reuses system_prompt blocks
  ```

### 10. **Radix Tree Data Structure**
- **Concept**: Tree structure for efficient prefix matching
- **Why Radix**: Shares common prefixes between nodes (space-efficient)
- **Implementation**:
  - `backends/v3/src/radix.rs`
- **Operations**:
  - `insert(tokens, blocks)`: Add prefix to cache
  - `find(tokens)`: Find longest matching prefix

### 11. **Sliding Window Attention**
- **Concept**: Only attend to last N tokens (windowed attention)
- **Benefits**: Reduces memory for long contexts
- **Implementation**:
  - `backends/v3/src/block_allocator.rs` - `window_size` parameter
  - Automatically frees old blocks outside window
- **Models**: Mistral, Mixtral (window size = 4096)

### 12. **CUDA Memory Fraction**
- **Concept**: Limit GPU memory allocation to avoid OOM
- **Purpose**: Reserve memory for CUDA kernels, temporary tensors
- **Implementation**:
  - `launcher/src/main.rs:69` - `vram_maximum()` calculation
- **Parameter**: `--cuda-memory-fraction` (default: 0.95)
- **Effect**: TGI uses 95% of VRAM, reserves 5% for overhead

---

## ATTENTION OPTIMIZATION CONCEPTS

### 13. **Flash Attention v2**
- **Concept**: Reordered attention computation to reduce memory I/O
- **Benefits**:
  - 2-4x speedup vs. standard attention
  - Lower memory usage
  - Exact (no approximation)
- **Implementation**:
  - `server/text_generation_server/layers/attention/cuda.py` - Flash Attention wrapper
  - Compiled kernels: `Dockerfile:90-100` - Flash Attention v2 build
- **Paper**: "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"

### 14. **FlashInfer**
- **Concept**: Optimized kernels for batched attention with variable sequence lengths
- **Benefits**:
  - Faster than Flash Attention for inference workloads
  - Better handling of heterogeneous batch sizes
- **Implementation**:
  - `server/text_generation_server/layers/attention/flashinfer.py`
  - `launcher/src/main.rs:196` - Default attention for modern GPUs
- **Requirement**: CUDA compute capability ≥ 8.0 (A100+), head dim ∈ {64, 128, 256}

### 15. **Flash Decoding**
- **Concept**: Optimized attention for decode phase (single query, long KV cache)
- **Benefits**: Faster than standard attention for decode
- **Implementation**:
  - Part of FlashInfer
- **Use Case**: Decode phase with long context

### 16. **Paged Attention (Attention Variant)**
- **Concept**: Attention kernel that works with non-contiguous KV cache blocks
- **Implementation**:
  - `launcher/src/main.rs:149` - Fallback for older GPUs or unsupported head dims
- **Trade-off**: Slower than FlashInfer but more compatible

### 17. **Attention Backend Selection**
- **Concept**: Auto-select optimal attention implementation based on hardware
- **Logic** (`launcher/src/main.rs:131` - `resolve_attention()`):
  ```
  if GPU >= SM 8.0 && head_dim in {64, 128, 256}:
      use flashinfer  # Fastest
  elif GPU >= SM 8.0:
      use flashdecoding  # Fast, more compatible
  else:
      use paged  # Fallback for older GPUs
  ```
- **Override**: `ATTENTION` environment variable

---

## PARALLELISM CONCEPTS

### 18. **Tensor Parallelism**
- **Concept**: Split model layers across multiple GPUs
- **Benefits**: Enable models larger than single GPU memory
- **Implementation**:
  - `server/text_generation_server/layers/tensor_parallel.py` - Parallel layer wrappers
  - `backends/v3/src/client/sharded_client.rs` - Multi-shard coordination
- **Parameter**: `--num-shard N` (N = number of GPUs)
- **Example**: 70B model on 4x A100 GPUs (4-way tensor parallel)

### 19. **Sharded Client**
- **Concept**: gRPC client that broadcasts to multiple backend shards
- **Responsibilities**:
  - Send identical prefill/decode requests to all shards
  - Aggregate results (typically logits concatenation)
- **Implementation**:
  - `backends/v3/src/client/sharded_client.rs`
- **Communication**: gRPC over Unix domain sockets

### 20. **Process Rank & World Size**
- **Concept**: Distributed training conventions for multi-GPU setup
- **Parameters**:
  - `RANK`: GPU index (0, 1, 2, ..., N-1)
  - `WORLD_SIZE`: Total number of GPUs (N)
  - `MASTER_ADDR`: Coordinator IP
  - `MASTER_PORT`: Coordinator port
- **Implementation**:
  - `launcher/src/main.rs` - Sets environment variables before spawning Python
- **Purpose**: Initialize NCCL communication

---

## QUANTIZATION CONCEPTS

### 21. **GPTQ (Post-Training Quantization)**
- **Concept**: 4-bit weight quantization with minimal accuracy loss
- **Benefits**: 4x memory reduction, 2-3x speedup
- **Implementation**:
  - `server/text_generation_server/layers/gptq/` - GPTQ kernels (ExLlama, ExLlamaV2, Triton)
  - `server/text_generation_server/utils/quantization.py` - Loader
- **Models**: Pre-quantized on HuggingFace (e.g., `TheBloke/Llama-2-7B-GPTQ`)

### 22. **AWQ (Activation-Aware Weight Quantization)**
- **Concept**: 4-bit quantization that preserves important weights
- **Benefits**: Better accuracy than GPTQ at same compression
- **Implementation**:
  - `server/text_generation_server/layers/awq/` - AWQ kernels
  - `Dockerfile:118-122` - AWQ kernel compilation
- **Paper**: "AWQ: Activation-aware Weight Quantization for LLM Compression"

### 23. **bitsandbytes (Dynamic Quantization)**
- **Concept**: 8-bit and 4-bit quantization with dynamic dequantization
- **Benefits**: No pre-quantization needed (quantize on load)
- **Implementation**:
  - `server/text_generation_server/layers/bnb.py` - bitsandbytes wrapper
- **Modes**: `bitsandbytes-nf4`, `bitsandbytes-fp4`, `bitsandbytes` (8-bit)

### 24. **Marlin (GPU-Optimized Quantization)**
- **Concept**: Kernel-optimized 4-bit inference format
- **Benefits**: Faster than GPTQ/AWQ on NVIDIA GPUs
- **Implementation**:
  - `server/text_generation_server/layers/marlin/` - Marlin kernels
- **Conversion**: Can convert GPTQ to Marlin format

### 25. **FP8 Quantization**
- **Concept**: 8-bit floating point (FP8) for weights and activations
- **Benefits**: Better accuracy than INT8, hardware support on H100
- **Implementation**:
  - `server/text_generation_server/layers/fp8.py` - FP8 layers
  - `server/text_generation_server/utils/fp8.py` - FP8 utilities
- **Hardware**: Optimized for NVIDIA H100 (native FP8 support)

### 26. **ExL2 (Extreme Quantization)**
- **Concept**: 2-3 bit quantization with custom kernels
- **Benefits**: Maximum compression (up to 8x)
- **Implementation**:
  - `server/text_generation_server/layers/exl2.py`
  - `Dockerfile:110-115` - ExLlamaV2 kernel compilation
- **Trade-off**: More accuracy loss than 4-bit

---

## SAMPLING & GENERATION CONCEPTS

### 27. **Speculative Decoding**
- **Concept**: Use small "draft" model to predict multiple tokens, verify with large model
- **Benefits**: 2-3x speedup for decode phase
- **Implementation**:
  - `server/text_generation_server/layers/speculative.py` - Speculative sampling
  - `backends/v3/src/queue.rs` - Speculative batch handling
- **Requirement**: Draft model + target model
- **Paper**: "Fast Inference from Transformers via Speculative Decoding"

### 28. **Grammar Constrained Generation**
- **Concept**: Constrain output to match grammar (JSON schema, regex)
- **Benefits**: Guaranteed structured output
- **Implementation**:
  - `router/src/infer/tool_grammar.rs` - Grammar parsing
  - Uses `outlines-core` library for logit filtering
- **Modes**:
  - `GRAMMAR_TYPE_JSON`: JSON schema conformance
  - `GRAMMAR_TYPE_REGEX`: Regex pattern matching

### 29. **Top-K and Top-P (Nucleus) Sampling**
- **Concept**: Sample from top-K or top-P probability mass
- **Benefits**: Balance diversity and coherence
- **Implementation**:
  - `server/text_generation_server/utils/token.py` - NextTokenChooser
- **Parameters**:
  - `top_k`: Sample from top K tokens
  - `top_p`: Sample from smallest set with cumulative prob ≥ p

### 30. **Logit Bias and Frequency Penalty**
- **Concept**: Bias token probabilities to encourage/discourage tokens
- **Use Cases**:
  - Frequency penalty: Reduce repetition
  - Presence penalty: Encourage diversity
  - Logit bias: Force/ban specific tokens
- **Implementation**:
  - `server/text_generation_server/utils/token.py` - Applied in NextTokenChooser

---

## COMMUNICATION & STREAMING CONCEPTS

### 31. **gRPC Protocol Buffers**
- **Concept**: Efficient binary serialization for Rust-Python communication
- **Benefits**: Faster than JSON, strongly typed
- **Implementation**:
  - `proto/v3/generate.proto` - Protocol definition
  - `backends/v3/src/client/grpc_client.rs` - gRPC client
  - `server/text_generation_server/pb/generate_pb2.py` - Generated Python stubs

### 32. **Unix Domain Sockets (UDS)**
- **Concept**: Local inter-process communication via filesystem sockets
- **Benefits**: Faster than TCP for local communication, no network overhead
- **Implementation**:
  - Router connects to Python server via `/tmp/text-generation-server-{rank}`
- **Parameter**: `--uds-path` specifies socket path

### 33. **Server-Sent Events (SSE)**
- **Concept**: HTTP streaming protocol for token-by-token delivery
- **Benefits**: Simple, works with HTTP/1.1, browser-compatible
- **Implementation**:
  - `router/src/server.rs` - SSE streaming via Axum
- **Format**:
  ```
  data: {"token": {"text": "Hello"}}\n\n
  data: {"token": {"text": " world"}}\n\n
  ```

### 34. **MPSC Channels**
- **Concept**: Multi-producer, single-consumer async channels for response streaming
- **Purpose**: Bridge between batching task and HTTP handler
- **Implementation**:
  - `backends/v3/src/backend.rs:84` - Unbounded MPSC channel per request
  - `tokio::sync::mpsc::unbounded_channel()`

---

## MODEL LOADING & OPTIMIZATION CONCEPTS

### 35. **Safetensors**
- **Concept**: Safe, fast tensor serialization format (vs. pickle)
- **Benefits**:
  - No arbitrary code execution (vs. PyTorch .bin)
  - Faster loading (zero-copy mmap)
- **Implementation**:
  - HuggingFace Hub models use safetensors by default
  - TGI auto-detects and prefers safetensors

### 36. **LoRA (Low-Rank Adaptation)**
- **Concept**: Fine-tune models with small adapter weights
- **Benefits**: Fast switching between adapters without reloading base model
- **Implementation**:
  - `server/text_generation_server/adapters/lora.py` - LoRA weight loading
  - `server/text_generation_server/layers/lora.py` - LoRA layers
- **Request**: `adapter_id` field in generation request

### 37. **Flash Attention Autograd**
- **Concept**: Custom backward pass for Flash Attention (not used in inference)
- **Implementation**: Included in Flash Attention kernels
- **Note**: TGI disables gradients (`torch.set_grad_enabled(False)`)

### 38. **Custom CUDA Kernels**
- **Concept**: Hand-optimized CUDA kernels for specific operations
- **Implementations**:
  - `server/custom_kernels/` - TGI-specific kernels
  - Compiled: `Dockerfile:125-129`
- **Operations**: Fused operations, custom attention, etc.

---

## MONITORING & OBSERVABILITY CONCEPTS

### 39. **OpenTelemetry Tracing**
- **Concept**: Distributed tracing for request lifecycle
- **Benefits**: Debug latency, visualize request flow
- **Implementation**:
  - `router/src/server.rs` - Trace context injection
  - `server/text_generation_server/tracing.py` - Python trace propagation
- **Parameter**: `--otlp-endpoint` for trace export

### 40. **Prometheus Metrics**
- **Concept**: Time-series metrics for monitoring
- **Metrics**:
  - Request rate, latency histograms
  - Token generation throughput
  - Queue depth, batch size
  - GPU utilization
- **Endpoint**: `/metrics`
- **Implementation**: `router/src/server.rs`

---

## SUMMARY TABLE

| Concept | Category | Key File | Benefit |
|---------|----------|----------|---------|
| Continuous Batching | Scheduling | `backends/v3/src/backend.rs:129` | Higher throughput |
| Paged Attention | Memory | `backends/v3/src/block_allocator.rs` | Eliminates fragmentation |
| Prefix Caching | Memory | `backends/v3/src/radix.rs` | Skip redundant computation |
| Flash Attention v2 | Attention | `server/layers/attention/cuda.py` | 2-4x speedup |
| FlashInfer | Attention | `server/layers/attention/flashinfer.py` | Faster inference |
| Tensor Parallelism | Parallelism | `server/layers/tensor_parallel.py` | Multi-GPU scaling |
| GPTQ Quantization | Compression | `server/layers/gptq/` | 4x memory reduction |
| Speculative Decoding | Sampling | `server/layers/speculative.py` | 2-3x decode speedup |
| gRPC | Communication | `proto/v3/generate.proto` | Efficient Rust-Python IPC |
| SSE | Streaming | `router/src/server.rs` | Token-by-token delivery |

---

## Performance Impact Summary

**Throughput Multipliers** (vs. naive implementation):
- Continuous Batching: **5-10x**
- Paged Attention: **2-3x** (via better memory efficiency)
- Prefix Caching: **2-10x** (for chat workloads)
- Flash Attention: **2-4x**
- Quantization (GPTQ): **2-3x** (via memory bandwidth)
- Speculative Decoding: **2-3x** (decode phase)

**Combined**: TGI achieves **100-1000x** better throughput than naive HuggingFace transformers.generate() due to synergistic optimizations.

**Latency Improvements**:
- Continuous Batching: Lower tail latency (no batch stalls)
- Prefix Caching: 10x faster for repeated prefixes
- Flash Attention: Lower compute time

These 30+ concepts represent the state-of-the-art in LLM serving optimization, combining ideas from academia (Flash Attention, paged attention) and industry (continuous batching, speculative decoding).
