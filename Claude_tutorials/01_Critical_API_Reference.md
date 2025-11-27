# Phase 1.1: TGI Critical API Reference - 30 Most Critical User-Facing Classes/Functions

## Overview

This document identifies and details the **30 most critical user-facing classes and functions** that manage the Text Generation Inference (TGI) lifecycle. These components form the backbone of TGI's request handling, batching, inference, and streaming capabilities.

---

## RUST COMPONENTS (Router & Backend)

### 1. **`BackendV3`** - Main Inference Backend Orchestrator
- **File**: `backends/v3/src/backend.rs:18`
- **Purpose**: Primary backend implementation that manages the entire inference lifecycle
- **Key Responsibilities**:
  - Maintains the request queue
  - Spawns background batching tasks
  - Implements the `Backend` trait for request scheduling
  - Manages health checks
- **User-Facing**: Indirectly (all HTTP requests flow through this)

### 2. **`BackendV3::schedule()`** - Request Scheduling Entry Point
- **File**: `backends/v3/src/backend.rs:79`
- **Purpose**: Main entry point for scheduling inference requests
- **Workflow**:
  1. Creates MPSC channel for streaming responses
  2. Appends request to queue as `Entry`
  3. Notifies batching task
  4. Returns `UnboundedReceiverStream` for streaming
- **User-Facing**: Called for every inference request

### 3. **`batching_task()`** - Core Batching Logic
- **File**: `backends/v3/src/backend.rs:129`
- **Purpose**: Background async task that implements TGI's continuous batching algorithm
- **Key Features**:
  - Waits for queue notifications
  - Calls `queue.next_batch()` to form optimal batches
  - Sends gRPC `Prefill` requests to Python server
  - Manages decode loop for token generation
  - Handles streaming responses back to clients
- **User-Facing**: Critical for throughput and latency

### 4. **`Queue`** - Request Queue with Dynamic Batching
- **File**: `backends/v3/src/queue.rs`
- **Purpose**: Thread-safe queue managing pending and in-flight requests
- **Key Methods**:
  - `append()`: Add new request
  - `next_batch()`: Form optimal batch based on batching parameters
  - Tracks state: entries, blocks allocated, prefix cache state
- **User-Facing**: Determines request prioritization and batch formation

### 5. **`Queue::next_batch()`** - Batch Formation Algorithm
- **File**: `backends/v3/src/queue.rs`
- **Purpose**: Implements the continuous batching strategy
- **Algorithm**:
  - Balances `waiting_served_ratio` between new and served requests
  - Respects `max_batch_prefill_tokens` and `max_batch_total_tokens`
  - Allocates KV cache blocks via `BlockAllocator`
  - Supports prefix caching via radix tree
- **User-Facing**: Directly impacts latency and throughput

### 6. **`BlockAllocator`** - KV Cache Memory Manager
- **File**: `backends/v3/src/block_allocator.rs`
- **Purpose**: Manages memory blocks for paged attention KV cache
- **Key Features**:
  - Allocates/deallocates fixed-size blocks (typically 8-16 tokens)
  - Tracks free blocks and allocation state
  - Supports prefix caching (shares blocks for common prefixes)
  - Prevents OOM by limiting concurrent allocations
- **User-Facing**: Determines max batch size and memory efficiency

### 7. **`RadixTree`** - Prefix Caching Optimizer
- **File**: `backends/v3/src/radix.rs`
- **Purpose**: Radix tree for caching common prompt prefixes
- **Benefits**:
  - Reuses KV cache blocks for repeated prefixes
  - Reduces redundant computation
  - Critical for chat applications with system prompts
- **User-Facing**: Improves latency for requests with shared prefixes

### 8. **`ShardedClient`** - Multi-GPU Coordinator
- **File**: `backends/v3/src/client/sharded_client.rs`
- **Purpose**: Manages multiple backend shards for tensor parallelism
- **Key Features**:
  - Broadcasts requests to all shards
  - Aggregates responses from distributed computation
  - Implements `Prefill` and `Decode` RPC coordination
- **User-Facing**: Enables multi-GPU inference

### 9. **`generate()`** - HTTP Generate Endpoint
- **File**: `router/src/server.rs`
- **Purpose**: `/generate` endpoint for single-shot text generation
- **Workflow**:
  1. Deserializes `GenerateRequest`
  2. Validates request via `Validation::validate()`
  3. Calls `Infer::generate()`
  4. Returns JSON `GenerateResponse`
- **User-Facing**: Primary API for non-streaming generation

### 10. **`generate_stream()`** - HTTP Streaming Endpoint
- **File**: `router/src/server.rs`
- **Purpose**: `/generate_stream` endpoint for token streaming
- **Workflow**:
  1. Validates `GenerateRequest`
  2. Calls `Infer::generate_stream()`
  3. Streams tokens as Server-Sent Events (SSE)
  4. Returns final generation with finish reason
- **User-Facing**: Primary API for streaming generation

### 11. **`chat_completions()`** - OpenAI Chat API
- **File**: `router/src/server.rs`
- **Purpose**: `/v1/chat/completions` OpenAI-compatible endpoint
- **Features**:
  - Supports chat message format
  - Applies chat templates
  - Handles tool/function calling
  - Streaming via `stream=true` parameter
- **User-Facing**: Industry-standard chat interface

### 12. **`Infer`** - High-Level Inference Orchestrator
- **File**: `router/src/infer/mod.rs`
- **Purpose**: Abstracts backend and provides high-level generation methods
- **Key Methods**:
  - `generate()`: Single-shot generation
  - `generate_stream()`: Streaming generation
  - `chat_completions()`: OpenAI-compatible chat
- **User-Facing**: Called by all HTTP endpoints

### 13. **`Validation`** - Request Validator
- **File**: `router/src/validation.rs`
- **Purpose**: Validates and normalizes generation requests
- **Checks**:
  - Input length vs. max_input_tokens
  - max_new_tokens vs. model limits
  - Sampling parameters (temperature, top_p, etc.)
  - Stop sequences and grammar constraints
- **User-Facing**: Provides early error messages

### 14. **`Validation::validate()`** - Main Validation Function
- **File**: `router/src/validation.rs`
- **Purpose**: Converts raw request to `ValidGenerateRequest`
- **Responsibilities**:
  - Tokenizes input
  - Validates all parameters
  - Computes token counts
  - Applies default values
- **User-Facing**: Every request passes through this

### 15. **`Tokenizer::encode()`** - Tokenization Interface
- **File**: `router/src/lib.rs`
- **Purpose**: Encodes text to token IDs
- **Implementations**:
  - **Rust**: Uses `tokenizers` crate (fast)
  - **Python**: Uses `transformers.AutoTokenizer` (flexible)
- **User-Facing**: Critical for multi-language and custom tokenizers

### 16. **`ChatTemplate`** - Chat Message Formatter
- **File**: `router/src/infer/chat_template.rs`
- **Purpose**: Applies Jinja2 chat templates to messages
- **Features**:
  - Supports custom templates from model config
  - Tool/function calling integration
  - BOS/EOS token handling
- **User-Facing**: Enables chat applications

---

## PYTHON COMPONENTS (Server & Models)

### 17. **`TextGenerationService`** - gRPC Service Implementation
- **File**: `server/text_generation_server/server.py:56`
- **Purpose**: Implements the gRPC `TextGenerationService` interface
- **Key Methods**:
  - `Info()`: Returns model capabilities
  - `Warmup()`: Memory calibration
  - `Prefill()`: Initial token processing
  - `Decode()`: Iterative token generation
  - `Health()`: Health checks
- **User-Facing**: Backend for all Rust router calls

### 18. **`TextGenerationService::Prefill()`** - Prefill Phase Handler
- **File**: `server/text_generation_server/server.py`
- **Purpose**: Processes initial input tokens and generates first token
- **Workflow**:
  1. Deserializes batch from protobuf
  2. Calls `model.generate_token(batch)`
  3. Returns first token + cached batch state
- **User-Facing**: Critical for time-to-first-token (TTFT)

### 19. **`TextGenerationService::Decode()`** - Decode Phase Handler
- **File**: `server/text_generation_server/server.py`
- **Purpose**: Continues generation for batched requests
- **Workflow**:
  1. Retrieves cached batch
  2. Calls `model.generate_token(batch)`
  3. Filters completed requests
  4. Caches updated batch
  5. Returns tokens for all requests
- **User-Facing**: Critical for throughput and latency

### 20. **`Model`** - Abstract Base Model Class
- **File**: `server/text_generation_server/models/model.py`
- **Purpose**: Defines interface for all model implementations
- **Key Methods**:
  - `warmup()`: Initialize model and determine limits
  - `generate_token()`: Generate next token for batch
  - `decode()`: Decode token IDs to text
- **User-Facing**: Foundation for all model types

### 21. **`FlashCausalLM`** - Flash Attention Optimized Model
- **File**: `server/text_generation_server/models/flash_causal_lm.py`
- **Purpose**: Base class for Flash Attention-enabled models
- **Features**:
  - Flash Attention v2 integration
  - Paged attention support
  - Prefix caching
  - Speculative decoding
- **User-Facing**: Used for Llama, Mistral, Qwen2, etc.

### 22. **`FlashCausalLM::generate_token()`** - Core Generation Logic
- **File**: `server/text_generation_server/models/flash_causal_lm.py`
- **Purpose**: Generates next token for entire batch
- **Workflow**:
  1. Prepares input tensors (input_ids, position_ids, attention masks)
  2. Runs forward pass through model
  3. Samples next tokens via `NextTokenChooser`
  4. Updates batch state (KV cache, positions, etc.)
  5. Checks stopping criteria
- **User-Facing**: Core inference loop

### 23. **`get_model_with_lora_adapters()`** - Model Factory
- **File**: `server/text_generation_server/models/__init__.py`
- **Purpose**: Instantiates the correct model class based on architecture
- **Logic**:
  - Detects model type from config
  - Selects appropriate model class (FlashCausalLM, VlmCausalLM, etc.)
  - Loads weights with optional quantization
  - Initializes LoRA adapters if specified
- **User-Facing**: Main entry point for model loading

### 24. **`CausalLMBatch`** - Batch Data Structure
- **File**: `server/text_generation_server/models/causal_lm.py`
- **Purpose**: Container for batched requests and their state
- **Key Fields**:
  - `input_ids`: Token IDs for all requests
  - `attention_mask`: Attention masks
  - `position_ids`: Position IDs for RoPE
  - `past_key_values`: KV cache
  - `next_token_choosers`: Sampling strategies
  - `stopping_criterias`: Stop conditions
- **User-Facing**: Central to batching efficiency

### 25. **`CausalLMBatch.from_pb()`** - Batch Deserialization
- **File**: `server/text_generation_server/models/causal_lm.py`
- **Purpose**: Converts protobuf batch to Python batch object
- **Responsibilities**:
  - Tokenizes inputs
  - Constructs tensors
  - Initializes NextTokenChoosers and StoppingCriteria
- **User-Facing**: Entry point for every prefill

### 26. **`CausalLMBatch.concatenate()`** - Batch Merging
- **File**: `server/text_generation_server/models/causal_lm.py`
- **Purpose**: Merges multiple batches for continuous batching
- **Use Case**:
  - Combines new prefill batch with cached decode batch
  - Enables dynamic batching
- **User-Facing**: Critical for continuous batching

### 27. **`CausalLMBatch.filter()`** - Batch Filtering
- **File**: `server/text_generation_server/models/causal_lm.py`
- **Purpose**: Removes completed requests from batch
- **Workflow**:
  - Filters tensors by request IDs
  - Frees KV cache blocks
  - Returns new smaller batch
- **User-Facing**: Prevents wasted computation on finished requests

### 28. **`NextTokenChooser`** - Sampling Strategy
- **File**: `server/text_generation_server/utils/token.py` (likely)
- **Purpose**: Implements sampling algorithms
- **Methods**:
  - Temperature scaling
  - Top-k filtering
  - Top-p (nucleus) sampling
  - Repetition penalty
  - Grammar/regex constraints
- **User-Facing**: Controls generation quality and diversity

### 29. **`StoppingCriteria`** - Generation Termination Logic
- **File**: `server/text_generation_server/utils/token.py` (likely)
- **Purpose**: Determines when to stop generation
- **Conditions**:
  - EOS token encountered
  - max_new_tokens reached
  - Stop sequences matched
  - Max time exceeded
- **User-Facing**: Prevents runaway generation

### 30. **`Weights`** - Model Weight Loader
- **File**: `server/text_generation_server/models/model.py` or utilities
- **Purpose**: Loads and manages model weights
- **Features**:
  - Loads from HuggingFace Hub or local path
  - Applies quantization (GPTQ, AWQ, bitsandbytes, etc.)
  - Handles sharding for tensor parallelism
  - Supports LoRA adapter merging
- **User-Facing**: Critical for model initialization

---

## Request Flow Through Critical Components

```
HTTP Request (/generate_stream)
    ↓
[1] generate_stream() - HTTP endpoint
    ↓
[13][14] Validation::validate() - Request validation
    ↓
[15] Tokenizer::encode() - Text to tokens
    ↓
[12] Infer::generate_stream() - High-level orchestration
    ↓
[1][2] BackendV3::schedule() - Add to queue
    ↓
[4][5] Queue::next_batch() - Form optimal batch
    ↓
[6] BlockAllocator - Allocate KV cache blocks
    ↓
[7] RadixTree - Check prefix cache
    ↓
[8] ShardedClient - Broadcast to shards
    ↓
[17][18] TextGenerationService::Prefill() - gRPC prefill
    ↓
[23] get_model_with_lora_adapters() - Model factory
    ↓
[25] CausalLMBatch.from_pb() - Deserialize batch
    ↓
[22] FlashCausalLM::generate_token() - Forward pass
    ↓
[28] NextTokenChooser - Sample first token
    ↓
[29] StoppingCriteria - Check if done
    ↓
[Return first token to Rust]
    ↓
[3] batching_task() - Decode loop
    ↓
[19] TextGenerationService::Decode() - Iterative generation
    ↓
[22] FlashCausalLM::generate_token() - Generate next token
    ↓
[27] CausalLMBatch.filter() - Remove completed
    ↓
[Stream token to client via SSE]
    ↓
[Repeat decode until all requests complete]
```

---

## Summary

These **30 critical components** form the complete inference lifecycle:

1. **Rust Components (1-16)**: Handle HTTP serving, request validation, batching, and streaming
2. **Python Components (17-30)**: Handle model loading, GPU computation, and token generation
3. **Communication**: gRPC protocol buffers bridge Rust and Python

**Key Insights**:
- **Continuous Batching**: `Queue::next_batch()` and `batching_task()` enable high throughput
- **Paged Attention**: `BlockAllocator` enables efficient KV cache management
- **Prefix Caching**: `RadixTree` reduces redundant computation
- **Streaming**: MPSC channels + SSE enable low-latency token streaming
- **Multi-GPU**: `ShardedClient` coordinates tensor parallelism

This architecture achieves industry-leading throughput and latency by carefully orchestrating these components across the Rust-Python boundary.
