# Inference Request Lifecycle Guide

## Overview

This guide provides a detailed walkthrough of the complete lifecycle of a single streaming inference request through Text Generation Inference (TGI). We'll trace the request from HTTP ingress through the Rust router, gRPC communication to Python server, GPU computation, and streaming response back to the client.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Phase 1: HTTP Request Reception](#phase-1-http-request-reception)
3. [Phase 2: Request Validation](#phase-2-request-validation)
4. [Phase 3: Queue and Batching](#phase-3-queue-and-batching)
5. [Phase 4: Prefill (gRPC)](#phase-4-prefill-grpc)
6. [Phase 5: GPU Computation](#phase-5-gpu-computation)
7. [Phase 6: Decode Loop](#phase-6-decode-loop)
8. [Phase 7: Token Streaming](#phase-7-token-streaming)
9. [Phase 8: Request Completion](#phase-8-request-completion)
10. [Timeline & Performance Metrics](#timeline--performance-metrics)
11. [Error Handling](#error-handling)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         HTTP Client                              │
│                   (curl, browser, SDK)                           │
└────────────────────────┬────────────────────────────────────────┘
                         │ POST /generate_stream
                         │ {"inputs": "Hello", "parameters": {...}}
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Rust HTTP Router                            │
│  ┌──────────────┐   ┌─────────────┐   ┌───────────────────┐   │
│  │  Axum Server │──▶│ Validation  │──▶│ BackendV3         │   │
│  │ (HTTP/SSE)   │   │ (Tokenize)  │   │ (Schedule)        │   │
│  └──────────────┘   └─────────────┘   └─────────┬─────────┘   │
│                                                   │              │
│                                    ┌──────────────▼────────┐    │
│                                    │ Queue                 │    │
│                                    │ (Continuous Batching) │    │
│                                    └──────────┬────────────┘    │
│                                               │                  │
│                                ┌──────────────▼────────────┐    │
│                                │ Batching Task             │    │
│                                │ (Form Batches)            │    │
│                                └──────────┬────────────────┘    │
└───────────────────────────────────────────┼────────────────────┘
                                             │ gRPC
                                             │ (Unix Socket)
                         ┌───────────────────▼───────────────────┐
                         │     Python gRPC Server                │
                         │  ┌──────────────────────────────────┐ │
                         │  │ TextGenerationService           │ │
                         │  │ ┌────────────┐ ┌──────────────┐ │ │
                         │  │ │  Prefill() │ │   Decode()   │ │ │
                         │  │ └─────┬──────┘ └──────┬───────┘ │ │
                         │  └───────┼────────────────┼─────────┘ │
                         │          │                │           │
                         │  ┌───────▼────────────────▼─────────┐ │
                         │  │     Model.generate_token()      │ │
                         │  │ ┌────────────────────────────┐  │ │
                         │  │ │  PyTorch Forward Pass      │  │ │
                         │  │ │  (Flash Attention, CUDA)   │  │ │
                         │  │ └────────────────────────────┘  │ │
                         │  └─────────────────────────────────┘ │
                         └─────────────────────────────────────┘
                                             │
                                             │ gRPC Response
                                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Rust HTTP Router                               │
│                   (Stream Tokens via SSE)                        │
└────────────────────────┬────────────────────────────────────────┘
                         │ Server-Sent Events (SSE)
                         │ data: {"token": {"text": "Hello"}}\n\n
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                         HTTP Client                              │
│                   (Receives Streamed Tokens)                     │
└─────────────────────────────────────────────────────────────────┘
```

---

## Phase 1: HTTP Request Reception

### Entry Point: HTTP POST /generate_stream

**File**: `router/src/server.rs`

**Request Format**:

```json
POST http://localhost:8080/generate_stream
Content-Type: application/json

{
  "inputs": "What is the capital of France?",
  "parameters": {
    "max_new_tokens": 100,
    "temperature": 0.7,
    "top_p": 0.9,
    "stop": ["\n\n"]
  }
}
```

**Code Flow**:

1. **Axum HTTP Server** receives POST request
2. Deserializes JSON body into `GenerateRequest` struct
3. Passes to `generate_stream()` handler function

**Key Components**:

- **Axum Router**: High-performance async Rust web framework
- **Request Deserialization**: Serde JSON → Rust struct
- **OpenAPI Schema**: Automatic API documentation via utoipa

**Code** (`router/src/server.rs`):

```rust
async fn generate_stream(
    Extension(infer): Extension<Infer>,
    Json(req): Json<GenerateRequest>,
) -> Result<Response, InferError> {
    // Validation happens next...
}
```

---

## Phase 2: Request Validation

### Tokenization and Parameter Validation

**File**: `router/src/validation.rs`

**What Happens**:

1. **Tokenize Input**: Convert text to token IDs
2. **Validate Parameters**:
   - `max_new_tokens` ≤ model max
   - Input length ≤ `max_input_tokens`
   - Temperature, top_p in valid ranges
   - Stop sequences are valid
3. **Create ValidGenerateRequest**: Immutable validated request

**Tokenization**:

```rust
// Rust tokenizer (fast)
let encoding = tokenizer.encode(inputs, true)?;
let input_ids = encoding.get_ids();

// Or Python tokenizer (flexible)
let input_ids = py_tokenizer.encode(inputs)?;
```

**Validation Checks**:

| Check | Purpose | Error if Failed |
|-------|---------|-----------------|
| Input length | Prevent OOM | `Input too long (N > max_input_tokens)` |
| max_new_tokens | Prevent infinite generation | `max_new_tokens too large` |
| Temperature | Valid sampling | `temperature must be > 0` |
| top_p | Valid sampling | `top_p must be in (0, 1]` |
| Stop sequences | Tokenizable | `Cannot tokenize stop sequence` |

**Output**: `ValidGenerateRequest`

```rust
struct ValidGenerateRequest {
    inputs: String,
    input_ids: Vec<u32>,
    input_length: usize,
    truncate: Option<usize>,
    parameters: ValidParameters,
    stopping_parameters: StoppingCriteriaParameters,
    // ...
}
```

---

## Phase 3: Queue and Batching

### Request Scheduling

**File**: `backends/v3/src/backend.rs`

**What Happens**:

1. **Create MPSC Channel**: For streaming tokens back
2. **Create Entry**: Wrap request with metadata
3. **Append to Queue**: Thread-safe queue insertion
4. **Notify Batching Task**: Wake up background task
5. **Return Stream**: HTTP handler returns receiver stream

**Code**:

```rust
fn schedule(&self, request: ValidGenerateRequest)
    -> Result<UnboundedReceiverStream<Result<InferStreamResponse, InferError>>, InferError>
{
    // Create channel for streaming
    let (response_tx, response_rx) = mpsc::unbounded_channel();

    // Create entry
    self.queue.append(Entry {
        request,
        response_tx,
        span: Span::current(),  // OpenTelemetry tracing
        queue_time: Instant::now(),  // For TTFT measurement
        batch_time: None,
        block_allocation: None,
    });

    // Wake up batching task
    self.batching_task_notifier.notify_one();

    // Return stream
    Ok(UnboundedReceiverStream::new(response_rx))
}
```

**Timeline**:

- **T0**: Request enters queue
- **T0+1ms**: Batching task wakes up
- **T0+5ms**: Batch formed (if enough requests)

---

### Batch Formation

**File**: `backends/v3/src/queue.rs`

**What Happens**:

1. **Wait for Requests**: Batching task blocks until notified
2. **Form Batch**: `queue.next_batch()` selects requests
3. **Allocate Blocks**: Reserve KV cache memory blocks
4. **Check Prefix Cache**: Reuse blocks for common prefixes

**Batching Algorithm**:

```
Input: max_batch_prefill_tokens, max_batch_total_tokens
Output: Batch of requests

1. Calculate available token budget
2. While budget remaining:
   a. Pop request from queue
   b. Check if request fits in budget
   c. Allocate KV cache blocks
   d. Check prefix cache for block reuse
   e. Add to batch
3. Return batch
```

**Prefix Caching**:

```
Request 1: [system_prompt, user_msg_1]  → Blocks [0,1,2,3,4,5]
Request 2: [system_prompt, user_msg_2]  → Reuse [0,1,2] (system_prompt)
                                          Allocate [6,7] (user_msg_2)
```

**Output**: `Batch` struct

```rust
struct Batch {
    id: u64,
    requests: Vec<ValidGenerateRequest>,
    size: u32,
    max_tokens: u32,
}
```

---

## Phase 4: Prefill (gRPC)

### Send Prefill RPC to Python Server

**Rust File**: `backends/v3/src/backend.rs`
**Python File**: `server/text_generation_server/server.py`

**What Happens**:

1. **Rust**: Serialize batch to protobuf
2. **Rust**: Send gRPC Prefill RPC over Unix socket
3. **Python**: Receive RPC
4. **Python**: Deserialize protobuf to Python batch
5. **Python**: Call `model.generate_token(batch)`
6. **Python**: Return first token + cached batch
7. **Rust**: Receive response
8. **Rust**: Send token to HTTP client via SSE

**gRPC Protocol** (`proto/v3/generate.proto`):

```protobuf
service TextGenerationService {
    rpc Prefill(PrefillRequest) returns (PrefillResponse);
    rpc Decode(DecodeRequest) returns (DecodeResponse);
}

message PrefillRequest {
    Batch batch = 1;
    optional CachedBatch cached_batch = 2;  // For chunking
}

message PrefillResponse {
    repeated Generation generations = 1;
    optional CachedBatch batch = 2;
    uint64 forward_ns = 3;
    uint64 decode_ns = 4;
}
```

**Python Prefill Handler**:

```python
async def Prefill(self, request, context):
    # Deserialize batch
    batch = self.model.batch_type.from_pb(
        request.batch,
        self.model.tokenizer,
        self.model.dtype,
        self.model.device
    )

    # Generate first token
    generations, next_batch, timings = self.model.generate_token(batch)

    # Cache batch for decode
    self.cache.set(next_batch)

    # Return response
    return PrefillResponse(
        generations=[g.to_pb() for g in generations],
        batch=next_batch.to_pb() if next_batch else None,
        forward_ns=timings[0],
        decode_ns=timings[1],
    )
```

**Timeline**:

- **T0**: gRPC call sent
- **T0+1ms**: Python receives, deserializes
- **T0+50ms**: GPU forward pass completes
- **T0+51ms**: First token sampled
- **T0+52ms**: gRPC response sent
- **T0+53ms**: Rust receives token
- **T0+54ms**: Token sent to client via SSE

---

## Phase 5: GPU Computation

### PyTorch Forward Pass

**File**: `server/text_generation_server/models/flash_causal_lm.py`

**What Happens**:

1. **Prepare Inputs**: Create tensors (input_ids, attention_mask, position_ids)
2. **Load Weights**: Model weights on GPU (already loaded)
3. **Forward Pass**: Compute logits via model(input_ids, ...)
4. **Sample Token**: Apply temperature, top-p, sample from distribution
5. **Update Batch**: Increment positions, update KV cache
6. **Check Stopping**: EOS token, max tokens, stop sequences

**Code**:

```python
def generate_token(self, batch: CausalLMBatch):
    # Prepare inputs
    input_ids = batch.input_ids.to(self.device)
    attention_mask = batch.attention_mask.to(self.device)
    position_ids = batch.position_ids.to(self.device)

    # Forward pass (Flash Attention)
    with torch.no_grad():
        logits = self.model.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=batch.past_key_values,
        ).logits

    # Sample next tokens
    next_tokens = []
    for i, chooser in enumerate(batch.next_token_choosers):
        next_token = chooser(logits[i, -1, :])  # Last token logits
        next_tokens.append(next_token)

    # Update batch state
    batch.input_ids = torch.tensor(next_tokens, device=self.device)
    batch.position_ids += 1
    # past_key_values updated in-place during forward

    # Check stopping criteria
    stopped = [criteria(tokens) for criteria, tokens in zip(
        batch.stopping_criterias, batch.all_input_ids)]

    # Create generations
    generations = [
        Generation(
            request_id=batch.requests[i].id,
            tokens=Tokens(ids=[next_tokens[i]], ...),
            generated_text=... if stopped[i] else None,
        )
        for i in range(len(batch))
    ]

    # Filter stopped requests
    next_batch = batch.filter([i for i, s in enumerate(stopped) if not s])

    return generations, next_batch, timings
```

**Flash Attention**:

```python
# Flash Attention v2 (optimized attention)
from flash_attn import flash_attn_func

output = flash_attn_func(
    q, k, v,
    dropout_p=0.0,
    causal=True,
    window_size=(-1, -1),  # Full attention or sliding window
)
```

**Timeline**:

- **T0**: Forward pass starts
- **T0+30ms**: Attention computation (Flash Attention)
- **T0+45ms**: MLP layers
- **T0+50ms**: Logits computed
- **T0+51ms**: Sampling (temperature, top-p)
- **T0+52ms**: Token selected

---

## Phase 6: Decode Loop

### Iterative Token Generation

**File**: `backends/v3/src/backend.rs`

**What Happens**:

1. **Receive First Token**: From Prefill RPC
2. **Send Decode RPC**: With cached batch
3. **Receive Next Token**: From Python
4. **Stream to Client**: Via SSE
5. **Repeat**: Until all requests complete (EOS or max tokens)

**Continuous Batching Magic**:

During decode loop, new requests can be added to batch!

```rust
// Decode loop
while let Some(batch) = cached_batch {
    // Try to add new requests (continuous batching!)
    if let Some((new_entries, new_batch, span)) = queue
        .next_batch(min_size, max_size, prefill_budget, token_budget)
        .await
    {
        // Concatenate new batch with current batch
        if support_chunking {
            // Prefill new requests while decoding old ones
            cached_batch = prefill(&mut client, new_batch, Some(batch), &mut entries).await;
        } else {
            // Prefill separately, then merge
            new_cached_batch = prefill(&mut client, new_batch, None, &mut new_entries).await;
            batches.push(new_cached_batch);
        }
    }

    // Decode for all requests
    cached_batch = decode(&mut client, batches, &mut entries).await;
}
```

**Timeline** (20 token generation):

- **T0**: Prefill completes, first token returned
- **T0**: Decode loop starts
- **T0+50ms**: Decode 1 (token 2)
- **T0+100ms**: Decode 2 (token 3)
- **T0+150ms**: Decode 3 (token 4) + NEW REQUEST ADDED TO BATCH
- **T0+200ms**: Decode 4 (token 5 + new request's prefill)
- ...
- **T0+1000ms**: Decode 20 (token 21), EOS reached
- **T0+1000ms**: Request complete

---

## Phase 7: Token Streaming

### Server-Sent Events (SSE)

**File**: `router/src/server.rs`

**What Happens**:

1. **Receive Token**: From decode() via MPSC channel
2. **Format as SSE**: Convert to JSON
3. **Send to Client**: Via HTTP chunked encoding

**SSE Format**:

```
data: {"token":{"id":1234,"text":"Hello","logprob":-0.5,"special":false}}\n\n
data: {"token":{"id":1526,"text":" world","logprob":-0.3,"special":false}}\n\n
data: {"token":{"id":13,"text":"!","logprob":-0.2,"special":false}}\n\n
data: {"generated_text":"Hello world!","finish_reason":"eos_token"}\n\n
```

**Code**:

```rust
// Convert to SSE
let sse_event = sse::Event::default()
    .json_data(InferStreamResponse::Intermediate { token, top_tokens })?;

// Send via HTTP
Ok(sse_event)
```

**Client-Side Parsing** (JavaScript):

```javascript
const eventSource = new EventSource('/generate_stream');

eventSource.onmessage = (event) => {
  const data = JSON.parse(event.data);
  if (data.token) {
    console.log('Token:', data.token.text);
  } else if (data.generated_text) {
    console.log('Complete:', data.generated_text);
    eventSource.close();
  }
};
```

---

## Phase 8: Request Completion

### Cleanup and Finalization

**What Happens**:

1. **Stopping Criteria Met**: EOS token, max tokens, or stop sequence
2. **Python**: Mark generation complete
3. **Rust**: Receive final token with `generated_text`
4. **Rust**: Send final SSE event
5. **Rust**: Remove entry from queue
6. **Python**: Filter batch (remove completed request)
7. **Python**: Free KV cache blocks

**Final SSE Event**:

```json
{
  "token": {"id": 13, "text": "!", "logprob": -0.2, "special": false},
  "generated_text": "Hello world!",
  "finish_reason": "eos_token",
  "details": {
    "generated_tokens": 3,
    "seed": 42,
    "queued": "2024-01-15T10:30:45.123Z",
    "start": "2024-01-15T10:30:45.150Z"
  }
}
```

**Cleanup**:

- **Rust**: Entry removed from `IntMap<u64, Entry>`
- **Python**: Batch filtered via FilterBatch RPC
- **GPU**: KV cache blocks freed

---

## Timeline & Performance Metrics

### End-to-End Timeline (Example: 7B Model, 50 tokens)

| Time (ms) | Event | Component | Notes |
|-----------|-------|-----------|-------|
| 0 | HTTP request received | Rust Router | Client sends POST |
| 1 | Validation complete | Rust Router | Input tokenized |
| 2 | Request queued | Rust Backend | Entry created |
| 3 | Batch formed | Rust Backend | With 7 other requests |
| 5 | gRPC Prefill sent | Rust Backend | Protobuf serialized |
| 6 | Python receives | Python Server | Deserialized |
| 10 | Batch created | Python Server | Tensors allocated |
| 60 | Prefill complete | GPU | 512 input tokens processed |
| 62 | First token sampled | Python Server | Temperature applied |
| 63 | gRPC response sent | Python Server | Token + cached batch |
| 64 | **First token to client (TTFT)** | **Rust Router** | **SSE event sent** |
| 94 | Token 2 (decode 1) | GPU | 30ms per token |
| 124 | Token 3 (decode 2) | GPU | |
| ... | ... | ... | ... |
| 1564 | Token 50 (decode 48) | GPU | EOS token |
| 1565 | Final event sent | Rust Router | Complete |
| 1566 | Request cleaned up | Rust + Python | Memory freed |

**Key Metrics**:

- **TTFT (Time to First Token)**: 64ms
- **Token Throughput**: ~30ms/token = 33 tokens/sec
- **Total Time**: 1.566 seconds
- **Throughput**: 50 tokens / 1.566s = 32 tokens/sec

### Scaling with Batch Size

| Batch Size | TTFT (ms) | Token Throughput (tok/s per request) | Total Throughput (tok/s) |
|------------|-----------|---------------------------------------|--------------------------|
| 1 | 60 | 33 | 33 |
| 4 | 70 | 30 | 120 |
| 16 | 100 | 25 | 400 |
| 64 | 200 | 20 | 1280 |
| 128 | 350 | 15 | 1920 |

**Observation**: Larger batches increase TTFT but massively improve total throughput.

---

## Error Handling

### Error Propagation

```
HTTP Client
    ↓ Connection closed
Rust Router (SSE)
    ↓ MPSC channel error
Rust Backend (Batching Task)
    ↓ gRPC error
Python Server
    ↓ Exception
GPU / PyTorch
```

### Common Errors

| Error | Cause | Where Caught | Client Sees |
|-------|-------|--------------|-------------|
| `Input too long` | Input > max_input_tokens | Validation | HTTP 400 |
| `CUDA OOM` | Batch too large | Python forward | SSE error event |
| `gRPC timeout` | Python server crashed | Rust backend | SSE error event |
| `Client disconnected` | User cancelled | Rust backend | Channel closed |
| `Model not found` | Invalid model ID | Python startup | Startup failure |

### Error SSE Event

```json
{
  "error": "CUDA out of memory",
  "error_type": "generation"
}
```

---

## Summary

### Request Lifecycle Phases

1. **HTTP Reception** (1ms): Receive request, deserialize JSON
2. **Validation** (1ms): Tokenize, validate parameters
3. **Queueing** (3ms): Schedule, form batch, allocate blocks
4. **Prefill gRPC** (60ms): Send RPC, GPU forward pass, first token
5. **Streaming TTFT** (64ms): First token to client
6. **Decode Loop** (1500ms): Iterative token generation
7. **Completion** (1ms): Final event, cleanup

### Performance Characteristics

- **Latency**: TTFT = 60-200ms (batch size dependent)
- **Throughput**: 1000-5000 tokens/sec (GPU dependent)
- **Concurrency**: 128-512 requests (memory dependent)
- **Efficiency**: 10-100x better than naive transformers.generate()

### Key Optimizations

1. **Continuous Batching**: Dynamic request addition/removal
2. **Paged Attention**: Efficient KV cache memory
3. **Prefix Caching**: Reuse common prefixes (10x speedup)
4. **Flash Attention**: 2-4x faster attention
5. **gRPC Protocol**: Fast Rust-Python communication
6. **SSE Streaming**: Immediate token delivery

This lifecycle represents the cutting edge of LLM serving optimization, achieving industry-leading throughput and latency through careful engineering across the entire stack.
