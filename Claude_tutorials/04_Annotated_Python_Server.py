# ============================================================================
# ANNOTATED: text_generation_server/server.py
# ============================================================================
#
# PURPOSE: This file implements the gRPC server that handles all inference
# requests from the Rust router. It's the Python-side interface that loads
# models, manages batches, and executes GPU computations.
#
# ARCHITECTURE:
#   Rust Router (HTTP) --[gRPC over UDS]--> Python Server (Inference)
#
# KEY RESPONSIBILITIES:
#   1. Load and initialize ML models (via get_model_with_lora_adapters)
#   2. Implement gRPC service (TextGenerationService)
#   3. Handle Prefill (initial token generation) and Decode (continuation)
#   4. Manage batch cache for continuous batching
#   5. Coordinate multi-GPU sharding
#
# ============================================================================

import asyncio
import os
import torch
import time
import signal

from grpc import aio  # Async gRPC for Python
from loguru import logger

from grpc_reflection.v1alpha import reflection  # gRPC service discovery
from pathlib import Path
from typing import List, Optional

# WHAT: Import batch cache for storing in-flight batches between Prefill/Decode calls
# WHY: Continuous batching requires maintaining batch state across multiple RPC calls
from text_generation_server.cache import Cache

# WHAT: Exception interceptor for gRPC error handling
# WHY: Gracefully handle errors and convert them to gRPC status codes
from text_generation_server.interceptor import ExceptionInterceptor

# WHAT: Model loading factory function
# WHY: Abstracts model initialization logic and selects correct model class
from text_generation_server.models import Model, get_model_with_lora_adapters

# WHAT: LoRA adapter configuration
# WHY: Support dynamic adapter loading for fine-tuned models
from text_generation_server.utils.adapter import AdapterInfo

# WHAT: Prefill chunking utilities
# WHY: Enable interleaving long prefills with decode to reduce latency spikes
from text_generation_server.utils.prefill_chunking import set_max_prefill_tokens

# ============================================================================
# VISION-LANGUAGE MODEL SUPPORT (VLM)
# ============================================================================
# WHAT: Import VLM-specific batch types (special handling for image inputs)
# WHY: VLMs require different batch structure (text + image embeddings)
# HOW: Try-except because VLM support requires specific GPU features
try:
    from text_generation_server.models.vlm_causal_lm import (
        VlmCausalLMBatch,
    )
    from text_generation_server.models.idefics_causal_lm import IdeficsCausalLMBatch
    from text_generation_server.models.mllama_causal_lm import MllamaCausalLMBatch

    # WHAT: Set of VLM batch types for isinstance checks
    # WHY: VLM batches need special deserialization (from_pb_processor vs from_pb)
    VLM_BATCH_TYPES = {
        VlmCausalLMBatch,
        IdeficsCausalLMBatch,
        MllamaCausalLMBatch,
    }
except (ImportError, NotImplementedError):
    # WHAT: Fallback when VLM support unavailable (CPU or non-Flash builds)
    # WHY: VLMs require Flash Attention and GPU, gracefully degrade
    VLM_BATCH_TYPES = set()

# ============================================================================
# PROTOCOL BUFFERS (gRPC Interface Definition)
# ============================================================================
# WHAT: Generated gRPC service and message definitions
# WHY: Binary protocol for efficient Rust-Python communication
# HOW: Generated from proto/v3/generate.proto via protoc
from text_generation_server.pb import generate_pb2_grpc, generate_pb2

# WHAT: OpenTelemetry tracing interceptor
# WHY: Distributed tracing across Rust-Python boundary
from text_generation_server.tracing import UDSOpenTelemetryAioServerInterceptor

# WHAT: Global adapter index mapping
# WHY: Map adapter IDs to integer indices for efficient lookup
from text_generation_server.models.globals import set_adapter_to_index


# ============================================================================
# SIGNAL HANDLER
# ============================================================================
# WHAT: Handles SIGINT (Ctrl+C) and SIGTERM (container shutdown) gracefully
# WHY: Prevent abrupt termination that could corrupt in-flight requests
# HOW: Sets flag to stop processing loop, allows current requests to finish
class SignalHandler:
    # WHAT: Flag indicating whether server should continue processing
    # WHY: Shared state between signal handler and main loop
    KEEP_PROCESSING = True

    def __init__(self):
        # WHAT: Register signal handlers for graceful shutdown
        # WHY: SIGINT = user interrupt, SIGTERM = container orchestrator shutdown
        signal.signal(signal.SIGINT, self.exit_gracefully)
        signal.signal(signal.SIGTERM, self.exit_gracefully)

    def set_keep_processing(self, value: bool):
        # WHAT: Setter for KEEP_PROCESSING flag
        # WHY: Allow external code to trigger shutdown
        self.KEEP_PROCESSING = value

    def exit_gracefully(self, signum, frame):
        # WHAT: Signal handler callback
        # WHY: Set flag to False to stop main loop
        # HOW: Main loop checks KEEP_PROCESSING periodically
        print(f"Exiting gracefully: Signal {signum}")
        self.set_keep_processing(False)


# ============================================================================
# TEXT GENERATION SERVICE (gRPC Service Implementation)
# ============================================================================
# WHAT: Implements TextGenerationService gRPC interface
# WHY: This is the main entry point for all inference requests from Rust router
# HOW: Inherits from auto-generated ServiceServicer base class
class TextGenerationService(generate_pb2_grpc.TextGenerationServiceServicer):
    """
    gRPC Service for Text Generation Inference

    This service handles:
    - Info: Model capabilities (max tokens, dtype, device, etc.)
    - Health: GPU health checks
    - Warmup: Memory calibration and batch size calculation
    - Prefill: Initial token generation (first token)
    - Decode: Continuation token generation (subsequent tokens)
    - FilterBatch: Remove completed requests from batch
    - ClearCache: Clear cached batches
    """

    def __init__(
        self,
        model: Model,
        cache: Cache,
        server_urls: List[str],
    ):
        # WHAT: Initialize service with loaded model and cache
        # WHY: Model contains all inference logic, cache stores batches
        self.cache = cache  # Batch cache for continuous batching
        self.model = model  # Loaded PyTorch model with generate_token() method
        self.quantize = model.quantize  # Quantization method (gptq, awq, etc.)
        self.server_urls = server_urls  # URLs of all shards (multi-GPU)

        # NOTE: Inference mode optimization is currently disabled
        # REASON: Conflicts with GLOO backend used for CPU fallback
        # if model.device.type == "cuda":
        #     # Force inference mode for the lifetime of TextGenerationService
        #     self._inference_mode_raii_guard = torch._C._InferenceMode(True)

    # ========================================================================
    # INFO RPC: Return Model Capabilities
    # ========================================================================
    async def Info(self, request, context):
        """
        WHAT: Returns model information and capabilities
        WHY: Router needs to know model limits (max tokens, dtype, etc.)
        WHEN: Called once during router startup
        RETURNS: InfoResponse with:
          - requires_padding: Whether model needs padding
          - dtype: Model data type (float16, bfloat16)
          - device_type: Device (cuda, cpu)
          - window_size: Optional sliding window size
          - speculate: Speculative decoding tokens
          - support_chunking: Whether prefill chunking is supported
          - block_size: KV cache block size for paged attention
          - use_prefix_caching: Whether prefix caching is enabled
        """
        return self.model.info

    # ========================================================================
    # HEALTH RPC: GPU Health Check
    # ========================================================================
    async def Health(self, request, context):
        """
        WHAT: Verifies GPU is functioning
        WHY: Router needs to know if backend is healthy before routing requests
        WHEN: Called periodically by router health checks
        HOW: Allocates small tensor on GPU to verify CUDA works
        RETURNS: HealthResponse (empty protobuf message)
        """
        if self.model.device.type == "cuda":
            # WHAT: Allocate small tensor on GPU
            # WHY: Verifies CUDA is working and GPU is accessible
            # HOW: torch.zeros() creates tensor, .cuda() moves to GPU
            torch.zeros((2, 2)).cuda()
        return generate_pb2.HealthResponse()

    # ========================================================================
    # SERVICE DISCOVERY RPC: Multi-GPU Shard Discovery
    # ========================================================================
    async def ServiceDiscovery(self, request, context):
        """
        WHAT: Returns URLs of all backend shards
        WHY: For multi-GPU tensor parallelism, router needs all shard URLs
        WHEN: Called during router startup if sharded=true
        RETURNS: ServiceDiscoveryResponse with list of unix socket URLs
        EXAMPLE: ["unix:///tmp/text-generation-server-0",
                  "unix:///tmp/text-generation-server-1"]
        """
        return generate_pb2.ServiceDiscoveryResponse(urls=self.server_urls)

    # ========================================================================
    # CLEAR CACHE RPC: Clear Batch Cache
    # ========================================================================
    async def ClearCache(self, request, context):
        """
        WHAT: Clears cached batches (all or specific ID)
        WHY: Allow router to explicitly clear cache on errors
        WHEN: Called on request cancellation or error recovery
        HOW: Deletes batch from cache by ID or clears entire cache
        """
        if request.HasField("id"):
            # WHAT: Delete specific cached batch by ID
            # WHY: Request was cancelled, free its resources
            self.cache.delete(request.id)
        else:
            # WHAT: Clear entire cache
            # WHY: Global reset (error recovery)
            self.cache.clear()
        return generate_pb2.ClearCacheResponse()

    # ========================================================================
    # FILTER BATCH RPC: Remove Completed Requests
    # ========================================================================
    async def FilterBatch(self, request, context):
        """
        WHAT: Removes completed/cancelled requests from a batch
        WHY: Continuous batching requires removing finished requests
        WHEN: Called by router when some requests in batch have finished
        HOW:
          1. Pop batch from cache by ID
          2. Call batch.filter(request_ids) to keep only specified IDs
          3. Cache filtered batch
          4. Return filtered batch protobuf
        PERFORMANCE: Critical for continuous batching efficiency
        """
        # WHAT: Retrieve batch from cache
        # WHY: Can't filter batch we don't have
        batch = self.cache.pop(request.batch_id)
        if batch is None:
            raise ValueError(f"Batch ID {request.batch_id} not found in cache.")

        # WHAT: Filter batch to keep only specified request IDs
        # WHY: Remove completed/cancelled requests
        # HOW: batch.filter() creates new batch with subset of requests
        filtered_batch = batch.filter(request.request_ids)

        # WHAT: Cache filtered batch for next Decode call
        # WHY: Continuous batching needs batch state persisted
        self.cache.set(filtered_batch)

        # WHAT: Return filtered batch as protobuf
        # WHY: Router needs updated batch state
        return generate_pb2.FilterBatchResponse(batch=filtered_batch.to_pb())

    # ========================================================================
    # WARMUP RPC: Memory Calibration and Batch Size Calculation
    # ========================================================================
    async def Warmup(self, request, context):
        """
        WHAT: Calibrates memory and determines maximum batch sizes
        WHY: Need to know memory limits before accepting requests
        WHEN: Called once during router startup
        HOW:
          1. Set max prefill tokens (for chunking)
          2. Allocate quantization kernel buffers (if GPTQ/ExL2)
          3. Deserialize warmup batch from protobuf
          4. Run warmup forward pass (allocates KV cache)
          5. Calculate max supported tokens based on available memory
          6. Return max_supported_total_tokens, max_input_tokens, max_total_tokens

        CRITICAL: This RPC determines the memory budget for all future requests
        """
        # WHAT: Set global max prefill tokens for chunking
        # WHY: Chunking needs to know max chunk size
        set_max_prefill_tokens(request.max_prefill_tokens)

        # ====================================================================
        # QUANTIZATION KERNEL BUFFER ALLOCATION
        # ====================================================================
        if self.quantize in {"exl2", "gptq"}:
            try:
                # WHAT: Allocate global GPTQ/ExLlama kernel buffers
                # WHY: GPTQ uses shared buffers for matrix decompression
                # HOW: Buffers sized based on max_prefill_tokens
                # WHEN: Only after model loaded (need weight shapes)
                from text_generation_server.layers.gptq import (
                    create_exllama_buffers,
                    set_device,
                )

                set_device(self.model.device)
                create_exllama_buffers(request.max_prefill_tokens)
            except ImportError:
                # WHAT: Ignore if GPTQ kernels not available
                # WHY: Graceful degradation for CPU or non-GPTQ builds
                pass

        # ====================================================================
        # DESERIALIZE WARMUP BATCH
        # ====================================================================
        # WHAT: Convert protobuf batch to Python batch object
        # WHY: Need batch to run warmup forward pass
        # HOW: Different deserialization for VLM vs text-only models
        if (
            self.model.batch_type in VLM_BATCH_TYPES
        ):  # Hack, i would rather use kwargs in the `from_pb` call
            # WHAT: VLM batch deserialization (includes image processor)
            # WHY: VLMs need processor to encode images
            batch = self.model.batch_type.from_pb_processor(
                request.batch,
                self.model.tokenizer,
                self.model.processor,  # Image/video processor
                self.model.model.config,
                self.model.dtype,
                self.model.device,
            )
        else:
            # WHAT: Text-only batch deserialization
            # WHY: Standard causal LM only needs tokenizer
            batch = self.model.batch_type.from_pb(
                request.batch, self.model.tokenizer, self.model.dtype, self.model.device
            )

        # ====================================================================
        # PARSE OPTIONAL MAX TOKEN LIMITS
        # ====================================================================
        # WHAT: Extract max_input_tokens and max_total_tokens from request
        # WHY: Router may specify limits, None means auto-detect
        # HOW: Check HasField() to distinguish None vs 0
        max_input_tokens = (
            request.max_input_tokens if request.HasField("max_input_tokens") else None
        )
        max_total_tokens = (
            request.max_total_tokens if request.HasField("max_total_tokens") else None
        )

        # ====================================================================
        # RUN WARMUP FORWARD PASS
        # ====================================================================
        # WHAT: Call model.warmup() to allocate KV cache and measure memory
        # WHY: Need to know memory footprint before accepting requests
        # HOW: Runs forward pass with warmup batch, measures peak memory
        # RETURNS: (max_supported_total_tokens, max_input_tokens, max_total_tokens)
        max_supported_total_tokens, max_input_tokens, max_total_tokens = (
            self.model.warmup(batch, max_input_tokens, max_total_tokens)
        )

        # ====================================================================
        # RETURN MEMORY LIMITS
        # ====================================================================
        # WHAT: Return memory limits to router
        # WHY: Router uses these to configure batching parameters
        # HOW: WarmupResponse protobuf message
        return generate_pb2.WarmupResponse(
            max_supported_total_tokens=max_supported_total_tokens,  # Total KV cache capacity
            max_input_tokens=max_input_tokens,  # Max input length
            max_total_tokens=max_total_tokens,  # Max total length (input + generated)
        )

    # ========================================================================
    # PREFILL RPC: Initial Token Generation (First Token)
    # ========================================================================
    async def Prefill(self, request, context):
        """
        WHAT: Processes input tokens and generates first token
        WHY: Prefill phase computes KV cache for all input tokens
        WHEN: Called once per request (or per chunk if chunking enabled)
        HOW:
          1. Deserialize batch from protobuf
          2. Optionally concatenate with cached batch (chunking mode)
          3. Run model.generate_token(batch) to generate first token
          4. Cache updated batch for subsequent Decode calls
          5. Return first token and cached batch reference

        PERFORMANCE CRITICAL:
          - Time-to-First-Token (TTFT) depends on this RPC
          - Prefill is memory-bound (loads all input tokens)
          - Batching prefills improves GPU utilization

        CHUNKING SUPPORT:
          - If support_chunking=true, can concatenate with cached decode batch
          - Enables interleaving long prefills with decode
        """
        # WHAT: Record start time for latency measurement
        # WHY: Track prefill latency for metrics/debugging
        start = time.time_ns()

        # ====================================================================
        # DESERIALIZE BATCH FROM PROTOBUF
        # ====================================================================
        # WHAT: Convert protobuf batch to Python batch object
        # WHY: Need batch to run forward pass
        # HOW: VLM vs text-only deserialization
        if (
            self.model.batch_type in VLM_BATCH_TYPES
        ):  # Hack, i would rather use kwargs in the `from_pb` call
            batch = self.model.batch_type.from_pb_processor(
                request.batch,
                self.model.tokenizer,
                self.model.processor,
                self.model.model.config,
                self.model.dtype,
                self.model.device,
            )
        else:
            batch = self.model.batch_type.from_pb(
                request.batch, self.model.tokenizer, self.model.dtype, self.model.device
            )

        # ====================================================================
        # CHUNKED PREFILL: CONCATENATE WITH CACHED BATCH
        # ====================================================================
        # WHAT: If chunking enabled, merge new prefill with cached decode batch
        # WHY: Interleave long prefills with decode to reduce latency spikes
        # HOW: Retrieve cached batch, concatenate tensors
        concat_ns = None
        if self.model.support_chunking:
            if request.HasField("cached_batch"):
                # WHAT: Retrieve cached batch by ID
                # WHY: Need to merge with new prefill chunk
                cached_batch = self.cache.pop(request.cached_batch.id)
                if cached_batch is None:
                    raise ValueError(
                        f"Batch ID {request.cached_batch.id} not found in cache."
                    )

                # WHAT: Concatenate cached batch with new prefill batch
                # WHY: Run both in single forward pass for efficiency
                # HOW: batch_type.concatenate() merges tensors (input_ids, KV cache, etc.)
                start_concat = time.time_ns()
                batch = self.model.batch_type.concatenate([cached_batch, batch])
                concat_ns = time.time_ns() - start_concat

        # ====================================================================
        # GENERATE FIRST TOKEN
        # ====================================================================
        # WHAT: Run forward pass and sample first token
        # WHY: This is the core inference operation
        # HOW: model.generate_token() does:
        #   1. Forward pass through model (compute logits)
        #   2. Sample next token for each request (temperature, top-p, etc.)
        #   3. Update batch state (KV cache, positions, etc.)
        #   4. Check stopping criteria (EOS, max tokens, etc.)
        # RETURNS: (generations, next_batch, timings)
        #   - generations: List of Generation objects (token, logprobs, etc.)
        #   - next_batch: Updated batch for next Decode call (or None if all done)
        #   - timings: (forward_ns, decode_ns) for profiling
        generations, next_batch, timings = self.model.generate_token(batch)

        # WHAT: Cache updated batch for next Decode call
        # WHY: Continuous batching requires batch state persistence
        # HOW: Cache indexed by batch.id
        self.cache.set(next_batch)

        # ====================================================================
        # RETURN RESPONSE
        # ====================================================================
        # WHAT: Return first tokens and cached batch reference
        # WHY: Router needs tokens to stream and batch ID for next Decode
        # HOW: PrefillResponse protobuf message
        return generate_pb2.PrefillResponse(
            generations=[generation.to_pb() for generation in generations],  # First tokens
            batch=next_batch.to_pb() if next_batch else None,  # Cached batch reference
            forward_ns=timings[0],  # Forward pass time
            decode_ns=timings[1],  # Sampling time
            total_ns=time.time_ns() - start,  # Total RPC time
            concat_ns=concat_ns,  # Concatenation time (if chunking)
        )

    # ========================================================================
    # DECODE RPC: Continuation Token Generation (Subsequent Tokens)
    # ========================================================================
    async def Decode(self, request, context):
        """
        WHAT: Generates next token for batched requests
        WHY: Continuation of generation after Prefill
        WHEN: Called iteratively until all requests complete
        HOW:
          1. Retrieve cached batches by ID
          2. Optionally concatenate multiple batches (continuous batching)
          3. Run model.generate_token(batch) to generate next token
          4. Cache updated batch
          5. Return tokens for all requests

        PERFORMANCE CRITICAL:
          - Decode throughput determines overall serving throughput
          - Decode is compute-bound (many requests, 1 token each)
          - Batching decodes is crucial for GPU efficiency

        CONTINUOUS BATCHING:
          - Can merge multiple batches (new prefills + ongoing decodes)
          - Removes completed requests dynamically
        """
        # WHAT: Record start time for latency measurement
        start = time.time_ns()

        # ====================================================================
        # VALIDATE REQUEST
        # ====================================================================
        # WHAT: Ensure at least one batch is provided
        # WHY: Can't decode empty batch
        if len(request.batches) == 0:
            raise ValueError("Must provide at least one batch")

        # ====================================================================
        # RETRIEVE CACHED BATCHES
        # ====================================================================
        # WHAT: Pop all cached batches from cache by ID
        # WHY: Need batch state to continue generation
        # HOW: Cache.pop() removes and returns batch
        batches = []
        for batch_pb in request.batches:
            batch = self.cache.pop(batch_pb.id)
            if batch is None:
                raise ValueError(f"Batch ID {batch_pb.id} not found in cache.")
            batches.append(batch)

        # WHAT: Validate we got at least one batch
        # WHY: All batches might have been cleared (error case)
        if len(batches) == 0:
            raise ValueError("All batches are empty")

        # ====================================================================
        # CONCATENATE BATCHES (CONTINUOUS BATCHING)
        # ====================================================================
        # WHAT: If multiple batches, merge them into single batch
        # WHY: Run single forward pass for all requests (more efficient)
        # HOW: batch_type.concatenate() merges tensors
        if len(batches) > 1:
            start_concat = time.time_ns()
            batch = self.model.batch_type.concatenate(batches)
            concat_ns = time.time_ns() - start_concat
        else:
            batch = batches[0]
            concat_ns = None

        # ====================================================================
        # GENERATE NEXT TOKEN
        # ====================================================================
        # WHAT: Run forward pass and sample next token for all requests
        # WHY: Core inference operation
        # HOW: Same as Prefill, but only processes 1 token per request
        # RETURNS: (generations, next_batch, timings)
        generations, next_batch, timings = self.model.generate_token(batch)

        # WHAT: Cache updated batch for next Decode call
        # WHY: Continuous batching requires batch state persistence
        self.cache.set(next_batch)

        # ====================================================================
        # RETURN RESPONSE
        # ====================================================================
        # WHAT: Return next tokens and cached batch reference
        # WHY: Router needs tokens to stream and batch ID for next Decode
        return generate_pb2.DecodeResponse(
            generations=[generation.to_pb() for generation in generations],  # Next tokens
            batch=next_batch.to_pb() if next_batch else None,  # Updated batch reference
            concat_ns=concat_ns,  # Concatenation time
            forward_ns=timings[0],  # Forward pass time
            decode_ns=timings[1],  # Sampling time
            total_ns=time.time_ns() - start,  # Total RPC time
        )


# ============================================================================
# SERVER STARTUP FUNCTION
# ============================================================================
def serve(
    model_id: str,
    lora_adapters: Optional[List[AdapterInfo]],
    revision: Optional[str],
    sharded: bool,
    quantize: Optional[str],
    speculate: Optional[int],
    dtype: Optional[str],
    kv_cache_dtype: Optional[str],
    trust_remote_code: bool,
    uds_path: Path,
    max_input_tokens: int,
):
    """
    WHAT: Main entry point for Python server
    WHY: Called by text-generation-server CLI
    WHEN: Startup (one per GPU shard)
    HOW:
      1. Load model via get_model_with_lora_adapters()
      2. Create gRPC server with interceptors
      3. Register TextGenerationService
      4. Listen on Unix domain socket
      5. Run until SIGTERM
    """

    # WHAT: Inner async function (gRPC requires async)
    # WHY: Python's asyncio.run() needs async entry point
    async def serve_inner(
        model_id: str,
        lora_adapters: Optional[List[AdapterInfo]],
        revision: Optional[str],
        sharded: bool = False,
        quantize: Optional[str] = None,
        speculate: Optional[int] = None,
        dtype: Optional[str] = None,
        kv_cache_dtype: Optional[str] = None,
        trust_remote_code: bool = False,
    ):
        # ====================================================================
        # UNIX SOCKET URL CONSTRUCTION
        # ====================================================================
        # WHAT: Build Unix socket URLs for gRPC communication
        # WHY: Rust router connects via Unix sockets (faster than TCP)
        # HOW: Format: unix:///tmp/text-generation-server-{rank}
        unix_socket_template = "unix://{}-{}"
        adapter_to_index = {}

        if sharded:
            # WHAT: Multi-GPU setup (tensor parallelism)
            # WHY: Each GPU runs separate Python process
            # HOW: RANK and WORLD_SIZE from environment (set by launcher)
            server_urls = [
                unix_socket_template.format(uds_path, rank)
                for rank in range(int(os.environ["WORLD_SIZE"]))
            ]
            local_url = server_urls[int(os.environ["RANK"])]
        else:
            # WHAT: Single GPU setup
            # WHY: Only one Python process
            local_url = unix_socket_template.format(uds_path, 0)
            server_urls = [local_url]

        # ====================================================================
        # MODEL LOADING
        # ====================================================================
        # WHAT: Load and initialize model
        # WHY: This is the most expensive operation (downloads weights, loads to GPU)
        # HOW: get_model_with_lora_adapters() is factory function that:
        #   1. Detects model architecture from config.json
        #   2. Selects appropriate model class (FlashCausalLM, VlmCausalLM, etc.)
        #   3. Loads weights from HuggingFace Hub or local path
        #   4. Applies quantization if specified
        #   5. Initializes LoRA adapters if specified
        # EXCEPTION: If model loading fails, log and re-raise (fatal error)
        try:
            model = get_model_with_lora_adapters(
                model_id,
                lora_adapters,
                revision,
                sharded,
                quantize,
                speculate,
                dtype,
                kv_cache_dtype,
                trust_remote_code,
                max_input_tokens,
                adapter_to_index,
            )

        except Exception:
            logger.exception("Error when initializing model")
            raise

        # ====================================================================
        # SIGNAL HANDLER SETUP
        # ====================================================================
        # WHAT: Create signal handler for graceful shutdown
        # WHY: Allow clean shutdown on Ctrl+C or container stop
        signal_handler = SignalHandler()

        # WHAT: Set global adapter index mapping
        # WHY: Shared state for adapter lookup
        set_adapter_to_index(adapter_to_index)

        # ====================================================================
        # gRPC SERVER CREATION
        # ====================================================================
        # WHAT: Create async gRPC server with interceptors
        # WHY: Need server to handle RPC calls from Rust router
        # HOW: aio.server() creates async gRPC server
        server = aio.server(
            interceptors=[
                # WHAT: Exception interceptor for error handling
                # WHY: Convert Python exceptions to gRPC status codes
                ExceptionInterceptor(lambda: signal_handler.set_keep_processing(False)),
                # WHAT: OpenTelemetry tracing interceptor
                # WHY: Propagate trace context from Rust to Python
                UDSOpenTelemetryAioServerInterceptor(),
            ],
            options=[
                # WHAT: Set max message size to i32::MAX (2GB)
                # WHY: Large batches can have huge protobuf messages
                # HOW: gRPC option (default is 4MB, too small)
                ("grpc.max_receive_message_length", (1 << 31) - 1)
            ],
        )

        # ====================================================================
        # REGISTER SERVICE
        # ====================================================================
        # WHAT: Register TextGenerationService with server
        # WHY: gRPC needs to know which service to route RPCs to
        # HOW: Auto-generated add_*_to_server() function from protobuf
        generate_pb2_grpc.add_TextGenerationServiceServicer_to_server(
            TextGenerationService(model, Cache(), server_urls), server
        )

        # ====================================================================
        # ENABLE gRPC REFLECTION
        # ====================================================================
        # WHAT: Enable gRPC service reflection for debugging
        # WHY: Allows tools like grpcurl to introspect service
        # HOW: reflection.enable_server_reflection() adds reflection service
        SERVICE_NAMES = (
            generate_pb2.DESCRIPTOR.services_by_name["TextGenerationService"].full_name,
            reflection.SERVICE_NAME,
        )
        reflection.enable_server_reflection(SERVICE_NAMES, server)

        # ====================================================================
        # BIND TO UNIX SOCKET
        # ====================================================================
        # WHAT: Listen on Unix domain socket
        # WHY: Rust router connects to this socket for gRPC communication
        # HOW: add_insecure_port() binds server to socket path
        # SECURITY: "insecure" means no TLS (Unix sockets are local-only)
        server.add_insecure_port(local_url)

        # ====================================================================
        # START SERVER
        # ====================================================================
        # WHAT: Start gRPC server (non-blocking)
        # WHY: Begin accepting RPC calls
        await server.start()

        logger.info("Server started at {}".format(local_url))

        # ====================================================================
        # MAIN LOOP: WAIT FOR SHUTDOWN SIGNAL
        # ====================================================================
        # WHAT: Loop until SIGTERM/SIGINT received
        # WHY: Keep server alive until shutdown requested
        # HOW: Check signal_handler.KEEP_PROCESSING flag periodically
        while signal_handler.KEEP_PROCESSING:
            await asyncio.sleep(0.5)

    # ========================================================================
    # RUN ASYNC SERVER
    # ========================================================================
    # WHAT: Run async server function
    # WHY: Python asyncio requires asyncio.run() to start event loop
    # HOW: Blocks until server shuts down
    asyncio.run(
        serve_inner(
            model_id,
            lora_adapters,
            revision,
            sharded,
            quantize,
            speculate,
            dtype,
            kv_cache_dtype,
            trust_remote_code,
        )
    )


# ============================================================================
# KEY INSIGHTS
# ============================================================================
#
# 1. CONTINUOUS BATCHING:
#    - Prefill creates initial batch with first token
#    - Decode iteratively generates tokens for entire batch
#    - FilterBatch removes completed requests dynamically
#    - Cache stores batch state between RPC calls
#
# 2. MEMORY MANAGEMENT:
#    - Warmup RPC determines memory budget
#    - KV cache allocated during first forward pass
#    - Paged attention manages blocks (handled in model, not here)
#
# 3. CHUNKED PREFILL:
#    - If support_chunking=true, can merge prefill with decode batch
#    - Reduces latency spikes from long prompts
#    - Enabled by concatenating batches in Prefill RPC
#
# 4. PERFORMANCE:
#    - Prefill: memory-bound (loads all input tokens)
#    - Decode: compute-bound (many requests, 1 token each)
#    - Batching is crucial for GPU utilization
#
# 5. MULTI-GPU:
#    - Each GPU runs separate Python process (RANK environment variable)
#    - Rust router coordinates via ShardedClient (broadcasts to all shards)
#    - ServiceDiscovery RPC returns all shard URLs
#
# ============================================================================
