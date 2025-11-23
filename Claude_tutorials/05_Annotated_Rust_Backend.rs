// ============================================================================
// ANNOTATED: backends/v3/src/backend.rs
// ============================================================================
//
// PURPOSE: This is the CORE of TGI's continuous batching algorithm. It implements
// the Rust-side backend that orchestrates the entire inference lifecycle:
//   - Accepts validated requests from HTTP router
//   - Manages request queue and dynamic batching
//   - Sends gRPC Prefill/Decode calls to Python server
//   - Streams tokens back to HTTP clients
//
// ARCHITECTURE:
//   HTTP Router (Axum) --> BackendV3 (Queue + Batching) --> Python Server (gRPC)
//                             ↓
//                      UnboundedReceiverStream (SSE to client)
//
// KEY RESPONSIBILITIES:
//   1. Request queueing and scheduling
//   2. Continuous batching algorithm (dynamic batch formation)
//   3. gRPC communication with Python inference server
//   4. Token streaming to HTTP clients
//   5. Error handling and metrics
//
// CRITICAL INSIGHT:
//   This file implements the "continuous batching" concept that makes TGI
//   10-100x more efficient than naive HuggingFace transformers.generate().
//
// ============================================================================

/// Batching and inference logic
use crate::client::{
    Batch, CachedBatch, ClientError, Generation, Health, InfoResponse, ShardedClient,
};
use crate::queue::{Entry, Queue};
use async_trait::async_trait;
use nohash_hasher::IntMap;  // Fast integer-keyed hashmap (no hash function needed)
use std::sync::Arc;
use text_generation_router::infer::{Backend, GeneratedText, InferError, InferStreamResponse};
use text_generation_router::validation::ValidGenerateRequest;
use text_generation_router::{FinishReason, PrefillToken, Token};
use tokio::sync::mpsc::error::SendError;
use tokio::sync::{mpsc, Notify};  // MPSC channels for streaming, Notify for signaling
use tokio::time::Instant;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tracing::{info_span, instrument, Instrument, Span};

// ============================================================================
// BACKEND V3 STRUCT
// ============================================================================
// WHAT: Main backend implementation for TGI v3 (current generation)
// WHY: Provides interface between HTTP router and Python inference server
// HOW: Contains queue, batching task, and gRPC client
pub struct BackendV3 {
    /// WHAT: Thread-safe request queue
    /// WHY: Holds pending and in-flight requests for batching
    /// HOW: Clone-able Arc-wrapped queue for sharing with batching task
    queue: Queue,

    /// WHAT: Notification primitive for waking up batching task
    /// WHY: Efficient signaling when new requests arrive (avoid polling)
    /// HOW: Arc<Notify> is like a lightweight semaphore
    batching_task_notifier: Arc<Notify>,

    /// WHAT: gRPC client for communicating with Python server(s)
    /// WHY: Handles all RPC calls (Prefill, Decode, FilterBatch, etc.)
    /// HOW: ShardedClient abstracts single or multi-GPU setup
    client: ShardedClient,
}

impl BackendV3 {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        client: ShardedClient,
        waiting_served_ratio: f32,
        max_batch_prefill_tokens: u32,
        max_batch_total_tokens: u32,
        max_waiting_tokens: usize,
        max_batch_size: Option<usize>,
        shard_info: InfoResponse,
    ) -> Self {
        // ====================================================================
        // CHUNKING CONFIGURATION
        // ====================================================================
        // WHAT: Check if model supports prefill chunking
        // WHY: Chunking changes batching strategy (can ignore waiting_served_ratio)
        // HOW: shard_info.support_chunking from Python's model.info
        if shard_info.support_chunking {
            tracing::warn!("Model supports prefill chunking. `waiting_served_ratio` and `max_waiting_tokens` will be ignored.");
        }

        // WHAT: Extract block size for paged attention
        // WHY: Queue needs to know block size for memory allocation
        let block_size = shard_info.block_size;

        // ====================================================================
        // QUEUE INITIALIZATION
        // ====================================================================
        // WHAT: Create request queue with model-specific configuration
        // WHY: Queue manages request lifecycle and batch formation
        // HOW: Queue::new() takes all model capabilities from shard_info
        let queue = Queue::new(
            shard_info.requires_padding,        // Some models need padding to fixed length
            block_size,                         // KV cache block size (e.g., 16 tokens)
            shard_info.use_prefix_caching,     // Enable prefix caching if model supports it
            shard_info.window_size,            // Sliding window size (None for full attention)
            shard_info.speculate,              // Speculative decoding tokens (0 if disabled)
            max_batch_total_tokens,            // Maximum total tokens across all requests
            shard_info.support_chunking,       // Whether prefill chunking is supported
        );

        // WHAT: Create notification primitive for batching task
        // WHY: Allow schedule() to wake up batching task efficiently
        let batching_task_notifier = Arc::new(Notify::new());

        // ====================================================================
        // SPAWN BACKGROUND BATCHING TASK
        // ====================================================================
        // WHAT: Spawn async task that runs batching_task() in background
        // WHY: Batching logic runs independently from HTTP handler threads
        // HOW: tokio::spawn() creates new async task
        // CRITICAL: This is where the continuous batching algorithm lives
        tokio::spawn(batching_task(
            client.clone(),                    // Clone gRPC client for task
            waiting_served_ratio,              // Balance new vs. served requests
            max_batch_prefill_tokens,          // Max tokens in prefill batch
            max_batch_total_tokens,            // Max total tokens in batch
            max_waiting_tokens,                // Max tokens from waiting requests
            max_batch_size,                    // Max number of requests in batch
            shard_info.support_chunking,       // Chunking mode flag
            queue.clone(),                     // Clone queue for task access
            batching_task_notifier.clone(),    // Clone notifier for task
        ));

        Self {
            queue,
            batching_task_notifier,
            client,
        }
    }
}

// ============================================================================
// BACKEND TRAIT IMPLEMENTATION
// ============================================================================
// WHAT: Implements Backend trait for HTTP router integration
// WHY: Router needs uniform interface for different backend types
// HOW: Provides schedule(), health(), and metadata methods
#[async_trait]
impl Backend for BackendV3 {
    // ========================================================================
    // SCHEDULE: Add Request to Queue and Return Stream
    // ========================================================================
    // WHAT: Main entry point for scheduling inference requests
    // WHY: Called by HTTP handler for every /generate or /generate_stream request
    // WHEN: Immediately after request validation
    // HOW:
    //   1. Create MPSC channel for streaming responses
    //   2. Wrap request in Entry with channel and metadata
    //   3. Append to queue
    //   4. Notify batching task
    //   5. Return receiver stream for HTTP handler to consume
    #[instrument(skip_all)]
    fn schedule(
        &self,
        request: ValidGenerateRequest,
    ) -> Result<UnboundedReceiverStream<Result<InferStreamResponse, InferError>>, InferError> {
        // ====================================================================
        // CREATE RESPONSE CHANNEL
        // ====================================================================
        // WHAT: Create unbounded MPSC channel for streaming tokens
        // WHY: Batching task sends tokens, HTTP handler receives and streams to client
        // HOW: unbounded = no backpressure (fast producers, slow consumers OK)
        // TRADE-OFF: Unbounded can use more memory, but avoids deadlocks
        let (response_tx, response_rx) = mpsc::unbounded_channel();

        // ====================================================================
        // CREATE QUEUE ENTRY
        // ====================================================================
        // WHAT: Wrap request with metadata and response channel
        // WHY: Queue needs more than just the request (timing, tracing, etc.)
        // HOW: Entry struct contains all state for request lifecycle
        self.queue.append(Entry {
            request,                            // Validated request (params, tokens, etc.)
            response_tx,                        // Channel sender for streaming tokens
            span: Span::current(),              // OpenTelemetry span for tracing
            temp_span: None,                    // Temporary span for batch tracking
            queue_time: Instant::now(),         // Time request entered queue (for TTFT)
            batch_time: None,                   // Time request entered batch (set by batching task)
            block_allocation: None,             // KV cache blocks (set by queue.next_batch)
        });

        // ====================================================================
        // NOTIFY BATCHING TASK
        // ====================================================================
        // WHAT: Wake up batching task to process new request
        // WHY: Batching task waits on notifier to avoid busy-polling
        // HOW: notify_one() wakes one waiting task (there's only one batching task)
        self.batching_task_notifier.notify_one();

        // ====================================================================
        // RETURN STREAM
        // ====================================================================
        // WHAT: Return receiver wrapped as stream
        // WHY: HTTP handler expects Stream trait for SSE
        // HOW: UnboundedReceiverStream adapts MPSC receiver to Stream
        Ok(UnboundedReceiverStream::new(response_rx))
    }

    // ========================================================================
    // HEALTH: Check Backend Health
    // ========================================================================
    // WHAT: Health check for monitoring
    // WHY: Router exposes /health endpoint, needs to check backend status
    // HOW: Delegates to gRPC client health checks
    async fn health(&self, current_health: bool) -> bool {
        if current_health {
            // WHAT: If currently healthy, do lightweight check (device allocation)
            // WHY: Avoid expensive checks when everything is working
            // HOW: Check if GPU can allocate memory (device_health RPC)
            self.client.device_health().await
        } else {
            // WHAT: If unhealthy, do full check (model health)
            // WHY: Need to verify model is still loaded and functional
            // HOW: Run full health check (model_health RPC)
            self.client.model_health().await
        }
        .is_ok()
    }

    fn start_health(&self) -> bool {
        // WHAT: Initial health state
        // WHY: Backend starts healthy (will fail on first request if broken)
        true
    }

    fn name(&self) -> &'static str {
        // WHAT: Backend name for logging and metrics
        "tgi-v3"
    }
}

// ============================================================================
// BATCHING TASK - CONTINUOUS BATCHING ALGORITHM
// ============================================================================
/// WHAT: Background task that implements continuous batching
/// WHY: This is the CORE of TGI's performance advantage
/// WHEN: Runs continuously in background, triggered by notifier
/// HOW: Infinite loop that:
///   1. Waits for notification (new request or batch completion)
///   2. Forms optimal batch from queue
///   3. Sends Prefill RPC to Python server
///   4. Enters decode loop:
///      a. Optionally adds new requests to batch (continuous batching!)
///      b. Sends Decode RPC
///      c. Streams tokens to clients
///      d. Filters completed requests
///   5. Repeats until all requests complete
///
/// CONTINUOUS BATCHING INSIGHT:
///   Unlike traditional batching (wait for all requests to finish), continuous
///   batching dynamically adds/removes requests during generation. This means:
///   - Short requests don't wait for long ones
///   - GPU stays busy (no idle time between batches)
///   - Throughput increases 5-10x vs. static batching
#[allow(clippy::too_many_arguments)]
pub(crate) async fn batching_task(
    mut client: ShardedClient,
    waiting_served_ratio: f32,
    max_batch_prefill_tokens: u32,
    max_batch_total_tokens: u32,
    max_waiting_tokens: usize,
    max_batch_size: Option<usize>,
    support_chunking: bool,
    queue: Queue,
    notifier: Arc<Notify>,
) {
    // ========================================================================
    // INFINITE LOOP - CONTINUOUS BATCHING
    // ========================================================================
    // WHAT: Run forever, processing batches as requests arrive
    // WHY: Background task that never exits (until process shutdown)
    loop {
        // ====================================================================
        // WAIT FOR NOTIFICATION
        // ====================================================================
        // WHAT: Sleep until new request arrives or batch completes
        // WHY: Avoid busy-polling (efficient CPU usage)
        // HOW: notifier.notified() is async primitive that yields until signaled
        notifier.notified().await;

        // ====================================================================
        // FORM BATCHES AND PROCESS
        // ====================================================================
        // WHAT: Drain queue and process all available batches
        // WHY: Multiple requests might have arrived while processing previous batch
        // HOW: while let loop continues until no more batches can be formed
        while let Some((mut entries, batch, span)) = queue
            .next_batch(
                None,                           // min_size (None = no minimum)
                max_batch_size,                 // max_size (e.g., 128 requests)
                max_batch_prefill_tokens,       // max prefill tokens (e.g., 4096)
                max_batch_total_tokens,         // max total tokens (e.g., 16384)
            )
            .await
        {
            // ================================================================
            // PREFILL PHASE
            // ================================================================
            // WHAT: Process input tokens and generate first token
            // WHY: Prefill computes KV cache for all input tokens
            // HOW: Call prefill() function which sends gRPC Prefill RPC
            // RETURNS: cached_batch (contains batch state for decode)
            let mut cached_batch = prefill(&mut client, batch, None, &mut entries)
                .instrument(span)  // Attach OpenTelemetry span for tracing
                .await;

            // WHAT: Track tokens from waiting requests added to batch
            // WHY: Used to decide when to force adding new requests
            let mut waiting_tokens = 1;

            // ================================================================
            // DECODE LOOP - CONTINUOUS BATCHING MAGIC HAPPENS HERE
            // ================================================================
            // WHAT: Generate tokens until all requests complete
            // WHY: This is where continuous batching shines
            // HOW: Loop while cached_batch.is_some() (i.e., requests remaining)
            while let Some(batch) = cached_batch {
                // ============================================================
                // BATCH METADATA
                // ============================================================
                // WHAT: Extract batch info for metrics and decision-making
                let batch_size = batch.size;              // Number of requests in batch
                let batch_max_tokens = batch.max_tokens;  // Total tokens (input + generated)
                let current_tokens = batch.current_tokens; // Tokens in current decode
                let mut batches = vec![batch];

                // WHAT: Record metrics for monitoring
                metrics::gauge!("tgi_batch_current_size").set(batch_size as f64);
                metrics::gauge!("tgi_batch_current_max_tokens").set(batch_max_tokens as f64);

                // ============================================================
                // CALCULATE TOKEN BUDGETS
                // ============================================================
                // WHAT: Determine how many tokens we can add from new requests
                // WHY: Must respect max_batch_total_tokens limit (KV cache memory)
                // HOW: Subtract current batch tokens from total budget
                let token_budget = max_batch_total_tokens.saturating_sub(batch_max_tokens);

                // ============================================================
                // BATCHING STRATEGY: CHUNKING VS. NON-CHUNKING
                // ============================================================
                // WHAT: Choose batching strategy based on model capabilities
                // WHY: Chunking-enabled models can merge prefill with decode
                let (min_size, max_size, prefill_token_budget) = if support_chunking {
                    // CHUNKING MODE:
                    // - Can concatenate new prefill with current decode batch
                    // - Prefill budget = max_prefill - current_tokens
                    // - Ignore min_size (chunking allows consistent compute utilization)
                    let prefill_token_budget =
                        max_batch_prefill_tokens.saturating_sub(current_tokens);
                    (None, None, prefill_token_budget)
                } else {
                    // NON-CHUNKING MODE:
                    // - Must run prefill and decode separately
                    // - Apply waiting_served_ratio to balance new vs. served requests
                    let min_size = if waiting_tokens >= max_waiting_tokens {
                        // If we haven't added new requests for a while, force add even small batch
                        None
                    } else {
                        // Otherwise, require minimum batch size (waiting_served_ratio)
                        // EXAMPLE: If batch_size=10, ratio=1.2, min_size=floor(10*1.2)=12
                        // MEANING: Only add new batch if >= 12 new requests waiting
                        Some((batch_size as f32 * waiting_served_ratio).floor() as usize)
                    };

                    // WHAT: Calculate max requests we can add
                    // WHY: Can't exceed max_batch_size
                    let max_size =
                        max_batch_size.map(|max_size| max_size.saturating_sub(batch_size as usize));

                    (min_size, max_size, max_batch_prefill_tokens)
                };

                // ============================================================
                // TRY TO ADD NEW REQUESTS (CONTINUOUS BATCHING!)
                // ============================================================
                // WHAT: Check if we can add new requests to current batch
                // WHY: This is the "continuous" part of continuous batching
                // HOW: Call queue.next_batch() with constraints
                if let Some((mut new_entries, new_batch, span)) = queue
                    .next_batch(min_size, max_size, prefill_token_budget, token_budget)
                    .await
                {
                    // ========================================================
                    // METRICS: TRACK CONCAT REASON
                    // ========================================================
                    // WHAT: Record why we're concatenating batches
                    // WHY: Useful for understanding batching behavior
                    if min_size.is_some() {
                        metrics::counter!("tgi_batch_concat", "reason" => "backpressure")
                            .increment(1);
                    } else {
                        let counter = if support_chunking {
                            metrics::counter!("tgi_batch_concat", "reason" => "chunking")
                        } else {
                            metrics::counter!("tgi_batch_concat", "reason" => "wait_exceeded")
                        };
                        counter.increment(1);
                    }

                    // ========================================================
                    // CHUNKING MODE: PREFILL + DECODE IN SINGLE CALL
                    // ========================================================
                    // WHAT: If chunking enabled, merge new prefill with decode batch
                    // WHY: Single forward pass is more efficient
                    // HOW: Pass cached_batch to prefill() RPC
                    let new_cached_batch = if support_chunking {
                        // WHAT: Pop cached batch (will be passed to prefill)
                        let cached_batch = batches.pop();

                        // WHAT: Extend entries with new entries
                        // WHY: All requests will be in single batch
                        entries.extend(new_entries);

                        // WHAT: Prefill new requests while decoding old ones
                        // WHY: Interleave prefill and decode for better GPU utilization
                        // HOW: Python server concatenates batches before forward pass
                        let new_cached_batch =
                            prefill(&mut client, new_batch, cached_batch, &mut entries)
                                .instrument(span)
                                .await;

                        // WHAT: If empty, all requests finished
                        if new_cached_batch.is_none() {
                            break;
                        }
                        new_cached_batch
                    } else {
                        // ====================================================
                        // NON-CHUNKING MODE: SEPARATE PREFILL
                        // ====================================================
                        // WHAT: Mark old entries as waiting
                        // WHY: Old requests must wait for new prefill to complete
                        // HOW: Add "waiting" span for tracing
                        entries.iter_mut().for_each(|(_, entry)| {
                            let entry_waiting_span = info_span!(parent: &entry.span, "waiting");
                            span.follows_from(&entry_waiting_span);
                            entry_waiting_span.follows_from(&span);
                            entry.temp_span = Some(entry_waiting_span);
                        });

                        // WHAT: Prefill new batch separately
                        // WHY: Model doesn't support chunking
                        let new_cached_batch =
                            prefill(&mut client, new_batch, None, &mut new_entries)
                                .instrument(span)
                                .await;

                        // WHAT: If successful, extend entries
                        if new_cached_batch.is_some() {
                            entries.extend(new_entries);
                        }
                        new_cached_batch
                    };

                    // WHAT: Reset waiting counter
                    // WHY: We just added new requests
                    waiting_tokens = 1;

                    // WHAT: Add new batch to batches vector
                    // WHY: Will be sent to decode() together
                    if let Some(new_cached_batch) = new_cached_batch {
                        batches.push(new_cached_batch);
                    }
                }

                // ============================================================
                // TRACING: LINK ENTRIES TO BATCH
                // ============================================================
                // WHAT: Create span for batch and link to all entries
                // WHY: Distributed tracing to track request through lifecycle
                let next_batch_size = entries.len();
                let next_batch_span =
                    info_span!(parent: None, "batch", batch_size = next_batch_size);
                entries.iter_mut().for_each(|(_, entry)| {
                    let entry_batch_span = info_span!(parent: &entry.span, "infer");
                    next_batch_span.follows_from(&entry_batch_span);
                    entry_batch_span.follows_from(&next_batch_span);
                    entry.temp_span = Some(entry_batch_span);
                });

                // ============================================================
                // DECODE: GENERATE NEXT TOKEN
                // ============================================================
                // WHAT: Send Decode RPC to generate next token for all requests
                // WHY: Continue generation for all in-flight requests
                // HOW: Call decode() function which sends gRPC Decode RPC
                // RETURNS: cached_batch (updated batch state, or None if all done)
                cached_batch = decode(&mut client, batches, &mut entries)
                    .instrument(next_batch_span)
                    .await;

                // WHAT: Increment waiting counter
                // WHY: Track how long since we added new requests
                waiting_tokens += 1;
            }

            // ================================================================
            // BATCH COMPLETE - RESET METRICS
            // ================================================================
            // WHAT: All requests in batch finished
            // WHY: Reset metrics to reflect no active batch
            metrics::gauge!("tgi_batch_current_size").set(0.0);
            metrics::gauge!("tgi_batch_current_max_tokens").set(0.0);
        }
    }
}

// ============================================================================
// PREFILL - SEND PREFILL RPC TO PYTHON SERVER
// ============================================================================
/// WHAT: Sends Prefill RPC to Python server to generate first token
/// WHY: Prefill computes KV cache for input tokens (memory-bound operation)
/// WHEN: Called once per request (or per chunk if chunking enabled)
/// HOW:
///   1. Send gRPC Prefill RPC with batch and optional cached_batch
///   2. Receive first token for each request
///   3. Filter and send tokens to HTTP clients
///   4. Return cached batch for decode loop
/// RETURNS: Option<CachedBatch> (None if all requests finished)
#[instrument(skip_all)]
async fn prefill(
    client: &mut ShardedClient,
    batch: Batch,
    cached_batch: Option<CachedBatch>,
    entries: &mut IntMap<u64, Entry>,
) -> Option<CachedBatch> {
    let start_time = Instant::now();
    let batch_id = batch.id;
    metrics::counter!("tgi_batch_inference_count", "method" => "prefill").increment(1);

    // ========================================================================
    // SEND PREFILL RPC
    // ========================================================================
    // WHAT: Call client.prefill() to send gRPC Prefill RPC
    // WHY: Python server does the actual inference
    // HOW: ShardedClient broadcasts to all shards, aggregates results
    // RETURNS: (generations, next_batch, timings) on success
    match client.prefill(batch, cached_batch).await {
        Ok((generations, next_batch, timings)) => {
            let start_filtering_time = Instant::now();

            // ================================================================
            // SEND TOKENS TO CLIENTS
            // ================================================================
            // WHAT: Stream first tokens to HTTP clients
            // WHY: Clients are waiting for time-to-first-token (TTFT)
            // HOW: filter_send_generations() sends via MPSC channels
            filter_send_generations(generations, entries);

            // ================================================================
            // FILTER BATCH
            // ================================================================
            // WHAT: Remove completed requests from batch
            // WHY: Some requests may finish on first token (e.g., max_new_tokens=1)
            // HOW: filter_batch() sends FilterBatch RPC to Python
            let next_batch = filter_batch(client, next_batch, entries).await;

            // ================================================================
            // METRICS
            // ================================================================
            // WHAT: Record timing metrics for monitoring
            if let Some(concat_duration) = timings.concat {
                metrics::histogram!("tgi_batch_concat_duration", "method" => "decode")
                    .record(concat_duration.as_secs_f64());
            }
            metrics::histogram!("tgi_batch_forward_duration", "method" => "prefill")
                .record(timings.forward.as_secs_f64());
            metrics::histogram!("tgi_batch_decode_duration", "method" => "prefill")
                .record(timings.decode.as_secs_f64());
            metrics::histogram!("tgi_batch_filter_duration", "method" => "prefill")
                .record(start_filtering_time.elapsed().as_secs_f64());
            metrics::histogram!("tgi_batch_inference_duration", "method" => "prefill")
                .record(start_time.elapsed().as_secs_f64());
            metrics::counter!("tgi_batch_inference_success", "method" => "prefill").increment(1);

            next_batch
        }
        // ====================================================================
        // ERROR HANDLING
        // ====================================================================
        // WHAT: If error occurs, fail entire batch
        // WHY: Cannot recover from inference errors (model crash, OOM, etc.)
        // HOW: Clear cache, send errors to all clients
        Err(err) => {
            let _ = client.clear_cache(Some(batch_id)).await;
            send_errors(err, entries);
            metrics::counter!("tgi_batch_inference_failure", "method" => "prefill").increment(1);
            None
        }
    }
}

// ============================================================================
// DECODE - SEND DECODE RPC TO PYTHON SERVER
// ============================================================================
/// WHAT: Sends Decode RPC to Python server to generate next token
/// WHY: Decode continues generation (compute-bound operation)
/// WHEN: Called iteratively until all requests complete
/// HOW:
///   1. Send gRPC Decode RPC with cached batches
///   2. Receive next token for each request
///   3. Filter and send tokens to HTTP clients
///   4. Return updated cached batch
/// RETURNS: Option<CachedBatch> (None if all requests finished)
#[instrument(skip_all)]
async fn decode(
    client: &mut ShardedClient,
    batches: Vec<CachedBatch>,
    entries: &mut IntMap<u64, Entry>,
) -> Option<CachedBatch> {
    let start_time = Instant::now();
    let batch_ids: Vec<u64> = batches.iter().map(|b| b.id).collect();
    metrics::counter!("tgi_batch_inference_count", "method" => "decode").increment(1);

    // ========================================================================
    // SEND DECODE RPC
    // ========================================================================
    // WHAT: Call client.decode() to send gRPC Decode RPC
    // WHY: Python server generates next token
    // HOW: Can send multiple batches (will be concatenated server-side)
    match client.decode(batches).await {
        Ok((generations, next_batch, timings)) => {
            let start_filtering_time = Instant::now();

            // ================================================================
            // SEND TOKENS TO CLIENTS
            // ================================================================
            // WHAT: Stream next tokens to HTTP clients
            // WHY: SSE streaming requires immediate token delivery
            filter_send_generations(generations, entries);

            // ================================================================
            // FILTER BATCH
            // ================================================================
            // WHAT: Remove completed requests from batch
            // WHY: Continuous batching requires dynamic batch size
            let next_batch = filter_batch(client, next_batch, entries).await;

            // ================================================================
            // METRICS
            // ================================================================
            if let Some(concat_duration) = timings.concat {
                metrics::histogram!("tgi_batch_concat_duration", "method" => "decode")
                    .record(concat_duration.as_secs_f64());
            }
            metrics::histogram!("tgi_batch_forward_duration", "method" => "decode")
                .record(timings.forward.as_secs_f64());
            metrics::histogram!("tgi_batch_decode_duration", "method" => "decode")
                .record(timings.decode.as_secs_f64());
            metrics::histogram!("tgi_batch_filter_duration", "method" => "decode")
                .record(start_filtering_time.elapsed().as_secs_f64());
            metrics::histogram!("tgi_batch_inference_duration", "method" => "decode")
                .record(start_time.elapsed().as_secs_f64());
            metrics::counter!("tgi_batch_inference_success", "method" => "decode").increment(1);

            next_batch
        }
        // ====================================================================
        // ERROR HANDLING
        // ====================================================================
        Err(err) => {
            for id in batch_ids {
                let _ = client.clear_cache(Some(id)).await;
            }
            send_errors(err, entries);
            metrics::counter!("tgi_batch_inference_failure", "method" => "decode").increment(1);
            None
        }
    }
}

/// WHAT: Filter batch by removing completed requests
/// WHY: Continuous batching requires dynamic batch size adjustment
/// HOW: Send FilterBatch RPC to Python server to update cache
#[instrument(skip_all)]
async fn filter_batch(
    client: &mut ShardedClient,
    next_batch: Option<CachedBatch>,
    entries: &IntMap<u64, Entry>,
) -> Option<CachedBatch> {
    let mut batch = next_batch?;

    // WHAT: No need to filter if batch size matches entries
    // WHY: Optimization to skip RPC call
    if batch.size as usize == entries.len() {
        return Some(batch);
    }

    let id = batch.id;

    // WHAT: Retain only requests still in entries
    // WHY: entries contains active requests, batch may have completed ones
    batch.request_ids.retain(|id| entries.contains_key(id));

    if batch.request_ids.is_empty() {
        // WHAT: All requests finished, clear batch from cache
        // WHY: Free KV cache memory
        client.clear_cache(Some(id)).await.unwrap();
        None
    } else {
        // WHAT: Some requests remain, update Python cache
        // WHY: Python needs to know which requests to keep in batch
        client.filter_batch(id, batch.request_ids).await.unwrap()
    }
}

/// WHAT: Send generations to clients and remove stopped requests
/// WHY: Core of token streaming functionality
/// HOW: For each generation, send tokens via MPSC channel, remove if stopped
#[instrument(skip_all)]
fn filter_send_generations(generations: Vec<Generation>, entries: &mut IntMap<u64, Entry>) {
    generations.into_iter().for_each(|generation| {
        let id = generation.request_id;
        let entry = entries
            .get(&id)
            .expect("ID not found in entries. This is a bug.");

        let _span = info_span!(parent: entry.temp_span.as_ref().expect("batch_span is None. This is a bug."), "send_generation", generation = ?generation).entered();

        // WHAT: Send tokens to client via MPSC channel
        // WHY: Client is waiting for next token
        // RETURNS: true if request stopped (EOS, max tokens, etc.)
        let stopped = send_responses(generation, entry).inspect_err(|_err| {
            tracing::error!("Entry response channel error.");
            metrics::counter!("tgi_request_failure", "err" => "dropped").increment(1);
        }).unwrap_or(true);

        // WHAT: Remove entry if request stopped
        // WHY: Free memory and remove from next batch
        if stopped {
            entries.remove(&id).expect("ID not found in entries. This is a bug.");
        }
    });
}

/// WHAT: Send token responses through entry's MPSC channel
/// WHY: Stream tokens to HTTP client via SSE
/// HOW: Send prefill tokens (if present), then generated tokens
/// RETURNS: true if generation complete (EOS, max tokens, etc.)
fn send_responses(
    generation: Generation,
    entry: &Entry,
) -> Result<bool, Box<SendError<Result<InferStreamResponse, InferError>>>> {
    // WHAT: Check if client disconnected
    // WHY: No point sending tokens to closed channel
    if entry.response_tx.is_closed() {
        metrics::counter!("tgi_request_failure", "err" => "dropped").increment(1);
        return Ok(true);
    }

    let mut stopped = false;

    // ========================================================================
    // SEND PREFILL TOKENS (OPTIONAL)
    // ========================================================================
    // WHAT: Send prefill tokens if client requested them
    // WHY: Useful for debugging and logprob analysis
    if let Some(prefill_tokens) = generation.prefill_tokens {
        let prefill_tokens = prefill_tokens
            .ids
            .into_iter()
            .zip(prefill_tokens.logprobs)
            .zip(prefill_tokens.texts)
            .map(|((id, logprob), text)| PrefillToken { id, text, logprob })
            .collect();

        entry
            .response_tx
            .send(Ok(InferStreamResponse::Prefill(prefill_tokens)))?;
    }

    // ========================================================================
    // SEND GENERATED TOKENS
    // ========================================================================
    // WHAT: Send all generated tokens (usually 1, can be >1 for speculative decoding)
    // WHY: Client needs tokens for streaming
    let tokens_ = generation.tokens.expect("Non empty tokens in generation");
    let n = tokens_.ids.len();
    metrics::histogram!("tgi_request_skipped_tokens").record((n - 1) as f64);

    let mut iterator = tokens_
        .ids
        .into_iter()
        .zip(tokens_.logprobs)
        .zip(tokens_.texts)
        .zip(tokens_.is_special)
        .enumerate()
        .peekable();

    while let Some((i, (((id, logprob), text), special))) = iterator.next() {
        let token = Token {
            id,
            text,
            logprob,
            special,
        };

        // WHAT: Extract top-k tokens if requested
        // WHY: For logprob analysis
        let top_tokens = if let Some(top_tokens_) = generation.top_tokens.get(i) {
            top_tokens_
                .ids
                .iter()
                .zip(top_tokens_.logprobs.iter())
                .zip(top_tokens_.texts.iter())
                .zip(top_tokens_.is_special.iter())
                .map(|(((&id, &logprob), text), &special)| Token {
                    id,
                    text: text.to_string(),
                    logprob,
                    special,
                })
                .collect()
        } else {
            vec![]
        };

        match (&generation.generated_text, iterator.peek()) {
            (Some(generated_text), None) => {
                // WHAT: Last token and generation complete
                // WHY: Send End response with complete text
                stopped = true;
                entry.response_tx.send(Ok(InferStreamResponse::End {
                    token,
                    top_tokens,
                    generated_text: GeneratedText::from(generated_text.clone()),
                    queued: entry.queue_time,
                    start: entry.batch_time.unwrap(),
                }))?;
            }
            _ => {
                // WHAT: Intermediate token
                // WHY: More tokens coming
                entry
                    .response_tx
                    .send(Ok(InferStreamResponse::Intermediate { token, top_tokens }))?;
            }
        }
    }

    Ok(stopped)
}

/// WHAT: Send errors to all clients in batch
/// WHY: Batch failed, need to notify all waiting clients
/// HOW: Drain entries and send error to each
#[instrument(skip_all)]
fn send_errors(error: ClientError, entries: &mut IntMap<u64, Entry>) {
    entries.drain().for_each(|(_, entry)| {
        let _send_error_span = info_span!(parent: entry.temp_span.as_ref().expect("batch_span is None. This is a bug."), "send_error").entered();
        let err = InferError::GenerationError(error.to_string());
        metrics::counter!("tgi_request_failure", "err" => "generation").increment(1);
        tracing::error!("{err}");

        entry
            .response_tx
            .send(Err(err))
            .unwrap_or(());
    });
}

// ============================================================================
// TYPE CONVERSIONS
// ============================================================================
impl From<crate::client::GeneratedText> for GeneratedText {
    fn from(value: crate::client::GeneratedText) -> Self {
        let v3_finish_reason = crate::client::FinishReason::try_from(value.finish_reason).unwrap();
        let finish_reason = match v3_finish_reason {
            crate::client::FinishReason::Length => FinishReason::Length,
            crate::client::FinishReason::EosToken => FinishReason::EndOfSequenceToken,
            crate::client::FinishReason::StopSequence => FinishReason::StopSequence,
        };

        Self {
            text: value.text,
            generated_tokens: value.generated_tokens,
            finish_reason,
            seed: value.seed,
        }
    }
}

// ============================================================================
// KEY INSIGHTS
// ============================================================================
//
// 1. CONTINUOUS BATCHING:
//    - batching_task() runs infinite loop
//    - Forms initial batch from queue
//    - Prefill generates first token
//    - Decode loop DYNAMICALLY ADDS new requests while generating
//    - This is the 5-10x throughput advantage vs. static batching
//
// 2. STREAMING:
//    - Each request gets UnboundedReceiverStream
//    - batching_task() sends tokens via MPSC channel
//    - HTTP handler consumes stream and sends SSE to client
//    - No backpressure (unbounded channel)
//
// 3. ERROR HANDLING:
//    - Batch-level errors fail all requests in batch
//    - Individual request errors handled by filter_send_generations
//    - Client disconnection detected via closed channels
//
// 4. METRICS:
//    - Extensive timing metrics for every operation
//    - Prefill vs. decode separated
//    - Concat, forward, decode, filter all measured
//
// 5. TRACING:
//    - OpenTelemetry spans link HTTP request to batch to gRPC call
//    - Enables distributed tracing across Rust-Python boundary
//
// ============================================================================
