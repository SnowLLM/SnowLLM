# Snow Tensor and static workspaces

SnowLLM uses Snow Tensor for language models, speculative decoding, vision encoders and checkpoint loading. The CLI and the model registry both build and run models through `ExecutionScheduler`. A CLI instance owns its scheduler. Models loaded together in one worker use the scheduler for their target GPU.

## Finding a model's forward pass

Start at `engine/runner.py::Runner.forward`. A captured HIP graph can replay directly. Otherwise the runner builds the context and calls the model runtime. The default `engine/paged.py::PagedRuntime` calls `model(ctx, out=runner.x[:ctx.M])`, selects the requested hidden rows and computes logits.

Use `models/__init__.py::resolve` to find the package for an architecture. Its `__init__.py` exports the loaders and capability flags. Look in `weights.py` for configuration checks and weight assembly, `model.py` for the top-level network and `layers.py` for layer implementations. A family can reuse another network. For example, MiniCPM-V adapts the Qwen3.5 model in its weight loader.

Qwen3.5, LFM2 and MiniCPM5 use the default `PagedRuntime` without a `runtime()` method. The runner sizes the cache, checkpoints and sampling workspace. `PagedResources` discovers KV, linear attention and short convolution layers through `cache_role`. A model using these conventions only needs to supply the forward pass and its model components. The target and MTP head share `context`, with `draft=True` for MTP.

Apply `@with_forward_context` to the model or MTP method that opens the context. It handles cleanup on return and on exceptions. Paged execution keeps the workspace plan active through row selection and the output head. Inner layers reuse the context. If the same method needs branch rewriting, put `@snow.rewrite` directly above `def`, below `@with_forward_context`.

Models with custom cache, context or graph handling provide a `model.runtime()` factory and a local `runtime.py`. A separate multi-token prediction head lives in `mtp.py`. For Qwen4, `weights.py` checks the FP8 format and `ple_io.py` reads the PLE metadata and locates the shards.

## Shared model layers

Use `Linear` from `models/projection.py` for ordinary projections. Load weights with `Linear.from_bf16(weight)` or `Linear.from_kquant(raw, fmt, n, k, row0=0)`. For quantized weights, `k` counts input columns and `raw` must contain complete quantization blocks. Pass the packed row count as `n` and specify `rows=` if fewer rows contribute to the output.

Call `y = layer(ctx, x)`. The input and output widths are `layer.columns` and `layer.rows`. The kernel uses the padded dimensions `layer.k` and `layer.n`. When the output width has padding, the layer returns a slice by default. If the consumer needs contiguous storage, construct the layer with `compact=True` or pass a contiguous `out=` buffer at the call site. This path keeps the same allocation sequence even for a single row so shorter inputs can replay the workspace plan.

DeepSeek V4.1 and GLM-5 Next override `_project` to call specialized kernels. Look in `models/embedding.py`, `models/head.py`, `models/norm.py` and `models/moe.py` for the shared token embedding, output head, RMSNorm and fused MoE layers.

## N-gram embeddings and vision

Qwen4 PLE and DeepSeek V4.1 Engram share `models/ngram.py` for history windows and hashing. `models/embedding_table.py` handles row reads across shards, checks prefetch IDs and decodes IQ4 rows. Qwen4 uses two row-ID buffers so the reader can finish one chunk while the model hashes the next. DeepSeek maps token IDs before hashing and resets history at image boundaries. It reuses the prefill output across layers and keeps separate decode outputs for graph replay.

For GLM, DeepSeek V4.1 and Gemma 4, start with `ImageGrid` and `GatedVisionTower` in `models/gated_vision.py`. Workspace planning and request batching use the same patch grid, merged grid and token count. Keep each model’s resize policy, patch layout and special tokens in its vision adapter. GLM groups two temporal planes per still image. DeepSeek includes a newline per merged row and two delimiters in its token count. Gemma places delimiters around the projected rows.

## RoPE and YaRN

Use `ops.rope_table(theta, dim)` for standard rotary frequencies. Pass `factor` and `original_context` for YaRN interpolation. The returned `RopeTable` holds FP32 inverse frequencies and a separate magnitude scale. Its `.to_device()` method allocates the device table through Snow.

Qwen uses `ops.rope_table_from_config` at load time and when switching context lengths. DeepSeek V4 and V4.1 compute two tables in FP64, using `rope_theta` for plain layers and `compress_rope_theta` for compressed layers. Compressed layers keep `mscale=1.0` even with YaRN. The rotation kernel depends on the layout. DeepSeek rotates adjacent pairs in the final 64 dimensions of each head.

Gemma4 and several vision encoders use `ops.direct_inv_freq` to compute negative powers directly in FP32. Taking the reciprocal of a rounded positive power can change the result. A vision workspace can pass `out` to fill a reserved table in place.

## Speculative decoding

Native MTP heads share `engine/speculative/mtp.py::MtpDecoder`. Start with `verify_step` to follow target verification and `propose_first` to see how accepted rows seed the next drafts. `adaptive.py::MtpDepth` selects the adaptive depth. External draft models use `dflash.py` and `dspark.py`. All three paths share acceptance accounting and stopping logic in `decoder.py`. For equal-width MTP and DFlash verification, `Decoder._verification_batch` builds the positions, KV slots and state indices in one staging call. For variable-length prefixes, see `verify_prefixes`.

Start with the default layout in `engine/speculative/state.py::MtpState`. Set `mtp_state` in a model's `runtime.py` only for a different layout. Gemma4's `AssistantState` shares target KV, GLM's `NextNState` separates persistent and scratch slots, and Qwen4's `StreamState` copies the accepted indexer rows into scratch slots. Reserve persistent buffers in `reserve` so capacity planning and startup use the same allocations. See `tests/test_snow_engine_buffers.py` for chunked prefill, row selection and HIP graph replay tests.

## What stays resident

With the default GPU allocator, `engine/startup.py` assigns offsets in a private block for each model's device weights, draft weights, KV cache, recurrent states, prefix checkpoints and fixed runtime buffers. These regions must survive a switch to another model. Views of the same storage count once.

Models on the same GPU take turns executing, so their activation plans can use the same buffer. Each model keeps its own offsets. The worker allocates enough space for the largest arena and holds that capacity until the last arena releases it. The registry excludes `vision_external_bytes` from resident tensor totals. This field covers image processing capacity that has yet to be allocated. Preallocated vision buffers still count toward the model block. For example, two models with 2 GiB and 3 GiB arenas share 3 GiB after loading. If the 2 GiB arena was already live, growing it requires room for the new 3 GiB buffer while the old one remains valid.

The registry drains requests on the affected target before loading. When the workspace grows, the worker invalidates graphs tied to the old address and rebinds the arenas. Graph capture runs after the batch of models has loaded. A smaller model can use the existing buffer without forcing other models to recapture.

`--host-alloc` uses the same scheduling rules with mapped host storage for weights, KV and workspace. In the default GPU mode, offloading individual weights to the host or disk leaves the activation workspace on the GPU.

## Request metadata

`engine/inputs.py` packs recurrent checkpoint positions and slot IDs into the preallocated int32 prefill buffer alongside the token mapping and query plan. Each checkpoint contributes two integers. The views are valid for that batch. To detect temporary device allocations, compare `snowllm.tensor.cuda.allocation_count()` before and after a request. Live bytes alone can miss buffers released during the request.

For adaptive DSpark, the first proposal after prefill can replay the draft graph because that graph omits the context write. The fixed-width graph includes the write. Prefix verification uses the sampler's fence to read target IDs from mapped host memory and compares them with the proposed IDs already held by the scheduler.

When decode rates differ across restarts, compare mean acceptance length (AL) and time per step. Adaptive DSpark times each verification shape at startup. Small timing differences can change the verification width and generated tokens even with a fixed seed. Inspect `engine.dflash.costs` by batch size for the `draft`, `graphs` and `eager` times in seconds. Compare changes in `engine.dflash.verify_hist`, where index zero means one verified row. Report diagnostics that reuse a timing table separately from default runs.

## Where weight loading gets scratch space

During one unified GPU startup, `checkpoint/weight_pool.py` traces target allocations with meta tensors. It records each storage ID, placement group and layer, size, aliases and last use. A view keeps its storage alive without adding another copy to the ledger. The draft has a separate weight plan.

For CPU offload, the planner projects the same trace onto each candidate device map. It recomputes GPU alignment, mapped and pinned host bytes, packing offsets and the loading peak. The activation layout is reusable while the execution path and shapes stay the same. A disk expert backend can change the allocations and require a new trace. The cache belongs to one startup.

The loader reserves the private model block, any required shared arena and any extra packing buffer before reading target weights. The planner chooses the packing regions in this order.

1. `checkpoint/weight_pool.py` fits temporaries into unwritten parts of the weight region. It packs the remaining temporary allocations by lifetime.
2. The target loader can borrow the uninitialized tail of the model block, including future draft, state and KV storage. The shared arena is reserved even if all target scratch fits in the tail.
3. Target and draft packing can use the idle shared arena. Once the target state and KV buffers are live, the draft cannot borrow their storage.
4. If either phase still needs separate scratch, reserve one buffer sized for the larger outstanding request. The two phases run in sequence. This allocation counts toward the loading peak and does not increase the shared arena's high-water mark.

The startup log prints `before weight loading` with the reserved `model`, `shared` and `packing` sizes in bytes. The incremental loading peak counts the private block, the full new arena if it grows, and extra packing storage. An existing arena that fits adds zero bytes. Reader buffers remain live during reservation. See [Windows HIP memory admission](./windows-memory.md) for host and driver accounting.

When the loader materializes weights, the storage plan selects the device even if a layer omits its placement map. A mismatch in allocation type, size, device or live regions raises `PlanMismatch`. Inspect the first failure and compare the dry and real allocation sequences for that group and layer. The unified loader stops automatic placement retries before entering the real weight build.

## Passing activations between layers

`ForwardContext` carries request data, cache references, scheduling metadata and workspace access. Layers pass activations through arguments and return values. LFM2 computes the RoPE tables once per batch. Its layer call is `x, residual = layer(ctx, x, residual, rope, next_norm)`. The fused residual normalization updates the residual in place.

LFM2 and Qwen3.5 take their result from the active arena when called as `model(ctx)`. The runner passes `out=` to keep a stable output address. Qwen4 returns both the head input and the residual streams. DeepSeek's DSpark draft passes its embedding input and pre-normalization output buffer with `embedded=` and `pre_head=`.

## Operator results

Model layers consume tensors returned by operators. The projections and SwiGLU below use the active workspace.

```python
gate = self.gate(ctx, x)
up = self.up(ctx, x)
hidden = ops.swiglu(gate, up, round_silu=True)
return self.down(ctx, hidden)
```

Inside `@with_forward_context` or `arena.execute`, `result_tensor` in `ops/allocation.py` records the output during planning and returns a view at its assigned offset during replay. Use `out=` for fixed addresses or supported in-place writes. For example, the LFM2 MLP uses `ops.swiglu(gate, up, out=gate, round_silu=True)` after the last read of the original gate. KV writes and recurrent state updates still modify their destinations.

When implementing an operator, obtain its result before entering `scratch_buffer` or `arena.frame()`. Temporary storage can be reused as soon as that scope ends. Store results that must survive the next replay in a separate persistent buffer.

## Reading a plan

`engine/resources.py` traces the text execution paths with meta tensors. A trace records the operation index, tensor ID, byte size and alignment. The planner assigns offsets using the first and last use of each tensor. During replay, the runner selects a path and checks that allocation requests match its plan. Ordinary execution and disk expert caching can require different plans. Placement retries reuse the offsets for each path.

Use ordinary Python conditions for fixed layer choices. Use `snow.static` (alias `snow.constexpr`) to check that a host scalar stays fixed during replay. For conditions that change allocations within one plan, use `if snow.dynamic(...)` (alias `snow.dyn_if`) inside `@snow.rewrite` or `@snow.plan`. The planner traces the feasible branches and replay follows the actual condition. If a dynamic branch returns early, both paths must terminate. Alternatively, assign the result in each branch and return it afterward.

The startup log reports `model GPU buffer` for the private block, including alignment padding. The per-model `workspace` figure can also include fixed outputs. To inspect the worker total, use the registry's `memory.tensor_bytes`. The registry deducts each model's arena requirement from its individual total and adds the allocated `shared_workspaces` capacity once. Driver memory and graph overhead require separate measurements.

The planner reports the additional GPU storage required during target weight loading (`load_peak`) and runtime setup (`runtime_peak`). Compare each phase with its own remaining budget (`load_room` and `runtime_room`). The two phases share the private model block, so use the larger peak when estimating the startup allocation. Runtime setup includes the full new workspace allocation on growth (`workspace_alloc_bytes`, zero on reuse) and any separate draft loading buffer (`draft_extra_bytes`). These planned figures exclude existing allocations. The runtime budget already accounts for any separate vision reservation.

For regression coverage, see `tests/test_unified_startup.py`, `tests/test_shared_workspace.py` and `tests/test_single_model_path.py`. The [Chinese development guide](../zh/development/snow.md) also covers DLPack, branch annotations and tracing examples.
