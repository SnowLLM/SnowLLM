# Release regression tests

The retained suite covers CLI and packaging, API protocols, memory budgets,
resource lifetimes, speculative scheduling, model loading and Engram I/O.
`test_benchmark_page.py` remains the website CI check. Run the `.mjs` files
separately with `node --test`.

Run Python scripts through `scripts/run-tests.sh`. On the shared GPU machine,
wrap that runner with `"$HOME/withgpu/withgpu"` and select the matching native
library using `SNOWLLM_LIB`.

### Select Python tests by tag

```sh
scripts/run-tests.sh --untagged
scripts/run-tests.sh --list --tag planner
scripts/run-tests.sh --tag cpu --exclude checkpoint --exclude sandbox --exclude browser
scripts/run-tests.sh --tag hip_shim
scripts/run-tests.sh --tag hip_shim --tag recipe
scripts/run-tests.sh --tag hip_shim --tag e2e test_issue17
"$HOME/withgpu/withgpu" scripts/run-tests.sh --tag gpu --exclude checkpoint
```

Each `--tag` is required. Each `--exclude` removes matching cases. Optional
name substrings match any of the supplied strings. With no flags, the shell
runner retains its original filename and suite behavior. On Windows use
`python tests/_test_tags.py --tag sandbox` for the sandbox job.

| Tag | Meaning |
| --- | --- |
| `cpu` | Runs without ROCm. Check additional requirements below. |
| `hip_shim` | Linux CPU with the ROCm SDK, kernel wheel and isolated HIP shim. |
| `gpu` | Run on a real GPU with the native library. |
| `unit`, `e2e` | Unit or end-to-end test. |
| `planner` | Planning, capacity or workspace regression. Can span all three environments. |
| `recipe` | Startup of every bundled recipe using sparse checkpoints under the HIP shim. |
| `checkpoint`, `browser`, `sandbox` | Requires a local model, browser setup or the sandbox job, respectively. |
| `numerical`, `slow` | Numerical comparisons or long-running cases. |

CI checks the inventory before installing test dependencies. It runs the CPU
selection above, the full shim group and a separate sandbox job. Use
`--tag planner --exclude gpu` with the shim dependencies for CPU and simulated
planning tests. Use `--list` to preview the selection without importing tests.

Add a literal `TEST_TAGS` tuple to each `tests/test_*.py` file. Give every case
one environment and one test kind. A standalone script counts as one case.
For unittest files, decorate classes or methods to override the environment
or kind. Other labels accumulate. Keep imports usable in every selected
environment. For example, defer GPU-only imports to the GPU method.

```python
import unittest
from _test_tags import tags

TEST_TAGS = ('cpu', 'unit', 'planner')

class PlanTests(unittest.TestCase):
    @tags('hip_shim')
    def test_native_plan(self):
        ...
```

`--untagged` fails on missing, conflicting or unknown tags. A query with no
matches also fails. POSIX tagged runs apply `SNOWLLM_TIMEOUT` per module and
once for the selected shim group.

### CPU checks with the HIP shim

Run `python tests/hip_shim/run.py` on Linux x86-64 with bubblewrap, unprivileged
user namespaces, g++, binutils and the packages from the `hip-shim` job in
[`checks.yml`](../.github/workflows/checks.yml). Use the shared machine's
`withgpu` wrapper there too. The runner builds a temporary HIP mock from
[`runtime.cpp`](hip_shim/runtime.cpp) and mounts it inside a private namespace
with GPU devices hidden. Only this test fixture needs compilation. The suite
runs against the installed kernel wheel without a GPU or model checkpoint.

The suite uses the kernel wheel's host dispatch and planning functions. The
shim reports gfx1151, 20 WGPs and 2 MiB L2. Device allocations reserve
inaccessible virtual addresses. Unsupported HIP calls abort the process.

- `suite.py` uses a 64 MiB device budget and checks each expected kernel
  submission. Its synthetic runner exercises batching, chunking and retirement.
- `recipe_startup.py` expands every model in `recipes-v3`, including named
  presets, other supported variant and draft combinations, and legacy IDs.
  Each entry runs in a fresh child process. The test reads a local receipt,
  applies CLI defaults, plans and loads the target and draft, captures graphs,
  checks speculative and vision selection, then closes the engine and checks
  that device allocations return to baseline. From target reader close through
  runtime startup, the test compares peak host and mapped bytes with the plan
  and rejects extra device tensor allocations, including temporary ones during
  graph warmup. Even a `PlanMismatch` recovered by an internal retry fails the test.
  The simulated GPU has 256 GiB to accommodate the largest layouts without
  writing expert caches to disk. The test substitutes tokenizer and processor
  objects and MinerU ONNX sessions. It runs each adaptive DSpark profiling
  step once with synthetic proposal readbacks and fixed timing.
  It checks startup with the host scheduler. It cannot establish whether a
  recipe fits a physical device or runs correctly under memory pressure.
- `model_requests.py` runs in a separate process with 96 GiB of virtual device
  memory and a reported host total of 32 GiB. It expands the checked-in
  `recipes-v3` presets, creates local installation receipts and starts the
  production CLI, tokenizer, loader, planner, model runners and async engine.
  The GGUF files have full tensor shapes and quantization, a synthetic BPE
  vocabulary and sparse payloads. The tests skip weight I/O and device math.
  They inject greedy tokens and verification results at the HIP boundary.

The HTTP cases cover Qwen3.8 Flash Next IQ4 and Q3 with a separate MTP head,
Flash Next Q3 with adaptive DFlash2, Qwen3.8 27B with integrated MTP, and
Qwen4 35B A3B with and without MTP. The DFlash2 case uses a sparse BF16
safetensors draft to check that loading its mapped weights fits the dry plan.
The NVFP4 case applies the CLI options from [issue #17](https://github.com/SnowLLM/SnowLLM/issues/17)
and checks both 7216-row MTP projections against the 8192-row plan.
Each preset serves an in-process HTTP completion and a longer streaming
completion with prefix reuse. Qwen4 also serves a chat request. Vision
weights and processors load at startup. Requests contain text only.

Model mode accepts launches from SnowLLM, runs callbacks
synchronously and tracks graph capture and replay calls. GPU tests remain
necessary for numerical output, stream ordering, graph execution, memory
usage and performance. Ignore loader throughput and memory logs from the shim.

Run individual cases with
`python tests/hip_shim/run.py __main__.ControlFlow.test_chunked_request` or
`python tests/hip_shim/run.py --models ModelRequests.test_issue17`.
Use `--models` alone for all HTTP cases.

The startup suite defaults to four workers. CI runs two independent shards
alongside the other HIP shim tests. The shards take alternating entries from
the same sorted catalogue. The default local run covers both shards.
Use `SNOWLLM_RECIPE_FILTER` to select IDs by substring, for example

```sh
SNOWLLM_RECIPE_FILTER='qwen3.8-flash-next:ud-q3-k-xl-ud3.1:dflash2' scripts/run-tests.sh --tag hip_shim --tag recipe
SNOWLLM_RECIPE_JOBS=4 SNOWLLM_RECIPE_SHARD=1/2 scripts/run-tests.sh --tag hip_shim --tag recipe
```

To refresh a layout, run `PYTHONPATH=src python tests/hip_shim/checkpoint.py PATH`
with the first GGUF shard or a directory of safetensors shards. Review the JSON
and save it under [hip_shim/fixtures](hip_shim/fixtures). Files contain shapes,
quantization and configuration. The test merges shards into sparse files
and generates synthetic tokens and small metadata tables. Target filenames
use `MODEL_VARIANT.json`. The Flash Next MTP head uses `flash-mtp.json`.
The HTTP cases reuse the Qwen4 BF16 projector layout in `mmproj.json`
with the output width set to the target model's hidden size.

### GPU and checkpoint tests

`test_engine_e2e.py`, `test_glm5_next_e2e.py` and `test_deepseek41_cache_e2e.py` require their local checkpoints.
The V4.1 cache test covers ordinary decoding, native DSpark and adaptive DSpark; `SNOWLLM_TEST_DSV41`
overrides its checkpoint directory.
It also accepts `plain8k`, `dspark8k` or `dspark-adaptive` as a mode argument for
the default prefill chunk or adaptive DSpark profiling checks.
`SNOWLLM_TEST_HOST_OFFLOAD` sets an explicit weight offload amount for these runs.
Operator precision, weight-layout probes, runtime audits and model tuning
reports belong in the private development workspace.

`test_memory_plan.py` checks allocator interference and alignment, view aliases,
retained outputs, unannotated uses, scratch scopes and graph replay.

`test_activation_workspace.py` replays the Qwen4 MTP projection allocations for
7216, 7232 and 8191 rows against an 8192-row plan. It simulates the old kernel's
partial-tile temporary so the regression stays reproducible with newer kernels.
It also checks prefix cache reuse across model geometries, independent Gemma
decode peaks and the lifetime of noncontiguous OCR inputs. Run it together with
`test_mineru_norm.py` to check the Qwen2-VL layer normalization order. Neither
test file requires checkpoints.

Use `workspace_capacity` for a scratch allocation shared by multiple widths.
Include every fixed parameter that affects size in the key or query arguments. For persistent buffers reserved outside
a trace, pass `reserve=True` at the reservation site. Keep dispatch predicates and
launch validation tied to the current shape. A change in allocation order or
tensor type needs a separate plan key.

Pass the query from `ops._workspace` directly to `workspace_capacity` so ABI 100
can compute a range of widths in one native call. Wrapping it in a lambda
retains the per-width fallback. `test_capi_compatibility.py` checks incremental
peaks, cache isolation, invalid queries and default and explicit prefill tiles.

`test_mixed_gguf.py` checks packed IQ3_S/Q5_0/Q5_1 GEMMs, partial superblocks,
independent HC formats and FP32 injection against dequantized references.
`test_full_qkv_decode_lds.py` checks Full QKV IQ3_S/IQ4_XS mixed formats, the optional
index projection, scratch bounds, graph replay and decode/prefill fallback against FP32 references.
`test_qwen38_flash_next_q4_fast.py` covers Q5_0 decoding and shared-expert format selection.
Set `SNOWLLM_QWEN38_FLASH_NEXT_Q4_FAST_GGUF` to the Qwen3.8-Flash-Next-Q4-Fast.GGUF file to also check all 48 layers'
loading plan, representative mixed-format attention projections, and MoE decode/prefill
with graph replay. These checks load individual layers and do not require the full model
to fit in memory. Run through withgpu with a native library matching the working tree ABI.
`test_qwen38_flash_next_q4_fast_e2e.py` uses the same environment variable to load the complete model and
check English/Chinese answers with HIP graph decoding; it requires room for all weights.


LFM coverage: `test_lfm2.py` checks short-convolution state, chunking, snapshots, speculative
accept/reject restoration, graph replay and BF16 RoPE.
`test_lfm2_reference.py` compares three dequantized layers with Transformers; `test_lfm2_e2e.py`
checks the full official Q4_K_M checkpoint, batching and prefix reuse. Set `SNOWLLM_LFM_DIR` to override
`~/models/LFM2.5-8B-A1B-Q4_K_M`. Run GPU tests through `~/withgpu/withgpu`, for example:

```sh
~/withgpu/withgpu scripts/run-tests.sh test_lfm2
```

`test_lfm2_dspark_e2e.py` additionally needs the official Q8_0 DSpark draft in
`~/models/LFM2.5-8B-A1B-DSpark-Q8_0` (`SNOWLLM_LFM_DSPARK_DIR` overrides it).
It covers batched adaptive DSpark, target/draft graphs and prefix restoration.
Both end-to-end tests also accept the Q8_0 target via `SNOWLLM_LFM_DIR`.
Both target formats pass on Linux gfx1151 and Windows Radeon 780M (gfx1103).
The Transformers reference test forces routing to the last ordinary expert and poisons
the workspace across decode and prefill shapes to check all expert tiles are computed.

`test_lfm2_tool_parser.py` checks Python-style LFM tool lists, nested literals,
multiple calls, fragmented markers and rejection of executable expressions.
`test_reasoning_splitter.py` checks generated and pre-opened thinking tags while
preserving raw completion text.
`test_thinking_controls.py` checks mandatory thinking metadata and rejects disabling
across the chat protocols before rendering or streaming, while allowing history controls.
`test_lfm2_server.py` exercises real-weight Chat Completions, Responses and Messages:
plain/streaming tools, Chat/Responses result history, Chinese factual questions, sampling
and penalties, eight staggered requests over four slots, and cancellation followed by recovery.
`SNOWLLM_LFM_SPEC=plain|fixed|adaptive` selects decoding (default `fixed`).
`test_lfm2_scheduling.py` forces KV preemption and replay in a 2048-token shared cache,
checks generation at the exact context boundary, then checks subsequent chat generation.

The server test defaults to an 8192-token capacity and a roughly 4096-token PG19 prose
retrieval prompt. `SNOWLLM_LFM_CONTEXT` changes capacity; `SNOWLLM_LFM_LONG_TOKENS` sets comma-separated
retrieval lengths. Set `SNOWLLM_LFM_LONG_CORPUS` to another text file or `repeat` for repeated
inventory records, and `SNOWLLM_LFM_REPORT` to save responses and phase timings as JSON.
These retrieval checks assert answer quality and can fail even when generation succeeds;
long repeated records expose looping reasoning within the 512-token output budget.
`test_lfm2_long_attention.py` separately compares all six target attention layers at identical
Q/K/V against FP32 attention, including the final three causal queries of a long prefill.
`SNOWLLM_LFM_ATTENTION_TOKENS` selects its length (default 8192; tested at 120000 on gfx1151).

Multi-model coverage: `test_multimodel.py` and `test_multimodel_management.py` are CPU-only
scheduler, streaming-binding and lifecycle tests, including independent GPU/NPU queues,
target routing, cancellation, unavailable backends and device failure isolation using fake backends.
`test_shared_workspace.py` checks per-target sharing, delayed graph capture, growth,
failed allocations, partial batch failures and memory accounting without hardware.
`test_unified_startup.py` uses the HIP shim to check each model's private GPU block,
workspace reuse across runners and the release of oversized loading scratch.
`node --test tests/test_webui.mjs`
checks the frontend helpers, including streamed code blocks and syntax profiles. The optional CPU-only `test_multimodel_browser.py` uses
Playwright/Chromium with GPU acceleration disabled to check background sessions,
model selection, batch loading, target persistence, once-per-startup advice and targeted cancellation;
`SNOWLLM_TEST_BROWSER` selects Chromium.

To verify the WebUI highlighting data against the pinned SciTE and GitHub Primer archives,
run `python scripts/update-webui-syntax.py --check` with network access. For an upgrade, review
the upstream archives and licenses, update their URLs and SHA-256 values in the script, then
run it without `--check`. Review the generated `syntax.json`, `syntax.css` and `syntax-LICENSE.txt`
together. The updater reads data without running upstream code. Tests and builds use local files.

`test_multimodel_e2e.py` loads LFM and Qwen together, checks shared workspace addresses and growth,
compares independent and interleaved generation, and checks targeted unloading. Run it through withgpu.
`SNOWLLM_MULTI_MODEL_A` / `SNOWLLM_MULTI_MODEL_B` override the checkpoints;
`SNOWLLM_MULTI_EAGER=0` enables graphs; `SNOWLLM_MULTI_DRAFT_A` /
`SNOWLLM_MULTI_DRAFT_B` enable each model's drafter.
`SNOWLLM_MULTI_IMAGE_B=1` additionally compares isolated and interleaved image requests
using a MiniCPM-V 4.7 checkpoint as model B.

`test_single_model_path.py` checks scheduler ownership, shared workspace reuse and
recovery after a failed step on CPU. `test_single_model_e2e.py` checks the registry lifecycle,
ordinary and streaming Chat, Responses and Messages, unknown model rejection and absence
of worker management endpoints. Run it through withgpu. `SNOWLLM_SINGLE_MODEL` selects its checkpoint.
`SNOWLLM_SINGLE_REPORT` saves deterministic protocol outputs for baseline comparison.
`test_capacity.py` and `test_startup_planning.py` cover a shared 12 GB/GiB ceiling
with 8 GB/GiB already occupied, including loading peaks and reusable host pool blocks.

Run `python tests/check_multimodel_daemon.py` directly: its CPU supervisor starts
the GPU child through withgpu, so wrapping the whole test in the same lock would
nest it. The test skips when invoked inside an inherited default withgpu lock.
It checks one worker PID across loads, streaming proxying, labelled metrics,
failed-load isolation and final worker shutdown.

`test_multimodel_capacity_e2e.py` uses two small resident instances under a 16 GiB
ceiling, rejects a larger model without evicting either instance, checks targeted
force unloading, and verifies identical live Tensor allocation counts after repeated
load/unload cycles. Run it through withgpu with the same checkpoint overrides.

`SNOWLLM_MULTI_HOST_ALLOC=1` repeats the capacity/lifetime test with mapped host Tensor pools; live allocations are distinguished from reusable allocator segments.

Set `SNOWLLM_MULTI_PROFILE_DIR` and `SNOWLLM_TRACE=1` for a per-model CPU/GPU trace of the interleaved inference test. `SNOWLLM_MULTI_EAGER_A=1` / `SNOWLLM_MULTI_EAGER_B=1` select mixed eager/graph execution when `SNOWLLM_MULTI_EAGER=0`.

Run `python -m unittest discover -s tests -p test_mineru.py` for the CPU checks.
Install the `mineru` extra and pull `b/mineru` to run the GPU checks.
Set `SNOWLLM_MINERU_DIR` to the downloaded `MinerU-4.1-ONNX` directory.

```sh
~/withgpu/withgpu python tests/test_mineru_onnx.py
~/withgpu/withgpu python tests/test_mineru_memory.py
~/withgpu/withgpu python tests/test_mineru_transpose.py
~/withgpu/withgpu python tests/test_mineru_relation.py
~/withgpu/withgpu python tests/test_mineru_norm.py
~/withgpu/withgpu python tests/test_mineru_graphs.py
~/withgpu/withgpu python tests/test_mineru_capacity.py
~/withgpu/withgpu python tests/test_mineru_vision_graphs.py
~/withgpu/withgpu python tests/test_mineru_e2e.py
```

`test_mineru_onnx.py` compares the eight GPU sessions against CPU ONNX Runtime,
including the OCR class IDs and scores. It checks that the native ONNX kernels
receive the selected non-default HIP stream and that device allocations match
the admitted weights and workspaces. The three optional reference tests
`test_mineru_reference.py`, `test_mineru_projections.py` and
`test_mineru_vision_attention.py` use a separate PyTorch environment for
the reference calculation. Run them through the same GPU launcher.

`test_mineru_e2e.py` checks model-only serving without importing MinerU, the native
parser through all three model tiers, formula/seal/table inference, the adapter CLI,
and the native WebUI managed API subprocess with the upstream Tasks client.
`SNOWLLM_MINERU_COEXIST=1` also checks colocated LFM inference.
`SNOWLLM_MINERU_DIR` selects the bundle directory.
`SNOWLLM_MINERU_GPU_LIMIT_GIB` selects the worker ceiling (default 12 GiB).
The projection test covers BF16 bias/activation/residual fusion, native FP16
projections, aliased residuals and the shared workspace query. Graph tests cover
shared Arena plans, admission of a whole forward, changed inputs,
independent vision outputs, pool eviction and recapture.
The vision attention test checks head dimensions 72/80 against FP32 attention,
8/16-key boundaries, packed output dispatch, unaligned output views, ragged and
empty image segments, varied input scales, and graph input refresh.

`test_mineru_memory.py` checks remaining shared GPU allowance and rejects oversized
Arena plans before allocation, including eager mode.
`test_mineru_capacity.py` checks capacity reuse across vision shapes, workspace
growth, graph promotion, output independence and admission before allocation.
