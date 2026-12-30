# CLI options

Options for `snowllm PATH|RECIPE`, grouped as in `snowllm --help`.

```sh
snowllm qwen3.6-35b-a3b-fp8 --max-model-len 32k --num-spec 2
```

For `--mtp-head`, `--vision-head`, `--processor-dir` and `--chat-template`, use absolute paths or paths relative to the model directory. When selecting a GGUF file directly, relative paths start in its parent directory.

Defaults come from the CLI parser; recipes or model architectures may adjust them. Explicit flags take precedence except when the capacity planner selects one to calculate, as described below.

## Model recipes

`snowllm pull inkling-2-mini` and `snowllm inkling-2-mini` select the same preset for the installed system RAM. To prepare a download for a different machine, pass `--recipe-memory 32` to both commands. This value is in GiB. The runtime memory planner still checks available RAM and VRAM at load time.

`snowllm recipes --bundle` lists the names included in the wheel. Use `MODEL:PRESET` to pin a choice, for example `qwen3.8-flash-next:iq4-mtp-adaptive`. Additional supported variant and draft combinations appear as `MODEL:VARIANT:DRAFT`. Explicit CLI options override the selected preset. The [v3 catalogue](https://snowllm.dev/recipe-v3.json) lists variants, supported draft parameters, recommended memory tiers and inference defaults. Previous recipe IDs continue to select their original configurations.

In a v3 model recipe, a draft with its own checkpoint sources and no files required from the target weights is shared by all weight variants. The `none` method is also shared when defined. A variant lists native or package-specific methods in `specs` and can opt out of a method in `exclude_specs`. A spec can set `checkpoint` to a key in the model's `sources`. The source supplies the repository, revision, files and install subdirectory. Set `spec_label` to a qualified name such as `DFlash2@san-digital` to expose the checkpoint in the CLI and WebUI.

For Qwen3.8 Flash Next with Unsloth Dynamic v3.1 UD-IQ2_XS, use `b/qwen3.8-flash-next:iq2-mtp-adaptive`. The 79.53 GB download includes the BF16 vision projector and shared Q8_0 MTP head. Use `b/qwen3.8-flash-next:ud-iq2-xs-ud3.1:none` to skip the MTP head and disable speculative decoding. Both use the engine defaults for context length, concurrency and prefill chunk size.

On a Radeon 8060S with 64 GiB of reserved VRAM, the adaptive MTP preset needed 68.52 GiB in the memory planner at the engine defaults of 409600 tokens and four concurrent requests. With `--max-model-len 32768 --max-num-seqs 2`, the plan fit in 56.69 GiB at the same 8192-token prefill chunk size. Both requests share the 32768-token KV cache.

Qwen3.8 Flash Next offers `DFlash2@incoai` (original, default cap 8) and `DFlash2@san-digital` (continued training, default cap 16). Both enable adaptive drafting. Use `--dflash-block` or the WebUI draft block size field to set any integer cap from 1 up to the selected checkpoint's limit. The cap includes the anchor, so a cap of 12 allows up to 11 draft candidates. An explicit 0 selects the engine default of 8.

```sh
snowllm pull b/qwen3.8-flash-next:ud-q3-k-xl-ud3.1:DFlash2@san-digital
snowllm b/qwen3.8-flash-next:ud-q3-k-xl-ud3.1:DFlash2@san-digital --dflash-block 12
```

### Local recipes {#local-recipes}

Create a local recipe from a model directory or the first GGUF shard, then add and run a preset with a 64K context.

```sh
snowllm recipe create my-model --model /models/MyModel
snowllm preset create my-model:long --max-model-len 64k
snowllm local/my-model:long
```

You can also copy a bundled recipe with `snowllm recipe clone b/qwen4-35b-a3b my-qwen`. The copy has its own settings and shares the original weights.

Use `snowllm recipes --local` to list local recipes and `snowllm local/ID` to run the default preset. The CLI and Web UI share `recipes/ID.json` next to the active [configuration file](./configuration).

## Serving

| Option | Default | Description |
| --- | --- | --- |
| `PATH` / `--model PATH` | Unset | Checkpoint directory, downloaded recipe or specific GGUF file. For a split model, pass the first shard. |
| `--chat-template FILE` | `chat_template.jinja` or embedded template | Use a Jinja template from a separate file for a GGUF model. |
| `--dir DIR` | Unset | Load the named recipe using its receipt and weights in this checkpoint directory. |
| `--host` | `127.0.0.1` | API listener address. |
| `--api-key-file` | Unset | File containing the inference API key. The environment alternative is `SNOWLLM_API_KEY`. |
| `--enable-api-auth` | Unset | Enable inference authentication and initialize its key file if needed. The JSON field is `enable_api_auth`. |
| `--port` | `8000` | API listener port. |
| `--served-model-name` | Unset | `NAME` inherits the default YaRN factor. `NAME=FACTOR` sets it explicitly. Repeatable. Explicit IDs take precedence over generated [YaRN aliases](../integrations/http-api#yarn-model-aliases). |
| `--default-max-tokens` | Unset | Default reply limit; unset uses remaining context. |
| `--seed` | Unset | Random seed for sampling. |

## Capacity

| Option | Default | Description |
| --- | --- | --- |
| `--max-num-seqs` | `4` | Maximum concurrent requests, up to 256; each request holds attention state. |
| `--max-model-len` / `--max-ctx-len` | `409600` | Total KV token capacity shared by all requests. Input + output per request is capped at the smaller of this capacity and the model's supported context limit. The base model ID uses this limit to select its default YaRN factor. |
| `--max-gpu-mem` | `0.9` | GPU memory ceiling: fraction (`0.9`) or capacity (`20GB`, `20GiB`). |
| `--max-host-mem` | Unset; no automatic host weight offload | Host buffer ceiling: fraction or capacity; explicitly enables automatic host weight offload. Without a configured ceiling, host buffers are constrained by available RAM and platform mapping limits. |
| `--host-alloc` | Disabled | Allocate GPU tensors with mapped `hipHostMalloc` memory. Weights, KV, workspace and temporary tensors use host RAM; excludes host/disk offload. |
| `--device-map` | `auto` | Use GPU, host and disk budgets in priority order. Override destinations by group, for example `*=gpu,experts[12]=host,experts[14-40]=disk`. [Layer selectors](../guides/memory-management#layer-placement) |
| `--offload-ratio` | Unset | Host-resident fraction of total final weight bytes, from 0 to 1. Enable offload with `--device-map auto`. Placement rounds to supported weight groups/layers. |
| `--host-offload` | Legacy | Move at least SIZE of model weights to host memory, e.g. `8GiB`, rounded to weight groups. Independent of disk savings; `0` disables host offload. Alternative to `--offload-ratio` or a fixed `--device-map`. |
| `--max-disk-offload` | Unset | Maximum expert weights automatically offloaded to disk; does not limit cache file sizes. |
| `--disk-offload-gpu-cache-experts` | `0` | GPU cache budget in routed expert slots per eligible layer. DeepSeek V4.1 Flash redistributes this budget across disk layers by default. Use at least the router top-k. The native disk proxy supports decode graphs with dynamic expert routing. |
| `--dsv41-expert-cache-ratio` | `1.2` | DeepSeek V4.1 Flash only. Target expert slots per full-length layer divided by slots per replay layer. Use a positive finite number or `1.0` for uniform allocation. |
| `--moe-cache-mode` | `all` | Cache gate/up and down together (`all`), only down (`down`), or select by GPU budget (`auto`). VQ stores all three matrices together and supports `all` and `auto`. |
| `--prefix-memory-ratio` | `0.08` | Prefix snapshot memory budget as a fraction of base cache memory. |
| `--num-kv-blocks` | Unset | Set the KV cache block count manually. |

For an APU with a small VRAM carve-out, use `snowllm MODEL --host-alloc`.
GPU kernels still execute on the GPU; Tensor storage is allocated in mapped host RAM through `hipHostMalloc`, with allocator caching and separate graph pools.
The memory planner uses host RAM capacity and availability, including reusable allocator cache.
In this mode the host memory flags bound host allocations independently of the GPU ceiling; driver-owned GPU allocations still require VRAM.
PyTorch graph setup can also allocate vendor-library handle state in VRAM; these allocations are outside the Tensor host pool.
Model loading checks its planned allocation peak before pinning weights. Decode graphs and the inference worker use host-backed pools as well. The host allocator caps new cache segments; existing segments and registered I/O/message buffers share the host budget.
`--host-alloc` conflicts with `--host-offload`, `--max-disk-offload`, `--offload-ratio`, active `--device-map` placement and MoE LRU settings, including an explicit zero host-offload target.
Explicit command-line allocation/offload choices override conflicting recipe defaults. `--no-host-alloc` disables a recipe's allocator default.

`--max-disk-offload` caps expert weights offloaded to disk. Placement uses host and disk budgets only when GPU memory is insufficient; a fitting model remains on the GPU. Exceeding the ceiling is an error.

GPU, host, and disk limits accept binary shorthand such as `10G` for `10GiB`. Use `10GB` to specify a decimal capacity.

```bash
snowllm MODEL --max-gpu-mem 64GiB --max-host-mem 16GiB --max-disk-offload 32GiB
```

A fixed slot count must also fit any configured disk ceiling. The previous spelling `--moe-cache-experts` remains available. Where the requested budget allows it, `auto` keeps gate/up resident. DeepSeek V4 non-VQ also accepts fewer slots than top-k.

Memory ceilings are limits, not allocation targets. Context defaults to 409600 tokens and prefill chunks to 8192 tokens; recipes may provide explicit defaults. The CLI does not calculate or replace context, utilization or an explicit offload ratio. Automatic placement uses GPU, then explicitly enabled host/disk budgets without changing the workload. See [memory management](../guides/memory-management.md).

KV capacity is shared across all requests and defaults to the configured `--max-model-len` token count, with model-specific state/window layouts. Concurrency does not multiply this capacity. Each request is capped at the smaller of the shared capacity and the model's supported context limit. An explicit `--num-kv-blocks` overrides the pool size. Prefix checkpoint space is based on the workload-sized cache rather than spare VRAM. Raising a ceiling does not expand either cache to fill the device. An insufficient budget produces an error instead of reducing context or chunk size.

```bash
snowllm MODEL --max-gpu-mem 0.8 --max-host-mem 0.5
snowllm MODEL --max-gpu-mem 16GiB --max-host-mem 8GiB
snowllm MODEL --host-alloc --max-host-mem 16GiB
```

A bare number is a fraction in `(0, 1]`; capacities require units, such as `20GB` or `20GiB` (GB = 10⁹ bytes, GiB = 2³⁰ bytes). Disk limits accept capacities only. Existing GPU occupancy is deducted from the GPU ceiling. The host ceiling bounds planned mapped/pinned buffers and I/O staging, subject to available RAM; it is not a process RSS limit. Explicit CLI budgets override recipe budgets. The Web UI GPU memory limit accepts the same fraction or capacity syntax.

These limits guide placement. The planner budgets for driver and graph costs, and available memory can change during startup. The default GPU path reserves the shared workspace before reading target weights. See [Memory management](../guides/memory-management.md) for the two peak estimates. `--gpu-memory-utilization` remains a hidden alias for the fraction form of `--max-gpu-mem`. The old `--gpu-memory-limit` and coupled capacity solver have been removed.

## Throughput

| Option | Default | Description |
| --- | --- | --- |
| `--num-spec` / `--num-speculative-tokens` | `2` | MTP draft tokens per step, or the cap with `--mtp-adaptive`. Use `0` to disable MTP. |
| `--mtp-adaptive` | Off | Adjust native MTP depth on Qwen3.6, Qwen3.8 and GLM-5.3-Flash from target verification feedback. Set the cap with `--num-spec` (positive integer). |
| `--mtp-head-shortlist` | Off | Screen greedy MTP drafts and rescore candidates with the original weights. The flag alone keeps Q4. See [supported models and memory costs](./models#mtp-head-shortlist). |
| `--mtp-head-shortlist-quant` | `q4` | With screening enabled, choose `q4` (128 candidates) or `q2` (512 candidates). Q2 requires compatible kernels and a [supported GGUF head](./models#mtp-head-shortlist). GLM-5.3-Flash supports Q2 screening only. |
| `--mtp-prompt-lookup` | Off | Reuse matching request text and tool results as target-verified drafts. |
| `--spec-tool-draft` | Off | With adaptive speculation, draft native tool-call markup or tokens determined by the tool schema. The target verifies every proposed token. |
| `--mtp-head FILE` | Automatic | Select a separate GGUF MTP head. Requires positive `--num-spec` and no `--dflash`. |
| `--dflash` | Unset | DFlash or DSpark draft file or directory. A Safetensors draft needs `config.json` next to it. Replaces MTP and shares the memory budget. |
| `--dflash-block` | `0` | DFlash/DFlash2 block size, including the anchor. Omit to use the recipe setting. Set `0` for 8 (DSpark uses its checkpoint size). |
| `--dflash-adaptive` | Off | Adjust verification width each step for DFlash, DFlash2 and Inkling DSpark, up to `--dflash-block`. |
| `--dflash-p-min` | `0.0` | DSpark confidence threshold; 0 disables early stopping. |
| `--kv-cache-dtype` | `bf16` | `bf16` and `auto` use BF16. Qwen3.8-Flash-Next and Qwen4-35B-A3B also accept experimental `int8` and `nvfp4` for [QSA caches](../guides/performance#long-contexts). INT8 support on other models varies. |
| `--max-num-batched-tokens` | `8192` | Fixed prefill chunk size, e.g. `2k`. See [tuning](../guides/performance#prefill-chunk-size). |
| `--batch-prefill` | Off | Batch fresh prompts; requires --num-spec 0, may change output. |
| `--mtp-window` | `0` | Recent tokens visible to MTP; 0 uses full context. |
| `--mtp-sinks` | `64` | Leading tokens retained with --mtp-window. |

For batches of two or more requests, startup captures speculative graphs for up to seven draft tokens per request (eight target verification rows including the anchor). Single-request capture follows the configured depth. Startup captures planned target graphs before optional draft graphs. If the budget runs out during target capture, startup fails. Shapes outside the capture plan and uncaptured draft steps run eagerly. Use `--enforce-eager` to disable graphs.

## Multimodal

| Option | Default | Description |
| --- | --- | --- |
| `--limit-mm-per-prompt` | `4` | Images one request may carry. |
| `--vision-head FILE` | Recipe selection or automatic | Select a GGUF projector, or use `none` for text-only inference. |
| `--processor-dir DIR` | Model directory | Read `preprocessor_config.json` and `video_preprocessor_config.json` for a GGUF model from this directory. |
| `--vision-placement {auto,gpu,disk}` | `auto` | Place the selected visual encoder on the GPU or stream its packed weights from disk during image encoding. Auto streams chat projectors and keeps the MinerU encoder on the GPU. |
| `--allow-image-urls` | Off | Allow fetching HTTP(S) images; data URLs always work. |

## Diagnostics

| Option | Default | Description |
| --- | --- | --- |
| `--version` | — | Show the installed version and exit. |
| `--enforce-eager` | Off | Disable GPU graph execution. |
| `--enable-profiler` | Off | Enable torch profiling controlled by `POST /start_profile` and `POST /stop_profile`; does not start recording at startup. |
| `--profiler-dir` | `SNOWLLM_TORCH_PROFILER_DIR` or `~/.cache/snowllm/profiler` | Trace output directory; use with `--enable-profiler`. |
| `--stats-interval` | `10.0` | Seconds between throughput logs; 0 disables logs. |
| `--stats-exact` | Off | Synchronize each step for GPU timing; slows inference. |

For compatibility, `--profile-dir DIR` and a nonempty `SNOWLLM_TORCH_PROFILER_DIR`
also enable profiling endpoints. See the [curl profiling example](../integrations/http-api#profiling).

## Expert disk cache

Set `SNOWLLM_MOE_CACHE_DIRS` to one or more directories when using
`--disk-offload-gpu-cache-experts` or `--max-disk-offload`. Separate directories with `:` on Linux or `;` on Windows:

::: code-group

```bash [Bash]
export SNOWLLM_MOE_CACHE_DIRS=/disk-a/snowllm-experts:/disk-b/snowllm-experts
```

```powershell [PowerShell]
$env:SNOWLLM_MOE_CACHE_DIRS = 'D:\SnowLLM\moe;E:\SnowLLM\moe'
```

:::

At load time, standard experts are written to process-private temporary files under `~/.cache/snowllm/experts` or the configured directories, distributed by layer. Allow disk space for all routed experts of each cached layer in the selected mode. VQ reads directly from the original GGUF, including split files.

**DeepSeek V4 non-VQ persistent striped cache**. Setting the directories for this model selects the following compatibility path.

Missing records are built from GGUF on first use. Later loads reuse the pre-shuffled quantized
planes, skipping GPU weight shuffling while retaining the final copy into the LRU slot.
Every expert is striped across the directories in 4 KiB-aligned pieces and read through one
batched I/O queue, so a single expert miss can use multiple drives. Directories on the same
physical drive do not add drive bandwidth; speed also depends on the I/O and memory limits.

Files are grouped by layer and projection. Each shard reserves offsets for all experts in that
layer; filesystems without sparse-file support may allocate the entire shard on first use.
Source file identity, geometry, format, layout version and directory order identify the cache.
Interrupted records, missing shards and truncated files are rebuilt. Both `all` and `down` modes
reuse records across different LRU capacities. Unset the variable to read GGUF directly.

In `all` mode, when the routed working set fits in the cache and contains misses, cached routed
experts and resident shared experts execute while missing weights load on a separate stream.
Only the missing experts execute afterward, before reduction in the original expert order.

## Commands

Use `snowllm COMMAND --help` for options specific to each command.

| Command | Purpose |
| --- | --- |
| `webui` | Start the local model management service and browser interface. |
| `pull [RECIPE]` | Download a model. |
| `recipes` | List available recipes. |
| `pi` | Connect Pi to SnowLLM. |
| `load MODEL` | Load a model in the running service. |
| `unload` | Unload the current model. |
| `status` | Show service status. |

See [Web UI](../webui) for model management and [Performance tuning](../guides/performance) for tuning advice.

## Benchmark {#benchmark}

```sh
snowllm bench run --model-id MODEL_ID --isl 1k,8k --osl 256 --reps 4 --warm 1
snowllm bench run --model-id MODEL_ID --workload file-edit --isl 1k,8k
snowllm bench list
snowllm bench show RUN_ID
snowllm bench cancel RUN_ID
snowllm bench export RUN_ID --out result.json
```

Tests models loaded in the Web UI service. `--conc` accepts comma-separated concurrency levels; `--thinking` accepts `auto|on|off`. `--detach` starts a background task; `run --out` exports standard result rows after a successful run. `export --results-only` exports rows instead of the full record. These subcommands accept `--admin-host`, `--admin-port`, `--admin-url` and `--admin-api-key-file`. See [Web UI benchmarks](../webui#benchmark) for defaults, exclusive execution and metrics. The existing `benchmarks/bench_context.py`, `run.sh` and `perf_sweep.sh` entries remain available.

For an ordinary inference server or an external HTTP server, use the packaged standard client directly:

```sh
snowllm bench context --base-url http://127.0.0.1:8000/v1 \
  --model SERVED_NAME --tokenizer /models/example \
  --isl 1024,8192 --osl 256 --reps 4 --warm 1 --out results.json
```

`context` preserves the legacy `benchmarks/bench_context.py` arguments and defaults. It does not manage model loading or reserve the server; ensure the server configuration and request isolation meet your test requirements.
