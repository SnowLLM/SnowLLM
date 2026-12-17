# Disk Offload {#disk-offload}

::: tip Generate a command online or use the Web UI
When model weights exceed the available GPU memory, SnowLLM can keep routed expert weights for MoE models or vision head weights for multimodal models on an SSD and read them into GPU memory as needed.

- **Command line** — Choose a model in the [model catalogue](https://snowllm.dev/recipe/), configure offload and copy the launch command.
- **Web UI** — In the [model loading dialog](./webui), set the GPU memory budget and disk offload limit to offload routed experts as needed. For vision head offload, enable the head and set **Vision weight placement** to **Stream from disk**.
:::

## MoE routed expert offload

For each token, an MoE model uses only a subset of the routed experts in each layer. SnowLLM caches expert weights in GPU memory and reads from the SSD only on a cache miss. When the cache is full, it evicts the least recently used (LRU) expert among those the current computation does not need.

There are two ways to configure routed expert offload. You can set a GPU memory budget and let SnowLLM determine how much to offload, or specify the number of GPU cache slots per layer.

### Set a GPU memory budget

This command sets a GPU memory budget of 64 GiB and lets SnowLLM offload up to 32 GiB of routed expert weights to disk.

```bash
snowllm b/qwen3.8-flash-next:iq4-mtp-adaptive --max-model-len 8192 --max-gpu-mem 64GiB --max-disk-offload 32GiB
```

SnowLLM offloads enough weights to fit the GPU memory budget. If you also set `--max-host-mem`, SnowLLM uses host memory before offloading to disk.

`--max-disk-offload` limits the amount of expert weights offloaded to disk. The expert cache on the SSD can be larger. Once the server is ready, check both values under `runtime_config` in `/health`.

| Field | Meaning |
| --- | --- |
| `disk_offloaded_weight_bytes` | Expert weights offloaded to disk, in bytes |
| `disk_expert_cache_bytes` | Disk space planned for the expert cache on this load, in bytes |

### Set the GPU cache slots per layer

Each slot holds the weights of one expert. Qwen3.8 Flash Next has 512 routed experts per layer. With 384 slots per layer, the GPU can cache 75% of the experts at a time, for an offload ratio of 25%.

```bash
snowllm b/qwen3.8-flash-next:iq4-mtp-adaptive --disk-offload-gpu-cache-experts 384
```

### Layer-specific caching for DeepSeek V4.1 Flash {#v41-expert-cache}

When prefilling a long prompt, the earlier layers of DeepSeek V4.1 Flash process the entire chunk. The later layers process only the final window. The earlier layers typically use more distinct experts, so SnowLLM gives them a larger share of the GPU cache by default.

`--dsv41-expert-cache-ratio` applies only to DeepSeek V4.1 Flash. The default value of `1.2` targets 20% more slots per layer in the first group. Set it to `1` to give each layer the same number of slots.

For example, suppose you offload the routed experts in layers 6–29 of 1214 IQ1_S with a GPU cache budget of 222 slots per layer. Here is how SnowLLM divides that budget.

| Allocation | Slots per layer, layers 6–19 | Slots per layer, layers 20–29 |
| --- | ---: | ---: |
| Default (`1.2`) | 239 | 198 |
| Uniform (`1`) | 222 | 222 |

SnowLLM adjusts the allocation within the available budget whether it sizes the cache automatically or you specify a slot count. If all offloaded layers belong to the same group, each gets the same number of slots. Check `runtime_config.disk_offload_gpu_cache_by_layer` in `/health` after loading.

Both 1017 VQ and 1214 IQ support decode graphs with disk offload. Check whether `graph_replays` in `/health` increases during generation.

### SSD cache for DeepSeek V4.1 Flash 1214

The [IQ1_S and IQ1_M presets](./reference/models#limitations) both carry the **(disk offload)** label and enable adaptive DSpark and streamed BF16 vision by default. Before loading a model in the Web UI, click **?** next to **Disk offload limit** to see how much extra space to reserve.

The set of experts in GPU memory changes as requests arrive. To let the GPU load any expert on demand, SnowLLM keeps a copy of **all routed experts in each offloaded layer** on the SSD. The cache includes experts that are currently in GPU memory.

The table shows estimated disk usage with automatic offload on a 96 GiB GPU. Both presets set the GPU memory limit to 97%, the host weight budget to 10 GiB and the disk offload limit to 128 GiB.

| Preset | Expert weights offloaded | Estimated expert cache size | Space to reserve for all layers |
| --- | ---: | ---: | ---: |
| IQ1_S (disk offload) | 24.2 GiB | 97.5 GiB | 108 GiB |
| IQ1_M (disk offload) | 43.6 GiB | 118.2 GiB | 126 GiB |

These figures exclude the original model files. Streamed vision needs about 0.9 GiB of additional cache space. Keep the original GGUF files.

The first load takes longer because SnowLLM converts the expert weights to a format the GPU can use directly. It stores them in `~/.cache/snowllm/experts/snowllm-iq-v1` by default.

When you load the same weights again, SnowLLM reuses the cache and fills in any missing entries. The startup log shows how many experts SnowLLM cached and how many it reused. If the SSD runs out of space or a write fails, loading stops with an error.

### Use multiple SSDs for faster expert reads

One SSD is sufficient. If you have multiple physical NVMe drives, setting one expert cache directory per drive can speed up parallel reads. Multiple directories on the same drive share its bandwidth. SnowLLM distributes the cache as evenly as possible across directories without adjusting for drive speed.

In the Web UI, enter the paths under **Settings → Developer settings → MoE expert cache directories**. Save, then unload all models and reload. On the command line, set `SNOWLLM_MOE_CACHE_DIRS` before starting the model. Separate paths with a colon on Linux or a semicolon on Windows.

::: code-group

```bash [Linux]
export SNOWLLM_MOE_CACHE_DIRS=/mnt/ssd1/snowllm/experts:/mnt/ssd2/snowllm/experts
```

```powershell [Windows PowerShell]
$env:SNOWLLM_MOE_CACHE_DIRS = 'D:\SnowLLM\experts;E:\SnowLLM\experts'
```

:::

If you change directories, existing cache files stay in their original location.

### How the offload ratio affects performance

We tested Qwen3.8 Flash Next at several expert offload ratios to compare peak GPU memory usage, prefill throughput and decode throughput.

| Test parameter | Configuration |
| --- | --- |
| GPU | AMD Radeon 8060S |
| Expert cache | One PCIe 4.0 SSD |
| Model | Qwen3.8 Flash Next |
| Weight quantization | UD-IQ4_XS (Unsloth Dynamic v3.1) for the main model, Q8_0 for the MTP module |
| Expert routing | Each layer selects 10 of 512 routed experts per token (Top-10) |
| Recipe | `b/qwen3.8-flash-next:iq4-mtp-adaptive` (default settings) |
| Workloads | PG-19 and file-edit, one request at a time, one warm-up per workload and configuration |
| Prefill | 8,192 input tokens divided by time to first token for the first request after warm-up |
| Decode | 1,024 input tokens, median throughput over four requests |

From left to right, the curves show 128, 256, 384 and 512 GPU cache slots per layer, corresponding to 75%, 50%, 25% and 0% offload. At 0%, the expert cache was preloaded and recorded no misses during measurement. Crosses mark the baseline with offload disabled, where the model uses resident expert weights directly.

#### Prefill

![PG-19 and file-edit prefill throughput at 8K by peak serving VRAM](/benchmarks/qwen38-disk-offload/prefill.svg)

#### Decode

![PG-19 and file-edit decode throughput at 1K by peak serving VRAM](/benchmarks/qwen38-disk-offload/decode.svg)

## Multimodal vision head offload {#offloading-a-multimodal-vision-head}

With a vision head enabled, use `--vision-placement disk` to keep its large projection weights on disk. SnowLLM reads these weights during image encoding. Text-only requests skip those reads. You can enable vision head offload on its own or together with MoE expert offload.

```bash
snowllm b/qwen3.8-flash-next:iq4-mtp-adaptive:vision=bf16 --max-model-len 8192 --vision-placement disk
```
