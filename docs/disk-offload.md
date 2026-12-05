# Disk Offload {#disk-offload}

::: tip Generate a command online or use the Web UI
When model weights exceed the available GPU memory, SnowLLM can keep routed expert weights for MoE models or vision head weights for multimodal models on an SSD and read them into GPU memory as needed.

- **Command line** — Choose a model in the [model catalogue](https://snowllm.dev/recipe/), configure offload and copy the launch command.
- **Web UI** — In the [model loading dialog](./webui), set the GPU memory budget and disk offload limit to offload routed experts as needed. For vision head offload, enable the head and set **Vision weight placement** to **Stream from disk**.
:::

## MoE routed expert offload

SnowLLM loads routed expert weights from SSD into each layer’s GPU cache on demand, evicting the least recently used (LRU) expert outside the current computation when the cache is full.

Models with routed expert disk offload include Qwen MoE, Gemma 4 26B-A4B IT, MiniCPM-V 4.7, GLM-5.3-Flash, DeepSeek V4/V4.1, Inkling 2 Mini and LFM2.5-8B-A1B. Gemma 4 requires a SnowLLM-Kernels build with support for its expert offload.

### Set a GPU memory budget

Set a GPU memory budget and a ceiling on the expert weights SnowLLM can offload. This example gives the GPU a 64 GiB budget and allows up to 32 GiB of routed expert weights on disk.

```bash
snowllm b/qwen3.8-flash-next:iq4-mtp-adaptive --max-model-len 8192 --max-gpu-mem 64GiB --max-disk-offload 32GiB
```

SnowLLM chooses how much to offload based on the memory shortfall. Once the server is ready, check `runtime_config.disk_offloaded_weight_bytes` in `/health`. A positive value gives the number of expert weight bytes offloaded. If the model fits within the budget, the value is zero.

### Set the GPU cache slots per layer

Qwen3.8 Flash Next has 512 routed experts per layer. Keeping 384 GPU cache slots per layer gives the 25% offload ratio shown in the charts below.

```bash
snowllm b/qwen3.8-flash-next:iq4-mtp-adaptive --disk-offload-gpu-cache-experts 384
```

### Use multiple SSDs for faster expert reads

Before starting the server, set `SNOWLLM_MOE_CACHE_DIRS` to writable cache directories on separate **physical SSDs**. Separate the paths with a colon on Linux or a semicolon on Windows, then run the launch command above in the same shell.

::: code-group

```bash [Linux]
export SNOWLLM_MOE_CACHE_DIRS=/mnt/ssd1/snowllm/experts:/mnt/ssd2/snowllm/experts
```

```powershell [Windows PowerShell]
$env:SNOWLLM_MOE_CACHE_DIRS = 'D:\SnowLLM\experts;E:\SnowLLM\experts'
```

:::

Qwen MoE and Gemma 4 place each layer's cache file in one directory, cycling through the directories so that different drives serve different layers. The persistent cache for non-VQ DeepSeek V4 stripes each expert record across the drives, allowing parallel reads even for a single cache miss. The VQ path reads directly from the original GGUF shards on the drives that hold them.

Multiple SSDs can increase available read bandwidth when expert reads limit throughput. The gain depends on the backend and cache hit rate.

In the Web UI, enter the same path list under **Settings → Developer settings → MoE expert cache directories** and save. Unload all models and reload to apply it. An environment value supplied when starting the Web UI takes precedence.

### How the offload ratio affects performance

Qwen3.8 Flash Next has 512 routed experts per layer. On PG-19, reducing the active expert cache from 512 to 384 slots per layer (25% offload) lowered peak serving VRAM from **81.5 GiB to 67.2 GiB**. Prefill fell from 1,200 to 449 tok/s and decode from 45.2 to 41.9 tok/s.

**Test configuration**　Radeon 8060S, single PCIe 4.0 SSD. The default `b/qwen3.8-flash-next:iq4-mtp-adaptive` recipe uses a 409,600-token context, four request slots, adaptive MTP and prefix caching enabled at a ratio of 0.08. Both PG-19 and file-edit used one request at a time with 1,024 input tokens. The local kernel build processes mixed-quantization experts in a full prefill batch.

**0% offload comparison**　Both runs kept all experts in GPU memory. The standard runtime uses resident weights directly when all 512 experts per layer fit. To measure the cache mechanism itself, a benchmark build kept the cache path active and filled every slot before timing. Both workloads recorded zero expert cache misses during measurement.

| Expert offload | Workload | Peak VRAM (GiB) | Prefill (tok/s) | Decode (tok/s) |
| --- | --- | ---: | ---: | ---: |
| Disabled | PG-19 | 81.58 | 1,307 | 50.2 |
| Enabled | PG-19 | 81.51 | 1,200 | 45.2 |
| Disabled | file-edit | 81.58 | 1,293 | 100.1 |
| Enabled | file-edit | 81.51 | 1,210 | 89.5 |

#### Prefill

![PG-19 and file-edit prefill throughput by serving VRAM](/benchmarks/qwen38-disk-offload/prefill.svg)

#### Decode

![PG-19 and file-edit decode throughput by serving VRAM](/benchmarks/qwen38-disk-offload/decode.svg)

The horizontal axis shows peak serving VRAM, sampled every 0.2 seconds after subtracting device usage before startup. From left to right, the connected points show 75%, 50%, 25% and 0% offload with the expert cache active. Crosses mark the separate baseline with expert offload disabled. Each workload had one warm-up and four retained requests per configuration. Prefill is the input length divided by time to first token for the first retained request. Decode is the median throughput across the four requests. The benchmark process group had a 16 GiB host memory limit. Some runs triggered memory reclaim.

<a href="./benchmarks/qwen38-disk-offload/curve.csv" download>Download chart data (CSV)</a> · [Configure disk offload](./guides/memory-management#disk-weight-offload)

## Multimodal vision head offload {#offloading-a-multimodal-vision-head}

With a vision head enabled, use `--vision-placement disk` to keep its large projection weights on disk. SnowLLM reads these weights during image encoding. Text-only requests skip those reads. You can enable vision head offload on its own or together with MoE expert offload.

```bash
snowllm b/qwen3.8-flash-next:iq4-mtp-adaptive:vision=bf16 --max-model-len 8192 --vision-placement disk
```
