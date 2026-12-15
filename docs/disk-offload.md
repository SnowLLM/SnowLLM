# Disk Offload {#disk-offload}

::: tip Generate a command online or use the Web UI
When model weights exceed the available GPU memory, SnowLLM can keep routed expert weights for MoE models or vision head weights for multimodal models on an SSD and read them into GPU memory as needed.

- **Command line** — Choose a model in the [model catalogue](https://snowllm.dev/recipe/), configure offload and copy the launch command.
- **Web UI** — In the [model loading dialog](./webui), set the GPU memory budget and disk offload limit to offload routed experts as needed. For vision head offload, enable the head and set **Vision weight placement** to **Stream from disk**.
:::

## MoE routed expert offload

SnowLLM can offload routed expert weights to disk and cache a subset in GPU memory. During inference, it loads weights on demand. When the cache is full, it evicts the least recently used (LRU) expert among those the current computation does not need.

There are two ways to configure routed expert offload. You can set a GPU memory budget and let SnowLLM determine how much to offload, or specify the number of GPU cache slots per layer.

### Set a GPU memory budget

Set a GPU memory budget and a ceiling on the expert weights SnowLLM can offload. This example gives the GPU a 64 GiB budget and allows up to 32 GiB of routed expert weights on disk.

```bash
snowllm b/qwen3.8-flash-next:iq4-mtp-adaptive --max-model-len 8192 --max-gpu-mem 64GiB --max-disk-offload 32GiB
```

SnowLLM chooses how much to offload based on the memory shortfall. Once the server is ready, check `runtime_config.disk_offloaded_weight_bytes` in `/health`.

### Set the GPU cache slots per layer

For example, Qwen3.8 Flash Next has 512 routed experts per layer. The following command sets 384 GPU cache slots per layer, enough to cache 75% of the experts at a time and offload the remaining 25%.

```bash
snowllm b/qwen3.8-flash-next:iq4-mtp-adaptive --disk-offload-gpu-cache-experts 384
```

### Use multiple SSDs for faster expert reads

SnowLLM can offload routed expert weights across multiple SSDs. It assumes equal read speeds and distributes weights as evenly as possible across cache directories, without adjusting the split for actual drive speeds.

For example, with two SSDs, specify one cache directory on each drive. Set `SNOWLLM_MOE_CACHE_DIRS` before starting the model. Separate paths with a colon on Linux or a semicolon on Windows.

::: code-group

```bash [Linux]
export SNOWLLM_MOE_CACHE_DIRS=/mnt/ssd1/snowllm/experts:/mnt/ssd2/snowllm/experts
```

```powershell [Windows PowerShell]
$env:SNOWLLM_MOE_CACHE_DIRS = 'D:\SnowLLM\experts;E:\SnowLLM\experts'
```

:::

You can also set the expert cache directories in the Web UI.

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
