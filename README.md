# SnowLLM

A local LLM inference framework, hand-tuned for **AMD Ryzen AI Max** and compatible with other **AMD RDNA 3 / RDNA 3.5 APUs**.

For more information, visit [snowllm.dev](https://snowllm.dev/) ([中文](https://snowllm.dev/?lang=zh_cn)).

We're optimizing `qwen38_flash_next` / `qwen35_moe` performance and improving the Web UI experience. Have a request? Share it in [Discussions](https://github.com/SnowLLM/SnowLLM/discussions).

SnowLLM is fast with:

- Kernels hand-tuned for the Ryzen AI Max series
- Compute precision chosen for what the hardware runs fastest
- Tuned for low-concurrency inference
- Speculative decoding

## Recent News

- **2026-12-22** — Optimized long-context decoding for **Qwen4-35B-A3B** and **Qwen3.8-Flash-Next**. In [Sandbox](https://snowllm.dev/docs/guides/sandbox), `snowllm webui` now installs the Runtime on first use.
- **2026-12-21** — Create [custom model recipes](https://snowllm.dev/docs/guides/custom-models) in the Web UI and stream tool arguments through the API. Try [Sandbox (Preview)](https://snowllm.dev/docs/guides/sandbox) on Linux and Windows.
- **2026-12-17** — **DeepSeek V4.1 Flash 1214** now supports [Unsloth’s 1-bit GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) with adaptive DSpark and streamed vision. (Plan for 192 GiB of system RAM or enable [disk offload](https://snowllm.dev/docs/disk-offload), preferably with two NVMe SSDs.)
- **2026-12-04** — **Qwen4-35B-A3B** and **Gemma 4 26B-A4B IT** support image input and adaptive MTP. Qwen4 decodes PG-19 at **64.8 tok/s** with 32K input on Ryzen AI Max+ 395. [Benchmarks](https://snowllm.dev/benchmark/?model=Qwen4-35B-A3B%20UD-Q4_K_M#benchmarks).
- **2026-11-30** — Choose model weights, a draft model and a vision head in the Web UI.
- **2026-11-25** — **Inkling 2 Mini** Q4 and Q8 now use adaptive DSpark with prompt lookup.
- **2026-11-24** — **MiniCPM-V 4.7** long-context benchmarks were corrected after a BF16 verification bug. [Measurements](https://snowllm.dev/docs/development/benchmarks#radeon-780m).
- **2026-11-23** — **Qwen3.8-Flash-Next UD3.1** can draft up to seven tokens per step with adaptive MTP.
- **2026-11-20** — Faster prefill for **Qwen3.8-Flash-Next** and **Qwen3.5 MoE**. Run PG-19 benchmarks from the Web UI.
- **2026-11-10** — Serve multiple models at one API endpoint. Parse documents with **MinerU**.
- **2026-10-29** — **MiniCPM-V 4.7 on Ryzen 9 7940HS (RDNA 3)**: 132K context capacity on a 32 GiB Windows machine. [Benchmarks](https://snowllm.dev/docs/development/benchmarks#radeon-780m).
- **2026-10-26** — **DeepSeek V4.1 Flash support**, including embedded DSpark decoding.
- **2026-10-21** — **MiniCPM-V 4.7 support** with adaptive DSpark: **63.7 tok/s at 8K input** on Ryzen AI Max+ 395.
- **2026-10-19** — **GLM-5.3-Flash support**: **26.8 tok/s at 220K input**, **4.3×** llama.cpp decode throughput, on Ryzen AI Max+ 395.
- **2026-10-12** — **Local Web UI** for model management and chat.

## Demo

https://github.com/user-attachments/assets/fa191709-bca4-4caa-a5ed-9a0ef290a76b

SnowLLM vs. llama.cpp on a single Ryzen AI Max+ 395, both driven through [pi.dev](https://pi.dev) on nginx log triage task, running Qwen3.6 35B A3B with a **2.4x** speedup!

<sub>[Qwen3.6-35B-A3B UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) GGUF for both, on the same hardware, one engine at a time.</sub>

## Support Matrix

Each rate pair is **prefill / decode** in tok/s at the indicated input length (1K = 1,024 tokens). PG-19 summarizes a passage. File Edit renames a symbol in one turn. A dash marks a workload or length without a reported result for that configuration.

| Model | Weights | Speculative decoding | System RAM | GPU | 8K PG-19 | 8K File Edit | 220K PG-19 | 220K File Edit |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.8-Flash-Next | UD3.1 UD-IQ4_XS | Adaptive MTP (up to 7) | 128 GiB | Radeon 8060S | 1,917.6 / 50.36 | 2,054.7 / 84.49 | 1,865.3 / 45.21 | 1,838.6 / 78.10 |
| Qwen3.8-Flash-Next | UD3.1 UD-Q3_K_XL | Adaptive MTP (up to 7) | 128 GiB | Radeon 8060S | 1,973.6 / 52.05 | 2,091.7 / 86.75 | 1,847.9 / 45.60 | 1,848.6 / 79.83 |
| Qwen4-35B-A3B | UD-Q4_K_M | Adaptive MTP (up to 31) | 64 GiB* | Radeon 8060S | 3,002.3 / 64.78 | 2,923.4 / 195.94 | 2,551.8 / 59.31 | 2,542.7 / 172.18 |
| MiniCPM-V 4.7 35B-A3B | Q4_K_M | Adaptive DSpark block 8 | 64 GiB | Radeon 8060S | 4,143.9 / 73.93 | 4,277.8 / 205.47 | 1,313.3 / 42.73 | 1,312.9 / 105.48 |
| Inkling 2 Mini | UD-Q8_K_XL | Adaptive DSpark block 8 + prompt lookup | 64 GiB* | Radeon 8060S | 1,952.3 / 42.42 | 1,928.1 / 98.40 | 702.7 / 20.78 | 700.8 / 44.42 |
| MiniCPM-V 4.7 35B-A3B | mix_q3gud_im | Adaptive DSpark block 8 | 32 GiB | Radeon 780M | 1,186.2 / 28.35 | 1,174.6 / 73.20 | — | — |
| Inkling 2 Mini | UD-Q4_K_M | Adaptive DSpark block 8 + prompt lookup | 32 GiB | Radeon 780M | 617.6 / 18.86 | 614.8 / 35.20 | — | — |
| LFM2.5-8B-A1B | Q4_K_M | DSpark block 9 | 16 GiB* | Radeon 780M | 1,269.4 / 43.38 | — | — | — |
| DeepSeek-V4.1-Flash | VQ + Q4_K | Adaptive DSpark block 5 | 128 GiB (Linux), 192 GiB (Windows) | Radeon 8060S | 875.3 / 22.33 | 913.8 / 41.56 | 763.5 / 19.78 | 787.4 / 37.83 |
| GLM-5.3-Flash | UD-IQ2_XXS | Adaptive MTP (up to 2) | 128 GiB | Radeon 8060S | 546.5 / 25.29 | 548.1 / 31.90 | 497.7 / 26.79 | 496.8 / 29.89 |
| DeepSeek-V4-Flash | IQ2_XXS | Adaptive DSpark block 5 | 128 GiB | Radeon 8060S | 878.0 / 25.74 | 872.0 / 46.91 | 638.5 / 21.86 | 651.7 / 38.33 |
| Qwen3.6-35B-A3B | UD-Q4_K_XL | MTP k=2 | 64 GiB | Radeon 8060S | 3,806.5 / 83.84 | — | 1,244.0 / 33.59 | — |
| Qwen3.6-35B-A3B | UD-Q4_K_XL | DFlash block 8 | 64 GiB | Radeon 8060S | 4,325.6 / 76.36 | 4,219.5 / 206.28 | 1,310.0 / 37.14 | — |

The GLM and DeepSeek measurements used Linux, 8,192-token prefill chunks, a 16 GiB host weight budget and zero disk-offloaded expert weights. The V4.1 run used a 226,304-token context and a 96 GiB GPU budget. [Placement settings](docs/guides/memory-management.md)

At **32K input**, Qwen3.8-Flash-Next UD3.1 UD-IQ4_XS on the 8060S reached **1,982.9 / 49.61 tok/s** on PG-19 and **1,990.8 / 85.03 tok/s** on File Edit. On the same GPU, Qwen4 with adaptive MTP reached **2,837.5 / 64.83 tok/s** on PG-19 and **2,849.3 / 188.43 tok/s** on File Edit.

File Edit output caps were 1,024 tokens for Qwen3.8, Qwen4, Inkling and MiniCPM. The Qwen3.6 File Edit control used 256 tokens. On the 780M, both MiniCPM workloads used GPU-first weight placement with a 5.25 GiB host budget.

\* Qwen4 is recommended for 64 GiB systems. Its measurements used a 128 GiB machine. Inkling Q8’s 64 GiB tier is estimated from the 128 GiB Ryzen AI Max+ 395 run (39.1 GiB of GPU tensors at 220K context). LFM’s 16 GiB tier is estimated for a single 8K request (about 6.6 GiB of device memory). The Ryzen 9 7940HS test machine had 32 GiB of RAM.

[Benchmark measurements (CSV)](web/benchmark/recommendations.csv) · [Benchmark charts](https://snowllm.dev/benchmark/) · [Supported models](docs/reference/models.md).

## Requirements

- Linux or Windows 11, an AMD Ryzen APU with [RDNA 3 or RDNA 3.5 graphics](https://snowllm.dev/docs/getting-started/installation#choose-your-apu-target). WSL2 works;
  ROCm reaches the GPU there through `/dev/dxg`, so set it up with
  [AMD's WSL guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installryz/wsl/howto_wsl.html)
  first
- ROCm **7.x**.
- Python **3.10 – 3.14**, and ROCm builds of torch and torchvision — see below.

## Install

```sh
curl -fsSL https://snowllm.dev/install.sh | sh
```

The default channel is Stable. For Dev:

```sh
curl -fsSL https://snowllm.dev/install.sh | sh -s -- --channel dev
```

- Checks the machine before downloading anything: GPU, driver access, Python, disk, network
- Installs into `~/.local/share/snowllm`, links `snowllm` into `~/.local/bin`
- Re-run the same command to upgrade; use `--channel stable` to switch back to Stable, or `--uninstall` to remove

Or do it by hand — torch and torchvision must come from AMD's index:

```sh
# https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html
pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ \
    "torch[device-gfx1151]==2.12.0+rocm7.14.0" \
    "torchvision==0.27.0+rocm7.14.0"
python -m pip install --upgrade snowllm
```

For Dev, use `python -m pip install --upgrade --pre snowllm` instead.
See [switching channels with pip](docs/getting-started/installation.md#change-channels-with-pip).

The SnowLLM container image includes Python and ROCm PyTorch for all five GPU targets.
Follow the [Docker installation guide](https://snowllm.dev/docs/getting-started/installation#container) to choose a SnowLLM version and start the Web UI.

### Working from a checkout

The native package lives in `src/snowllm/`. With the matching PyTorch and kernel dependencies installed, run `python -m pip install -e .` from the repository root for development. To run tests directly from the checkout, `scripts/run-tests.sh` sets `PYTHONPATH` for you.

The optional [sandbox launcher](sandbox/README.md) lives in `src/snowllm_sandbox/`. Install it with `python -m pip install ./sandbox` in a separate environment. The standard-library modules used by both packages live in `src/snowllm_common/`. Each wheel includes its own copy under its own package name. The launcher allowlist is in `sandbox/backend.py`.

## Integrations

| API | Endpoint |
| --- | --- |
| OpenAI Chat Completions | `http://127.0.0.1:8000/v1/chat/completions` |
| OpenAI Responses | `http://127.0.0.1:8000/v1/responses` |
| Anthropic Messages | `http://127.0.0.1:8000/v1/messages` |

To connect [Pi](https://pi.dev), load a model in the Web UI. Open **Settings → Client configuration templates**, choose **Pi**, and merge the copied configuration into `~/.pi/agent/models.json`.

## Web UI

Start the Web UI to download models, load or switch checkpoints, chat, and monitor
inference through a local Web UI:

```sh
snowllm webui                 # opens the Web UI at http://127.0.0.1:8001
snowllm webui --no-browser    # terminal / headless use
```

The inference API stays at `http://127.0.0.1:8000` across model switches.
You can also manage models from another terminal:

```sh
snowllm load qwen3.6-35b-a3b-fp8 --max-model-len 32k
snowllm status
snowllm unload
```

See [the Web UI guide](docs/webui.md) for configuration overrides, CLI commands,
monitoring, and Web UI details.

## Get a model

A recipe is one model at one precision. `snowllm pull` fetches it:

```sh
snowllm recipes
snowllm pull qwen3.8-flash-next-q3-k-xl
```

- Fetches over several connections at once, and resumes where it stopped
- Checks every file against the sha256 the repository publishes
- A recipe that wants a newer snowllm downloads anyway and says which version it wants

Checkpoints live in `~/models` by default. Set `models_dir` in the JSON configuration
or override it with `SNOWLLM_MODELS`. `snowllm <recipe>` looks there;
`snowllm pull --dir PATH` selects a different download directory.

| Env                    | What it does                                          |
| ---------------------- | ----------------------------------------------------- |
| `SNOWLLM_MODELS`       | checkpoint directory (`~/models`)                     |
| `HF_ENDPOINT`          | mirror to fetch from                                  |
| `HF_TOKEN`             | token for gated repositories                         |

Use `--bundle` to read recipes shipped with SnowLLM instead of fetching the online catalogue:

```sh
snowllm recipes --bundle
snowllm pull qwen3.8-flash-next-q3-k-xl --bundle
```

## Run

```sh
snowllm qwen3.8-flash-next-q3-k-xl
snowllm ~/models/Qwen3.8-Flash-Next-UD-Q3_K_XL
snowllm qwen3.8-flash-next-q3-k-xl --bundle
```

Common flags (`snowllm --help` lists every option):

| Flag                       | What it does                                                 |
| -------------------------- | ------------------------------------------------------------ |
| `--host` `--port`          | Where the OpenAI-compatible API listens. `127.0.0.1:8000` by default — loopback, so reaching it from another machine takes `--host 0.0.0.0`. |
| `--max-num-seqs`           | Maximum concurrent requests, up to 256. |
| `--max-model-len`          | Context length, e.g. `32k`. A per-request ceiling, not a reservation: the KV pool is shared, and a request that outgrows it is preempted and re-prefilled. |
| `--max-gpu-mem` | GPU memory ceiling: a fraction (default `0.9`) or capacity (`20GB`, `20GiB`). Caches do not expand to fill unused memory. |
| `--max-host-mem` | Host buffer ceiling as a RAM fraction or capacity; explicitly enables automatic host weight offload. |
| `--max-disk-offload` | Maximum expert weights automatically offloaded to disk, currently supported only for DeepSeek V4 Flash GGUF. |
| `--prefix-memory-ratio`    | Prefix snapshot budget as a fraction of base cache memory (`0.08` by default, `0` to disable). |
| `--max-num-batched-tokens` | Prefill chunk size, e.g. `8k`. The default is a fixed `2048` tokens. |
| `--num-spec`               | MTP draft tokens per step (`2` by default, `0` to disable). |
| `--dflash`                 | Path to a DFlash or DSpark draft checkpoint, replacing MTP. |
| `--device-map`             | Offload model weights to host RAM; see the [memory placement options](docs/reference/cli.md#capacity). |
| `--kv-cache-dtype`         | `bf16` (default) or experimental `int8`. INT8 supports Qwen3.6-27B, Qwen3.6-35B-A3B, Qwen3.8-27B and MiniCPM-V 4.7 35B-A3B. |
| `--limit-mm-per-prompt`    | Images one request may carry.                                |

## Roadmap

- More models
- Tensor parallelism at any degree
- NPU/GPU co-working prefill
- Native INT4 quantization

## Questions

Ask in [Discussions](https://github.com/SnowLLM/SnowLLM/discussions). Hardware reports from the rest of the
Ryzen AI Max 300 and 400 series and other RDNA 3 / RDNA 3.5 APUs are especially useful.

## License

- SnowLLM: [Apache-2.0](LICENSE)
- SnowLLM-Kernels: All rights reserved
