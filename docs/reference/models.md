<script setup>
import ModelRecipes from './ModelRecipes.vue'
</script>

# Supported models {#supported-models}

The list follows the bundled v3 recipes. Expand **Presets** for recipe IDs. **Bundle only** models are not in the online recipe feed. Image input is supported by at least one configuration and may require selecting a vision head. See the [model catalogue](https://snowllm.dev/recipe/) for more options and [benchmarks](https://snowllm.dev/benchmark/) for measured speed.

## Model list {#models}

<ModelRecipes />

## Limitations {#limitations}

| Model | Notes |
| --- | --- |
| Qwen4-35B-A3B | The bundled recipe `b/qwen4-35b-a3b` loads Unsloth UD-Q4_K_M and the BF16 image projector with a Qwen4-capable SnowLLM-Kernels build. It inherits the engine’s context, concurrency and prefill settings. Keep both GGUF shards on a local SSD for on-demand PLE reads. The recommended preset uses the checkpoint’s adaptive MTP head. At 8K input on Radeon 8060S, decode with adaptive MTP reached 64.78 tok/s on PG-19 and 195.94 on file-edit, compared with 54.67 and 55.70 with speculation disabled. It can verify up to 31 copied tokens per round and generate up to 7 learned proposals. Use `--num-spec 7` to reduce state snapshot memory. The optional `b/qwen4-35b-a3b:ud-q4-k-m:mtp-adaptive-shortlist` recipe adds 273 MiB of resident weights. At startup it derives a Q4_K projection from the bundled Q8_0 output head. The drafter uses it to select candidates and scores them again with Q8_0. Target verification and sampling use the full Q8_0 vocabulary. The official FP8 safetensors use the bundled BF16 vision tower and read FP8 PLE rows from disk. The `b/qwen4-35b-a3b:fp8:mtp-adaptive` preset requires a kernel library that supports FP8 routed experts with a separate BF16 shared expert. For long contexts, `b/qwen4-35b-a3b:ud-q4-k-m:mtp-adaptive-nvfp4-kv` reduces each 256-element QSA key or value from the default 512 BF16 bytes to 144 bytes. The indexer uses BF16. |
| Qwen3.8-Flash-Next | Keep the PLE lookup tables on a local SSD for on-demand reads. When you select DSpark, the recipe enables adaptive verification so that the scheduler can use the draft’s confidence head and tool-call drafting. The checkpoint proposes up to seven tokens per round. |
| DeepSeek V4 / V4.1 | V4 serves text. V4.1 Flash 1017 accepts images with the BF16 vision head included in the download. Keep its matching Engram tables on a local SSD. |
| DeepSeek V4.1 Flash 1214 | Both **(disk offload)** presets enable adaptive DSpark and streamed BF16 vision. Choose `b/deepseek-v4.1-flash-1214:ud-iq1-s-dspark-adaptive` or `b/deepseek-v4.1-flash-1214:ud-iq1-m-dspark-adaptive` (default). Append `:vision=none` to omit vision. Both allow one request, 97% GPU memory, 10 GiB of host weights and 128 GiB of disk offload. Beyond the downloads, reserve up to 108 GiB (S) or 126 GiB (M) for expert caching and about 0.9 GiB for vision. |
| GLM-5.3-Flash | Select the BF16 vision head to accept images. The recipes default to text. |
| Gemma 4 26B-A4B IT | Loading `b/gemma-4-26b-a4b-it` selects text inference with the separate Q8_0 adaptive MTP assistant (about 440 MiB). Context, concurrency and prefill chunk size inherit the engine defaults. At 8K input on Radeon 8060S, adaptive MTP with up to 15 draft tokens increased decode from 54.77 to 61.86 tok/s on PG-19 and from 54.77 to 216.50 tok/s on file-edit. Select `:q4-k-m` for plain decode or `:q4-k-m:mtp` for three fixed draft tokens. Append `:vision=bf16` to enable images. With MTP enabled, the scheduler prefills requests individually and batches speculative decode. [Benchmark results](../development/benchmarks) |
| Inkling-2-Mini (GGUF) | The Q4 and Q8 vision recipes accept one or more images through chat `image_url` parts. Text generation uses BF16 KV and supports batched requests. Both DSpark recipes pair Q4_K_M or Q8_K_XL with a Q8_0 draft and enable prompt lookup. For single-request greedy decoding, the draft selects candidate vocabulary tiles and the target adapts its verification width up to eight positions, including the anchor. Sampled drafts use full-vocabulary scores and rejection sampling. For a smaller memory footprint use `--no-dflash-adaptive --dflash-block 4`. |
| MiniCPM-V 4.7 | Single images, multiple images and high-resolution slices are supported. Video and LES expert streaming are not implemented. |
| LFM2.5-8B-A1B | Thinking must stay enabled. Requests that disable it return HTTP 400. |
| MinerU | `mineru-vlm` serves the VLM alone; `mineru` serves the full bundle. See [MinerU integration](../integrations/mineru). |

For Qwen4, send function definitions in `tools` on `POST /v1/chat/completions`. With `tool_choice="auto"`, a model-generated call appears in `choices[0].message.tool_calls`. Qwen4 also accepts `"none"`. See [Tool calling](../integrations/http-api#tool-calling) for forced calls and strict mode. Tool calling works with speculation disabled. By default the WebUI sends no tool definitions. Enable [conversation tools](../webui#chat-tools) per chat.

Gemma 4 uses the tokenizer and chat template embedded in the GGUF. Its thinking control is a switch. Set `reasoning_effort` or `thinking_level` to `none` to disable it. Values from `minimal` through `max` enable the same thought channel. Chat returns that channel in `reasoning_content`. Chat and Responses expose Gemma function calls as structured output, including streaming calls and tool results in subsequent turns.

DeepSeek V4.1 and GLM require SnowLLM-Kernels with 64-wide vision attention. Streaming text MoE experts from disk also requires disk expert operators in that build. GLM uses Pillow and NumPy for image preprocessing. Transparent pixels are composited onto white before resizing.

Inkling 2 Mini, MiniCPM-V 4.7, Qwen vision models, DeepSeek V4.1 and GLM-5.3-Flash default to `--vision-placement disk` when a vision head is loaded. MinerU defaults to GPU placement to reuse its vision graphs. Selecting disk placement streams its Qwen2-VL encoder using eager execution. The document pipeline keeps its own layout and OCR models.

On first load, disk placement packs the visual projections into `$XDG_CACHE_HOME/snowllm/vision` (by default `~/.cache/snowllm/vision`). Allow about 925 MiB of extra disk space for the DeepSeek BF16 head or 1.05 GiB for the GLM F16 head. Subsequent loads reuse the cache. Text requests skip the projections. Image encoding streams them into temporary GPU memory and releases the buffer afterwards. Small parameters such as normalization weights and biases stay resident. Selecting a vision head enables this independently of text expert disk offload.

For image input, select the head in the WebUI or append `:vision=bf16` to a recipe ID for both download and launch, for example `b/glm-5.3-flash:ud-iq2-xxs-mtp:vision=bf16` or `b/deepseek-v4.1-flash-1017:vq-q4-k-none:vision=bf16`. Image tokens share the model context with text. For DeepSeek V4.1 and GLM-5.3-Flash, the startup planner budgets for the largest image allowed by the context and for the embeddings of up to `--limit-mm-per-prompt` images per request. Images from one request are grouped within the vision token budget. The encoder reads each projection once per group and checks workspace and host memory at runtime. Lowering the image count reduces the embedding budget. Reducing the context can also reduce the maximum image size.

Run `snowllm pull b/inkling-2-mini:ud-q4-k-m-vision` for Q4 vision with DSpark, or use `b/inkling-2-mini:ud-q8-k-xl-vision` for Q8. If you already have the text GGUF, place the vision weights (612 MiB) alongside it and restart the server with a SnowLLM runtime and kernel library that support Inkling vision. [Download Unsloth’s mmproj-BF16.gguf](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/mmproj-BF16.gguf)

On the tested Radeon 780M with a 16 GiB dedicated GPU allocation, the Inkling Q4 recipe ran with expert weights mapped into host memory. Use `snowllm b/inkling-2-mini-ud-q4-k-m --max-gpu-mem 15.5GiB --max-host-mem 7GiB --host-offload 6.5GiB` for a 32K context.

Available context and concurrency depend on the [memory configuration](../guides/memory-management). Download size is not inference memory usage.

## MTP draft vocabulary shortlisting {#mtp-head-shortlist}

Screening defaults to off. The existing `--mtp-head-shortlist` flag and shortlist preset use Q4_K and keep 128 candidates. Q2 keeps 512 candidates. Both modes build one screening weight copy at startup and rescore candidates with the original weights at each greedy draft step. Screening can miss a token and affect acceptance length and throughput. Target verification and sampling still use the full vocabulary.

Use the command below with a Q2-capable SnowLLM-Kernels build. Omit `--mtp-head-shortlist-quant q2` to use Q4 with older kernels.

```sh
snowllm b/qwen4-35b-a3b:ud-q4-k-m:mtp-adaptive --mtp-head-shortlist --mtp-head-shortlist-quant q2
```

These figures cover additional resident screening weights. Screening and rescoring also use runtime workspace.

| Model | Draft output head | Q4 | Q2 acceleration |
|---|---|---:|---:|
| Qwen3.6-35B-A3B and Qwen4-35B-A3B | Q8_0 or Q6_K, width 2048 | 273 MiB | 152 MiB |
| Qwen3.6 / Qwen3.8-27B | Q6_K, width 5120 | 682 MiB | 379 MiB |
| Qwen3.8 Flash Next | Q6_K, width 2560 | 341 MiB | 189 MiB |
| Gemma 4 26B-A4B | Separate Q8_0 assistant, width 1024 | 144 MiB | 80 MiB |
| GLM-5.3-Flash | Q4_K, width 4096 | Unsupported | 189 MiB |

Check the tensor format in the GGUF. Qwen and GLM use the target output head. Gemma 4 uses the assistant's token embedding matrix. Specify both flags for GLM. The kernels must support the head format and dimensions. DFlash, DSpark and safetensors are unsupported for this option.

## List and run recipes {#usage}

```sh
snowllm recipes --bundle
snowllm pull b/RECIPE_ID
snowllm b/RECIPE_ID
```

This list follows the bundled recipes. Run `snowllm recipes` to see recipes in the online catalogue.
