<script setup>
import ModelRecipes from './ModelRecipes.vue'
</script>

# Supported models {#supported-models}

Expand **Recipes** to see recipe IDs. See [Model downloads](../guides/models) for installation and [Benchmarks](https://snowllm.dev/benchmark/) for measured speed.

## Model list {#models}

<ModelRecipes />

## Limitations {#limitations}

| Model | Notes |
| --- | --- |
| Qwen3.8-Flash-Next | PLE lookup tables are read on demand; keep them on a local SSD. |
| DeepSeek V4 / V4.1 | Text only; keep the matching Engram files on a local SSD. |
| Inkling-2-Mini (GGUF) | The Q4 and Q8 vision recipes accept one or more images through chat `image_url` parts. Text generation uses BF16 KV and supports batched requests. Both DSpark recipes pair Q4_K_M or Q8_K_XL with a Q8_0 draft and enable prompt lookup. For single-request greedy decoding, the draft selects candidate vocabulary tiles and the target adapts its verification width up to eight positions, including the anchor. Sampled drafts use full-vocabulary scores and rejection sampling. For a smaller memory footprint use `--no-dflash-adaptive --dflash-block 4`. |
| MiniCPM-V 4.7 | Single images, multiple images and high-resolution slices are supported. Video and LES expert streaming are not implemented. |
| LFM2.5-8B-A1B | Thinking must stay enabled. Requests that disable it return HTTP 400. |
| MinerU | `mineru-vlm` serves the VLM alone; `mineru` serves the full bundle. See [MinerU integration](../integrations/mineru). |

Run `snowllm pull b/inkling-2-mini:ud-q4-k-m-vision` for Q4 vision with DSpark, or use `b/inkling-2-mini:ud-q8-k-xl-vision` for Q8. If you already have the text GGUF, place the vision weights (612 MiB) alongside it and restart the server with a SnowLLM runtime and kernel library that support Inkling vision. [Download Unsloth’s mmproj-BF16.gguf](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/mmproj-BF16.gguf)

On the tested Radeon 780M with a 16 GiB dedicated GPU allocation, the Inkling Q4 recipe ran with expert weights mapped into host memory. Use `snowllm b/inkling-2-mini-ud-q4-k-m --max-gpu-mem 15.5GiB --max-host-mem 7GiB --host-offload 6.5GiB` for a 32K context.

Available context and concurrency depend on the [memory configuration](../guides/memory-management). Download size is not inference memory usage.

## List and run recipes {#usage}

```sh
snowllm recipes --bundle
snowllm pull b/RECIPE_ID
snowllm b/RECIPE_ID
```

This list follows the bundled recipes. Run `snowllm recipes` to see recipes in the online catalogue.
