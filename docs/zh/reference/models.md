<script setup>
import ModelRecipes from '../../reference/ModelRecipes.vue'
</script>

# 支持的模型 {#supported-models}

展开“方案”查看 recipe ID。下载与启动方法见[下载模型](../guides/models)，实测速度见[性能测试](https://snowllm.dev/benchmark/)。

## 模型列表 {#models}

<ModelRecipes chinese />

## 使用限制 {#limitations}

| 模型 | 需要注意 |
| --- | --- |
| Qwen3.8-Flash-Next | PLE 查找表按需从磁盘读取，请保留在本地 SSD。 |
| DeepSeek V4 / V4.1 | 目前仅支持文本；匹配的 Engram 文件需保留在本地 SSD。 |
| Inkling-2-Mini（GGUF） | Q4 和 Q8 视觉配方支持在聊天请求中用 `image_url` 传入一张或多张图片。文本推理使用 BF16 KV，支持多请求批处理。Q4_K_M 和 Q8_K_XL 的 DSpark 配方均搭配 Q8_0 草稿，默认启用提示词查找。单请求贪心解码时，草稿先筛选候选词表块，目标模型自适应选择验证宽度，每轮含锚点最多验证 8 个位置。采样草稿使用全词表打分和拒绝采样。需要降低显存占用时可用 `--no-dflash-adaptive --dflash-block 4`。 |
| MiniCPM-V 4.7 | 支持单图、多图和高分辨率切片；暂不支持视频和 LES 专家流式加载。 |
| LFM2.5-8B-A1B | 必须开启 thinking，关闭时 API 返回 HTTP 400。 |
| MinerU | `mineru-vlm` 仅提供 VLM；`mineru` 提供整套模型，见 [MinerU 接入](../integrations/mineru)。 |

使用 `snowllm pull b/inkling-2-mini:ud-q4-k-m-vision` 下载带 DSpark 的 Q4 视觉配方，Q8 对应 `b/inkling-2-mini:ud-q8-k-xl-vision`。已有文本 GGUF 时，也可以只将视觉权重（612 MiB）放到主 GGUF 所在目录，再用支持 Inkling 视觉的 SnowLLM 和内核库重启服务。[下载 Unsloth 的 mmproj-BF16.gguf](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/mmproj-BF16.gguf)

实测 Radeon 780M 的专用显存配置为 16 GiB，Inkling Q4 将部分专家权重放在主机内存。32K 上下文可使用 `snowllm b/inkling-2-mini-ud-q4-k-m --max-gpu-mem 15.5GiB --max-host-mem 7GiB --host-offload 6.5GiB`。

可用上下文和并发取决于内存配置，见[内存管理](../guides/memory-management)。下载体积不等于推理显存占用。

## 查询与启动 {#usage}

```sh
snowllm recipes --bundle
snowllm pull b/RECIPE_ID
snowllm b/RECIPE_ID
```

列表随内置 recipe 更新；使用线上目录时可运行 `snowllm recipes` 查看可用方案。
