<script setup>
import ModelRecipes from '../../reference/ModelRecipes.vue'
</script>

# 支持的模型 {#supported-models}

下表来自当前内置 v3 配方。展开「预设」可复制配方 ID。「仅内置」表示该模型不在在线配方源中，使用 `b/` 前缀从当前安装包选择配方。表中「图片」表示至少一种配置支持图像输入，不代表默认启用视觉头。

更多量化、草稿组合和生成命令，见[官网模型目录](https://snowllm.dev/recipe/)。速度实测见[性能测试](https://snowllm.dev/benchmark/)。

## 模型列表 {#models}

<ModelRecipes chinese />

## 使用限制 {#limitations}

| 模型 | 需要注意 |
| --- | --- |
| Qwen4-35B-A3B | 内置 UD-Q4_K_M 默认带 BF16 视觉头，不启用推测解码。可选自适应 MTP 或 Q8_0 DFlash2 草稿。两个 GGUF 分片应放在本地 SSD，供 PLE 按需读取。需要支持 Qwen4 的 SnowLLM-Kernels。 |
| Qwen3.8 Flash Next | 默认推荐 UD3.1。已有 UD3 权重时请选对应的旧版配方。PLE 查找表应保留在本地 SSD。 |
| Gemma 4 26B-A4B IT | Q4_K_M 默认是文本配置。用 `:vision=bf16` 启用图片输入，可与 `:mtp` 或 `:mtp-adaptive` 组合。两种 MTP 都使用独立 Q8_0 助手，默认分别提议 3 个或最多 15 个草稿 token。需要支持 Gemma 4 的 SnowLLM-Kernels。思考只有开启和关闭两种状态，`none` 关闭，其他等级使用同一思考模式。 |
| DeepSeek V4 / V4.1 Flash | V4 Flash 0731 支持文本。V4.1 Flash 1017 可选 BF16 视觉头，匹配的 Engram 表应放在本地 SSD。 |
| GLM-5.3-Flash | 默认文本，可选 BF16 视觉头。图片预处理需要提供 `Glm5NextImageProcessorPil` 的 Transformers。 |
| Inkling 2 Mini | Q4 和 Q8 均有可接收单图、多图的视觉预设。DSpark 预设搭配 Q8_0 草稿。显存紧张时可试 `--no-dflash-adaptive --dflash-block 4`。 |
| MiniCPM-V 4.7 | 支持单图、多图和高分辨率切片，不支持视频或 LES 专家流式加载。 |
| LFM2.5-8B-A1B | 必须开启思考，主动关闭时 API 返回 HTTP 400。 |
| MinerU | `b/mineru-vlm` 只提供 VLM。完整文档解析使用 `b/mineru`，见 [MinerU 接入](../integrations/mineru)。 |

Qwen4 的自适应 MTP 预设最多验证 31 个复制草稿 token，预测头逐个生成的草稿最多 7 个。需要降低快照显存占用时，可试 `--num-spec 7`。其他推测配置见[性能调优](../guides/performance#speculative-decoding)。

### 视觉头与内存 {#vision-heads-and-memory}

可以在 Web UI 选择视觉头，也可给支持可选视觉头的配方加 `:vision=bf16`。下载与启动时使用同一个 ID。图片 token 与文本共享上下文。DeepSeek V4.1 和 GLM 的视觉路径需要支持 64 维视觉注意力的 SnowLLM-Kernels，必要时可用 `--limit-mm-per-prompt` 限制每请求图片数。

聊天模型的可流式视觉权重通常默认从磁盘读取，MinerU 默认常驻 GPU。详见[视觉头卸载](../disk-offload#多模态模型的视觉头卸载)。下载体积不等于推理显存占用，实际容量见[内存管理](../guides/memory-management)。

## 查询与启动 {#usage}

```sh
snowllm recipes --bundle
snowllm pull b/qwen4-35b-a3b
snowllm b/qwen4-35b-a3b
```

查看在线目录用 `snowllm recipes`。其他下载方式见[下载模型](../guides/models)。
