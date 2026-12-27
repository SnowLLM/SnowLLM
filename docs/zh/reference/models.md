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
| Qwen4-35B-A3B | 按模型名加载时默认使用 UD-Q4_K_M、BF16 视觉头和权重自带的自适应 MTP，上下文、并发数和 prefill chunk 继承引擎设置。Radeon 8060S 在 8K 输入下启用自适应 MTP 后，PG-19 的解码速度从 54.67 升至 64.78 tok/s，file-edit 从 55.70 升至 195.94 tok/s。显式选择 `ud-q4-k-m` 可关闭推测解码，也可另选 Q8_0 DFlash2。两个 GGUF 分片应放在本地 SSD，供 PLE 按需读取。需要支持 Qwen4 的 SnowLLM-Kernels。 官方 FP8 safetensors 使用内置的 BF16 视觉塔，并从磁盘按需读取 FP8 PLE 行。自适应 MTP 预设 `b/qwen4-35b-a3b:fp8:mtp-adaptive` 需要支持 FP8 路由专家与独立 BF16 共享专家的内核库。 预设 `b/qwen4-35b-a3b:ud-q4-k-m:mtp-adaptive-nvfp4-kv` 使用 NVFP4 压缩长上下文的 QSA KV。每条 256 维 K 或 V 从默认 BF16 的 512 字节降到 144 字节，索引器使用 BF16。 |
| Qwen3.8 Flash Next | 默认推荐 UD3.1。已有 UD3 权重时请选对应的旧版配方。PLE 查找表应保留在本地 SSD。选择 DSpark 时，配方启用自适应验证，利用草稿置信度头选择验证长度，并支持工具调用草稿。该草稿模型每轮最多提议 7 个 token。 |
| Gemma 4 26B-A4B IT | 按模型名加载时使用文本模式，额外下载约 440 MiB 的 Q8_0 自适应 MTP 助手。上下文、并发数和 prefill chunk 继承引擎默认值。在 Radeon 8060S 的 8K 输入测试中，自适应 MTP 每轮最多提议 15 个 token，PG-19 解码从 54.77 提升到 61.86 tok/s，file-edit 从 54.77 提升到 216.50 tok/s。显式选 `:q4-k-m` 使用普通解码，选 `:q4-k-m:mtp` 使用固定 3 个草稿 token。追加 `:vision=bf16` 启用图片。思考支持开启和关闭。需要支持 Gemma 4 的 SnowLLM-Kernels。[性能测试](../development/benchmarks) |
| DeepSeek V4 / V4.1 Flash | V4 Flash 0731 支持文本。V4.1 Flash 1017 可选 BF16 视觉头，匹配的 Engram 表应放在本地 SSD。 |
| DeepSeek V4.1 Flash 1214 | 两个预设均标注 **(disk offload)**，默认启用自适应 DSpark 和 BF16 流式视觉。使用 `b/deepseek-v4.1-flash-1214:ud-iq1-s-dspark-adaptive` 或 `b/deepseek-v4.1-flash-1214:ud-iq1-m-dspark-adaptive`（默认）。追加 `:vision=none` 可关闭视觉。单并发，显存上限 97%，主机权重预算 10 GiB，磁盘卸载上限 128 GiB。除下载文件外，IQ1_S 和 IQ1_M 分别为专家缓存预留最多 108 和 126 GiB，视觉缓存另需约 0.9 GiB。 |
| GLM-5.3-Flash | 默认文本，可选 BF16 视觉头。图片预处理使用 Pillow 和 NumPy，缩放前将透明像素合成到白底上。 |
| Inkling 2 Mini | Q4 和 Q8 均有可接收单图、多图的视觉预设。DSpark 预设搭配 Q8_0 草稿。显存紧张时可试 `--no-dflash-adaptive --dflash-block 4`。 |
| MiniCPM-V 4.7 | 支持单图、多图和高分辨率切片，不支持视频或 LES 专家流式加载。 |
| LFM2.5-8B-A1B | 必须开启思考，主动关闭时 API 返回 HTTP 400。 |
| MinerU | `b/mineru-vlm` 只提供 VLM。完整文档解析使用 `b/mineru`，见 [MinerU 接入](../integrations/mineru)。 |

Qwen4 的自适应 MTP 预设最多验证 31 个复制草稿 token，预测头逐个生成的草稿最多 7 个。需要降低快照显存占用时，可试 `--num-spec 7`。其他推测配置见[性能调优](../guides/performance#speculative-decoding)。

Qwen4 支持在 `POST /v1/chat/completions` 的 `tools` 字段声明函数。默认 `tool_choice="auto"`，模型发起调用时，结果位于 `choices[0].message.tool_calls`。也可用 `"none"` 禁用工具。强制调用和严格模式见[工具调用](../integrations/http-api#tool-calling)。关闭 MTP 时仍可调用工具。WebUI 默认不发送工具定义，可按会话启用[对话工具](../webui#chat-tools)。

### 视觉头与内存 {#vision-heads-and-memory}

可以在 Web UI 选择视觉头，也可给支持可选视觉头的配方加 `:vision=bf16`。下载与启动时使用同一个 ID。图片 token 与文本共享上下文。DeepSeek V4.1 和 GLM 的视觉路径需要支持 64 维视觉注意力的 SnowLLM-Kernels，必要时可用 `--limit-mm-per-prompt` 限制每请求图片数。

聊天模型的可流式视觉权重通常默认从磁盘读取，MinerU 默认常驻 GPU。详见[视觉头卸载](../disk-offload#多模态模型的视觉头卸载)。下载体积不等于推理显存占用，实际容量见[内存管理](../guides/memory-management)。

## MTP 草稿词表筛选 {#mtp-head-shortlist}

引擎默认关闭筛选。`--mtp-head-shortlist` 和已有筛选预设沿用 Q4_K，保留 128 个候选。Q2 保留 512 个候选。两档都在启动时生成一份初筛权重，贪心起草时用原始输出权重逐步重算候选。初筛可能漏选，影响草稿接受长度和吞吐。主模型验证和采样仍使用完整词表。

以下命令可在支持 Q2 的 SnowLLM-Kernels 上启用 Q2。若沿用旧内核，去掉 `--mtp-head-shortlist-quant q2` 即可使用 Q4。

```sh
snowllm b/qwen4-35b-a3b:ud-q4-k-m:mtp-adaptive --mtp-head-shortlist --mtp-head-shortlist-quant q2
```

下表仅列出额外常驻的初筛权重。运行时还会为筛选和重算分配工作区。

| 模型 | 草稿输出头 | Q4 | Q2 加速 |
|---|---|---:|---:|
| Qwen3.6-35B-A3B、Qwen4-35B-A3B | Q8_0 或 Q6_K，2048 维 | 273 MiB | 152 MiB |
| Qwen3.6 / Qwen3.8-27B | Q6_K，5120 维 | 682 MiB | 379 MiB |
| Qwen3.8 Flash Next | Q6_K，2560 维 | 341 MiB | 189 MiB |
| Gemma 4 26B-A4B | 独立 assistant 的 Q8_0，1024 维 | 144 MiB | 80 MiB |
| GLM-5.3-Flash | Q4_K，4096 维 | 不支持 | 189 MiB |

以实际 GGUF 张量格式为准。Qwen 和 GLM 使用主模型的输出头，Gemma 4 使用 assistant 的词嵌入矩阵。GLM 需要显式指定两个选项。内核必须支持对应的格式和维度。此选项不适用于 DFlash、DSpark 或 safetensors。

## 查询与启动 {#usage}

```sh
snowllm recipes --bundle
snowllm pull b/qwen4-35b-a3b
snowllm b/qwen4-35b-a3b
```

查看在线目录用 `snowllm recipes`。其他下载方式见[下载模型](../guides/models)。
