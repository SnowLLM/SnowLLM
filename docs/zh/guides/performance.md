# 性能调优 {#performance-tuning}

## 量化 {#quantization}

低比特权重减少内存占用，但需要反量化。生成可能更快，预填充可能更慢。请结合实际负载比较内存、准确率和速度。

## 预填充分块大小 {#prefill-chunk-size}

`--max-num-batched-tokens` 控制 Prefill 分块，CLI 默认 8192，配方可覆盖。增大分块可能提高吞吐，但会占用更多工作区。对比时同时看预填充 tok/s 和首 token 延迟。

```sh
snowllm MODEL --max-num-batched-tokens 8k
```

在 Web UI 加载窗口的「推理设置 → Prefill 分块大小」填 `8k` 即可。

## 推测解码 {#speculative-decoding}

主模型会批量验证草稿 token。代码、固定格式输出通常能接受较长草稿。自由文本可从较短草稿开始，比较生成速度和平均接受长度（AL）。

```sh
# MTP：设置草稿长度
snowllm qwen3.6-35b-a3b-fp8-mtp --num-spec 3

# DFlash：设置草稿分块大小
snowllm qwen3.6-35b-a3b-q4-k-xl-dflash --dflash-block 16

# DSpark：设置草稿分块大小
snowllm deepseek-v4-flash-iq2-xxs-400k --dflash-block 8
```

MTP 使用模型内置的预测头，部分模型使用独立的 MTP 助手。DFlash 和 DSpark 使用独立草稿模型，块大小由 `--dflash-block` 控制，此时不使用 `--num-spec`。显式参数覆盖配方默认值，DSpark 分块不得低于模型要求的最小值。

### 自适应草稿 {#adaptive-speculation}

| 方法 | 开关 | 怎样调整 |
| --- | --- | --- |
| MTP | `--mtp-adaptive` | 根据近期草稿的接受情况增减提议长度。`--num-spec` 设上限。 |
| DFlash / DFlash2 | `--dflash-adaptive` | 根据验证反馈调整每轮送给主模型的草稿长度。`--dflash-block` 设上限。Inkling 的 DSpark 也用这个开关。 |
| 带置信度头的 DSpark | `--dspark-adaptive --dflash-p-min 0` | 结合草稿置信度和实测耗时，选择值得送去验证的草稿前缀。`--dflash-block` 限制草稿块大小。 |

带置信度头的 DeepSeek V4 或 MiniCPM-V 4.7 DSpark 可这样开启：

```sh
snowllm MODEL --dspark-adaptive --dflash-p-min 0
```

DeepSeek V4.1 Flash 1214 的 `ud-iq1-s-dspark-adaptive` 和 `ud-iq1-m-dspark-adaptive` 预设每轮提议 5 个 token，主模型验证其中的前 0 到 5 个。所有放置方式都沿用通用 DSpark 调度器，根据草稿置信度和启动时实测的验证耗时选取前缀。验证长度会影响浮点舍入，候选分数接近时，即使贪心解码也可能产生不同文本。加 `--no-dspark-adaptive` 恢复固定长度。

### 提示词查找与工具调用草稿 {#speculative-helpers}

- **提示词查找 `--mtp-prompt-lookup`**。在当前请求的提示词、已生成文本或工具返回内容中查找匹配片段，将后续 token 用作草稿。例如编辑文件时，可复用工具返回的原文中不需要修改的部分。这不是 Prefill 的前缀缓存，也不限于 MTP。
- **工具调用草稿 `--spec-tool-draft`**。根据请求中注册的工具和模型支持的调用格式，提议工具调用的固定结构，例如起始标记或函数名。主模型仍会验证候选 token，开关本身不会执行工具。仅在支持该格式且开启自适应推测解码时生效。

两个开关可以同时使用。是否默认开启取决于配方，显式参数可以覆盖配方设置。

## 功耗限制 {#power-limits}

同配置下速度有差异时，检查功耗上限、散热和降频。

## 长上下文 {#long-contexts}

### 混合稀疏注意力模型

Qwen3.8-Flash-Next、DeepSeek V4 等模型目前不支持 INT8 KV Cache，请保留默认的 `bf16`。

顺序聊天通常保留 `--prefix-memory-ratio` 默认值 `0.08`。每个并发请求已预留两份快照的容量，用于系统提示词和最新前缀。频繁分叉、回退或交替使用多个会话时，可以提高预算以减少重复 Prefill，但会增加内存占用。

```sh
snowllm MODEL --prefix-memory-ratio 0.16
```

### 稠密注意力模型

对支持的稠密注意力模型，实验性的 INT8 KV 将缓存体积降至 BF16 的约一半，可能加快长上下文生成，但也可能拖慢 Prefill 或改变结果。

```sh
snowllm MODEL --kv-cache-dtype int8
```
