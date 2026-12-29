# 性能调优 {#performance-tuning}

## 量化 {#quantization}

低比特权重减少内存占用，但需要反量化。生成可能更快，预填充可能更慢。请结合实际负载比较内存、准确率和速度。

## 预填充分块大小 {#prefill-chunk-size}

`--max-num-batched-tokens` 控制 Prefill 分块，CLI 默认 8192，配方可覆盖。增大分块可能提高吞吐，但会占用更多工作区。对比时同时看预填充 tok/s 和首 token 延迟。

```sh
snowllm MODEL --max-num-batched-tokens 8k
```

在 Web UI 加载窗口的「推理设置 → Prefill 分块大小」填 `8k` 即可。

## Windows 下的显存上限 {#windows-gpu-memory}

GPU 专用显存不足时，WDDM 可能将部分数据移至系统内存或磁盘。频繁换入换出会[严重降低预填充吞吐量](https://github.com/SnowLLM/SnowLLM/issues/14#issuecomment-8176296512)。

如果还要运行其他桌面程序，建议先用 `--max-gpu-mem` 的默认值 `0.9`，为它们留出 10% 的专用显存。

```sh
snowllm MODEL --max-gpu-mem 0.9
```

启动时，如果已用专用显存加上 SnowLLM 的显存上限超过专用显存总量，SnowLLM 会打印警告。可调低 `--max-gpu-mem` 或关闭占用显存的程序。例如，专用显存共 16 GiB，其他程序已占用 3 GiB，可将上限设为 `12GiB`。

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

## 磁盘卸载 {#disk-offload}

TBD

## 功耗限制 {#power-limits}

同配置下速度有差异时，检查功耗上限、散热和降频。

## 长上下文 {#long-contexts}

### 混合稀疏注意力模型

DeepSeek V4 目前不支持 INT8 KV Cache，请保留默认的 `bf16`。

顺序聊天通常保留 `--prefix-memory-ratio` 默认值 `0.08`。每个并发请求已预留两份快照的容量，用于系统提示词和最新前缀。频繁分叉、回退或交替使用多个会话时，可以提高预算以减少重复 Prefill，但会增加内存占用。

```sh
snowllm MODEL --prefix-memory-ratio 0.16
```

### 稠密注意力模型

对支持的稠密注意力模型，实验性的 INT8 KV 将缓存体积降至 BF16 的约一半，可能加快长上下文生成，但也可能拖慢 Prefill 或改变结果。

```sh
snowllm MODEL --kv-cache-dtype int8
```

### QSA 缓存精度

Qwen3.8-Flash-Next 和 Qwen4-35B-A3B 可以压缩主干和 MTP 的 K、V，索引器仍使用 BF16。三种格式可以使用同一份模型权重。Flash Next 的缓存压缩和 QSA INT8 需要配套的 SnowLLM-Kernels 构建。

如果优先考虑精度，且显存充足，建议保留默认的 BF16。需要节省显存时，可以先试 INT8。NVFP4 更省显存，量化误差也可能更大。建议用自己的任务验证效果，尤其是长上下文检索。

| 格式 | 每个 256 维 K 或 V 向量的字节数，含缩放因子 | 缩放因子 |
| --- | ---: | --- |
| BF16 | 512 | 无 |
| INT8 | 272 | 每 32 个值共享一个 BF16 缩放因子 |
| NVFP4 | 144 | 每 16 个值共享一个 E4M3 缩放因子 |

表中只计算 K/V 缓存本身。索引缓存和压缩格式在预填充时临时展开的 BF16 页面也会占用显存。

```sh
snowllm MODEL --kv-cache-dtype int8
snowllm MODEL --kv-cache-dtype nvfp4
```
