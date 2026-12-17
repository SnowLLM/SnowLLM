# 磁盘卸载 {#disk-offload}

::: tip 在线生成命令或使用 Web UI
显存放不下全部模型权重时，SnowLLM 可以将 MoE 模型的路由专家权重或多模态模型的视觉头权重保存在 SSD 上，推理时再按需读入显存。

- **命令行**　在[官网模型目录](https://snowllm.dev/recipe/)选择模型，配置卸载参数，然后复制启动命令。
- **Web UI**　在[模型加载窗口](./webui)中，设置显存预算和磁盘卸载上限即可按需卸载路由专家。要卸载视觉头，先启用视觉头，再将「视觉权重放置」设为「从磁盘流式读取」。
:::

## MoE 路由专家卸载

SnowLLM 支持将路由专家（routed experts）的权重卸载到磁盘，只在显存中缓存一部分。推理时按需加载专家权重，缓存满时按最近最少使用（LRU）策略，优先换出当前计算不需要且最久未使用的专家。

路由专家卸载有两种配置方式。你可以设置显存预算，让 SnowLLM 自动决定卸载量，也可以直接指定每层的显存缓存槽数。

### 按显存预算自动卸载

启动模型时设置显存预算和允许卸载的专家权重上限。例如，下面的配置将 GPU 预算设为 64 GiB，允许最多 32 GiB 的路由专家权重卸载到磁盘：

```bash
snowllm b/qwen3.8-flash-next:iq4-mtp-adaptive --max-model-len 8192 --max-gpu-mem 64GiB --max-disk-offload 32GiB
```

SnowLLM 根据实际显存缺口决定卸载量。服务就绪后，查看 `/health` 中的 `runtime_config.disk_offloaded_weight_bytes`。

### 固定每层的显存缓存槽数

以 Qwen3.8 Flash Next 为例，每层有 512 个路由专家。下面的命令将每层的显存缓存槽数设为 384，可同时缓存 75% 的专家，卸载比例为 25%。

```bash
snowllm b/qwen3.8-flash-next:iq4-mtp-adaptive --disk-offload-gpu-cache-experts 384
```

### DeepSeek V4.1 Flash 分层缓存 {#v41-expert-cache}

DeepSeek V4.1 Flash 默认按层分配磁盘专家的 GPU 缓存。全长层处理整个 Prefill 分块，回放层只处理末尾窗口。启动时，模型用 `--dsv41-expert-cache-ratio R` 控制每个全长层与每个回放层的目标槽数比。默认值为 `1.2`，即每个全长层的目标容量比每个回放层多 20%。每层的 LRU 独立运行，推理期间容量固定。

| R | 分配方式 |
| --- | --- |
| `1.2` | 模型默认值，目标比例为 6 比 5 |
| `1.0` | 每层均分 |
| `0.8` | 每个全长层的目标容量为回放层的 80% |

该选项只接受有限正数，仅适用于 DeepSeek V4.1 Flash。可以使用自动预算，也可以用 `--disk-offload-gpu-cache-experts N` 指定相当于每层 N 槽的总预算。规划器计入每层量化格式、对齐和共享临时区，按整数分配。实际比例受预算、路由 top-k 和专家总数限制。例如磁盘层为 6–29、均分预算为 222 槽时，默认比例下 1214 IQ1_S 的第 6–19 层为 239 槽，1017 VQ 为 238 槽，两者第 20–29 层均为 198 槽。

分层适用于同时缓存两组投影的 `all` 模式。若磁盘层只覆盖一段、最大分块不超过回放窗口、无法为较大组的每层增加一槽、原生库不支持分层或分层将超出磁盘卸载上限，规划器会维持均分。所有容量限制仍然生效。可在 `/health` 的 `runtime_config.disk_offload_gpu_cache_by_layer` 中查看实际槽数。

### DeepSeek V4.1 Flash 1214 的 SSD 缓存

一块 SSD 即可使用。选择 IQ1_S 或 IQ1_M 并同时卸载两组专家权重时，首次启动会为磁盘层的全部路由专家建立持久化缓存。后续启动复用已有记录，只补齐缺失项。启动日志显示新建和复用的专家数。推理期间无需重新打包。

缓存默认保存在 `~/.cache/snowllm/experts/snowllm-iq-v1`。请保留原始 GGUF 文件。更换权重或布局可能产生新的缓存文件。请为磁盘层的全部专家预留空间，GPU 缓存槽数和 `--max-disk-offload` 都不限制缓存文件大小。例如，IQ1_S 的第 6–29 层共需约 62 GiB。空间不足或写入失败时，启动会报错。

1214 IQ 和 1017 VQ 均支持卸载时的 Decode Graph。生成期间可以查看 `/health` 中的 `graph_replays` 是否增长。

### 用多块 SSD 加速专家读取

SnowLLM 支持将路由专家权重卸载到多块 SSD。分配时假设各盘读取速度相同，按缓存目录尽量均分权重，不会根据实际盘速调整比例。

例如，使用两块 SSD 时，在每块盘上各指定一个缓存目录。启动模型前，设置环境变量 `SNOWLLM_MOE_CACHE_DIRS`，Linux 用冒号分隔路径，Windows 用分号。

::: code-group

```bash [Linux]
export SNOWLLM_MOE_CACHE_DIRS=/mnt/ssd1/snowllm/experts:/mnt/ssd2/snowllm/experts
```

```powershell [Windows PowerShell]
$env:SNOWLLM_MOE_CACHE_DIRS = 'D:\SnowLLM\experts;E:\SnowLLM\experts'
```

:::

也可以在 Web UI 中设置专家缓存目录。

### 卸载比例对性能的影响

我们以 Qwen3.8 Flash Next 为例，做了一组对照实验，比较不同专家卸载比例下的峰值显存占用、Prefill 吞吐和 Decode 吞吐。

| 测试项 | 配置 |
| --- | --- |
| GPU | AMD Radeon 8060S |
| 专家缓存 | 单块 PCIe 4.0 SSD |
| 模型 | Qwen3.8 Flash Next |
| 权重量化 | 主模型 UD-IQ4_XS（Unsloth Dynamic v3.1），MTP 模块 Q8_0 |
| 专家路由 | 每层从 512 个路由专家中为每个 token 选取 10 个（Top-10） |
| 启动配方 | `b/qwen3.8-flash-next:iq4-mtp-adaptive`（默认配置） |
| 负载 | PG-19 和 file-edit，单并发，每档每种负载预热 1 次 |
| Prefill | 输入 8,192 个 token，吞吐为预热后首个请求的输入长度除以首 token 时延 |
| Decode | 输入 1,024 个 token，取 4 次请求的吞吐中位数 |

曲线从左到右依次对应每层 128、256、384 和 512 个显存缓存槽，卸载比例分别为 75%、50%、25% 和 0%。0% 组预先填满专家缓存，测量期间全部命中。叉号表示关闭卸载，直接使用常驻显存的专家权重。

#### Prefill

![PG-19 和 file-edit 的 8K Prefill 吞吐与峰值显存](/benchmarks/qwen38-disk-offload/prefill.svg)

#### Decode

![PG-19 和 file-edit 的 1K Decode 吞吐与峰值显存](/benchmarks/qwen38-disk-offload/decode.svg)

## 多模态视觉头卸载 {#多模态模型的视觉头卸载}

启用视觉头后，可以用 `--vision-placement disk` 将视觉头中的大型投影权重保存在磁盘上。处理图片时，SnowLLM 按需读取这些权重。纯文本请求会跳过这一步。此选项可以单独使用，也可以与 MoE 专家卸载同时启用。

```bash
snowllm b/qwen3.8-flash-next:iq4-mtp-adaptive:vision=bf16 --max-model-len 8192 --vision-placement disk
```
