# 磁盘卸载 {#disk-offload}

::: tip 在线生成命令或使用 Web UI
显存放不下全部模型权重时，SnowLLM 可以将 MoE 模型的路由专家权重或多模态模型的视觉头权重保存在 SSD 上，推理时再按需读入显存。

- **命令行**　在[官网模型目录](https://snowllm.dev/recipe/)选择模型，配置卸载参数，然后复制启动命令。
- **Web UI**　在[模型加载窗口](./webui)中，设置显存预算和磁盘卸载上限即可按需卸载路由专家。要卸载视觉头，先启用视觉头，再将「视觉权重放置」设为「从磁盘流式读取」。
:::

## MoE 路由专家卸载

MoE 模型每处理一个 token，只会用到每层的一部分路由专家。SnowLLM 可以把这些专家的权重缓存在显存中，命中缓存时直接使用，未命中时再从 SSD 读取。缓存满时，SnowLLM 从当前计算不需要的专家中，优先换出最久未使用的专家（LRU）。

路由专家卸载有两种配置方式。你可以设置显存预算，让 SnowLLM 自动决定卸载量，也可以直接指定每层的显存缓存槽数。

### 按显存预算自动卸载

下面的命令将显存预算设为 64 GiB，最多允许将 32 GiB 的路由专家权重卸载到磁盘。

```bash
snowllm b/qwen3.8-flash-next:iq4-mtp-adaptive --max-model-len 8192 --max-gpu-mem 64GiB --max-disk-offload 32GiB
```

SnowLLM 根据实际显存缺口决定卸载量。如果同时设置了 `--max-host-mem`，会先用主机内存，再用磁盘。

`--max-disk-offload` 限制卸载的权重总量。SSD 上的专家缓存可能更大。服务就绪后，可以在 `/health` 的 `runtime_config` 中查看这两个数值。

| 字段 | 含义 |
| --- | --- |
| `disk_offloaded_weight_bytes` | 实际卸载到磁盘的专家权重大小，单位为字节 |
| `disk_expert_cache_bytes` | 本次加载为专家缓存规划的磁盘空间，单位为字节 |

### 固定每层的显存缓存槽数

一个缓存槽可以放下一个专家的权重。以 Qwen3.8 Flash Next 为例，每层有 512 个路由专家。下面的命令为每层保留 384 个槽位，可同时缓存 75% 的专家，卸载比例为 25%。

```bash
snowllm b/qwen3.8-flash-next:iq4-mtp-adaptive --disk-offload-gpu-cache-experts 384
```

### DeepSeek V4.1 Flash 分层缓存 {#v41-expert-cache}

DeepSeek V4.1 Flash 在 Prefill 阶段分两组处理。前一组层处理整个分块，后一组层只处理末尾窗口。提示词较长时，前一组通常会用到更多不同的专家，因此 SnowLLM 默认会为这一组多分配一些缓存槽。

`--dsv41-expert-cache-ratio` 只适用于 DeepSeek V4.1 Flash。默认值为 `1.2`，表示前一组每层的目标槽数比后一组多 20%。设为 `1` 可恢复均分。

以 1214 IQ1_S 为例，将第 6–29 层的路由专家卸载到磁盘，按每层 222 个槽位计算显存预算。下表对比了两种分配方式。

| 缓存分配 | 第 6–19 层（槽/层） | 第 20–29 层（槽/层） |
| --- | ---: | ---: |
| 默认分配（`1.2`） | 239 | 198 |
| 均分（`1`） | 222 | 222 |

无论是自动卸载还是手动指定槽数，SnowLLM 都会在预算允许的范围内调整每层的槽数。如果卸载的层都属于同一组，则按层均分。加载后，可在 `/health` 的 `runtime_config.disk_offload_gpu_cache_by_layer` 中查看实际分配。

1017 VQ 和 1214 IQ 都支持在磁盘卸载时使用 Decode Graph。生成文本时，可查看 `/health` 中的 `graph_replays` 是否增长。

### DeepSeek V4.1 Flash 1214 的 SSD 缓存

[IQ1_S 和 IQ1_M 两个预设](./reference/models#limitations)均标有 **(disk offload)**，默认启用自适应 DSpark 和 BF16 流式视觉头。加载前，点击 Web UI 中「磁盘卸载上限」旁的 **?**，可查看需要额外预留的磁盘空间。

显存中缓存的专家会随请求变化。为了随时换入所需的专家，SnowLLM 会在 SSD 上保存**每个卸载层的全部路由专家权重**，包括当前已缓存在显存中的部分。

以 96 GiB 显存为例，两个预设都将显存上限设为 97%，主机权重预算设为 10 GiB，磁盘卸载上限设为 128 GiB。下表是自动卸载时的容量估算。

| 预设 | 卸载的专家权重 | 预计专家缓存大小 | 缓存所有层时建议预留 |
| --- | ---: | ---: | ---: |
| IQ1_S (disk offload) | 24.2 GiB | 97.5 GiB | 108 GiB |
| IQ1_M (disk offload) | 43.6 GiB | 118.2 GiB | 126 GiB |

表中的缓存大小不含原始 GGUF 文件，请保留这些文件。流式视觉头还需约 0.9 GiB 的缓存空间。

首次加载耗时较长，因为 SnowLLM 需要将专家权重转换为适合 GPU 计算的格式，并写入 SSD。默认缓存目录为 `~/.cache/snowllm/experts/snowllm-iq-v1`。

再次加载相同权重时，SnowLLM 会复用已有缓存，只补齐缺失的部分。启动日志会显示新建和复用的专家数。磁盘空间不足或写入失败时，SnowLLM 会停止加载并报错。

### 用多块 SSD 加速专家读取

一块 SSD 即可使用。如果有多块物理 NVMe 盘，在每块盘上各设置一个专家缓存目录，有助于提高并行读取速度。同一块盘上的多个目录共享磁盘带宽。SnowLLM 会尽量均分缓存，不会根据各盘的实际读速调整分配比例。

在 Web UI 的 **设置 → 开发者设置 → MoE 专家缓存目录** 中填写路径，保存后卸载所有模型再重新加载。使用命令行时，在启动前设置 `SNOWLLM_MOE_CACHE_DIRS`。Linux 用冒号分隔路径，Windows 用分号。

::: code-group

```bash [Linux]
export SNOWLLM_MOE_CACHE_DIRS=/mnt/ssd1/snowllm/experts:/mnt/ssd2/snowllm/experts
```

```powershell [Windows PowerShell]
$env:SNOWLLM_MOE_CACHE_DIRS = 'D:\SnowLLM\experts;E:\SnowLLM\experts'
```

:::

更改缓存目录后，已有缓存仍保留在原处。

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

启用视觉头后，可以用 `--vision-placement disk` 将视觉头中的大型投影权重保存在磁盘上。SnowLLM 只在处理图片时读取这些权重，纯文本请求会跳过这一步。视觉头卸载可以单独使用，也可以和 MoE 专家卸载一起使用。

```bash
snowllm b/qwen3.8-flash-next:iq4-mtp-adaptive:vision=bf16 --max-model-len 8192 --vision-placement disk
```
