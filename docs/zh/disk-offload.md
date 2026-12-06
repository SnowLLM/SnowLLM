# 磁盘卸载 {#disk-offload}

::: tip 在线生成命令或使用 Web UI
显存放不下全部模型权重时，SnowLLM 可以将 MoE 模型的路由专家权重或多模态模型的视觉头权重保存在 SSD 上，推理时再按需读入显存。

- **命令行**　在[官网模型目录](https://snowllm.dev/recipe/)选择模型，配置卸载参数，然后复制启动命令。
- **Web UI**　在[模型加载窗口](./webui)中，设置显存预算和磁盘卸载上限即可按需卸载路由专家。要卸载视觉头，先启用视觉头，再将「视觉权重放置」设为「从磁盘流式读取」。
:::

## MoE 路由专家卸载

SnowLLM 按需从 SSD 将路由专家权重读入每层的显存缓存，缓存满时按最近最少使用（LRU）策略换出当前计算用不到的专家。

目前支持路由专家磁盘卸载的模型包括 Qwen MoE、Gemma 4 26B-A4B IT、MiniCPM-V 4.7、GLM-5.3-Flash、DeepSeek V4/V4.1、Inkling 2 Mini 和 LFM2.5-8B-A1B。Gemma 4 需要配合支持该模型专家卸载的 SnowLLM-Kernels 构建。

### 按显存预算自动卸载

启动模型时设置显存预算和允许卸载的专家权重上限。例如，下面的配置将 GPU 预算设为 64 GiB，允许最多 32 GiB 的路由专家权重卸载到磁盘：

```bash
snowllm b/qwen3.8-flash-next:iq4-mtp-adaptive --max-model-len 8192 --max-gpu-mem 64GiB --max-disk-offload 32GiB
```

SnowLLM 根据实际显存缺口决定卸载量。服务就绪后，查看 `/health` 中的 `runtime_config.disk_offloaded_weight_bytes`：大于 0 表示已启用专家磁盘卸载，数值为实际卸载的权重字节数。模型能在预算内完整驻留时，该值为 0。

### 固定每层的显存缓存槽数

Qwen3.8 Flash Next 每层有 512 个路由专家。每层保留 384 个显存缓存槽，对应下方曲线中 25% 的卸载比例。

```bash
snowllm b/qwen3.8-flash-next:iq4-mtp-adaptive --disk-offload-gpu-cache-experts 384
```

### 用多块 SSD 加速专家读取

启动服务前，设置环境变量 `SNOWLLM_MOE_CACHE_DIRS`，将专家缓存目录分别放在不同的**物理 SSD** 上。Linux 用冒号分隔目录，Windows 用分号。设置后，在同一终端启动模型。

::: code-group

```bash [Linux]
export SNOWLLM_MOE_CACHE_DIRS=/mnt/ssd1/snowllm/experts:/mnt/ssd2/snowllm/experts
```

```powershell [Windows PowerShell]
$env:SNOWLLM_MOE_CACHE_DIRS = 'D:\SnowLLM\experts;E:\SnowLLM\experts'
```

:::

Qwen MoE、Gemma 4 等模型按层轮流放置缓存文件，两块盘分别承担读取不同层的工作。DeepSeek V4 非 VQ 的持久化缓存会把同一专家的权重记录分条存到各盘，一次缓存未命中也可以并行读多块 SSD。VQ 路径直接读取原始 GGUF，读取位置由 GGUF 分片所在的磁盘决定。

当专家读取成为瓶颈时，多块 SSD 可以提高可用读取带宽，实际收益取决于后端和缓存命中率。

使用 Web UI 时，可直接在 **设置 → 开发者设置 → MoE 专家缓存目录** 中填写并保存上述路径列表。卸载全部已加载模型并重新加载后生效。启动 Web UI 时设置的环境变量优先。

### 卸载比例对性能的影响

Qwen3.8 Flash Next 每层有 512 个路由专家。在 PG-19 上，开启卸载机制并将每层常驻槽位从 512 减到 384（卸载 25%），服务峰值显存从 **81.5 GiB 降至 67.2 GiB**。Prefill 从 1,200 降至 449 tok/s，decode 从 45.2 降至 41.9 tok/s。

**测试配置**　Radeon 8060S，单块 PCIe 4.0 SSD。使用 `b/qwen3.8-flash-next:iq4-mtp-adaptive` 的默认配置：409,600-token 上下文、4 个请求槽、adaptive MTP，前缀缓存开启（比例 0.08）。PG-19 和 file-edit 均为单并发、1,024 个输入 token。测试使用支持混合量化专家整批 prefill 的本地内核构建。

**0% 卸载对照**　两组都让全部专家驻留显存。常规配置在每层保留全部 512 个专家时直接使用常驻权重。为单独测量缓存机制的开销，开启组使用测试构建保留缓存路径，在计时前装满全部槽位。两个负载在测量期间的专家缓存未命中数均为 0。

| 卸载机制 | 负载 | 峰值显存（GiB） | Prefill（tok/s） | Decode（tok/s） |
| --- | --- | ---: | ---: | ---: |
| 关闭 | PG-19 | 81.58 | 1,307 | 50.2 |
| 开启 | PG-19 | 81.51 | 1,200 | 45.2 |
| 关闭 | file-edit | 81.58 | 1,293 | 100.1 |
| 开启 | file-edit | 81.51 | 1,210 | 89.5 |

#### Prefill

![PG-19 和 file-edit 的 prefill 吞吐随服务显存的变化](/benchmarks/qwen38-disk-offload/prefill.svg)

#### Decode

![PG-19 和 file-edit 的 decode 吞吐随服务显存的变化](/benchmarks/qwen38-disk-offload/decode.svg)

横轴是服务峰值显存，每 0.2 秒采样并扣除启动前的设备占用。连线从左到右对应开启卸载机制后的 75%、50%、25% 和 0% 卸载比例，叉号单独标出关闭卸载机制的基线。每档每个负载预热 1 次，保留 4 次请求。Prefill 取首个保留请求的输入长度除以首 token 时延，decode 取 4 次请求吞吐的中位数。测试进程组的主机内存上限为 16 GiB，部分测试触发了内存回收。

## 多模态视觉头卸载 {#多模态模型的视觉头卸载}

启用视觉头后，可以用 `--vision-placement disk` 将视觉头中的大型投影权重保存在磁盘上。处理图片时，SnowLLM 按需读取这些权重。纯文本请求会跳过这一步。此选项可以单独使用，也可以与 MoE 专家卸载同时启用。

```bash
snowllm b/qwen3.8-flash-next:iq4-mtp-adaptive:vision=bf16 --max-model-len 8192 --vision-placement disk
```
