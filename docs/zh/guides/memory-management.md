# 内存管理

先按模型和量化格式估算权重大小，再为缓存和工作区留出空间。

## 控制内存用量

| 参数 | CLI 默认值 | 怎样降低内存占用 |
| --- | --- | --- |
| `--max-model-len` / `--max-ctx-len` | 400K | 减少所有请求共享的 KV token 容量。 |
| `--max-num-seqs` | 4 | 降低并发，只处理单个请求时设为 `1`。 |
| `--max-num-batched-tokens` | 8192 | 缩小 Prefill 分块以减少工作区内存，长提示词处理可能变慢。 |
| `--prefix-memory-ratio` | 0.08 | 降低前缀快照预算，顺序聊天通常保留默认值。 |

配方可覆盖这些默认值。在 Web UI 加载窗口的「推理设置」可调整上下文、并发和分块。单请求、32K 上下文也可这样启动：

```bash
snowllm MODEL --max-model-len 32K --max-num-seqs 1
```

`MODEL` 是配方名或本地路径。`--max-model-len` 是共享容量，不会乘以并发数。单条请求的输入加输出仍受模型上限约束。需要单独设置扩展比例时，见 [YaRN 别名](../integrations/http-api#yarn-model-aliases)。

## 自动内存放置

优先用自动放置。SnowLLM 先使用显存，不足时再使用已配置的主机内存或磁盘预算。预算是上限，不会自动改变上下文或并发。

| 参数 | 含义 | 默认值 | 示例值 |
| --- | --- | --- | --- |
| `--max-gpu-mem` | 显存上限 | 0.9 | `0.8`、`20GB` |
| `--max-host-mem` | 主机内存上限 | 未设置 | `0.5`、`32GB` |
| `--max-disk-offload` | 最多允许卸载到磁盘的专家权重 | 0 | `80GB` |
| `--host-alloc` | 尽可能使用主机内存分配 | 关闭 | `--host-alloc` |

显存和主机内存上限可填比例（如 `0.9`）或容量（如 `20GB`、`20GiB`）。设置 `--max-host-mem` 后，放不进显存的权重可按需移到主机内存，仍由 GPU 计算。未设置时不启用自动主机权重卸载，但主机缓冲仍受系统可用内存和平台限制。

```bash
snowllm MODEL --max-gpu-mem 20GB --max-host-mem 32GB
```

### 什么时候分配显存

默认 GPU 路径在读取主模型权重正文前分配模型区、共享工作区和额外打包区。此时读取缓冲仍在使用。过去依靠延迟分配工作区才能启动的配置，可能需要增加主机卸载量或减小上下文。

将加载峰值 `load_peak` 与 `load_room` 比较，再将运行峰值 `runtime_peak` 与 `runtime_room` 比较。自动放置可在加载前调整卸载层。开始加载权重后如果容量不足，SnowLLM 会直接报告错误，不再自动重读整模。释放内存或调整预算后再启动。

在 Radeon 8060S 上运行 Linux 版 Flash-Next 时，预热图实测占用 2 MiB，首张主图的驻留增量为 56 MiB，后续主图各增加 2–4 MiB。对这一模型系列，规划器按首个形状 56 MiB、后续形状各 4 MiB 估算。如果预热实测值更大，就采用实测值。每次捕获前都会按此前观测到的最大增量检查剩余空间，因此有两个及以上形状时，最后一个形状也按首个形状的标准计入预算。捕获时仍会核对实际用量。

### 启动失败时怎样调整 {#startup-memory-error}

先看启动日志。如果日志给出 `--max-model-len` 建议值，按该值调整后重新启动验证。要保留上下文，可按实际瓶颈调整：

- **工作区大**：减小 `--max-num-batched-tokens`。
- **并发状态大**：减小 `--max-num-seqs`。
- **预算不足**：有可用显存时提高 `--max-gpu-mem`。主机上限限制权重卸载时，才提高 `--max-host-mem`。
- **原生 Windows 分配失败**：检查 [UMA 和分页文件](./windows-pagefile)。

### Windows GPU 内存检查

在 Windows 上，如果用户未设置 `GPU_RESOURCE_CACHE_SIZE`，SnowLLM 会在 HIP 启动前将它设为 `0`。关闭 PAL 的第二层缓存后，Windows 可以回收更多 Snow Tensor 分配器已释放的内存。修改环境变量后请重启进程。

使用支持内存检查的 SnowLLM-Kernels DLL 时，工作进程会检查 Snow Tensor 新申请的设备内存段和原生锁页内存，日志会给出申请大小和触发的限制。

| 日志中的限制 | 建议 |
| --- | --- |
| GPU segment budget | 加载前，自动放置可在主机或磁盘预算内为可卸载的权重选择位置。使用固定布局时，请减小负载或调整布局。 |
| DXGI budget 或 WDDM residency | 关闭其他占用 GPU 的应用。在核显上，把权重移到主机内存后仍可能占用同一份 Windows 预算。 |
| WDDM shared residency 或 available RAM | 减少锁页缓冲或主机卸载量。单独提高 `--max-host-mem` 无法增加 Windows 可映射的空间。 |
| Windows commit | 检查[分页文件](./windows-pagefile)和其他程序的内存占用。 |

检查使用 Windows 当前的统计值，提交 GPU 命令前可用空间仍可能变化。如果出现 HIP 719 或 `unspecified launch failure`，请重启受影响的工作进程，并检查日志中最先出现的错误。仅凭这条报错无法判定是哪笔分配出了问题。

内存池的生命周期和重试条件见 [Windows HIP 内存分配检查](../development/windows-memory)。

### 主机内存分配模式

核显只预留少量显存时，可用 `--host-alloc` 从主机内存分配，计算仍由 GPU 执行。用 `--max-host-mem` 限制用量。

```bash
snowllm MODEL --host-alloc --max-host-mem 24GiB
```

`--host-alloc` 与 host/disk offload 互斥。

## 磁盘权重卸载

当显存和可用主机内存仍不足时，可以将部分专家权重留在磁盘。GPU 缓存近期使用的专家，需要时再从磁盘读取。这能降低显存占用，但磁盘读取会增加推理耗时。

例如，允许最多 80GB 专家权重放到磁盘：

```bash
snowllm MODEL --max-gpu-mem 0.9 --max-disk-offload 80GB
```

`80GB` 是上限，实际需要多少就卸载多少。它限制的是卸载的权重，不是磁盘缓存文件大小；运行时仍需为 GPU 专家缓存和读取缓冲留出空间。

使用自动放置和磁盘上限时，若加载权重前测得 GPU 容量缺口，规划器可在主机和磁盘上限内缩小每层 GPU 专家缓存。显式设置每层专家槽位数会固定缓存大小。

专家缓存与多盘配置见[磁盘卸载指南](../disk-offload)。

可用 `SNOWLLM_MOE_CACHE_DIRS` 指定缓存位置。通用后端按层分配目录；DeepSeek V4 非 VQ 支持跨目录的持久化分条缓存。Linux 用 `:` 分隔路径，Windows 用 `;`。

::: code-group

```bash [Bash]
export SNOWLLM_MOE_CACHE_DIRS=/mnt/ssd1/moe:/mnt/ssd2/moe
snowllm MODEL --max-disk-offload 80GB
```

```powershell [PowerShell]
$env:SNOWLLM_MOE_CACHE_DIRS = 'D:\SnowLLM\moe;E:\SnowLLM\moe'
snowllm MODEL --max-disk-offload 80GB
```

:::

## 手动内存放置

::: warning
手动放置需要充分理解模型的权重分组、内存占用和卸载机制。配置不当可能导致内存不足或性能下降，通常建议使用自动内存放置。
:::

通常只需设置三个上限。自动规划优先在 GPU 驻留权重，显存不足时先使用允许的主机预算，再将可卸载的路由专家放到磁盘。手动放置可以用同一张映射指定三个位置。

```bash
snowllm MODEL --max-gpu-mem 64GiB --max-host-mem 16GiB --max-disk-offload 32GiB
snowllm MODEL --device-map '*=gpu,head=host,experts=disk' --max-host-mem 16GiB --max-disk-offload 32GiB
```

未指定的权重默认在 GPU。`head=host` 将输出层放到主机，`experts=disk` 允许从磁盘按需换入路由专家。给出磁盘上限时按实际缺口计算 GPU 缓存槽位；单独将专家显式映射到磁盘时，默认每层保留路由 top-k 个 GPU 槽位。可用 `--disk-offload-gpu-cache-experts N` 设置每层 GPU 缓存预算。DeepSeek V4.1 Flash 默认[按层重新分配](../disk-offload#v41-expert-cache)，可用 `--dsv41-expert-cache-ratio 1.0` 恢复均分。所有已配置的容量上限仍生效。

### 按层放置权重 {#layer-placement}

每条规则写成 `权重组选择器=位置`。位置可以是 `gpu`、`host` 或 `disk`。disk 仅接受路由专家组 `experts`。下面两列使用相同的层选择规则。

| 选择范围 | 主机内存 | 磁盘 |
| --- | --- | --- |
| 全部符合条件的专家层 | `experts=host` | `experts=disk` |
| 指定层号 12（从 0 编号） | `experts[12]=host` | `experts[12]=disk` |
| 层号 14 到 40，含两端 | `experts[14-40]=host` | `experts[14-40]=disk` |
| 选取至多两个符合条件的层 | `experts:2=host` | `experts:2=disk` |

一组权重可以分配给多个位置。加载器先分配明确指定的层号和范围，再按规则的书写顺序处理 `:N`。每条数量规则从余下符合条件的层中按该组权重大小降序选取，同大小时优先选层号小的。整组规则接收剩余符合条件的层。显式范围重叠或某个明确指定的层不支持目标位置时，加载器会报错。

```bash
snowllm MODEL --device-map '*=gpu,experts[12]=host,experts[14-40]=disk'
```

#### 仅指定主机分组的简写

例如，将一层专家的 down 投影权重放到主机内存：

```bash
snowllm MODEL --device-map experts.down:1 --max-host-mem 32GB
```

常用写法如下：

| 写法 | 含义 |
| --- | --- |
| `experts` | 将专家权重分组放到主机内存。 |
| `experts:2` | 将两层的专家权重放到主机内存。 |
| `experts.down:1` | 只将一层专家的 down 投影权重放到主机内存。 |
| `experts:2,head` | 同时放置两层专家权重和输出层权重。 |

冒号后的数字是层数，不是层号；SnowLLM 按该分组的权重大小，从大到小选择层。`--max-host-mem` 仍限制主机内存使用，指定的权重放不下时会报错。

旧式主机分组简写与 `--host-alloc`、`--max-disk-offload` 互斥。

## 视觉权重放置 {#vision-weight-placement}

显存紧张时用 `--vision-placement disk`，图片编码时按需读取，纯文本请求不读视觉权重。频繁处理图片且显存充足时用 `--vision-placement gpu`，避免重复读取。详见[视觉头卸载](../disk-offload#多模态模型的视觉头卸载)。
