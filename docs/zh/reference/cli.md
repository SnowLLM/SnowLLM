# 命令行选项 {#cli-options}

以下选项用于 `snowllm PATH|RECIPE`，按 `snowllm --help` 的分组排列。

```sh
snowllm qwen3.6-35b-a3b-fp8 --max-model-len 32k --num-spec 2
```

`--mtp-head`、`--vision-head`、`--processor-dir` 和 `--chat-template` 支持绝对路径。相对路径以模型目录为基准。直接指定 GGUF 时，以该文件所在目录为基准。

默认值来自 CLI 解析器，方案或模型架构可能调整它们。显式参数优先，但容量规划器可能按下述规则选择其中一项重新计算。

## 模型配方

`snowllm pull inkling-2-mini` 与 `snowllm inkling-2-mini` 按整机物理内存选择同一预设。给另一台机器准备模型时，可在两个命令中都传 `--recipe-memory 32`，单位为 GiB。启动时内存规划器仍会检查实际可用的 RAM 与显存。

`snowllm recipes --bundle` 列出 wheel 内置的名称。可以用 `模型ID:预设名` 固定配置，例如 `qwen3.8-flash-next:iq4-mtp-adaptive`。其他支持的量化与草稿组合以 `模型ID:量化变体:草稿` 列出。显式 CLI 参数覆盖预设。[v3 在线目录](https://snowllm.dev/recipe-v3.json) 列出量化变体、支持的草稿参数、推荐内存档位及推理默认值。原有配方 ID 继续对应原配置。

在 v3 模型配方中，如果草稿有独立的 checkpoint 来源，且无需从主权重包读取额外文件，各量化变体会自动继承该方法。模型定义了 `none` 时，各变体也可关闭投机解码。变体的 `specs` 列出原生 MTP 等依赖权重包的方法，`exclude_specs` 可排除不兼容的方法。spec 的 `checkpoint` 字段引用模型 `sources` 中的条目，由该条目指定仓库、revision、文件和安装子目录。用 `spec_label` 设置 `DFlash2@san-digital` 这样的名称，即可在 CLI 和 WebUI 中选择对应的 checkpoint。

Qwen3.8 Flash Next 的 Unsloth Dynamic v3.1 UD-IQ2_XS 预设为 `b/qwen3.8-flash-next:iq2-mtp-adaptive`。下载量约 79.53 GB，包含 BF16 视觉投影和共享 Q8_0 MTP 头。使用 `b/qwen3.8-flash-next:ud-iq2-xs-ud3.1:none` 可跳过 MTP 头下载并关闭投机解码。两种配置的上下文长度、并发数和 prefill 分块大小均继承引擎默认值。

在预留 64 GiB 显存的 Radeon 8060S 上，自适应 MTP 按引擎默认的 409600 token 上下文、并发 4 规划需要 68.52 GiB。启动时加上 `--max-model-len 32768 --max-num-seqs 2`，保持 prefill 分块为 8192，显存规划降至 56.69 GiB，两个请求共享 32768 token 的 KV 缓存。

Qwen3.8 Flash Next 提供 `DFlash2@incoai`（原版，默认上限 8）和 `DFlash2@san-digital`（续训版，默认上限 16），两者默认开启自适应起草。可用 `--dflash-block` 或 WebUI 的「草稿块大小」输入从 1 到该 checkpoint 上限的任意整数。块长包含锚点，例如填 12 时每轮最多起草 11 个候选 token。显式填 0 使用引擎默认值 8。

```sh
snowllm pull b/qwen3.8-flash-next:ud-q3-k-xl-ud3.1:DFlash2@san-digital
snowllm b/qwen3.8-flash-next:ud-q3-k-xl-ud3.1:DFlash2@san-digital --dflash-block 12
```

### 本地配方 {#local-recipes}

用模型目录或首个 GGUF 分片创建本地配方，再添加一个 64K 上下文预设并启动。

```sh
snowllm recipe create my-model --model /models/MyModel
snowllm preset create my-model:long --max-model-len 64k
snowllm local/my-model:long
```

也可以用 `snowllm recipe clone b/qwen4-35b-a3b my-qwen` 复制内置配方。副本独立保存配置，共用原有权重。

用 `snowllm recipes --local` 查看本地配方，`snowllm local/ID` 启动默认预设。CLI 和 Web UI 共用[配置文件](./configuration)旁的 `recipes/ID.json`。

## 服务 {#serving}

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `PATH` / `--model PATH` | 未设置 | 模型目录、已下载的配方或指定的 GGUF 文件。分片模型传入第一片。 |
| `--chat-template FILE` | `chat_template.jinja` 或内置模板 | 为 GGUF 模型指定独立的 Jinja 聊天模板文件。 |
| `--dir DIR` | 未设置 | 从指定的模型目录读取所选配方的收据和权重。 |
| `--host` | `127.0.0.1` | API 监听地址。 |
| `--api-key-file` | 未设置 | 存放推理 API Key 的文件，也可用环境变量 `SNOWLLM_API_KEY` 设置。 |
| `--enable-api-auth` | 未设置 | 开启推理认证，按需初始化 Key 文件。对应的 JSON 字段是 `enable_api_auth`。 |
| `--port` | `8000` | API 监听端口。 |
| `--served-model-name` | 未设置 | `名称` 继承默认 YaRN 倍率，`名称=倍率` 可显式指定。支持多个名称，显式配置的 ID 优先于自动生成的 [YaRN 别名](../integrations/http-api#yarn-model-aliases)。 |
| `--default-max-tokens` | 未设置 | 默认回复上限；未设置时使用剩余上下文。 |
| `--seed` | 未设置 | 采样随机种子。 |

## 容量 {#capacity}

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `--max-num-seqs` | `4` | 最大并发请求数，最多 256；每个请求持有注意力状态。 |
| `--max-model-len` / `--max-ctx-len` | `409600` | 所有请求共享的 KV token 总容量。单请求的输入与输出总长度不超过该值和模型支持上限中的较小值。基础模型 ID 按单请求上限确定默认 YaRN 倍率。 |
| `--max-gpu-mem` | `0.9` | GPU 内存上限：比例（`0.9`）或容量（`20GB`、`20GiB`）。 |
| `--max-host-mem` | 未设置，不自动 host 卸载 | host 缓冲上限：比例或容量；显式设置后允许自动 host 权重卸载。未设置上限时，主机缓冲受可用 RAM 和平台映射限制约束。 |
| `--host-alloc` | 关闭 | 通过映射的 `hipHostMalloc` 分配 GPU Tensor：权重、KV、workspace 和临时 Tensor 均使用主机 RAM；与 host/disk offload 互斥。 |
| `--device-map` | `auto` | 默认依次用 GPU、主机和磁盘预算。可按权重组指定位置，例如 `*=gpu,experts[12]=host,experts[14-40]=disk`。 [层选择语法](../guides/memory-management#layer-placement) |
| `--offload-ratio` | 未设置 | 最终权重总字节数中驻留主机内存的比例，取值 0–1。通过 `--device-map auto` 开启卸载，实际比例按可放置的权重分组和层取整。 |
| `--host-offload` | 兼容参数 | 将至少指定大小的模型权重放到主机内存，例如 `8GiB`，按权重分组取整；与 disk 目标独立，`0` 禁用 host 卸载。与 `--offload-ratio`、固定分组的 `--device-map` 互斥。 |
| `--max-disk-offload` | 未设置 | 自动磁盘卸载的专家权重上限；不限制 cache 文件大小。 |
| `--disk-offload-gpu-cache-experts` | `0` | 每个可卸载 MoE 层的 GPU 缓存预算，以路由专家槽数计。DeepSeek V4.1 Flash 默认在磁盘层间重新分配预算。指定槽数时至少为路由 top-k。原生磁盘代理支持 Decode 图回放。 |
| `--dsv41-expert-cache-ratio` | `1.2` | 仅 DeepSeek V4.1 Flash 使用。每个全长层与每个回放层的目标专家缓存槽数比，须为有限正数。设为 `1.0` 恢复均分。 |
| `--moe-cache-mode` | `all` | `all` 换入 gate/up 和 down，`down` 仅换入 down，`auto` 按显存预算选择。VQ 的三组矩阵共用一个记录，使用 `all` 或 `auto`。 |
| `--prefix-memory-ratio` | `0.08` | 前缀快照内存预算与基础缓存内存的比例。 |
| `--num-kv-blocks` | 未设置 | 手动设置 KV 缓存块数。 |

对于显存预留较小的核显，可以使用 `snowllm MODEL --host-alloc`。
计算仍在 GPU 上执行，Tensor 存储改用 `hipHostMalloc` 映射的主机 RAM，并保留分配缓存和独立的 graph 内存池。
容量规划按 主机内存上限、当前可用 RAM 和可复用的分配缓存核算；host 预算与 GPU 显存上限独立。
驱动内部的 GPU 分配仍需要预留显存。模型加载会在 pin 权重前，按实际 shape 规划的加载峰值检查 RAM 容量。
PyTorch graph 初始化还可能为厂商库句柄分配显存，这部分不经过 Tensor host 内存池。
decode graph 和异步推理 worker 同样使用 host 分配池。host 分配器限制新申请的缓存段，已有缓存段及已登记的 I/O、调度缓冲共同占用 host 预算。
该参数与 `--host-offload`、`--max-disk-offload`、`--offload-ratio`、启用卸载的 `--device-map`、MoE LRU 设置互斥，host offload 字节数为 `0` 也不能同时指定。
显式的命令行分配/卸载选项会覆盖冲突的 recipe 默认值；可用 `--no-host-alloc` 关闭 recipe 中默认启用的 host allocator。

`--max-disk-offload` 限制最多可卸载到磁盘的专家权重。GPU 放不下时按需使用 host、disk 预算，放得下则保持 GPU 驻留；超出上限时报错。

显存、主机内存和磁盘卸载上限都接受 `10G` 这类简写，等同于 `10GiB`。如果用十进制单位，请写 `10GB`。

```bash
snowllm MODEL --max-gpu-mem 64GiB --max-host-mem 16GiB --max-disk-offload 32GiB
```

固定槽位数也须满足磁盘上限。旧参数名 `--moe-cache-experts` 仍可使用。DeepSeek V4 非 VQ 支持少于 top-k 个槽位。

内存参数只设置上限，不是需要占满的目标。context 默认 409600 tokens，prefill chunk 默认 8192 tokens；recipe 可以提供明确的默认值。CLI 不再反推或替换 context、util 或显式 offload 比例。配置 host 或 disk 上限后，自动按 GPU → host → disk 放置；未配置下一层预算时不会自动卸载。详见[内存管理](../guides/memory-management.md)。

默认 KV 总容量为 `--max-model-len` 指定的 token 数，由所有请求共享，并使用对应模型的状态和滑动窗口布局；并发数不会乘到总容量上。单请求上限为共享容量与模型支持上限中的较小值。`--num-kv-blocks` 可显式覆盖缓存池大小。前缀 checkpoint 空间按这份缓存需求核算，不按空闲显存扩大。提高预算不会自动扩张缓存；预算不足时报错，不自动缩短 context 或调整 chunk。

```bash
snowllm MODEL --max-gpu-mem 0.8 --max-host-mem 0.5
snowllm MODEL --max-gpu-mem 16GiB --max-host-mem 8GiB
snowllm MODEL --host-alloc --max-host-mem 16GiB
```

不带单位的数值表示 `(0, 1]` 范围内的比例；容量必须带单位，例如 `20GB` 或 `20GiB`（GB = 10⁹ 字节，GiB = 2³⁰ 字节）。磁盘上限只接受容量。已有 GPU 占用从上限中扣除。host 上限约束受管 mapped/pinned 缓冲和 I/O staging，并受可用 RAM 限制，不等于进程 RSS 上限。显式 CLI 预算覆盖 recipe 预算。Web UI 的显存上限输入框支持相同的比例或容量写法。

这些上限用于规划放置。规划器会为驱动和计算图开销留出预算，启动期间可用内存仍可能变化。默认 GPU 路径会在读取主模型权重前分配共享工作区。两个阶段的峰值见[内存管理](../guides/memory-management.md)。`--gpu-memory-utilization` 保留为 `--max-gpu-mem` 比例形式的隐藏别名。旧的 `--gpu-memory-limit` 及多参数联合求解已移除。

## 吞吐 {#throughput}

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `--num-spec` / `--num-speculative-tokens` | `2` | 每步 MTP 草稿 token 数，启用 `--mtp-adaptive` 后表示上限。设为 `0` 可禁用 MTP。 |
| `--mtp-adaptive` | 关闭 | 根据目标模型的验证结果调整 Qwen3.6、Qwen3.8 和 GLM-5.3-Flash 的原生 MTP 草稿长度。`--num-spec` 设置上限（正整数）。 |
| `--mtp-head-shortlist` | 关闭 | 在支持的 GGUF MTP 草稿头上初筛，再用原始权重重算。裸开关沿用 Q4。见[适用模型和额外显存](./models#mtp-head-shortlist)。 |
| `--mtp-head-shortlist-quant` | `q4` | 启用筛选后可选 `q4`（128 个候选）或 `q2`（512 个候选）。Q2 需要兼容的内核和 [GGUF 输出头](./models#mtp-head-shortlist)。GLM-5.3-Flash 仅支持 Q2 筛选。 |
| `--mtp-prompt-lookup` | 关闭 | 复用当前请求文本和工具返回内容作为草稿，交由目标模型验证。 |
| `--spec-tool-draft` | 关闭 | 在自适应推测解码中，起草模型原生的工具调用标记，或根据工具 Schema 提议已确定的 token。每个候选 token 均由主模型验证。 |
| `--mtp-head FILE` | 自动识别 | 指定独立的 GGUF MTP 头。要求 `--num-spec` 大于零，且不能同时使用 `--dflash`。 |
| `--dflash` | 未设置 | DFlash 或 DSpark 草稿模型文件或目录。Safetensors 草稿文件需要同目录的 `config.json`。替代 MTP 并共享内存预算。 |
| `--dflash-block` | `0` | DFlash/DFlash2 块长，含锚点。省略时沿用配方；设为 `0` 时取 8（DSpark 取 checkpoint 块长）。 |
| `--dflash-adaptive` | 关闭 | 逐轮调整 DFlash、DFlash2 和 Inkling DSpark 的验证宽度，上限由 `--dflash-block` 指定。 |
| `--dflash-p-min` | `0.0` | DSpark 置信度阈值；`0` 禁用提前停止。 |
| `--kv-cache-dtype` | `bf16` | `bf16` 和 `auto` 均使用 BF16。Qwen3.8-Flash-Next 和 Qwen4-35B-A3B 的 [QSA 缓存](../guides/performance#long-contexts)还可选实验性的 `int8` 和 `nvfp4`。其他模型对 INT8 的支持情况各异。 |
| `--max-num-batched-tokens` | `8192` | 固定预填充分块大小，如 `2k`。见[调优指南](../guides/performance#prefill-chunk-size)。 |
| `--batch-prefill` | 关闭 | 批量处理新提示词；要求 --num-spec 0，可能改变输出。 |
| `--mtp-window` | `0` | MTP 可见的最近 token 数；`0` 使用完整上下文。 |
| `--mtp-sinks` | `64` | 配合 --mtp-window 保留的开头 token 数。 |

启动时，SnowLLM 为两个及以上请求的批次预抓推测解码图，每个请求最多覆盖 7 个草稿 token，加上锚点共 8 行验证。单请求按配置深度预抓。启动时优先捕获计划内的主模型解码图，再捕获可选的草稿图。主图捕获期间预算耗尽会导致启动失败。计划外形状和未捕获的草稿步骤使用 eager 执行。可用 `--enforce-eager` 关闭图执行。

## 多模态 {#multimodal}

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `--limit-mm-per-prompt` | `4` | 每个请求允许携带的图片数。 |
| `--vision-head FILE` | 配方选择或自动识别 | 指定 GGUF 视觉头。设为 `none` 可仅加载文本模型。 |
| `--processor-dir DIR` | 模型目录 | 从该目录读取 GGUF 模型的 `preprocessor_config.json` 和 `video_preprocessor_config.json`。 |
| `--vision-placement {auto,gpu,disk}` | `auto` | 选择视觉权重常驻 GPU 或在编码图片时从磁盘读取。自动模式对聊天模型使用磁盘，对 MinerU 使用 GPU。 |
| `--allow-image-urls` | 关闭 | 允许获取 HTTP(S) 图片；data URL 始终可用。 |

## 诊断 {#diagnostics}

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `--version` | — | 显示当前版本后退出。 |
| `--enforce-eager` | 关闭 | 禁用 GPU 图执行。 |
| `--enable-profiler` | 关闭 | 启用由 `POST /start_profile` 和 `POST /stop_profile` 控制的 torch profiling；启动时不自动采集。 |
| `--profiler-dir` | `SNOWLLM_TORCH_PROFILER_DIR` 或 `~/.cache/snowllm/profiler` | Trace 输出目录；配合 `--enable-profiler` 使用。 |
| `--stats-interval` | `10.0` | 吞吐日志间隔（秒）；`0` 禁用日志。 |
| `--stats-exact` | 关闭 | 每步同步以测量 GPU 时间；会降低推理速度。 |

兼容旧用法：`--profile-dir DIR` 和非空的 `SNOWLLM_TORCH_PROFILER_DIR` 也会启用
profiling 端点。完整流程见 [curl profiling 示例](../integrations/http-api#profiling)。

## 专家磁盘缓存

启用 `--disk-offload-gpu-cache-experts` 或 `--max-disk-offload` 后，可以用 `SNOWLLM_MOE_CACHE_DIRS` 指定一个或多个目录。Linux 用 `:` 分隔，Windows 用 `;` 分隔：

::: code-group

```bash [Bash]
export SNOWLLM_MOE_CACHE_DIRS=/disk-a/snowllm-experts:/disk-b/snowllm-experts
```

```powershell [PowerShell]
$env:SNOWLLM_MOE_CACHE_DIRS = 'D:\SnowLLM\moe;E:\SnowLLM\moe'
```

:::

通用路径在加载时将专家权重写入进程专用的临时文件。默认目录是 `~/.cache/snowllm/experts`，指定多个目录时按层轮换。所需磁盘空间包含每个卸载层全部 routed expert 在所选模式下的数据。VQ 直接读取原始 GGUF，包括分片文件。

**DeepSeek V4 非 VQ 的持久化分条缓存**。为此模型设置上述目录会选用以下兼容路径。

缺失记录在首次使用时从 GGUF 生成。后续直接读取预重排的量化权重，省掉 GPU 重排，保留最后的 LRU 入槽复制。
每个专家的数据都按 4 KiB 对齐切分到各个目录，由同一批量 I/O 队列读取，因此单个专家 miss 也可以并行利用多块盘。
同一物理盘上的多个目录不会增加磁盘带宽；实际加速还受 I/O 和内存带宽限制。

文件按层和 projection 分组，为该层全部专家预留固定偏移；不支持稀疏文件的文件系统可能在首次使用时分配整个分片。
缓存标识包含源文件信息、模型尺寸、格式、布局版本和目录顺序。写入中断、分片缺失或文件截断时会重建相应记录。
支持 `all` 和 `down` 模式，也可以在改变 LRU 容量后复用。取消该变量即可恢复直接读取 GGUF。

`all` 模式在本批路由集合能放入缓存且存在 miss 时，先计算命中的 routed expert 和常驻的 shared expert，
并在独立 stream 换入未命中权重；随后只计算未命中专家，按原顺序统一归并。

## 子命令 {#commands}

使用 `snowllm COMMAND --help` 查看各命令的选项。

| 命令 | 用途 |
| --- | --- |
| `webui` | 启动本地模型管理服务和浏览器界面。 |
| `pull [RECIPE]` | 下载模型。 |
| `recipes` | 列出可用方案。 |
| `pi` | 将 Pi 连接到 SnowLLM。 |
| `load MODEL` | 在运行中的服务里加载模型。 |
| `unload` | 卸载当前模型。 |
| `status` | 显示服务状态。 |

模型管理见 [Web UI](../webui)，调优建议见[性能调优](../guides/performance)。

## 性能测试 {#benchmark}

```sh
snowllm bench run --model-id MODEL_ID --isl 1k,8k --osl 256 --reps 4 --warm 1
snowllm bench run --model-id MODEL_ID --workload file-edit --isl 1k,8k
snowllm bench list
snowllm bench show RUN_ID
snowllm bench cancel RUN_ID
snowllm bench export RUN_ID --out result.json
```

测试 WebUI 服务中已加载的模型。`--conc` 支持逗号分隔的并发档位，`--thinking` 支持 `auto|on|off`；`--detach` 后台运行，`--out` 在测试成功完成后导出标准结果行。`export --results-only` 仅导出结果行，否则导出完整记录。上述子命令支持 `--admin-host`、`--admin-port`、`--admin-url` 和 `--admin-api-key-file`。默认配置、独占行为和指标口径见 [Web UI 性能测试](../webui#benchmark)。原有 `benchmarks/bench_context.py`、`run.sh` 和 `perf_sweep.sh` 入口继续可用。

直接测试普通推理服务或外部 HTTP 服务时，可使用安装包自带的标准客户端：

```sh
snowllm bench context --base-url http://127.0.0.1:8000/v1 \
  --model SERVED_NAME --tokenizer /models/example \
  --isl 1024,8192 --osl 256 --reps 4 --warm 1 --out results.json
```

`context` 与旧 `benchmarks/bench_context.py` 的参数和默认值相同；它不管理模型加载和服务独占，请确保服务端运行配置和测试期间的请求隔离符合测试要求。
