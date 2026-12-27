# Snow Tensor 和静态工作区

语言模型、投机解码、配套视觉编码和权重加载使用 Snow Tensor。CPU 计算由 NumPy 和 ml-dtypes 提供，GPU 计算由预编译的 HIP 内核提供。MinerU 的 VLM 和 8 个 ONNX 辅助模型同样使用 Snow Tensor，共用 SnowLLM 的显存分配器和当前 HIP stream。部分外部参考测试仍使用 PyTorch。

## 从哪里开始读

路径相对于 `src/snowllm/`。

| 入口 | 职责 |
| --- | --- |
| `engine/runner.py::Runner.forward` | 所有语言模型共用的前向入口。命中已捕获的 HIP 图时回放，否则创建上下文并调用当前模型的运行时。 |
| `engine/paged.py::PagedRuntime` | 默认分页解码路径。调用 `model(ctx, out=runner.x[:ctx.M])`，按请求选出需要的隐藏状态并计算 logits。 |
| `models/lfm2/model.py`、`engine/paged.py` | LFM2 的网络前向、卷积状态和前缀恢复。卷积和 QKV 算子在 `ops/lfm2.py`。 |
| `engine/resources.py::plan_activations`、`ops/arena.py::Arena` | 在一次 trace 中遍历预填充、解码和投机执行路径，冻结共享工作区。保留输入的后处理阶段按分配顺序测量额外空间。 |
| `snow/syntax.py`、`snow/control.py`、`snow/dim.py` | 把显式标注的主机分支降为函数调用，追踪并回放分支内的分配编号。 |
| `ops/trace.py`、`snow/layout.py` | 从使用记录生成生命周期，选择地址，检查回放请求。 |
| `snow/storage.py`、`ops/allocation.py` | 通过当前 arena 申请张量。与模型一起规划的临时区从这里进入。 |
| `ops/pools.py`、`engine/cache_resources.py`、`checkpoint/gguf/dequant.py` | 按容量分配持久状态、KV 和权重转换临时区。 |

## 模型目录

从 `models/__init__.py::resolve` 查找架构对应的模型包。包的 `__init__.py` 导出加载入口和能力标记。`weights.py` 校验配置并装配权重，`model.py` 定义顶层网络，`layers.py` 实现各层。复用已有实现时可以省略对应文件，例如 MiniCPM-V 的 `weights.py` 复用 Qwen3.5 的网络。

Qwen3.5、LFM2 和 MiniCPM5 都使用默认的 `PagedRuntime`，省略了 `runtime()`。公共 `Runner` 负责计算缓存、检查点和采样工作区的容量。`PagedResources` 通过各层的 `cache_role` 识别 KV、线性注意力和短卷积状态。遵循这些约定的模型只需提供模型组件和前向计算。主模型和 MTP 头共用 `context` 方法，MTP 调用传入 `draft=True`。

在负责打开 `ForwardContext` 的模型或 MTP 入口使用 `@with_forward_context`。它在调用前打开上下文，在正常返回和异常退出时都执行清理。分页执行路径会让工作区计划持续到选行和输出头执行完毕。内部各层沿用已有上下文。若同一个方法需要改写分支，把 `@snow.rewrite` 写在 `@with_forward_context` 下方，紧挨着 `def`。

模型需要自定义缓存、上下文或图捕获时，通过 `model.runtime()` 创建专属运行时，代码放在模型包的 `runtime.py`。独立的多 token 预测头放在 `mtp.py`。Qwen4 的 FP8 校验在 `weights.py`，`ple_io.py` 读取 PLE 元数据并定位分片。

## 公共模型层

普通投影使用 `models/projection.py` 的 `Linear`。加载时调用 `Linear.from_bf16(weight)` 或 `Linear.from_kquant(raw, fmt, n, k, row0=0)`。量化权重的 `k` 是输入列数，`raw` 必须包含完整的量化块。`n` 是实际打包的行数，如果只有部分行有效，用 `rows=` 指定输出宽度。

前向写成 `y = layer(ctx, x)`。输入和输出的宽度分别是 `layer.columns` 和 `layer.rows`，内核使用补齐后的 `layer.k` 和 `layer.n`。输出宽度有补齐时，默认返回切片。下游要求连续存储时，在构造时传入 `compact=True` 或在调用时提供连续的 `out=` 缓冲。即使只有一行，这条路径也执行相同的分配步骤，保证短序列可以回放同一份工作区计划。

DeepSeek V4.1 和 GLM-5 Next 通过重写 `_project` 调用专用内核。词嵌入、输出头、RMSNorm 和融合 MoE 的公共实现分别在 `models/embedding.py`、`models/head.py`、`models/norm.py` 和 `models/moe.py`。

## N-gram 嵌入与视觉编码

Qwen4 PLE 与 DeepSeek V4.1 Engram 共用 `models/ngram.py` 的历史窗口和哈希计算。`models/embedding_table.py` 负责跨分片取行、匹配预取行号和 IQ4 解码。Qwen4 使用两块行号缓冲，读取当前块时可以计算下一块的行号。DeepSeek 在哈希前映射 token ID，遇到图像时重置历史。prefill 逐层复用读取结果缓冲，decode 为图回放保留各层的独立结果。

GLM、DeepSeek V4.1 和 Gemma 4 的公共视觉入口是 `models/gated_vision.py` 中的 `ImageGrid` 和 `GatedVisionTower`。工作区规划和请求分批使用相同的原始网格、合并网格和 token 数。各模型保留自己的缩放策略、像素排列和特殊 token 规则。GLM 将静态图像复制为两个时间平面。DeepSeek 在合并后的每行末尾加入换行符，并计入首尾标记。Gemma 在投影行之外添加图像边界标记。

## RoPE 和 YaRN

`ops.rope_table(theta, dim)` 构造普通旋转频率表。传入 `factor` 和 `original_context` 后，同一个函数会按 YaRN 插值。返回的 `RopeTable` 包含 FP32 的 `inv_freq` 和独立的幅度系数 `mscale`，调用 `.to_device()` 时由 Snow 分配设备存储。

Qwen 加载和运行时切换上下文都通过 `ops.rope_table_from_config` 读取旋转维数。DeepSeek V4 和 V4.1 使用 FP64 计算两套表，普通层用 `rope_theta`，压缩层用 `compress_rope_theta`。压缩层启用 YaRN 时仍设置 `mscale=1.0`。应用旋转的内核取决于布局，DeepSeek 按相邻通道配对，只旋转每个头末尾的 64 维。

Gemma4 和部分视觉编码器通过 `ops.direct_inv_freq` 直接计算 FP32 负指数幂。先计算正指数幂再取倒数会改变舍入结果。视觉工作区可以传入 `out`，直接填充预留的频率表。

## 投机解码

原生 MTP 共用 `engine/speculative/mtp.py::MtpDecoder`。从 `verify_step` 看主模型如何验证草稿，从 `propose_first` 看如何按已接受行生成下一轮草稿。自适应深度由 `adaptive.py::MtpDepth` 决定。外部草稿模型分别走 `dflash.py` 和 `dspark.py`，三条路径共用 `decoder.py` 中的接受统计和停止逻辑。

MTP 和 DFlash 的等宽验证共用 `engine/speculative/decoder.py` 的 `Decoder._verification_batch`，一次准备位置、KV 槽位和状态索引。每个请求的验证长度不同时，见同文件的 `verify_prefixes`。

新增 MTP 头时，先看 `engine/speculative/state.py::MtpState` 的默认布局。只有状态布局不同才需要在模型的 `runtime.py` 设置 `mtp_state`。Gemma4 的 `AssistantState` 复用主模型 KV，GLM 的 `NextNState` 区分正式槽和临时槽，Qwen4 的 `StreamState` 将已接受行的索引器状态复制到临时槽。内存试算和实际启动都会构造同一个解码器类，新增的持久缓冲应在 `reserve` 中声明。分块预填充、状态选择与 HIP 图回放测试见 `tests/test_snow_engine_buffers.py`。

## Tensor 和 DLPack

`snow.Tensor` 和 `snowllm.tensor.Tensor` 指向同一个推理用类型。它支持现有模型用到的视图、索引和算子，不提供自动微分或完整的 PyTorch API。示例中的 `cuda` 是现有模型代码使用的设备名，实际通过 HIP 访问 AMD GPU。

```python
from snowllm import snow, tensor as st

x = snow.arange(12, device="cuda", dtype=st.float32).view(3, 4)
part = x[:, 1:]
y = snow.from_dlpack(part, copy=False)
assert y.data_ptr() == part.data_ptr()
assert y.stride() == (4, 1)
assert y.cpu().tolist()[0] == [1., 2., 3.]
```

`snow.from_numpy` 和 CPU Tensor 的 `.numpy()` 共享存储。只读数组保持只读。DLPack 支持传统胶囊和 1.0 版本，导入时保留生产者及其释放回调。只能消费同一个胶囊一次。跨设备或需要可写副本时，`copy=False` 会报错。负 stride 暂不支持。工作区视图只在计划的生命周期内有效，下一次回放可能覆盖原内容。需要长期保存时，在计划外复制到独立存储。

| 路径 | 用途 |
| --- | --- |
| `tensor/core.py`、`tensor/dlpack.py` | 存储、视图、步长、别名、meta 模式和跨库交换 |
| `tensor/cuda.py` | HIP 分配、流、事件、图回放和设备内存计数 |
| `tensor/ops.py`、`tensor/nn.py` | dtype 和形状检查、CPU 计算、模块遍历以及分配输出 |
| `tensor/native.py` | 在当前 HIP 流上执行逐元素计算、转换、归约、索引、行运算和随机数生成 |
| `tensor/random.py`、`engine/dflash_sampling.py` | 维护随机种子与偏移，图外填充随机数，避免每次回放重复采样 |

原生接口把最多 8 维的形状和以元素为单位的步长作为运行时参数。逐元素操作支持同一视图原地读写。避免使用部分重叠的输入和输出，任意跨步视图的重叠无法全部检出。

可将 `SNOWLLM_LIB` 指向本地内核库。加载绑定时会检查下表中的三个入口，缺失时列出入口名称。传入原生接口的张量超过 8 维时会报错。

| HIP 入口 | 计算范围 |
| --- | --- |
| `snowllm_tensor_op` | 逐元素计算、转换、归约、索引 |
| `snowllm_tensor_rows` | `rms_norm`、`softmax`、`cumsum`、`topk` |
| `snowllm_tensor_rand` | `rand` 使用 64 位种子和偏移，按逻辑元素数推进偏移 |

`topk` 接受 FP16、BF16 和 FP32 分数。并列时优先选择列号较小的元素。值、索引和输入的存储范围必须互不重叠。随机数须在图捕获前生成，并在每次回放前按需刷新。

新算子应先确定输出形状和 dtype，使用 `snow.empty` 或外部传入的 `out`。使用 `st.empty` 直接申请的底层存储不经过激活区规划。驱动、模块和图本身的开销与 Tensor 存储分别计量。

## 请求元数据

`engine/inputs.py` 将循环状态检查点的位置和槽位编号与 token 映射、查询计划一起写入预分配的 int32 输入缓冲区。每个检查点占两个整数，视图只在当前批次有效。检查请求期间的临时分配时，应比较请求前后的 `snowllm.tensor.cuda.allocation_count()`。只看存活字节数会漏掉请求结束前已释放的设备内存。

自适应 DSpark 的草稿图不包含上下文写入，因此 prefill 写完上下文后，第一批草稿就能复用该图。固定长度的草稿图包含上下文写入。验证前缀时，调度器等采样完成后从映射的主机内存读取目标 token，再与主机已有的草稿逐个比较。

排查跨进程的 decode 差异时，先对照平均接受长度（AL）和每步耗时。自适应 DSpark 启动时会测量不同验证行数的耗时。即使固定随机种子，两次测量的差异也可能改变验证宽度和生成结果。在引擎内可按并发数查看 `engine.dflash.costs` 的 `draft`、`graphs`、`eager`（单位为秒），并对照 `engine.dflash.verify_hist` 的增量。下标 0 表示验证一行。若用同一份耗时表做诊断，请单列结果，保留默认启动的对照数据。

## 前向计算中的数据传递

`ForwardContext` 提供请求、缓存、调度信息和工作区。各层通过参数和返回值传递中间 Tensor。以 LFM2 为例，整批请求只计算一次 RoPE 表，卷积层不读取它。

```python
residual = self.embed_tokens(ctx.batch.input_ids)
rope = ops.rope_cos_sin(ctx.batch.positions, self.inv_freq, mrope=False)
x = ops.rmsnorm_rows(residual, self.layers[0].operator_norm, eps=ctx.eps,
                     out=out, round_before_weight=True)
for i, layer in enumerate(self.layers):
    next_norm = self.layers[i + 1].operator_norm if i + 1 < len(self.layers) else self.norm
    x, residual = layer(ctx, x, residual, rope, next_norm)
```

`rmsnorm_residual` 会就地更新残差。LFM2 和 Qwen3.5 的 `model(ctx)` 从工作区取得结果，Runner 通过 `out=` 指定跨调用保留的地址。Qwen4 的主干同时返回输出头输入和残差流。DeepSeek 的 DSpark 草稿模型通过 `embedded=` 和 `pre_head=` 传递输入及归一化前的输出缓冲区。

## 算子的返回值

模型层直接使用算子的返回值。下面的投影和 SwiGLU 都从当前工作区取得输出。

```python
gate = self.gate(ctx, x)
up = self.up(ctx, x)
hidden = ops.swiglu(gate, up, round_silu=True)
return self.down(ctx, hidden)
```

在 `@with_forward_context` 或 `arena.execute` 内，`ops/allocation.py` 的 `result_tensor` 在规划时记录输出，在回放时返回已规划地址上的视图。需要固定输出地址或内核支持原地写入时，可以显式传 `out=`。例如 LFM2 的 MLP 用 `ops.swiglu(gate, up, out=gate, round_silu=True)` 复用已用完的 gate。KV 写入和循环状态更新仍会修改目标缓冲区。

实现算子时，先取得返回的 Tensor，再用 `scratch_buffer` 或 `arena.frame()` 管理临时空间。离开 frame 后临时空间可能立即复用。要把结果保留到下一次回放之后，需要写入独立的持久缓冲区。

## 规划和回放

调用原生内核的算子用 `@operator` 标记。嵌套算子返回的张量在调用它的外层算子结束前保持有效。比如 Inkling 的 `short_conv` 先合并专家输出，再把合并结果交给卷积读取。卷积输出不能覆盖这段输入。自定义权重容器可通过 `_snowllm_tensors` 属性提供所有底层张量，让规划器跟踪它们的最后一次使用。

固定模型和运行配置后，启动时每种文本工作区布局调用一次 `Arena.trace`。主模型和草稿模型用 meta Tensor 遍历各自需要的路径，共用一条时间线和递增的 Tensor 编号。每个入口保存自己的 plan key、行数上限、编号区间 `[start, stop)` 和分支控制流。分配记录为 `(t, tid, bytes, align)`。这里的 `t` 是操作序号，地址规划只需要每个编号的首次和末次使用。同一时刻的读写不能重叠。通用工作区按 512 字节对齐。对来自原生查询的非单调 scratch，`ops/operation.py::workspace_capacity` 缓存较小行数的最大值。

```python
from snowllm import snow

@snow.rewrite
def forward(ctx, x):
    m = snow.rows(x.shape[0])
    if snow.dynamic(m <= 2048):
        scratch = ctx.arena.workspace(m * 16)
    else:
        scratch = ctx.arena.workspace(m * 4)
    return scratch
```

以上代码在 8192 行的计划内分别按 2048 和 8192 行计算两个分支的上界。运行时执行实际分支，跳过另一段编号。嵌套调用共用当前分配序列。可使用 `snow.when` 或 `snow.cond` 手写分支。同一计划内保持固定且需要回放校验的条件用 `snow.static`，改变后会拒绝回放。`snow.constexpr` 是 `snow.static` 的别名，`snow.dyn_if` 是 `snow.dynamic` 的别名。动态分支里若需要提前返回，两条路径必须都以返回结束。也可以先给结果赋值，再在分支外统一返回。按主机参数做判断，不能读取设备 Tensor 的值做规划。普通的 Python 分支仍按实际路径执行，涉及分配差异时要显式标注或分开建计划。`snow.for_chunks` 用于每轮只写预分配结果且临时张量不逃逸的分块循环，见 `ops/disk_moe.py::OffloadInklingMoE`。

以 Qwen4 35B 的 MTP 配方为例，主干 prefill、主干 decode、MTP prefill、MTP decode、选中行的 MTP decode 和两条尾部预填充路径共用一张偏移表。运行时 `planner.begin(key)` 跳到对应的 `start`，超出 `stop` 或申请不匹配时拒绝回放。每条路径在退出时结束本段存储的生命周期，互斥路径可以复用同一地址。跨阶段保留的输出占用工作区底部，采样、输出头及草稿上下文写入需要的额外空间从保留区上界往后计算。

DFlash 和 DSpark 的固定宽度草稿按最大 batch 规划。单请求可以直接取视图，多请求通过 gather 收集行，`snow.cond` 在同一份记录里覆盖两个分支。自适应宽度下，单请求与多请求的 Q 和注意力输出若需要不同的重排缓冲，则在同一 trace 里增加入口。HIP graph 仍按实际 batch 和宽度分别捕获。改变模型、算子后端或容量上限需要重新规划。视觉编码器按输入形状缓存计划，DeepSeek V4 遇到未覆盖的执行路径会另行检查冻结容量。

设置环境变量 `SNOWLLM_MEMORY_TRACE` 为目录后，可在一份 JSON 中查看所有文本入口的 `paths`、`records`、`buffers`、`solver`、`solver_reason`、`retained_high_bytes` 和 `total_capacity_bytes`。已安装 Google MiniMalloc 绑定时，优先尝试在对齐容量下界上联合放置。各路径退出时，求解器将后续所需的空间固定在顶部，约束仍存活的输出。若搜索超时、没有得到解或缺少绑定，则按互斥时间段分别选择布局，合并为同一张偏移表。回退使用已有记录，无需再运行模型。不能据此保证总内存全局最优。

可以直接安装与 Python 和平台匹配的 MiniMalloc 0.1.0 wheel。仓库的可选构建脚本通过 `gh` 取固定版本源码，需要能构建 C++ 扩展的环境。在仓库根目录执行以下命令。

```sh
python scripts/build_minimalloc.py
python -m pip install --no-index --find-links build/minimalloc minimalloc==0.1.0
```

## 多模型如何共享工作区

CLI 和模型注册表都通过 `execution.py::ExecutionScheduler` 加载模型并执行推理。单模型 CLI 创建并管理自己的调度器。同一工作进程内，每张 GPU 上的多个模型由同一个调度器串行执行。每个模型保留独立的激活偏移表，执行时绑定到同一块工作区。

共享区按最大需求扩容。比如两个模型分别需要 2 GiB 和 3 GiB 的激活区，加载完成后共用 3 GiB。如果先加载了需要 2 GiB 的模型，扩容时要保留旧块，直到新的 3 GiB 存储申请成功。卸载较大的模型后，工作区仍保持 3 GiB，最后一个使用者退出时才释放。

注册表在加载前等待对应 GPU 上的请求结束。扩容时先让引用旧地址的 HIP 图失效，重新绑定各模型的 arena，等本批模型加载结束后再捕获。若新模型能直接复用现有工作区，其他模型的图可以继续使用。

## 卸载与工作区

默认 GPU 分配策略下，卸载权重时推理工作区仍在 GPU 上。全 GPU 和映射到主机的权重共用一张偏移表。自动放置首次需要磁盘专家时，再为支持磁盘的路径做一次 trace 和 pack。允许磁盘卸载但最终权重都能放进 GPU 或主机时，不会建立第二张表。直接指定磁盘层和缓存容量时可以按已知放置规划一次。`--host-alloc` 沿用相同的调度方式，权重、KV 和工作区使用映射到 GPU 的主机内存。

同一次启动中，选择其他层、调整专家缓存容量或因显存压力重试时，加载器复用对应的偏移表。每个候选仍需核算权重、专家缓存、共享溢出区、读盘暂存和实际加载峰值。候选之间只传递规划结果，真实分配的工作区在选定放置后绑定。

| 层 | 自动磁盘布局的容量依据 |
| --- | --- |
| 普通 MoE | 各层按相同的最大行数查询常驻和缓存内核，取两者上界。实际执行时按当前后端和块大小取视图。 |
| DeepSeek VQ | 按 VQ 自己的投影和码本格式查询，覆盖常驻时的最大块及缓存分块。 |
| Gemma 4 | 排序缓冲与重映射 ID 共用一次分配。能放入缓存的块需要重映射，整层加载的大块直接用逻辑 ID。 |
| Inkling | 用 `snow.cond` 覆盖单块、分块及仅卸载 down 时的额外排序，用 `snow.for_chunks` 回放较短的块和尾块。 |

规划器通过原生接口查询每条执行路径所需的工作区大小。混合放置时，磁盘层可能需要最大的工作区，因此容量核算也要覆盖磁盘路径。

## 常驻存储与加载临时区

`checkpoint/weight_pool.py` 在最终设备映射下复用加载器的 dry run。按底层存储首次出现的顺序收集加载完成后仍存活的 GPU 权重，多个视图只计一次。默认 GPU 启动时，`engine/startup.py` 为每个模型安排一块独立的常驻存储。设备上的主模型权重、草稿权重、KV 缓存、循环状态、前缀检查点和固定运行缓冲各有自己的切片，切换模型时保留内容。映射的主机权重和磁盘文件单独计费。

常驻权重中，大于等于 64 KiB 的存储按 64 KiB 对齐偏移，小存储按 512 字节对齐偏移。每个切片保留原始存储长度，包括量化内核要求的尾部填充。切片持有大 Tensor 的引用，视图偏移相对切片起点计算。冷启动准备视觉磁盘缓存时暂停权重池。

默认全 GPU 启动时，加载器只构建一次主模型的 meta Tensor。它在同一轮里统计各层可卸载的权重、记录加载临时区的生命周期，并为 prefill、decode 和已启用的投机路径统一求出激活偏移。草稿模型有独立的权重计划。权重、KV 和固定缓冲的容量核算不创建工作区 Trace。容量检查通过后，真实加载和推理使用这轮结果。同次启动内，权重在 GPU 与映射的主机内存之间移动时，只需更新权重、加载临时区和主机容量核算。推理工作区始终留在 GPU，沿用已生成的激活布局。磁盘专家后端可能切换算子、分块和临时缓冲，使用独立布局。单独加载权重时若缺少上下文、并发和草稿参数，激活规划会推迟到创建引擎。

加载器按每个 Storage 首次申请和最后一个视图释放的时点规划空间。常驻权重从低地址开始排布。规划器反向遍历事件，让较晚释放的临时存储优先借用固定权重块尚未写入的尾部。临时切片按 512 字节对齐。其余临时存储交给 `snow.layout.pack`，按生命周期计算偏移和所需字节数。

主模型加载时，剩余临时区优先借用常驻块尚未初始化的尾部，包括未来的草稿权重、状态和 KV 区域。若尾部放不下，可以借用空闲的共享工作区，或提前申请推理需要的工作区。如果文件读取器关闭前只能放下较小的加载临时区，加载器会推迟申请完整工作区，避免为此额外卸载权重。

草稿加载时，主模型 KV 和状态已经生效，只能借用空闲工作区。若可借用的区域均不足，加载器按该阶段的临时需求申请存储，用完释放。这笔用量计入相应阶段的峰值，不会抬高推理工作区的常驻容量。文件读取器、锁页缓冲和驱动开销分别核算，详见 [Windows HIP 内存分配检查](./windows-memory.md)。

同一放置范围、同一字节数的临时和常驻申请共用编号序列。回放时检查实际存活范围，切换加载流时同步。绑定到常驻块后，若视图延长了生命周期导致写入冲突，或退出加载时仍有临时视图指向工作区，加载器会拒绝交接。实际 runner 检查模型、几何参数、请求容量和投机配置，匹配时复用偏移表并绑定共享工作区，失配时重新规划。相关测试见 `tests/test_weight_pool.py`、`tests/test_unified_startup.py`、`tests/test_shared_workspace.py` 和 `tests/test_dspark_workspace.py`。

## 如何核对内存

比较两次运行时，先核对权重、KV 容量、并发、chunk、投机配置、前缀缓存和实际放置。自动卸载可能随可用显存变化，还需检查主机权重、磁盘权重和每层 GPU 专家缓存槽数。

| 指标 | 读数与范围 |
| --- | --- |
| 模型常驻块 | 启动日志的 `model GPU buffer` 包含对齐填充，加载时额外申请的临时区用完即释放。 |
| 启动增量 | 主模型加载和运行环境初始化的计划峰值分别为 `load_peak` 和 `runtime_peak`，与各阶段剩余预算 `load_room` 和 `runtime_room` 分别比较。两阶段共用常驻块，估算启动新增存储时取较大值。初始化峰值已包含新工作区 `workspace_alloc_bytes`（复用时为零，扩容时按整块计）和草稿加载临时区 `draft_extra_bytes`。已有分配以及单独预留的视觉容量已从初始化预算扣除。 |
| 工作区 | 单模型日志的 `[planner] workspace` 还可能包含固定输出。注册表汇总 `memory.tensor_bytes` 时，先扣除每个模型的激活区需求，再把 `shared_workspaces` 的实际容量加一次。视觉预算里尚未分配的部分记为 `vision_external_bytes`，不会计入注册表的常驻 Tensor 字节数。已经预分配的视觉缓冲仍计入模型常驻块。 |
| GPU 分配 | `st.cuda.memory_allocated()` 统计 Snow 向设备申请的字节。独立的 HIP 分配可能存在额外对齐和取整开销。 |
| 设备占用 | `[planner] ready GPU` 中的 `device` 在 Linux 上来自设备总量减空闲量。Windows 上使用进程 DXGI 读数，在 UMA 设备上扣除已知的主机映射，并以设备分配量为下限。注册表可能在这条日志之后才捕获图，应分别记录加载、捕获后和首请求的读数。 |
| 主机内存 | Linux 上用服务进程的 `RssAnon` 和 `VmHWM` 查看匿名驻留量与 RSS 高水位。另记覆盖服务端和客户端的 cgroup `memory.peak`、上限和 `memory.events`，其中峰值包含归属该组的文件页缓存。 |

提前分配工作区会把部分首请求开销移到就绪阶段。核对显存变化时，应对照相同阶段、相同统计接口的读数，避免将整卡占用减去 Tensor 预算直接解释为分配器碎片。

## 安装和验证

按[安装说明](../getting-started/installation.md)从当前源码安装。Linux 和 Windows 均通过 AMD 源安装 ROCm Core。MiniMalloc 是可选项。

以下测试使用合成输入或分层的数值对照。运行 GPU 测试需要本机适用的设备和内核包。整模型测试还需要相应权重和单独的内存预算。

| 路径 | 重点检查 |
| --- | --- |
| `tests/test_tensor_dlpack.py`、`test_tensor_hip.py`、`test_tensor_ops.py` | 跨流共享、所有权、图回放、精度与采样 |
| `tests/test_tensor_native.py` | 检查 HIP 广播、转换、索引、归约、行运算、随机序列和采样图回放 |
| `tests/test_snow_lfm2.py`、`test_snow_minicpm.py` | LFM2 卷积、MLP 和输出头，MiniCPM5 分页注意力，MiniCPM‑V 词表补齐与屏蔽 |
| `tests/test_qwen4exp_taps.py`、`test_snow_model_ops.py`、`test_draft_window.py` | Qwen3.5、Qwen4、PLE、DSpark 与 DFlash |
| `tests/test_gemma4_attention.py`、`test_gemma4_experts.py`、`test_gemma4_projection.py` | Gemma4 窗口、图像注意力、专家和投影 |
| `tests/test_deepseek_forward.py`、`test_glm_beta.py` | DeepSeek V4、V4.1 和 GLM 5 Next 前向框架及工作区复用 |
| `tests/test_inkling_decoder.py`、`test_inkling_dspark.py`、`test_disk_moe.py` | Inkling 解码、投机草稿、专家换入与缓存 |
| `tests/test_tensor_vision.py`、`test_snow_weight_buffers.py` | 视觉预处理、权重转换和临时区上界 |

内置 profiler 记录主机侧执行区间并导出 Chrome Trace。需要 GPU kernel 时间线时使用 `rocprofv3 --kernel-trace`。主机区间包含异步提交，不能直接视为 GPU 执行耗时。
