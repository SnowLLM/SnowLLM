# Web UI {#web-ui}

[快速开始](./getting-started/quick-start) · [配置参考](./reference/configuration)

```sh
snowllm webui
```

浏览器打开 `http://127.0.0.1:8001`。服务在终端运行，启动时不会加载模型。无桌面环境可加 `--no-browser`。

在「设置 → 客户端配置模板」可复制当前推理地址和模型 ID。推理端开启认证时，模板引用 `SNOWLLM_API_KEY`。见[客户端接入](./guides/integrations)。

## 管理模型 {#manage-models}

「模型」页面可下载、加载或卸载模型。加载窗口支持配置量化、推测解码和推理参数，也可点击「复制 CLI 命令」。自动化脚本可在 Web UI 运行期间执行：

```sh
snowllm webui pull b/qwen4-35b-a3b
snowllm webui logs --download
snowllm load b/qwen4-35b-a3b
snowllm status
snowllm webui logs
```

下载完成后再执行 `load`。卸载和多模型管理见[模型生命周期](#model-lifecycle)。

## 浏览器界面 {#browser-interface}

- **概览**查看运行状态、任务进度和资源用量。
- 在加载窗口选择配方后，如果缺少文件，可以直接点击 **下载**。下载完成后点击 **加载模型**，会使用刚才填写的设置。
- **模型**管理下载、存储和加载设置。下载可停止并续传，删除前需先停止下载。
- **聊天**保存会话及采样设置到当前浏览器。可从历史切换、导出或删除会话。切换会话不会停止生成，失败后可从最后一条消息重试。

聊天回复中的代码块在结束标记到达后高亮，配色跟随系统的深浅模式。支持 `python`、`cpp`、`hip`、`js`、`bash`、`sql` 等语言标签。未识别语言或过大的代码块保留纯文本。点击 **复制代码** 只复制代码内容。所有高亮资源均随 SnowLLM 安装，可离线使用。

在 **设置 → 磁盘卸载** 中输入或浏览服务端目录。下次加载时，专家文件写入其下的 `experts/`，流式视觉权重写入 `vision/`。清空可恢复默认位置，已有文件保留在原处。V4.1 的 Engram 表继续从模型目录读取。在 **设置 → 开发者设置 → MoE 专家缓存目录** 中可以为多块 SSD 单独指定专家缓存路径。Linux 用冒号分隔，Windows 用分号。保存后卸载所有模型再重新加载即可生效；启动 Web UI 时设置的 `SNOWLLM_MOE_CACHE_DIRS` 优先。磁盘预算和视觉权重放置仍在加载窗口选择。

Qwen3.8 Flash Next 默认推荐 UD3.1。已有 UD3 权重可选「UD3 旧版」。

支持独立视觉头的 GGUF 配方可在模型卡片或加载窗口切换「视觉头」。只跑文本可选「关闭」，不会删除已有视觉权重。

加载窗口中的 **视觉权重放置** 控制所选编码器。选择 **从磁盘流式读取**，图片编码结束后即可释放投影缓冲；选择 **常驻 GPU** 可在连续图片请求间复用权重。**模型默认值** 对聊天模型使用磁盘，对 MinerU VLM 使用 GPU。对应的启动选项为 `--vision-placement auto|disk|gpu`。

例如，用 `snowllm pull b/inkling-2-mini:ud-q4-k-m-dspark:vision=bf16` 下载带 BF16 视觉头的内置配方，再用 `snowllm load b/inkling-2-mini:ud-q4-k-m-dspark:vision=bf16` 加载。

### 本地配方 {#local-recipes}

在 **模型** 中选择 **创建配方**，添加服务端的本地权重或 Hugging Face 仓库中的权重，详见[自定义模型](./guides/custom-models)。也可以在模型卡片上选择 **复制配方**，或使用 **导入 JSON**。将配方来源切换至 **本地配方** 后，可编辑、导出或删除配方。副本与原配方共用权重文件，配置独立保存，不随原配方更新。

在 **加载模型** 窗口调整参数后选择 **另存为预设**。如果当前配方只读，可以一次填写本地配方 ID 和新预设 ID，完成复制和保存。如果当前是本地配方，可另存新预设或勾选 **更新当前预设**。显示名称支持中文。**保存到浏览器** 仅在当前浏览器中记住加载表单。[使用 CLI 管理同一份配方](./reference/cli#local-recipes)。

## 对话工具 {#chat-tools}

在聊天输入框下方点 **工具**，勾选需要的工具。浏览器会记住上次勾选的工具，供新会话使用。已有会话保留各自的选择。

默认每次调用前都能查看函数名和参数，选择 **允许一次** 或 **拒绝**。点 **本会话自动批准** 可允许本次调用，并自动批准当前会话后续对已勾选工具的调用。也可以在 **工具** 中打开或关闭 **自动批准**。刷新页面会保留这个设置，新会话默认关闭。每条回复最多调用两次。

两个工具都由浏览器本地执行，无需访问外部网站或配置 API 密钥。

- **当前时间**（`get_current_time`）返回浏览器所在设备的日期、时间、UTC 偏移和时区。可用「请调用时间工具，告诉我本地现在几点」测试。
- **计算器**（`calculate`）每次接受一个固定运算名和一到两个数字。可用「请调用计算器，算出从 80 增长到 100 的百分比」测试。确认时应看到 `percent_change`、`a=80` 和 `b=100`，结果为 25，表示 25%。

| 参数 | 支持的运算 |
| --- | --- |
| `a` | `abs`、`sign`、`round`、`trunc`、`floor`、`ceil`、`sqrt`、`cbrt`、`exp`、`ln`、`log2`、`log10` |
| `a` | `sin`、`cos`、`tan`、`asin`、`acos`、`atan`、`sinh`、`cosh`、`tanh`、`asinh`、`acosh`、`atanh`、`to_radians`、`to_degrees` |
| `a` 和 `b` | `add`、`subtract`、`multiply`、`divide`、`remainder`、`power`、`min`、`max`、`hypot`、`atan2`、`log_base`、`percent_of`、`percent_change` |

三角函数使用弧度。`log_base` 以 `b` 为底，`percent_of` 计算 `b` 的 `a%`。计算器不执行表达式或代码。它采用 JavaScript 双精度浮点数，可能有舍入误差。除零、无实数结果或输入及结果的绝对值超过 9,007,199,254,740,991 时会返回错误。

展开调用记录可查看参数和结果。记录随会话保存在浏览器中，导出会话时一同导出。工具结果只在当前回复中回填给模型，后续提问沿用对话正文。使用工具后的速度与耗时仅统计最终生成。

## 监控 {#monitoring}

「概览 → 资源趋势」默认关闭。开启后，即使关闭浏览器也会记录 CPU、核显、温度、功耗和内存，保留最近十分钟。Windows 上的 GPU 内存曲线显示整个核显的专用显存驻留量，包含所有进程的占用，不含共享系统内存。无法获取的读数会省略。

「任务中心」显示加载、卸载、性能测试和推理请求的状态，可查看错误或取消支持取消的任务。性能测试会先等已有请求结束，再独占推理服务，期间新请求返回 HTTP 503。任务记录不保存提示词或回复。

性能测试发出请求后，「推理请求」会自动展开，逐条显示正在执行的测试请求、输入输出 token 数和速率。要停止测试，请取消整场性能测试。测试结束后，「最近任务」只保留整场测试记录。普通推理请求仍可单独取消。

聊天显示的阶段速度不含浏览器和网络开销。监控工具可从推理端口读取 `/metrics` 或 `/metrics?format=json`。

## 同时使用多个模型 {#model-lifecycle}

在「模型」页面可加载多个模型，并设置默认模型。回复生成结束后，可在聊天页顶部切换到其他已加载的模型。下一条消息会带上当前会话的历史对话，草稿和会话设置也会保留。卸载默认模型后，请重新选择。

在 Web UI 或通过 `snowllm load` 追加模型时，已有模型可以继续驻留。直接用 `snowllm MODEL` 启动的进程只提供单模型服务，`snowllm load` 不会把新模型加入该进程。

同一 GPU 上的模型各自保留权重、KV 和状态，轮流使用共享工作区。追加模型时，worker 会暂停接收该 GPU 的新请求，等在途请求结束后再加载。如果工作区需要扩容，新旧缓冲会短暂共存，已有模型需要重建依赖旧地址的 HIP graph，前缀缓存也可能被清空。卸载部分模型会释放它们的常驻存储。工作区保留已申请的容量，直到最后一个使用它的模型卸载。

终端也支持按模型 ID 管理：

```sh
snowllm load /models/Large --id main -- --max-model-len 32k
snowllm load /models/Small --id helper -- --max-model-len 8k
snowllm status                 # 查看模型 ID 和加载进度
snowllm default helper        # 设置默认模型
snowllm unload main           # 只卸载 main，等待它的请求完成
snowllm unload helper --force # 中断 helper 的请求并卸载
snowllm unload --all          # 等待全部请求完成，卸载全部模型
```

不指定 `--id` 时以模型名称作为 ID，以 `snowllm status` 显示为准。只加载一个模型时可直接运行 `snowllm unload`。批量加载部分失败时，可在界面调整参数后重试，其他已加载模型仍可用。

多个 GPU 模型共用首次加载设置的内存上限，上下文等参数可分别设置。请选择 GPU，NPU 暂不可用。

在「推理设置 → 磁盘卸载上限」输入容量（例如 `16GiB`），加载器会在该上限内按需卸载 MoE 专家权重。留空沿用默认设置。同一 GPU worker 上的模型共用这个上限。

在 **高级设置 → 权重放置** 输入与 CLI 相同的映射，例如 `*=gpu,experts[12]=host,experts[14-40]=disk`。输入框中直接填写映射，无需 shell 引号。**磁盘卸载时，每层 GPU 最多缓存的专家数** 可固定每个磁盘层在 GPU 保留的槽位数。留空沿用配方和规划器设置。[按层放置权重](./guides/memory-management#layer-placement)

## 服务地址 {#service-addresses}

| 用途 | 默认地址 |
| --- | --- |
| 聊天客户端与 API | `http://127.0.0.1:8000/v1` |
| 浏览器 WebUI | `http://127.0.0.1:8001` |

## 一次加载多个模型 {#loading-multiple-models}

在加载窗口点击「+ 添加模型」，分别选择参数后提交。也可在命令行一次加载多个模型：

```sh
snowllm load /models/Large /models/Small -- --max-model-len 32k
```

`--` 后的选项应用到每个模型。加载期间，推理服务可能暂时无法接收新请求。设 `SNOWLLM_NO_LOAD_ADVICE=1` 可关闭加载建议。

## 配置 {#configuration}

在设置中指定模型存储、方案目录和内核库。目录与方案源修改对后续加载和下载生效；修改内核库前需卸载全部模型。不会移动已有文件。

JSON 路径、覆盖优先级和命令见[配置](./reference/configuration)。

## 服务管理 {#service-management}

`--host` 和 `--port` 设置推理地址，`--admin-host` 和 `--admin-port` 设置 Web UI 和管理地址。默认都只监听本机。要从其他设备访问，可按需指定监听地址。下面的命令同时启用两套认证：

```sh
snowllm webui --config ./server.json --host 0.0.0.0 --admin-host 0.0.0.0 --enable-auth
snowllm status --admin-api-key-file ./keys/admin.key
```

- 浏览器访问服务器的 `8001` 端口，用用户名 `snowllm` 和管理 Key 登录。管理命令使用 `--admin-api-key-file` 或 `SNOWLLM_ADMIN_API_KEY`。
- API 客户端连接推理端口，用推理 API Key。可用 `--api-key-file` 或 `SNOWLLM_API_KEY` 设置。两把 Key 必须不同。
- `--enable-webui-auth` 和 `--enable-api-auth` 可分别启用认证。未配置管理 Key 时，管理接口无需登录。
- 启用认证后，缺少的 Key 会生成在配置文件旁的 `keys/admin.key` 和 `keys/inference.key`。启动默认打印 Key，可加 `--no-show-keys` 隐藏。

`--admin-host` 指定管理端的监听地址。管理端不按主机名或浏览器来源过滤请求。`--admin-url` 可指定浏览器打开的地址或管理命令的连接地址。

修改管理端口后，管理命令也需要指定 `--admin-port`。两个端口都必须空闲。按 Ctrl+C 停止服务，未完成的下载可再次执行 `pull` 续传。

## 性能测试 {#benchmark}

在「性能测试」页面选择已加载模型、负载、输入长度及并发。输入含聊天模板，输入加输出上限须在当前上下文内。测试沿用运行中的推理配置，不会重新加载模型。

测试等待已有请求结束后独占服务。关闭页面不影响测试，取消时保留已完成样本并恢复推理。结果支持历史对比和 JSON 导出，保存在服务配置旁的 `benchmarks/<run_id>/`。配置不一致、未完成或过时的记录会标记。

生成速度取正式请求的中位数，TTFT 和 Prefill 速度取首次正式请求。测试使用 HTTP 客户端计时，包含传输开销，和聊天显示的引擎速度口径不同。

```sh
snowllm bench run --model-id main --isl 1k,8k
snowllm bench run --model-id main --workload file-edit --isl 1k,8k --detach
snowllm bench list
snowllm bench show RUN_ID
snowllm bench cancel RUN_ID
snowllm bench export RUN_ID --out result.json
snowllm bench export RUN_ID --results-only --out rows.json
```

`run` 默认等待，`--detach` 返回任务 ID 后退出。默认输入为 1K、8K、32K、128K、220K，每档预热 1 次、正式测试 4 次。上下文较小时用 `--isl` 指定更短的输入。
