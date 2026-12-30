<!-- snowllm-changelog:start -->
# Changelog / 更新日志

## 0.5.2 — 2026-12-30

Starting with 0.5.0, SnowLLM no longer requires PyTorch for inference. This release significantly reduces CPU usage and improves decoding performance. If you encounter any regressions or other issues, please [open a GitHub issue](https://github.com/SnowLLM/SnowLLM/issues/new/choose).

从 0.5.0 起，SnowLLM 推理不再依赖 PyTorch。本次更新大幅降低了推理时的 CPU 占用，提升了解码性能。如遇性能回退或其他问题，请[在 GitHub 提交 Issue](https://github.com/SnowLLM/SnowLLM/issues/new/choose)。

1. Level 0 is now the default. In single-request tests, CPU use dropped from about 100% to 10% on Windows and from 200% to 105% on Linux. 100% represents one logical core.
   默认启用 Level 0 解码调度。单请求实测，Windows 的 CPU 占用从约 100% 降至 10%，Linux 从约 200% 降至 105%（100% 代表一个逻辑核）。
2. On native Linux, try [SnowRT](https://snowllm.dev/docs/reference/configuration#decode-scheduling) in **Settings → Experimental settings**. Level 2 (`SNOWLLM_GRAPH_BACKEND=2`) lets the GPU decide whether to continue and launch the next decode step. In our Qwen4 test, CPU use fell to 18% for the whole request and 2% during decoding.
   原生 Linux 可在 Web UI 的「设置 → 实验性设置」中选用 [SnowRT](https://snowllm.dev/docs/zh/reference/configuration#decode-scheduling)。启用 Level 2（`SNOWLLM_GRAPH_BACKEND=2`）后，由 GPU 判断是否继续并提交下一轮解码。Qwen4 实测，整个请求的 CPU 占用降至 18%，解码阶段仅约 2%。
3. Further improved prefill performance for Qwen4 MoE and Qwen3.8-Flash-Next. On Windows, SnowLLM warns at startup if the configured GPU memory limit plus current usage exceeds dedicated GPU memory.
   进一步优化了 Qwen4 MoE 和 Qwen3.8-Flash-Next 的预填充性能。Windows 启动时，若当前显存占用与 SnowLLM 显存上限之和超过专用显存容量，会显示警告。
4. Added the `b/qwen3.8-flash-next:iq2-mtp-adaptive` preset for Qwen3.8-Flash-Next UD-IQ2_XS with vision and adaptive MTP. The main model and MTP can now reuse prefill metadata.
   新增 Qwen3.8-Flash-Next UD-IQ2_XS 预设 `b/qwen3.8-flash-next:iq2-mtp-adaptive`，支持视觉输入和自适应 MTP。主模型和 MTP 现可复用预填充元数据。
5. Fixed differences between planned and actual memory use during draft model loading, graph capture and warmup. Startup tests now cover every bundled recipe.
   修复草稿模型加载、计算图捕获和预热时实际内存分配与规划不一致的问题。启动测试现已覆盖全部内置配方。
6. DeepSeek V4.1 Flash 1214 recipes without DSpark now default to one concurrent request, matching the model's current limit.
   DeepSeek V4.1 Flash 1214 关闭 DSpark 时默认并发数调整为 1，与当前模型支持的上限一致。

## 0.5.2.dev1 — 2026-12-29

This development build contains the same code as 0.5.1. We are investigating a possible issue on Windows. Use this build only for testing.

此开发版与 0.5.1 的代码相同。我们正在排查 Windows 上可能存在的问题，此版本仅供测试。

## 0.5.1 — 2026-12-29

Starting with 0.5.0, SnowLLM no longer requires PyTorch for inference. This release significantly reduces CPU usage and improves decoding performance. If you encounter any regressions or other issues, please [open a GitHub issue](https://github.com/SnowLLM/SnowLLM/issues/new/choose).

从 0.5.0 起，SnowLLM 推理不再依赖 PyTorch。本次更新大幅降低了推理时的 CPU 占用，提升了解码性能。如遇性能回退或其他问题，请[在 GitHub 提交 Issue](https://github.com/SnowLLM/SnowLLM/issues/new/choose)。

1. Level 0 is now the default. In single-request tests, CPU use dropped from about 100% to 10% on Windows and from 200% to 105% on Linux. 100% represents one logical core.
   默认启用 Level 0 解码调度。单请求实测，Windows 的 CPU 占用从约 100% 降至 10%，Linux 从约 200% 降至 105%（100% 代表一个逻辑核）。
2. On native Linux, try [SnowRT](https://snowllm.dev/docs/reference/configuration#decode-scheduling) in **Settings → Experimental settings**. Level 2 (`SNOWLLM_GRAPH_BACKEND=2`) lets the GPU decide whether to continue and launch the next decode step. In our Qwen4 test, CPU use fell to 18% for the whole request and 2% during decoding.
   原生 Linux 可在 Web UI 的「设置 → 实验性设置」中选用 [SnowRT](https://snowllm.dev/docs/zh/reference/configuration#decode-scheduling)。启用 Level 2（`SNOWLLM_GRAPH_BACKEND=2`）后，由 GPU 判断是否继续并提交下一轮解码。Qwen4 实测，整个请求的 CPU 占用降至 18%，解码阶段仅约 2%。
3. Further improved prefill performance for Qwen4 MoE and Qwen3.8-Flash-Next. On Windows, SnowLLM warns at startup if the configured GPU memory limit plus current usage exceeds dedicated GPU memory.
   进一步优化了 Qwen4 MoE 和 Qwen3.8-Flash-Next 的预填充性能。Windows 启动时，若当前显存占用与 SnowLLM 显存上限之和超过专用显存容量，会显示警告。

## 0.5.0 — 2026-12-29

This major update improves inference performance. If you notice a regression or run into any other issue, please [report it on GitHub](https://github.com/SnowLLM/SnowLLM/issues/new/choose).
本次更新包含多项重要改动，提升了推理性能。如遇性能回退或其他问题，请[在 GitHub 提交 Issue](https://github.com/SnowLLM/SnowLLM/issues/new/choose)。

1. Inference now uses Snow Tensor and no longer requires PyTorch or its CachingAllocator.
   推理改用 Snow Tensor，不再依赖 PyTorch 及其 CachingAllocator。
2. Before loading weights, the new memory planner estimates peak GPU memory use separately for loading and inference.
   重构后的内存规划器可在加载权重前分别估算加载和推理阶段的显存峰值。
3. Improved prefill performance for Qwen3.8-Flash-Next, Qwen4 MoE and Qwen3.5 MoE.
   优化了 Qwen3.8-Flash-Next、Qwen4 MoE 和 Qwen3.5 MoE 的预填充性能。

## 0.5.0.dev3 — 2026-12-27

- Reserve the model buffer, shared activation workspace and packing scratch before reading target weights on the unified GPU startup path. Automatic placement can retry a reservation. Once weight loading begins, a capacity error stops startup without rereading the model.
  GPU 统一启动路径在读取主模型权重前分配模型区、共享激活工作区和打包临时区。自动放置可在预分配失败时重规划。开始加载权重后若容量不足，启动会报错退出，避免重新读取整个模型。
- Reuse weight and activation traces when changing CPU offload layers within one startup. Qwen MTP experts now follow the planned device placement.
  同一次启动中调整 CPU 卸载层时复用权重和激活追踪结果。修复 Qwen MTP 专家权重实际放置与计划不一致的问题。
- Include graph memory in weight placement and capture target decode graphs before optional draft graphs. Startup reports insufficient memory for target capture. Decode shapes outside the plan still run eagerly.
  权重放置时计入计算图预算，优先捕获主模型解码图，再捕获可选的草稿图。主图捕获预算不足时会在启动阶段报错，计划外的解码形状仍使用 eager 执行。
- Fix completed requests appearing as cancelled in Tasks when the client disconnects immediately after receiving the complete response or the final streaming event.
  修复客户端收完整个响应或流式结束事件后立即断开连接，任务中心误将已完成请求显示为已取消的问题。

## 0.5.0.dev2 — 2026-12-27

- Switch models in an existing Web UI chat while keeping the conversation and draft. Code blocks in replies now use offline syntax highlighting.
  Web UI 支持在当前会话切换模型，保留历史消息和草稿。回复中的代码块支持离线语法高亮。
- Enable the browser's calculator and local time tools in chat. New chats remember your tool selection. Review each call or enable automatic approval for the current chat.
  聊天时可启用浏览器本地的计算器和时间工具。新会话沿用上次勾选的工具，可逐次确认调用或为当前会话开启自动批准。
- Inspect active benchmark requests, token counts and generation rates in Tasks. The model loading dialog keeps its action buttons visible while you scroll. Click outside expanded logs to close them.
  任务中心可查看性能测试正在执行的推理请求、token 数和生成速率。滚动模型加载设置时，操作按钮始终可见。点击日志弹窗外部即可收起。

## 0.5.0.dev1 — 2026-12-26

- Run inference with Snow Tensor and precompiled HIP kernels without installing PyTorch or Triton. Snow Tensor supports DLPack exchange. Use the installation commands for your selected version when switching between releases.
  推理改用 Snow Tensor 和预编译 HIP 内核，无需安装 PyTorch 或 Triton。Snow Tensor 支持通过 DLPack 交换数据。切换版本时，请使用对应版本的安装命令。
- Plan GPU memory before loading weights. Models on the same GPU can share inference workspace while keeping separate weights and KV caches. The planner accounts for host and disk offload.
  加载权重前规划显存。同一 GPU 上的模型可共用推理工作区，各自保留权重和 KV 缓存。规划时会计入主机和磁盘卸载所需的缓冲区。
- Check GPU memory access on Windows during startup and include the failing stage and memory diagnostics in error reports.
  Windows 启动时检查显存是否可访问，出错时报告失败阶段和内存诊断信息。

## 0.4.14.dev2 — 2026-12-25

- On Windows systems with unified memory, reserve space for checkpoint readers before allocating GPU memory. This prevents a low initial memory budget from blocking model loading after more memory becomes available. [#18](https://github.com/SnowLLM/SnowLLM/issues/18)
  Windows 统一内存设备在分配显存前先为模型读取缓冲区留出空间，避免初始预算偏低导致可用内存恢复后仍无法加载模型。
- Reuse GPU memory freed by weight offload for the KV cache on Windows. This reduces unnecessary expert offload for long contexts. [#14](https://github.com/SnowLLM/SnowLLM/issues/14)
  Windows 上将权重迁到主机后，KV 缓存可复用腾出的显存，减少长上下文下不必要的专家权重卸载。
- Fix a crash when checking memory usage after repeated PyTorch memory pool changes.
  修复多次更换 PyTorch 内存池后查询内存用量时可能出现的崩溃。

## 0.4.14.dev1 — 2026-12-24

- Check Windows GPU and host memory budgets before allocating new memory. Automatic placement can retry within the configured limits. After a HIP 719 launch failure, restart the affected worker. In the [#14 retest](https://github.com/SnowLLM/SnowLLM/issues/14#issuecomment-8064242347) with a fixed 128 GiB page file, all 28 loads and 120 requests succeeded. Flash-Next offloaded 3.9 GiB more expert weights than in 0.4.13. Automatic page file sizing remains untested with this build.
  Windows 在申请新内存前检查 GPU 和主机内存预算，自动放置可在配置上限内重新规划。如果出现 HIP 719，请重启受影响的工作进程。[#14 复测](https://github.com/SnowLLM/SnowLLM/issues/14#issuecomment-8064242347)固定使用 128 GiB 页文件，28 次加载和 120 次请求均成功。Flash-Next 比 0.4.13 多卸载了 3.9 GiB 专家权重。此版本尚未复测自动管理页文件的配置。
- Optimize prompt processing for Qwen4 and Qwen3.8 Flash Next. Extend prefill improvements to Qwen3.6 and Qwen3.8 dense models and speed up quantized decoding on supported gfx11 GPUs.
  优化 Qwen4 和 Qwen3.8 Flash Next 的预填充，将部分优化推广到 Qwen3.6 和 Qwen3.8 稠密模型，并加速支持的 gfx11 GPU 上的量化解码。
- Support IQ-quantized GGUF routed experts in Qwen3.5, MiniCPM5 and LFM2 models. This build requires SnowLLM-Kernels 0.4.5.dev5 on Linux and Windows.
  Qwen3.5、MiniCPM5 和 LFM2 的路由专家新增 GGUF IQ 量化支持。Linux 和 Windows 均使用 SnowLLM-Kernels 0.4.5.dev5。

## 0.4.13 — 2026-12-24

SnowLLM and Sandbox 0.4.13 include the same fixes as 0.4.13.dev1.
SnowLLM 和 Sandbox 0.4.13 的修复内容与 0.4.13.dev1 相同。

- Fix Qwen4 MTP requests that could fail when a shorter prompt required more temporary GPU memory than a full prefill chunk. [#17](https://github.com/SnowLLM/SnowLLM/issues/17)
  修复 Qwen4 启用 MTP 时，较短输入比完整预填充分块需要更多临时显存而导致请求失败的问题。
- Correct the normalization order in MinerU Qwen2-VL and keep copies of noncontiguous image inputs valid until convolution finishes.
  修正 MinerU Qwen2-VL 的归一化顺序，并确保非连续图像输入的副本在卷积完成前保持有效。
- Check PyTorch support for the GPU before loading a model. Fix stalled download progress and missing completion updates in the Web UI.
  加载模型前检查 PyTorch 是否支持当前 GPU。修复 Web UI 下载进度停滞和完成状态未及时更新的问题。

## 0.4.13.dev1 — 2026-12-24

- Fix a Qwen4 MTP failure when a shorter prompt needs more workspace than the configured prefill chunk. The planner now accounts for intermediate input lengths across models. [#17](https://github.com/SnowLLM/SnowLLM/issues/17)
  修复 Qwen4 启用 MTP 后，较短输入所需临时显存超过预填充分块预算时请求失败的问题。各模型的显存规划现在会考虑中间长度的需求。
- Fix the normalization order in MinerU Qwen2-VL and keep noncontiguous image inputs available throughout convolution.
  修复 MinerU Qwen2-VL 的归一化顺序，并确保非连续图像输入的副本在卷积完成前保持有效。
- Detect incompatible PyTorch GPU builds before model loading. Keep download progress and completion status up to date in the Web UI.
  加载模型前检查 PyTorch 是否支持当前 GPU 架构。修复 Web UI 下载进度和完成状态可能停止更新的问题。

## 0.4.12 — 2026-12-23

- Qwen3.8 Flash Next now supports experimental INT8 and NVFP4 KV caches. Qwen4-35B-A3B gains INT8 alongside NVFP4. Both models default to BF16. Keep BF16 when accuracy is the priority. [#14](https://github.com/SnowLLM/SnowLLM/issues/14)
  Qwen3.8 Flash Next 新增实验性 INT8 和 NVFP4 KV 缓存，Qwen4-35B-A3B 在已有 NVFP4 的基础上新增 INT8。两款模型均默认使用 BF16，精度优先时建议保留默认值。
- Fix a causal masking issue in sparse attention during prefill. Optimize Qwen4 prefill and let adaptive MTP reuse matching text from the prompt.
  修复稀疏注意力在预填充时的因果掩码问题。优化 Qwen4 预填充，并让自适应 MTP 复用输入中已出现的文本。
- Select Q2 draft vocabulary screening in the Web UI or use `--mtp-head-shortlist --mtp-head-shortlist-quant q2` on supported GGUF models. Screening is off by default. The original flag alone still selects Q4. The target model verifies drafts with the full vocabulary.
  支持的 GGUF 模型可在 Web UI 中选择 Q2 草稿词表初筛，也可使用 `--mtp-head-shortlist --mtp-head-shortlist-quant q2`。初筛默认关闭，单独使用原有开关仍选择 Q4。主模型仍使用完整词表验证草稿。
- Fix GPU memory and CPU temperature history on Windows. Preserve authentication and lease headers in File Edit benchmarks. Sandbox usage reports now include the launcher version.
  修复 Windows 下显存和 CPU 温度历史记录的显示问题。文件编辑基准测试会保留认证和租约请求头。沙箱使用统计新增启动器版本。

## 0.4.11 — 2026-12-22

- Fix repeated `!` output on Qwen3.8 Flash Next when automatic memory planning moves weights to host memory during startup. Layers now refresh cached tensor addresses after the move. [#13](https://github.com/SnowLLM/SnowLLM/issues/13)
  修复 Qwen3.8 Flash Next 启动时自动内存规划将权重移至主机内存后，模型可能连续输出 `!` 的问题。权重迁移完成后，相关层会刷新缓存的张量地址。
- Keep Qwen3.5 MTP weights separate from main model layer selections and release temporary pinned buffers during weight packing.
  修复 Qwen3.5 主模型分层迁移时误移 MTP 权重的问题，并在权重打包过程中及时释放临时锁页内存。

## 0.4.10 — 2026-12-22

- Optimize long-context decoding on Qwen4 and Qwen3.8 Flash Next. Reduce the work needed to verify multiple draft tokens per step on Qwen models.
  优化 Qwen4 和 Qwen3.8 Flash Next 的长上下文解码，降低 Qwen 模型每步验证多个草稿 token 的开销。
- Extend `--mtp-head-shortlist` to Q6_K draft heads on supported Qwen GGUF models and the Q8_0 assistant for Gemma 4 26B-A4B. This option is off by default. It uses extra GPU memory and can change draft acceptance. The target model still verifies drafts using the full vocabulary.
  `--mtp-head-shortlist` 现支持部分 Qwen GGUF 模型的 Q6_K 草稿输出头，以及 Gemma 4 26B-A4B 的 Q8_0 辅助模型。该选项默认关闭，开启后会额外占用显存，可能影响草稿接受率。主模型仍使用完整词表验证草稿。
- SnowLLM Sandbox now bundles the matching SnowLLM wheel. Install Sandbox and native SnowLLM in separate Python environments. Run `snowllm webui` to set up the Runtime automatically on first use. You can run `snowllm recipes` and `snowllm pull` before installing the Runtime.
  SnowLLM Sandbox 现在内置同版本的 SnowLLM wheel。请将沙箱版和原生版安装在不同的 Python 环境中。首次运行 `snowllm webui` 时会自动安装 Runtime。安装 Runtime 前也可以用 `snowllm recipes` 查看配方、用 `snowllm pull` 下载模型。
- **Sandbox upgrade** — Stop the service and run `python -m pip install -U snowllm-sandbox` in the launcher's environment. This replaces `snowllm-sandbox upgrade`. If you’re upgrading from 0.1.0, the first run of `snowllm webui` creates a new Runtime and leaves the old one on disk. Future upgrades reuse the same environment and keep unchanged dependencies such as PyTorch and ROCm.
  **沙箱升级** — 先停止服务，再在启动器所在的环境中运行 `python -m pip install -U snowllm-sandbox`，原来的 `snowllm-sandbox upgrade` 命令已移除。从 0.1.0 升级后，首次运行 `snowllm webui` 会新建 Runtime，旧环境仍保留在磁盘上。此后可原地升级，复用版本未变的 PyTorch、ROCm 等依赖。
- Fix Windows Sandbox installation progress bars losing their colors and leaving old lines on screen.
  修复 Windows 下沙箱安装进度条丢失颜色、刷新后残留旧行的问题。

## 0.4.9 — 2026-12-21

- Create local recipes with multiple presets in the Web UI and try the optional SnowLLM Sandbox 0.1.0 launcher on Linux and Windows.
  在 Web UI 中为自定义模型创建包含多个预设的本地配方。Linux 和 Windows 用户还可选用 SnowLLM Sandbox 0.1.0 启动器。
- Run DeepSeek V4.1 Flash 1214 with Unsloth’s UD-IQ1_S or UD-IQ1_M GGUF, adaptive DSpark and streamed vision. Plan for 192 GiB of system RAM or use disk offload. Both presets enable disk offload by default. Startup reuses the expert cache and handles long prompts within the configured host memory budget.
  支持 Unsloth 的 DeepSeek V4.1 Flash 1214 UD-IQ1_S 和 UD-IQ1_M，启用自适应 DSpark 和流式视觉。建议配备 192 GiB 系统内存，或开启磁盘卸载。两个预设均默认开启磁盘卸载，可复用专家缓存，并修复了长提示词可能超出主机内存预算的问题。
- Chat Completions, Responses and Messages support required and named tool calls, strict JSON Schema validation and streaming tool arguments.
  Chat Completions、Responses 和 Messages 支持强制调用工具、指定函数、严格 JSON Schema 校验和工具参数增量输出。
- Configure Hugging Face endpoints, credentials and named recipe sources in Developer settings. Track downloads and per-request token counts and throughput in Tasks. Fix missing model and token statistics for models loaded through the Web UI or `snowllm load`.
  在开发者设置中配置 Hugging Face 端点、凭据和自定义配方来源。在任务中心查看下载进度、每次请求的 token 数和吞吐量。修复通过 Web UI 或 `snowllm load` 加载模型时漏报模型和 token 统计的问题。
- Install the preview launcher separately with `python -m pip install snowllm-sandbox`. Run `snowllm-sandbox webui` to detect the GPU and install a compatible Runtime. The launcher and Runtime report updates separately. Use `snowllm-sandbox upgrade` to update the Runtime.
  运行 `python -m pip install snowllm-sandbox` 单独安装沙箱预览版启动器，再运行 `snowllm-sandbox webui` 自动检测 GPU 并安装兼容的 Runtime。启动器和 Runtime 分别提示更新。使用 `snowllm-sandbox upgrade` 升级 Runtime。
- The `snowllm pi` command has been removed. Use **Settings → Client configuration templates** in the Web UI.
  移除 `snowllm pi` 命令。请在 Web UI 的「设置 → 客户端配置模板」中配置 Pi。

## 0.4.8.dev5 — 2026-12-20

- Install `snowllm-sandbox==0.1.0.dev2` to use the new Sandbox launcher. It checks the Runtime version in isolation, offers to install it when needed and shows the active version and directory at startup. Use `--runtime-version` and `--runtime-dir` to select a different version or location.
  单独安装 `snowllm-sandbox==0.1.0.dev2` 即可使用新版启动器。启动器在沙箱内检查 Runtime 版本，缺失或版本不匹配时提示安装，启动时显示实际版本和目录。可用 `--runtime-version` 和 `--runtime-dir` 指定版本和位置。
- Browse mounted model directories, create local recipes and record resource trends in the Sandbox Web UI. Settings and history persist across restarts. Model mounts remain read-only.
  Sandbox Web UI 支持浏览挂载的模型目录、创建本地配方和记录资源趋势。设置和历史记录可在重启后保留。模型目录仍以只读方式挂载。
- The Sandbox Web UI now warns and continues when you bind management to a non-loopback address without authentication. Anyone who can reach that port can manage models. Use `--enable-webui-auth` to require a management key or `--enable-auth` to protect both ports.
  Sandbox 管理端口监听非回环地址且未启用认证时，会显示警告并继续启动。能访问该端口的用户都可以管理模型。加 `--enable-webui-auth` 启用管理认证，或加 `--enable-auth` 同时保护推理和管理端口。

## 0.4.8.dev4 — 2026-12-19

- Create a local recipe in the Web UI with files from your computer or Hugging Face. Add multiple presets to combine model weights, vision heads, speculative decoding and inference settings. You can review and save the recipe before downloading any weights.
  在 Web UI 中选择本地文件或 Hugging Face 仓库中的资源，创建本地配方。同一配方可添加多个预设，分别组合模型权重、视觉头、投机解码方式和推理参数。解析和保存配方时无需下载权重。
- Track downloads in Overview and Tasks. Each inference request in Tasks now shows its start time, duration, input and output token counts, and prefill and decode throughput.
  在「概览」和「任务中心」查看下载进度。任务中心还会显示每次推理请求的开始时间、耗时、输入和输出 token 数，以及预填充和解码吞吐量。

## 0.4.8.dev3 — 2026-12-18

- Try the optional SnowLLM Sandbox preview on Linux or Windows. Install `snowllm-sandbox==0.1.0.dev1` separately to run inference in an isolated process. The regular SnowLLM installation stays independent.
  新增可选的 SnowLLM Sandbox 预览版。Linux 和 Windows 用户可单独安装 `snowllm-sandbox==0.1.0.dev1`，在隔离进程中运行推理。常规安装无需额外依赖。
- Check GGUF metadata, split files and tensor ranges before loading weights.
  加载权重前检查 GGUF 元数据、分片及张量范围。
- The `snowllm pi` command has been removed. To configure Pi, open **Settings → Client configuration templates** in the Web UI.
  移除 `snowllm pi` 命令。配置 Pi 请使用 Web UI 的「设置 → 客户端配置模板」。

## 0.4.8.dev2 — 2026-12-18

- Create and edit local recipes in the Web UI or CLI. Copy an existing recipe and save your own presets without duplicating model weights.
  在 Web UI 或命令行中创建和编辑本地配方。复制已有配方后可保存自己的预设，无需重复存储模型权重。
- Reduce repeated loading at startup with disk offload. Fix a host memory budget error that could interrupt long prompts on DeepSeek V4.1 Flash 1214.
  减少磁盘卸载模式下启动时的重复加载。修复 DeepSeek V4.1 Flash 1214 处理长提示词时可能因主机内存预算不足而中断的问题。
- Chat Completions, Responses and Messages now support required and named tool calls, strict JSON Schema validation and streaming of tool arguments.
  Chat Completions、Responses 和 Messages 现已支持强制调用工具、指定函数、严格 JSON Schema 校验和工具参数增量输出。
- Enable Tool Draft and Prompt Lookup in the adaptive DSpark presets for DeepSeek V4.1 Flash 1214 and MiniCPM5.
  DeepSeek V4.1 Flash 1214 和 MiniCPM5 的自适应 DSpark 预设默认启用工具调用草稿和提示词查找。

## 0.4.8.dev1 — 2026-12-17

- Run DeepSeek V4.1 Flash 1214 with Unsloth’s UD-IQ1_S or UD-IQ1_M GGUF, adaptive DSpark and streamed BF16 vision. (Plan for 192 GiB of system RAM or enable disk offload, preferably with two NVMe SSDs.)
  支持 Unsloth 发布的 DeepSeek V4.1 Flash 1214 UD-IQ1_S 和 UD-IQ1_M，默认启用自适应 DSpark 和 BF16 流式视觉。（建议配备 192 GiB 系统内存，或开启磁盘卸载。卸载时推荐使用两块 NVMe SSD。）
- Both presets enable disk offload by default and reuse the expert cache across launches. Reserve up to 108 GiB of extra SSD space for UD-IQ1_S or 126 GiB for UD-IQ1_M.
  两个预设均默认启用磁盘卸载，再次加载时可复用专家缓存。使用 UD-IQ1_S 时请额外预留最多 108 GiB 的 SSD 空间，UD-IQ1_M 则为 126 GiB。
- The Web UI now shows how much SSD space to reserve before loading these presets and the planned expert cache size after loading.
  Web UI 在加载前提示这两个预设需要预留的磁盘空间，加载后显示本次规划的专家缓存容量。

## 0.4.7 — 2026-12-13

- This release is solely for Lemonade SDK integration. SnowLLM can now load a GGUF model and its supporting files directly from separate cache directories.
  本次发布仅用于适配 Lemonade SDK，支持直接从不同的缓存目录加载 GGUF 模型及其配套文件。

## 0.4.6 — 2026-12-11

- Improve prefill speed for Qwen4-35B-A3B with NVFP4 KV cache.
  优化 Qwen4-35B-A3B 使用 NVFP4 KV Cache 的 Prefill 速度。
- Fix default sampling parameters for thinking and non-thinking modes.
  修复思考模式和非思考模式下的默认采样参数。

## 0.4.5 — 2026-12-10

- Update the Qwen4-35B-A3B GGUF presets to the December 7 MTP weights, which improve acceptance of the second and third draft tokens.
  Qwen4-35B-A3B GGUF 预设更新至 12 月 7 日的 MTP 权重，提高了第 2 和第 3 个草稿 token 的接受率。
- Add an optional NVFP4 KV cache preset for Qwen4-35B-A3B UD-Q4_K_M. BF16 remains the default. NVFP4 stores each quantized value in a quarter of the bits. At 409,600 tokens, total KV allocation fell from 8.86 to 2.69 GiB. On Radeon 8060S, 220K PG-19 prefill throughput fell from 2,942 to 1,978 tok/s.
  Qwen4-35B-A3B UD-Q4_K_M 新增可选的 NVFP4 KV Cache 预设，默认仍为 BF16。量化值的位宽是 BF16 的 1/4。在 409,600 token 容量下，KV 缓存实际从 8.86 降至 2.69 GiB。Radeon 8060S 上，220K PG-19 的 prefill 吞吐从 2,942 降至 1,978 tok/s。
- Add support for MiniCPM5-15B-A2.5B Q4_K_M, including fixed-depth and adaptive DSpark.
  新增 MiniCPM5-15B-A2.5B Q4_K_M 支持，可选固定深度或自适应 DSpark。

## 0.4.5.dev1 — 2026-12-09

- Run the official Qwen4-35B-A3B FP8 checkpoint with text and image inputs using `b/qwen4-35b-a3b:fp8:mtp-adaptive`. This FP8 variant requires SnowLLM 0.4.5.dev1.
  使用 `b/qwen4-35b-a3b:fp8:mtp-adaptive` 加载官方 Qwen4-35B-A3B FP8 权重，支持文本和图像输入。此 FP8 变体需要 SnowLLM 0.4.5.dev1。
- Batch embedding lookups during Qwen4 and Qwen3.8 Flash Next decode. Improve GDR prefill for Qwen4-35B-A3B, Qwen3.6-27B and Qwen3.8-27B on Radeon 8060S.
  Qwen4 和 Qwen3.8 Flash Next 在解码时批量查找嵌入，Qwen4-35B-A3B、Qwen3.6-27B 和 Qwen3.8-27B 在 Radeon 8060S 上的 GDR 预填充更快。
- Add GGUF presets for Inkling 2 Mini, Gemma 4 26B-A4B IT, Qwen3.8 Flash Next and Qwen4-35B-A3B with their matching vision and drafting weights.
  为 Inkling 2 Mini、Gemma 4 26B-A4B IT、Qwen3.8 Flash Next 和 Qwen4-35B-A3B 新增 GGUF 预设，配套使用相应的视觉和草稿权重。

## 0.4.4 — 2026-12-08

- The recommended Qwen4-35B-A3B and Gemma 4 26B-A4B IT presets enable adaptive MTP and inherit the engine’s context, concurrency and prefill settings. The Qwen3.8 Flash Next DSpark preset enables adaptive verification.
  Qwen4-35B-A3B 和 Gemma 4 26B-A4B IT 的推荐预设启用自适应 MTP，上下文、并发和预填充块长沿用引擎设置。Qwen3.8 Flash Next 的 DSpark 预设启用自适应验证。
- For batches of two or more requests, SnowLLM pre-captures speculative graphs up to seven draft tokens per request. Single-request capture follows the configured depth. Longer drafts can still run during inference.
  两个及以上请求组批时，推测解码为每个请求预抓最多 7 个草稿 token 的图。单请求按配置深度抓图，推理时仍可验证更长的草稿。
- Set the API model name when loading a model in the Web UI. Chat settings now support Top P, Top K, presence, frequency and repetition penalties, and no-repeat n-gram size. Clearing a sampling field restores the server default.
  Web UI 加载模型时可设置 API 模型名称。聊天设置新增 Top P、Top K、出现惩罚、频率惩罚、重复惩罚及禁止重复的 n-gram 长度。清空采样参数即可恢复服务端默认值。

## 0.4.3 — 2026-12-07

- The online catalogue includes Qwen4-35B-A3B and Gemma 4 26B-A4B IT. Clients starting with 0.4.1 can select their recipes. Version 0.4.0 shows the required upgrade and continues to list compatible models.
  在线目录新增 Qwen4-35B-A3B 和 Gemma 4 26B-A4B IT 配方。0.4.1 起可选用这些配方，0.4.0 会显示最低版本要求，其他兼容模型仍可使用。
- Download missing recipe files directly from the Web UI load dialog or the missing-model error banner. After the download finishes, load the model with the settings you entered.
  Web UI 加载窗口和缺少模型文件的错误提示都提供下载入口。下载完成后可沿用已填写的设置加载模型。

## 0.4.2 — 2026-12-06

- Load Unsloth’s Gemma 4 26B-A4B IT `UD-Q4_K_M` GGUF with Q5_1 routed experts and a shared Q8_0 token embedding and output head.
  支持加载 Unsloth 的 Gemma 4 26B-A4B IT `UD-Q4_K_M` GGUF，包括 Q5_1 路由专家和输入嵌入与输出头共用的 Q8_0 权重。
- Load model weights with Linux native AIO when io_uring is unavailable, including under the default Docker and Podman seccomp profiles.
  Linux 上无法使用 io_uring 时，改用原生 AIO 读取权重，支持 Docker 和 Podman 的默认 seccomp 配置。
- Improve prefill with routed experts on disk, including mixed-quantization experts on Qwen3.8 Flash Next. Gemma 4 26B-A4B IT also supports expert disk offload. The Web UI can place expert caches on multiple SSDs.
  提升路由专家磁盘卸载时的 prefill 吞吐，覆盖 Qwen3.8 Flash Next 混合量化专家，并支持 Gemma 4 26B-A4B IT 的专家磁盘卸载。Web UI 可配置多块 SSD 存放专家缓存。
- Select a v3 model catalogue in the Web UI and distinguish Qwen4-35B-A3B and Qwen3.8 Flash Next in model usage reports.
  Web UI 支持选择 v3 模型目录，模型使用统计可区分 Qwen4-35B-A3B 和 Qwen3.8 Flash Next。

## 0.4.2.dev2 — 2026-12-06

- On Linux, SnowLLM falls back to native AIO for weight reads when io_uring is unavailable, including under the default Docker and Podman seccomp profiles.
  Linux 上无法使用 io_uring 时，SnowLLM 会通过原生 AIO 读取权重，可在 Docker 和 Podman 的默认 seccomp 配置下加载模型。

## 0.4.2.dev1 — 2026-12-05

- Improve prefill throughput with routed expert disk offload, including mixed-quantization experts on Qwen3.8 Flash Next. Add routed expert offload for Gemma 4 26B-A4B IT.
  提升 MoE 路由专家磁盘卸载时的 prefill 吞吐，覆盖 Qwen3.8 Flash Next 的混合量化专家，并为 Gemma 4 26B-A4B IT 增加路由专家卸载支持。
- Configure expert cache directories on multiple SSDs in Web UI developer settings. The disk offload guide includes prefill and decode curves for PG-19 and file-edit.
  Web UI 开发者设置支持指定多块 SSD 上的专家缓存目录。磁盘卸载指南补充了 PG-19 和 file-edit 在不同卸载比例下的 prefill 与 decode 曲线。

- Distinguish Qwen4-35B-A3B and Qwen3.8 Flash Next in model usage reports.
  模型使用统计现在可以区分 Qwen4-35B-A3B 和 Qwen3.8 Flash Next。

## 0.4.1 — 2026-12-04

- Add Qwen4 and Gemma 4 support and fix high idle CPU usage on affected ROCm versions.
  新增 Qwen4 和 Gemma 4 支持，修复部分 ROCm 版本在模型空闲时仍占用 CPU 的问题。

- Add Qwen4-35B-A3B UD-Q4_K_M with image input, native adaptive MTP and an optional Q8_0 DFlash2 draft. On Radeon 8060S at 8K input, PG-19 decode reached 54.70 tok/s without speculation, 66.92 with adaptive MTP and 61.81 with DFlash2.
  新增 Qwen4-35B-A3B UD-Q4_K_M，支持图像输入、原生自适应 MTP 和可选的 Q8_0 DFlash2 草稿。在 Radeon 8060S 上，8K 输入的 PG-19 解码吞吐分别为普通模式 54.70、自适应 MTP 66.92、DFlash2 61.81 tok/s。
- Add Gemma 4 26B-A4B IT Q4_K_M with optional vision and fixed or adaptive MTP. Both Gemma 4 and Qwen4 are available through bundled recipes.
  新增 Gemma 4 26B-A4B IT Q4_K_M，支持可选视觉头、固定深度和自适应 MTP。Gemma 4 和 Qwen4 均可通过内置配方加载。
- Keep profiling off by default. On affected systems, polling GPU events could keep a CPU core busy even without requests. Enable profiling in WebUI developer settings when starting a worker for a trace.
  性能分析现默认关闭。此前部分环境会持续轮询 GPU 事件，即使没有请求也可能占用一个 CPU 核心。需要采集性能数据时，可在 WebUI 开发者设置中开启，对新启动的模型进程生效。
- Add client configuration templates and resource history to the WebUI. Report inference worker exits, retry failed instances and restore pending batch settings.
  WebUI 新增客户端配置模板和资源历史曲线。推理进程退出时会显示状态，支持重试失败实例并恢复待加载的批量设置。
- Protect nested model directories during deletion, verify resumed downloads and preserve installed files during forced downloads. Concurrent benchmarks report their timing mode and retain exports after failed runs.
  删除模型时保护嵌套的模型库，断点续传会校验文件，强制下载会保留已安装文件。并发基准测试会标明计时方式，失败后保留导出结果。

## 0.4.1.dev1 — 2026-12-01

- Reject nested model storage directories when saving settings. With existing configurations, block deletion of a model that contains another configured storage directory and explain how to move it safely.
  保存设置时拒绝嵌套模型库。对于已有配置，删除模型时若发现其中包含另一个已配置的模型库，会阻止删除并提示如何安全迁移。
- Verify resumed model downloads, preserve installed files during forced downloads, and resolve recipe profiles using installation receipts and the selected storage directories.
  校验断点续传的模型文件，强制重新下载时保留已有文件，并根据安装记录和所选模型库解析配方配置。
- Report inference worker exits, allow retrying failed instances, restore pending batch load settings and preserve the selected chat alias across status updates.
  显示推理进程退出状态，支持重试失败实例、恢复待加载的批量配置，并在状态刷新时保留聊天所选的模型别名。
- Report timing modes for concurrent decoding benchmarks, recover benchmark leases and preserve exports after failed runs.
  并发解码测试会标明计时方式。测试失败后可恢复资源占用状态并保留导出结果。

## 0.4.0 — 2026-11-30

- Choose model presets, weight formats, draft checkpoints and supported vision heads in the WebUI. Qwen3.8 Flash Next retains five legacy UD3 choices alongside UD3.1 recommendations.
  WebUI 支持选择模型预设、权重格式、草稿模型和可用视觉头。Qwen3.8 Flash Next 推荐 UD3.1，并保留五种 UD3 旧版方案。
- Select supported Qwen YaRN context presets by model ID, configure weight placement across GPU, host and disk, and retry failed model loads.
  支持按模型 ID 选择 Qwen YaRN 上下文预设，配置 GPU、主机和磁盘上的权重放置，并重试失败的模型加载。
- Preserve reasoning and tool output order while streaming and report interrupted requests in the task list.
  流式响应保留推理内容和工具输出的顺序，任务列表显示中断的请求。
- The WebUI can record ten minutes of CPU and integrated GPU activity on Linux and Windows. Each chart supports fullscreen. New chat sessions default to 32,768 output tokens.
  Linux 和 Windows 上的 WebUI 可按需记录最近十分钟的 CPU 和核显指标，每个指标支持独立全屏。新聊天会话的默认输出上限为 32,768 token。
- Reuse the Linux and Windows SnowLLM-Kernels 0.4.1.dev3 wheels shipped with 0.4.0.dev5.
  沿用 0.4.0.dev5 使用的 Linux 和 Windows SnowLLM-Kernels 0.4.1.dev3。

## 0.4.0.dev5 — 2026-11-30

- Select a YaRN preset by model ID on supported Qwen models. The aliases share the loaded weights and the configured request limit.
  支持 YaRN 的 Qwen 模型可通过模型 ID 选择缩放预设。各别名共享已加载的权重和实例的请求长度上限。
- Preserve output order, honor parallel tool-call settings, and report cancelled or interrupted inference across the API and daemon task list.
  保留输出顺序，遵循并行工具调用设置，并在 API 和守护进程任务列表中报告取消或中断的推理请求。
- Retry failed model loads and keep late status updates from overwriting a healthy worker's state. Checkpoint discovery skips unindexed Safetensors shard sets.
  支持重试失败的模型加载，防止过期状态覆盖健康 worker 的状态。查找权重时跳过缺少索引的 Safetensors 分片组。
- Optionally record ten minutes of CPU, RAM, disk and GPU metrics on the WebUI overview.
  WebUI 概览页可按需记录最近十分钟的 CPU、内存、磁盘和 GPU 指标。

## 0.4.0.dev4 — 2026-11-29

- Correct speculative decoding after request recovery and improve draft memory accounting.
  修复请求恢复后的投机解码，并更准确地计算草稿模型的内存需求。
- Honor greedy checkpoint defaults and handle sharded GGUF image projectors during discovery.
  遵循检查点的贪心生成设置，正确识别分片 GGUF 视觉投影器。
- Preserve reasoning and output ordering in the API, handle images returned by tools, and report stream failures.
  保留 API 输出与推理片段的原始顺序，正确处理工具返回的图片，并向客户端报告流式请求失败。

## 0.4.0.dev3 — 2026-11-28

- Choose GPU, host or disk placement for supported weights. Set the offload directory in WebUI settings.
  支持为相应权重选择 GPU、主机或磁盘，可在 WebUI 设置中指定卸载目录。
- Add image inputs for Inkling-2-Mini, DeepSeek-V4.1-Flash and GLM-5.3-Flash with compatible vision projectors.
  Inkling-2-Mini、DeepSeek-V4.1-Flash 和 GLM-5.3-Flash 搭配相应视觉投影器后可接收图像输入。
- Fix chat tokenization, tool-call ordering and mixed-batch sampling. Pin SnowLLM-Kernels to `0.4.1.dev3`.
  修复聊天分词、工具调用顺序及混合批次采样问题。内核依赖固定为 `0.4.1.dev3`。

## 0.4.0.dev2 — 2026-11-26

- Choose the original or continued-training DFlash2 checkpoint for Qwen3.8 Flash Next UD3.1 with `DFlash2@incoai` or `DFlash2@san-digital`. Both support adaptive drafting with a configurable block limit.
  Qwen3.8 Flash Next UD3.1 可通过 `DFlash2@incoai` 或 `DFlash2@san-digital` 选择原版或续训版草稿模型，两者均支持自适应起草和自定义块长上限。
- Flash-Next now verifies concurrent requests at a common width and reports unsupported sparse attention layouts. Pin SnowLLM-Kernels to `0.4.0`.
  Flash-Next 并发请求按共同宽度验证，遇到不支持的稀疏注意力布局会明确报错。SnowLLM-Kernels 依赖固定为 `0.4.0`。
- Select recipe presets, model weights and draft checkpoints in the WebUI. The CLI accepts unambiguous legacy recipe names. The HTTP benchmark supports file-edit workloads.
  WebUI 可选择配方预设、模型权重和草稿 checkpoint。CLI 兼容可唯一解析的旧配方名，HTTP benchmark 新增文件编辑负载。

## 0.4.0.dev1 — 2026-11-25

- Model recipes now select a complete preset by installed system RAM. Use a model ID with `snowllm pull MODEL` or `snowllm MODEL`, or select a preset with `MODEL:PRESET`. The v3 catalogue and wheel retain the existing recipe IDs.
  模型配方按整机内存选择量化、草稿和推理预设，也可用 `模型ID:预设名` 显式选择。v3 在线目录与内置目录均支持旧配方 ID。
- Enable adaptive native MTP for Qwen3.6, Qwen3.8-27B and GLM-5.3-Flash. Speculative presets enable prompt lookup and tool-call drafting, including the native Inkling and GLM tool formats.
  Qwen3.6、Qwen3.8-27B 和 GLM-5.3-Flash 新增原生自适应 MTP。投机预设默认开启提示词查找和工具调用草稿，支持 Inkling 与 GLM 的原生工具格式。

## 0.3.27 — 2026-11-25

- Add DSpark recipes for Inkling-2-Mini UD-Q4_K_M and UD-Q8_K_XL with adaptive verification and prompt lookup. Pin SnowLLM-Kernels to `0.3.17.dev20`.
  Inkling-2-Mini 的 UD-Q4_K_M 和 UD-Q8_K_XL 新增 DSpark 配方，支持自适应验证和提示词查找。内核依赖固定为 `0.3.17.dev20`。
- Support optional tool-call drafting with adaptive DFlash and DSpark.
  自适应 DFlash 和 DSpark 支持按需开启工具调用草稿。
- Parse native Inkling tool calls, adapt developer messages for Inkling and MiniCPM-V 4.7, and reject non-finite JSON numbers in tool arguments. Add a manual Pi regression that reads a log and writes a report.
  支持解析 Inkling 原生工具调用，适配 Inkling 和 MiniCPM-V 4.7 的 developer 消息，并拒绝工具参数中的非有限 JSON 数值。新增手动 Pi 回归，验证读取日志和写入报告。

## 0.3.26 — 2026-11-24

- Add Inkling-2-Mini UD-Q8_K_XL and UD-Q4_K_M GGUF text generation with batched requests, BF16 KV, decode graphs and prefix caching. SnowLLM now pins SnowLLM-Kernels `0.3.17.dev10`.
  支持 Inkling-2-Mini UD-Q8_K_XL 和 UD-Q4_K_M GGUF 文本生成，可使用连续批处理、BF16 KV、解码图和前缀缓存。内核依赖升级至 `0.3.17.dev10`。

- Prompt lookup and tool-call drafting are opt-in. Adaptive MTP prints a startup tip for available options. Flash-Next adaptive MTP accepts a positive draft depth, and fixed-width DFlash supports explicit prompt lookup.
  提示词查找和工具调用草稿默认关闭。自适应 MTP 启动时会提示可开启的选项。Flash-Next 自适应 MTP 接受正整数草稿深度，固定宽度 DFlash 支持显式开启提示词查找。

- Fuse LFM2.5 QKV projections, KV writes and residual normalization, and reduce GLM beta projections in one workgroup per output column.
  LFM2.5 融合 QKV 投影、KV 写入和残差归一化，GLM 的 beta 投影由每个工作组完成一列输出。

- Fix incorrect attention results during BF16 KV speculative verification with more than eight rows per request on the chunked decode path. SnowLLM-Kernels `0.3.17.dev3` through `0.3.17.dev5` (inclusive) passed a stale plan to BF16 attention. These kernels shipped with SnowLLM `0.3.23.dev3` through `0.3.25`, including stable releases `0.3.23`, `0.3.24` and `0.3.25`. The fix first shipped in kernel package `0.3.17.dev6`. Throughput measured on the affected path may include incorrect outputs.
  修复 BF16 KV 分块解码在单请求单轮验证超过 8 行时使用过期 attention 计划、产生错误输出的问题。受影响的内核版本为 `0.3.17.dev3` 至 `0.3.17.dev5`（含两端），对应 SnowLLM `0.3.23.dev3` 至 `0.3.25`，其中稳定版为 `0.3.23`、`0.3.24` 和 `0.3.25`。该问题自内核 `0.3.17.dev6` 起修复。受影响路径的历史吞吐可能包含错误输出。

## 0.3.25 — 2026-11-23

- Add adaptive MTP up to K=7 for Qwen3.8-Flash-Next UD3.1 Q3_K_XL and IQ4_XS. The new recipes share weights with the existing fixed-K=2 recipes.
  Qwen3.8-Flash-Next UD3.1 的 Q3_K_XL 和 IQ4_XS 新增自适应 MTP 配方，最高 K=7，与原有固定 K=2 配方共用权重。
- Add optional prompt lookup, tool-call drafting for Flash-Next MTP, and adaptive verification lengths for DFlash and DFlash2.
  新增可选的提示词查找、Flash-Next MTP 工具调用草稿，以及 DFlash 和 DFlash2 自适应验证长度。
- Fix row selection in batched Flash-Next MTP and QSA snapshots of partially filled groups. Pin SnowLLM-Kernels to `0.3.17.dev5`.
  修复 Flash-Next 批量 MTP 的行选择和 QSA 未满分组的快照恢复。SnowLLM-Kernels 固定为 `0.3.17.dev5`。

## 0.3.24 — 2026-11-21

- MiniCPM-V 4.7 DSpark recipes retain the first 64 tokens and use a 2,048-token recent draft attention window. The draft KV pool recycles older pages and preserves pages still held by prefix checkpoints. The 32 GiB Windows recipe now places weights automatically with a 94% GPU memory budget.
  MiniCPM-V 4.7 DSpark 配方保留开头 64 个 token，草稿注意力使用最近 2,048 个 token 的窗口。草稿 KV 池回收更早的页面，并保留前缀检查点仍引用的页面。32 GiB Windows 配方使用 94% 的显存预算，自动分配权重。
- Fix LFM2.5 single-token decoding when a full DSpark verification block no longer fits at the context limit.
  修复 LFM2.5 接近上下文上限时，剩余空间不足一个 DSpark 验证块的单 token 解码。
- At 128K input on PG-19, MiniCPM decoded at 38.6 tok/s on Ryzen 9 7940HS (mixed Q3, AL 3.73) and 74.9 tok/s on Ryzen AI Max+ 395 (Q4_K_M, AL 2.68). One of four 7940HS outputs contained a repeating passage.
  PG-19 输入为 128K 时，MiniCPM 在 Ryzen 9 7940HS 上的解码速度为 38.6 tok/s（混合 Q3，AL 3.73），在 Ryzen AI Max+ 395 上为 74.9 tok/s（Q4_K_M，AL 2.68）。7940HS 的四次输出中有一次出现重复片段。

## 0.3.23 — 2026-11-20

Substantially improve prefill performance for Qwen3.8-Flash-Next and Qwen3.5 MoE models. Add built-in benchmarking to the WebUI and improve the chat interface and dashboard.
大幅提升 Qwen3.8-Flash-Next 和 Qwen3.5 MoE 模型的 Prefill 性能。WebUI 新增 benchmark 功能，并改进聊天界面和仪表盘的显示。

- Queue model loads, unloads and benchmarks, with progress and cancellation for supported tasks. A benchmark can wait for a model load, then test the exact instance that load created. If the load fails, the benchmark reports the underlying error.
  模型加载、卸载和 benchmark 进入同一任务队列，可查看进度，并在允许时取消任务。排队的 benchmark 可以等待模型加载完成，并测试该任务创建的模型实例。加载失败时会显示具体原因。
- Bundle the standard PG-19 HTTP benchmark client and corpus in the wheel. Run benchmarks from the WebUI or CLI, compare runs in the WebUI, and export results as JSON. A running benchmark reserves the inference service until it finishes or is cancelled.
  Python wheel 内置标准 PG-19 HTTP benchmark 客户端和语料，可通过 WebUI 或 CLI 运行，在 WebUI 中对比结果并导出 JSON。Benchmark 运行期间独占推理服务，结束或取消后恢复服务。
- Configure independent API keys for inference and WebUI management. The WebUI accepts JSON startup settings and supports an HTTPS reverse proxy. For browser Basic Auth, use `snowllm` as the username and the management key as the password. Use `--no-show-keys` to suppress key values at startup.
  推理和 WebUI 管理支持独立的 API 密钥。WebUI 支持 JSON 启动配置及 HTTPS 反向代理。浏览器 Basic Auth 的用户名为 `snowllm`，密码为管理密钥。可用 `--no-show-keys` 隐藏启动时显示的密钥值。
- Refresh the WebUI model loading workspace and chat history, improve retry and Markdown rendering, and show the thinking levels supported by each model's chat template. Daemon logs show the current session.
  更新 WebUI 的模型加载界面和聊天记录，改进重试和 Markdown 渲染，并按模型聊天模板显示支持的思考强度。守护进程日志聚焦当前会话。
- Optimize Qwen3.8-Flash-Next prefill and MTP. On supported paths, prefetch the next chunk's PLE rows while the GPU processes the current chunk. Support PLE rows spanning GGUF shards, reuse attention metadata across layers in QSA prefill and paged decode, and reuse vision attention metadata across blocks.
  优化 Qwen3.8-Flash-Next 的 prefill 和 MTP。在支持的路径上，GPU 处理当前分块时预读下一块的 PLE 行。支持跨 GGUF 分片的 PLE 行，在 QSA prefill 和分页解码中跨层复用注意力元数据，并在视觉注意力模块中跨块复用元数据。
- Load GPU-resident GGUF weights through bounded sequential read windows and overlap file reads with GPU copies. Improve expert weight loading and enable optimized QSA on supported Windows GPUs.
  通过有界顺序读取窗口加载常驻 GPU 的 GGUF 权重，让文件读取与 GPU 拷贝重叠。改进专家权重加载，并在受支持的 Windows GPU 上启用优化的 QSA 路径。
- Group and rank recipes in the WebUI and website. Add the Qwen3.8-Flash-Next UD3.1 IQ4_XS recipe with MTP, raise both LFM2.5 DSpark recipes to a default of 128,000 tokens, and enable graph execution in the 32 GiB MiniCPM-V 4.7 recipe.
  在 WebUI 和网站对模型配方分组和排序。新增带 MTP 的 Qwen3.8-Flash-Next UD3.1 IQ4_XS 配方，将两套 LFM2.5 DSpark 配方的默认上下文提高到 128,000 token，并在 32 GiB MiniCPM-V 4.7 配方中启用图执行。
- Add opt-in HTTP controls for starting and stopping inference profiling and save compressed trace archives. Inspect tokenizers and checkpoint metadata without importing the GPU runtime.
  新增按需启用的 HTTP 推理 profiling 启停接口，保存压缩后的 trace 归档。检查 tokenizer 和 checkpoint 元数据时可跳过 GPU 运行时导入。
- Update standard HTTP benchmark comparisons for Flash-Next UD3.1 Q3 and IQ4 with and without MTP against llama.cpp b12479. Refresh the Radeon 780M results for LFM2.5 and for MiniCPM-V 4.7 with graph and eager execution.
  更新 Flash-Next UD3.1 Q3、IQ4 在有 MTP 和无 MTP 时与 llama.cpp b12479 的标准 HTTP benchmark 对比，并更新 Radeon 780M 上的 LFM2.5 结果及 MiniCPM-V 4.7 图执行与 eager 对比。
- Pin SnowLLM-Kernels to `0.3.17.dev4` and require HTTPX `>=0.27,<1`.
  SnowLLM-Kernels 固定为 `0.3.17.dev4`，HTTPX 版本要求为 `>=0.27,<1`。

## 0.3.23.dev5 — 2026-11-20

- Overlap Qwen3.8-Flash-Next PLE table reads with prefill. For two-chunk prompts, schedule an eligible remainder of at least 128 tokens first when both chunks fit the cache boundaries. Support PLE rows spanning GGUF shards and use mapped reads on Windows.
  Qwen3.8-Flash-Next 的 PLE 表预读可与 prefill 重叠。两块请求的余块达到 128 个 token 且两块均满足缓存边界时，优先执行余块。支持跨 GGUF 分片的 PLE 行，并在 Windows 上使用内存映射读取。
- Load GPU-resident GGUF weights through bounded sequential read windows and improve expert weight loading. SnowLLM-Kernels 0.3.17.dev4 includes the PLE read gate for Linux and Windows and enables the optimized QSA path on supported Windows GPUs.
  通过有界顺序读取窗口加载常驻 GPU 的 GGUF 权重，并优化专家权重加载。SnowLLM-Kernels 0.3.17.dev4 为 Linux 和 Windows 提供 PLE 读取同步组件，并在受支持的 Windows GPU 上启用优化的 QSA 路径。
- Bind queued WebUI benchmarks to the model instance created by their load task and report the underlying error when loading fails.
  WebUI 排队的 benchmark 会绑定到加载任务实际创建的模型实例，并在加载失败时显示具体原因。

## 0.3.23.dev4 — 2026-11-19

- Add independent API keys for inference and WebUI management, JSON startup settings and HTTPS reverse proxy support. WebUI startup shows the Basic Auth username.
  推理和 WebUI 管理可分别配置 API 密钥，支持 JSON 启动配置和 HTTPS 反向代理。WebUI 启动时会提示 Basic Auth 用户名。
- Update the WebUI model loading workspace, chat history and retry controls, Markdown rendering, task views and benchmark comparisons. Keep daemon logs scoped to the current session.
  更新 WebUI 的模型加载界面、聊天记录和重试、Markdown 渲染、任务视图及 benchmark 对比。守护进程日志只显示本次会话的记录。
- Group and rank recipes in the WebUI and website, and set both LFM2.5 DSpark recipes to a 128,000-token context by default.
  在 WebUI 和网站对模型配方分组和排序，两套 LFM2.5 DSpark 配方默认使用 128,000 token 上下文。
- Show thinking effort levels supported by each model's chat template.
  根据各模型的聊天模板显示支持的思考强度。

## 0.3.23.dev3 — 2026-11-18

- Improve attention performance in paged decode, QSA prefill and vision encoding with SnowLLM-Kernels 0.3.17.dev3.
  使用 SnowLLM-Kernels 0.3.17.dev3 改善分页解码、QSA prefill 和视觉编码的注意力性能。
- Enable graphs in the 32 GiB MiniCPM-V 4.7 recipe, add the Radeon 780M graph and eager retest at 1K and 8K, and synchronize the English and Chinese benchmark methodology.
  在 32 GiB MiniCPM-V 4.7 配方中启用图执行，补充 Radeon 780M 上 1K 和 8K 的图执行与 eager 重测，并同步中英文测试方法。
- Require HTTPX 0.27 or later within the 0.x series at runtime.
  运行时依赖 HTTPX 0.27 及以上的 0.x 版本。

## 0.3.23.dev2 — 2026-11-18

- Update Flash-Next attention, projection and MoE execution, with native dispatch and workspace planning shared by prefill and MTP paths.
  更新 Flash-Next 的注意力、投影与 MoE 执行，由 native 层统一管理 prefill 和 MTP 路径的选择及工作区规划。
- Add explicit HTTP profiling controls and compressed trace archives, including CLI options and bilingual usage documentation.
  新增显式 HTTP profiling 控制与压缩 trace 归档，并补充 CLI 选项和中英文使用说明。
- Refresh UD3.1 Q3 and IQ4 standard HTTP benchmark comparisons for SnowLLM with and without MTP and llama.cpp b12479; retain the updated Radeon 780M results.
  更新 UD3.1 Q3、IQ4 的标准 HTTP benchmark 对比，覆盖 SnowLLM MTP／无 MTP 和 llama.cpp b12479，并保留最新 Radeon 780M 结果。
- Require SnowLLM-Kernels 0.3.17.dev2 and check release artifacts for private implementation details and local machine identifiers.
  依赖升级至 SnowLLM-Kernels 0.3.17.dev2，并检查发布产物中的私有实现信息及本机标识。

## 0.3.23.dev1 — 2026-11-12

- Add a shared task queue with progress and cancellation for model operations and benchmarks in the CLI and Web UI.
  为模型操作和 benchmark 增加统一任务队列，在 CLI 与 WebUI 显示进度并支持取消。
- Ship the standard PG-19 benchmark client and corpus in the Python wheel, preserving the existing benchmark defaults and measurement rules.
  在 Python wheel 中打包标准 PG-19 benchmark 客户端与语料，沿用既有默认配置和计时口径。
- Keep tokenizer-only checkpoint inspection independent of GPU imports and improve checkpoint file discovery.
  tokenizer 与 checkpoint 元数据检查不再依赖 GPU 模块导入，并改进权重文件定位。
- Require SnowLLM-Kernels 0.3.17.dev1, including BF16 Flash-Next GDR scan and shared-expert prefill optimizations with checkpoint and graph regression coverage.
  依赖 SnowLLM-Kernels 0.3.17.dev1，合入 BF16 Flash-Next GDR scan 与 shared expert prefill 优化，并覆盖 checkpoint 和图执行回归。
- Validate release dependencies for Linux and Windows before publishing the Python package.
  在发布 Python 包前验证 Linux 与 Windows 的内核精确依赖产物。

## 0.3.22 — 2026-11-10

Bring multi-model serving, MinerU document parsing and the updated Web UI to the stable channel.

- Keep multiple models loaded at one inference address, share planned workspaces and memory budgets, and manage individual models or the whole service from the CLI.
  多模型共用一个推理地址，复用静态规划的工作区和内存预算，CLI 支持按模型 ID 管理或全部卸载。
- Configure independent model cards in the Web UI, show per-model runtime settings, and copy shell-safe loading commands for automation.
  WebUI 支持独立模型加载卡片、分模型运行参数及安全转义的 CLI 加载命令复制，方便自动化。
- Search ordered model directories, download into the first directory, and check required checkpoint and draft files before offering a recipe for loading.
  支持按顺序搜索多个模型目录、下载到首个目录，并在配方可加载检查中核对必要的模型及草稿文件。
- Add fullscreen highlighted logs, retain errors while suppressing routine polling access logs, and identify skipped models after a batch load failure.
  新增全屏高亮日志，过滤常规轮询访问记录并保留错误，批量加载失败后明确标记尚未尝试的模型。
- Add an explicit thinking toggle and show first-token latency, output token counts, and prefill/decode throughput with saved conversation statistics.
  新增显式 thinking 开关，显示首 token 延迟、输出 token 数及 prefill/decode 吞吐，并随会话保存统计。
- Add dedicated MinerU document parsing and a vision-language recipe, with improved visual inference and graph replay.
  新增独立的 MinerU 文档解析及视觉语言模型配方，改进视觉推理与图回放。
- Improve Flash-Next GGUF and mixed-quantization compatibility, version-pinned UD3.1 recipes, native projection and MoE paths, and ragged-batch memory planning.
  改进 Flash-Next GGUF 与混合量化兼容性、固定版本的 UD3.1 配方、原生投影与 MoE 路径以及非整齐批次的内存规划。
- Require SnowLLM-Kernels 0.3.16 and validate public wheel contents before publishing.
  依赖升级至 SnowLLM-Kernels 0.3.16，发布前校验公开 wheel 的文件范围及信息泄露。

## 0.3.22.dev4 — 2026-11-08

Improve Flash-Next q4-fast compatibility and update the standard benchmark comparisons.

- Improve Flash-Next q4-fast checkpoint loading and mixed-weight compatibility.
  改进 Flash-Next q4-fast 模型加载和混合权重兼容性。
- Fix attention correctness and recognize GGUF models with uppercase filenames.
  修复注意力计算正确性问题，支持识别大写文件名的 GGUF 模型。
- Add standard Flash-Next comparisons across q4-fast and Unsloth variants, and exclude retired measurements from current charts.
  新增 q4-fast 与 Unsloth 各版本的 Flash-Next 标准对比测试，当前图表排除已停用的历史记录。

## 0.3.22.dev3 — 2026-11-05

Add Flash-Next Q4-Fast and improve document parsing and model compatibility.

- Add the Q4-Fast recipe and mixed-quantization checkpoint support for Flash-Next.
  新增 Flash-Next Q4-Fast 配方和混合量化模型支持。
- Separate document parsing from model serving, add a MinerU vision-language recipe, and improve visual inference and graph replay.
  分离文档解析与模型服务，新增 MinerU 视觉语言模型配方，改进视觉推理和图回放。
- Generate supported-model documentation from bundled recipes and clarify DeepSeek V4.1 model naming.
  根据内置配方生成支持模型文档，明确 DeepSeek V4.1 模型命名。
- Require SnowLLM-Kernels 0.3.15.
  依赖升级至 SnowLLM-Kernels 0.3.15。

## 0.3.22.dev2 — 2026-11-02

Add MinerU document parsing and improve loading multiple models in the Web UI.

- Add the bundled MinerU recipe, GPU document models, a Documents page and a document parsing API for PDF files and images.
  新增 MinerU 整套模型配方、GPU 文档模型、「文档」页面及 PDF、图片解析 API。
- Load multiple models in one operation and reuse their working memory to reduce repeated initialization.
  支持一次加载多个模型并复用工作内存，减少重复初始化。
- Improve visual inference and memory reuse, use MIOpen from the installed ROCm PyTorch, and require SnowLLM-Kernels 0.3.14.
  优化视觉推理与内存复用，使用当前 ROCm PyTorch 的 MIOpen，依赖升级至 SnowLLM-Kernels 0.3.14。

## 0.3.22.dev1 — 2026-11-01

Add multi-model serving in the Web UI with shared execution and memory budgets.

- Keep multiple models loaded at one inference address, with per-session model selection and targeted unloading.
  WebUI 支持多个模型常驻、共用推理地址，可按会话选择模型和单独卸载。
- Share memory ceilings across models and serialize engine steps while preserving the standalone single-model path.
  模型共享内存上限，按步骤交替执行，保留原有单模型执行路径。
- Add per-model metrics and regression coverage for interleaved inference, capacity limits and allocation cleanup. SnowLLM-Kernels remains at 0.3.13.
  新增分模型指标及交错推理、容量限制和内存清理回归测试；SnowLLM-Kernels 依赖保持 0.3.13。

## 0.3.21 — 2026-11-01

Add LFM2.5-8B-A1B with DSpark and improve speculative decoding, API compatibility and benchmark validation.

- Add official Q4_K_M and Q8_0 LFM2.5-8B-A1B recipes with the Q8_0 DSpark draft, reusing the existing memory planner, cache, scheduler and inference operators.
  新增 LFM2.5-8B-A1B 官方 Q4_K_M 与 Q8_0 DSpark 配方，复用现有显存规划、缓存、调度和推理算子。
- Fix attention scheduling for active request counts and reserve prefill outputs for every request slot; require SnowLLM-Kernels 0.3.13 for the LFM operators and MoE sorting fixes.
  修复 attention 按活跃请求数调度及多请求 prefill 输出预留，依赖 SnowLLM-Kernels 0.3.13 提供 LFM 算子与 MoE 排序修复。
- Parse LFM tool calls and model-generated thinking tags across chat APIs. Reject requests that disable thinking for this LFM checkpoint while preserving other models' controls.
  支持 LFM 工具调用和模型生成的 thinking 标签；该 LFM 模型拒绝关闭 thinking，其他模型保留原有开关。
- Validate benchmark hardware and thinking settings, measure output rates from reported token usage, and omit local model paths from exported runtime metadata.
  校验 benchmark 硬件与 thinking 设置，按接口报告的 token 数统计吞吐，导出运行参数时移除本机模型路径。
- Publish Q4 results measured on Ryzen 9 7940HS / Radeon 780M (RDNA3, gfx1103). The 16 GiB minimum RAM remains an estimate; the test machine has 32 GiB installed.
  发布 Ryzen 9 7940HS / Radeon 780M（RDNA3、gfx1103）Q4 实测；16 GiB 最低内存仍为估算，测试机实际安装 32 GiB。

## 0.3.20 — 2026-10-31

Report startup memory shortages sooner and hide superseded development releases on the website.

- Check weight capacity before KV and workspace planning, report shortages without rebuilding the model to search for a context recommendation, and reuse host mapping measurements.
  在规划 KV 和工作区前检查权重容量，内存不足时直接报错，不再重建模型搜索推荐上下文，并复用 host 映射统计。
- Use incremental memory accounting with shared storage deduplication, and avoid real pinned memory allocations during simulated planning.
  内存统计改为增量计数并保留共享存储去重，模拟规划期间不再实际申请锁页内存。
- Show the Dev installation channel on the website only when its published version is newer than Stable; older Dev links switch to Stable automatically.
  官网仅在已发布的 Dev 版本比 Stable 更新时显示 Dev 安装通道，旧 Dev 链接自动切回 Stable。
- Clarify that the DeepSeek V4.1 Flash VQ + Q4_K DSpark configuration needs 128 GiB of RAM on Linux or 192 GiB on Windows.
  明确 DeepSeek V4.1 Flash VQ + Q4_K DSpark 配置在 Linux 上需要 128 GiB 内存，Windows 上需要 192 GiB。

## 0.3.19 — 2026-10-31

Bring bundled recipes, Stable / Dev installation channels, lower memory use, and fixes for DSpark startup and DeepSeek V4.1 prefix caching to the stable release.

- Bundle recipes with the wheel, add MiniCPM mixed-Q3 DSpark profiles including a 32 GiB Windows profile, and provide a dedicated Qwen3.6 Q4_K_XL MTP recipe.
  wheel 内置配方，新增 MiniCPM 混合 Q3 DSpark 方案及面向 32 GiB Windows 主机的配置，并提供独立的 Qwen3.6 Q4_K_XL MTP 配方。
- Add Stable / Dev installation and update channels, including channel selection on the website and separate upgrade notifications in the terminal and Web UI.
  新增 Stable / Dev 安装与更新通道，官网支持通道选择，终端和 Web UI 分别展示对应的升级提示。
- Reduce loading and inference memory, preallocate runtime buffers, and improve automatic weight placement and host memory accounting.
  降低加载与推理内存占用，预分配运行时缓冲，改进自动权重放置及主机内存计量。
- Complete DeepSeek V4.1 prefix caching and fix DSpark startup memory planning and profiling warmup with multiple request slots.
  补齐 DeepSeek V4.1 前缀缓存，修复 DSpark 启动内存规划及多请求槽位下的 profiling 预热。
- Improve Windows ROCm startup and model compatibility, configure Pi from the recipe catalogue, and print the equivalent startup command after applying recipe defaults.
  改进 Windows ROCm 启动和模型兼容性，支持按配方目录配置 Pi，并在应用配方默认值后打印等价启动命令。
- Require SnowLLM-Kernels 0.3.12 and correct the documented MiniCPM-V 4.7 Q4_K_M minimum RAM to 64 GiB.
  依赖 SnowLLM-Kernels 0.3.12，并将 MiniCPM-V 4.7 Q4_K_M 的文档最低内存修正为 64 GiB。

## 0.3.19.dev4 — 2026-10-31

Fix DSpark startup profiling with multiple requests and improve recipe compatibility validation.

- Match DSpark profiling warmup to the planned single head row when prefill does not request logits, preventing workspace shape errors with multiple request slots.
  DSpark profiling 预热在无需 logits 的 prefill 中使用规划好的单个 head 行，修复多请求槽位下的工作区形状错误。
- Validate published recipe clients against the recipes supported by each client's version.
  按各客户端版本支持的配方验证已发布客户端的兼容性。
- Correct the documented minimum RAM for MiniCPM-V 4.7 Q4_K_M to 64 GiB.
  将 MiniCPM-V 4.7 Q4_K_M 的文档最低内存修正为 64 GiB。

## 0.3.19.dev3 — 2026-10-30

Add Stable / Dev installation channels and update checks, with published PyPI versions shown on the homepage.

- Select Stable or Dev on the homepage, with version numbers from PyPI and installation commands for the selected system and APU.
  官网支持选择 Stable / Dev，从 PyPI 获取版本号，并按系统与 APU 生成安装命令。
- Add `--channel stable|dev` to the installer, including switching back from a development build to the latest stable release.
  安装脚本新增 `--channel stable|dev`，支持从开发版切回最新稳定版。
- Stable builds only report newer stable releases; development builds report newer stable and development releases, with separate notes and upgrade commands in the terminal and Web UI.
  稳定版只提示更新的稳定版；开发版同时检查两类更新，终端与 Web UI 分别展示更新说明和升级命令。

## 0.3.19.dev2 — 2026-10-29

Add bundled recipes and a MiniCPM 32 GiB profile, improve runtime allocation and Windows startup, and fix DeepSeek V4.1 prefix reuse and DSpark startup.

- Bundle recipe definitions with the wheel. Use `--bundle` or `b/RECIPE` to select them; the Web UI can switch between snowllm.dev and bundled recipes.
  wheel 内置配方定义，可通过 `--bundle` 或 `b/RECIPE` 使用；Web UI 支持在 snowllm.dev 与内置配方之间切换。
- Add a MiniCPM-V 4.7 mixed-Q3 DSpark profile for 32 GiB Windows hosts with a 132K BF16 context, and publish Radeon 780M benchmark comparisons and setup guidance.
  新增面向 32 GiB Windows 主机的 MiniCPM-V 4.7 混合 Q3 DSpark 方案，提供 132K BF16 上下文，并补充 Radeon 780M 对比测试和配置指南。
- Reserve scheduler and sampling buffers at startup, reuse speculative penalty storage, and account for pinned host memory over its storage lifetime.
  启动时预分配调度与采样缓冲，复用推测解码的惩罚计算存储，并按存储生命周期核算锁页主机内存。
- Discover Windows Torch ROCm kernel archives before GPU startup while preserving explicit user search paths.
  Windows 上在 GPU 启动前发现 Torch 的 ROCm 内核归档，并保留用户显式配置的搜索路径。
- Complete DeepSeek V4.1 prefix caching, including Engram history and encoder replay state; enable prefix reuse in both V4.1 recipes, including native DSpark.
  补齐 DeepSeek V4.1 前缀缓存中的 Engram 历史和 Encoder 回放状态，在两个 V4.1 方案中启用前缀复用，兼容原生 DSpark。
- Fix V4.1 DSpark startup memory planning and adjust automatic weight placement after adaptive profiling to respect the configured memory budget.
  修复 V4.1 DSpark 启动内存规划，并在自适应 profiling 后调整自动权重放置，遵守配置的内存预算。
- Add a dedicated Qwen3.6-35B-A3B Q4_K_XL MTP recipe with an embedded MTP head at depth 2; keep MTP disabled in the plain Q4_K_XL recipe.
  新增 Qwen3.6-35B-A3B Q4_K_XL MTP 独立方案，使用内嵌 MTP 预测头和深度 2；普通 Q4_K_XL 方案继续关闭 MTP。
- Print the equivalent startup command after applying recipe defaults and user overrides.
  应用 recipe 默认值及用户覆盖参数后，打印等价的完整启动命令。
- Show GPU memory shortfalls in readable units with actionable startup diagnostics.
  使用易读单位显示 GPU 内存缺口，并提供可操作的启动诊断。
- Remove the SNOWLLM_HF_TOKEN override; use HF_TOKEN, HUGGING_FACE_HUB_TOKEN or the saved Hugging Face token.
  移除 SNOWLLM_HF_TOKEN 覆盖变量，改用 HF_TOKEN、HUGGING_FACE_HUB_TOKEN 或已保存的 Hugging Face token。

## 0.3.19.dev1 — 2026-10-28

Add MiniCPM mixed-Q3 DSpark, reduce memory use, improve Windows compatibility and simplify Pi setup.

- Add a MiniCPM-V 4.7 mixed-Q3 vision recipe with a Q8 DSpark drafter (intended for machines with 32GB of RAM).
  新增 MiniCPM-V 4.7 混合 Q3 视觉方案，搭配 Q8 DSpark 草稿模型（为 32GB 内存的机器准备）。
- Reduce memory use during quantized model loading and inference, including DFlash and DSpark decoding.
  降低量化模型加载与推理时的内存占用，包括 DFlash 和 DSpark 解码。
- Improve automatic weight placement to reduce unnecessary host offload.
  优化自动权重放置，减少不必要的主机卸载。
- Remove the implicit 90% host memory ceiling when no host budget is configured; automatic host weight offload remains disabled by default.
  未配置主机预算时不再施加隐含的 90% 主机内存上限，自动主机权重卸载仍默认关闭。
- Fix Windows compatibility for DeepSeek V4 Flash 0731 and GLM 5.3 Flash. DeepSeek V4.1 Flash 1017 also runs, but prefix caching still needs fixes.
  修复 DeepSeek V4 Flash 0731 和 GLM 5.3 Flash 的 Windows 兼容性。DeepSeek V4.1 Flash 1017 也可运行，但前缀缓存仍有待修复。
- Configure Pi with all named models and context limits from the recipe catalogue without requiring a running inference service.
  Pi 配置直接读取 recipe 目录中的全部具名模型及上下文上限，无需提前启动推理服务。
- Require SnowLLM-Kernels 0.3.11. Existing expert disk caches can no longer be reused.
  依赖升级至 SnowLLM-Kernels 0.3.11，旧专家磁盘缓存不再复用。

## 0.3.18 — 2026-10-28

- Fix Flash-Next DFlash2 startup failures.
  修复 Flash-Next DFlash2 启动失败的问题。
- Show a one-line summary in update notifications.
  更新提示改为显示一行摘要。

## 0.3.17 — 2026-10-27

- Fix V4.1 DSpark tap buffers for the full decoder replay window and reuse activation workspace after target sampling.
  修复 V4.1 DSpark 回放窗口的 tap 缓冲规划，并在主模型采样后复用激活工作区。
- Set both V4.1 recipes to 8192-token prefill chunks and require 0.3.17 for the DSpark recipe.
  V4.1 普通版和 DSpark 版均默认使用 8192-token 预填充分块，DSpark 方案要求 0.3.17。
- Tighten the V4.1 host memory ceiling to 75% so automatic placement can use smaller weight groups instead of excessive whole-layer offload.
  V4.1 主机内存上限收紧到 75%，让自动放置选择更小的权重组，避免整层卸载占用过多主机内存。

## 0.3.16 — 2026-10-27

- Restore a shared KV pool across concurrent requests instead of multiplying context capacity by the request count.
  恢复多个并发请求共享 KV 池的容量计算，不再按并发数成倍预留上下文容量。
- Restore the 8192-token default prefill chunk and set it explicitly in Flash-Next recipes, preserving the existing GPU memory utilization limits.
  恢复默认 8192-token 预填充分块，并在 Flash-Next 方案中显式指定，保持原有 GPU 显存使用比例。

## 0.3.15 — 2026-10-27

- Restore the original recipe catalogue for SnowLLM 0.3.13 and use a separate schema-2 catalogue by default in 0.3.15.
  恢复 SnowLLM 0.3.13 的原目录格式，0.3.15 默认使用独立的 schema 2 目录。
- Read legacy recipe memory settings, migrate saved default catalogue URLs, and report version requirements before validating future recipe options.
  兼容旧 recipe 显存参数，自动迁移已保存的默认目录地址，并在校验未来版本参数前提示版本要求。
- Keep compatibility for 0.3.13 temporarily; a future release will remove compatibility with 0.3.13 and earlier.
  暂时保留 0.3.13 兼容支持；后续版本将移除对 0.3.13 及更早版本的兼容支持。

## 0.3.14 — 2026-10-26

- Add DeepSeek V4.1 Flash text inference, including optional embedded DSpark decoding.
  新增 DeepSeek V4.1 Flash 文本推理，支持可选的内置 DSpark 解码。
- Improve prefill and decode efficiency, and fix output agreement between ordinary and speculative decoding at longer contexts.
  改进 Prefill 与 Decode 效率，修复长上下文下普通解码与推测解码的输出一致性。
- Add explicit GPU, host and disk memory limits, automatic weight placement and expert disk caching.
  新增 GPU、主机和磁盘用量上限、自动权重放置及专家磁盘缓存。
- Fix multipart GGUF reads, loading-time memory accounting, cache lifetimes and Windows memory diagnostics.
  修复分片 GGUF 读取、加载阶段内存计量、缓存生命周期和 Windows 内存诊断。
- Show actionable CLI capacity errors and prominent bilingual Web UI failure messages with settings and log shortcuts.
  CLI 容量报错提供可操作的参数建议，Web UI 新增醒目的双语错误提示及设置、日志入口。
- Show release notes in update notifications and require SnowLLM-Kernels 0.3.9.
  更新通知支持显示发布说明，依赖 SnowLLM-Kernels 0.3.9。
<!-- snowllm-changelog:end -->
