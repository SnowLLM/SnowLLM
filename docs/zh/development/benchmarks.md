# 测试方法 {#benchmark-methodology}

性能测试页面按 GPU、模型和推理引擎分组。图表中的每个点对应一个实测输入长度（K = 1024）。原始 JSON 记录运行配置和样本。与结果文件同目录的同名 `.json.outdated` 标记会将该记录从图表和当前性能对比中移除。[性能图表](https://snowllm.dev/benchmark/) · [原始结果](https://github.com/SnowLLM/SnowLLM/tree/main/benchmarks/runs)

## 运行单项测试 {#running-a-benchmark}

在仓库根目录选择 recipe 和引擎（`snowllm` 或 `llama`）。使用 withgpu 调度的机器上，通过它的锁运行以下示例。

```sh
ISL=8192 "$HOME/withgpu/withgpu" benchmarks/run.sh snowllm qwen3.6-35b-a3b-q4-k-xl
```

`run.sh` 启动服务、运行 HTTP 测试并停止服务。recipe 后的参数传给服务端。用 `ISL` 设置输入长度、`OSL` 设置输出上限、`CONC` 设置并发数。[各 recipe 的测试命令](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/all_bench.sh)

## 工作负载 {#workload}

默认测试 1K、8K、32K、128K 和 220K 输入。每档长度逐个发送请求，丢弃一次预热并保留四次完整请求。PG-19 让模型以温度 0 总结一段文本，输出上限为 256 token。File-edit 要求在 `metrics.py` 中重命名局部变量，通常采用 1,024 token 的输出上限。输出上限为 256 token 的旧 file-edit 数据单独标注。输入长度包含聊天模板，且与输出上限之和必须在配置的上下文容量内。缺失的点表示该配置没有展示测量结果。

File-edit 会把测试时检出的仓库代码片段作为上下文。对比不同版本前，请核对记录中的语料和提示词哈希、实际输出长度及结束原因。

## 指标 {#metrics}

| 指标 | 标准单请求 HTTP 测量口径 |
| --- | --- |
| TTFT（秒） | 第一次保留请求从发起到收到首段流式正文或推理内容的时间。 |
| Prefill（tok/s） | 同一次请求的输入 token 数除以 TTFT。包含传输开销，并反映服务端的前缀缓存状态。 |
| Decode（tok/s） | 取保留请求的中位数。每次请求以 `(usage.completion_tokens - 1) / 从首段内容到流结束的秒数` 计算，包含推理 token。 |
| AL | 每个验证步平均输出的 token 数，包含纠正 token。 |
| 每步耗时（毫秒） | 每个验证步的耗时。记录缺少每步耗时时，图表按 `1000 × AL / Decode tok/s` 估算。 |

SnowLLM 并发测试在每次保留的重复测量前后读取引擎计数器，以 decode 累计耗时增量除以批次 decode 步数增量，再取有效样本的中位数。使用 `--stats-exact` 启动引擎时，计时包含 GPU 同步。结果在 `runtime_config.stats_exact` 中保存实际生效的同步设置。Web UI 会提示计时模式不同或未知的对比。并发记录缺少这些计数器时，步耗时留空。

llama.cpp 只报告接受比例时，图表用 `1 + 最大草稿宽度 × 接受比例` 估算 AL。草稿实际较短时，这个估计是上界。对照历史数据时，核对记录中的测量口径和引擎配置。早期 HTTP 测试可能按流式数据块计数，标为 **Engine** 的记录使用引擎侧墙钟时间。[HTTP 客户端](https://github.com/SnowLLM/SnowLLM/blob/main/snowllm/benchmark/context.py)

## Radeon 8060S 测试 {#radeon-8060s}

12 月的 MiniCPM-V 4.7 Q4_K_M 重测使用自适应 DSpark block 8、2,048 token 草稿窗口、BF16 KV 和 8,192 token 的 prefill chunk。服务配置四个槽，客户端逐个发请求。两种负载均覆盖五档输入，PG-19 和 file-edit 的输出上限分别为 256 和 1,024 token。[PG-19 样本](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/minicpm_v4_7_q4_k_m_dspark_adaptive_pg19_gfx1151_20261205.json) · [File-edit 样本](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/minicpm_v4_7_q4_k_m_dspark_adaptive_file_edit_gfx1151_20261205.json)

Qwen4-35B-A3B UD-Q4_K_M 的自适应 DFlash2（最大 block 8）在两种负载均覆盖五档输入。File-edit 的 1K 来自首次启动，其余长度使用相同服务配置重启后测得。客户端在分词跳过目标长度时，会尝试调整上下文片段的起点，以保持输入长度精确。[PG-19 样本](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/qwen4_35b_a3b_ud_q4_k_m_dflash2_radixark_pg19_gfx1151_20261205.json) · [File-edit 样本](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/qwen4_35b_a3b_ud_q4_k_m_dflash2_radixark_file_edit_gfx1151_20261205.json)

Gemma 4 26B-A4B IT Q4_K_M 测了无投机和自适应 MTP（最多 15 个草稿 token）两组，均使用 226,304 token 上下文、BF16 KV、8,192 token 的 prefill chunk 和单槽。220K 输入时，PG-19 的生成速度从 26.35 提升到 33.35 tok/s，file-edit 从 26.33 提升到 108.03 tok/s。在这个长度，两组保留的 file-edit 请求都实际生成了 326 token。[MTP PG-19 样本](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/gemma4_26b_a4b_it_q4_k_m_mtp_adaptive_pg19_gfx1151_20261205.json) · [MTP file-edit 样本](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/gemma4_26b_a4b_it_q4_k_m_mtp_adaptive_file_edit_gfx1151_20261205.json)

## Radeon 780M 测试 {#radeon-780m}

### MiniCPM-V 4.7 35B-A3B

12 月在 32 GiB 的 Ryzen 9 7940HS 上重测了混合 Q3 版，两种负载均覆盖 1K、8K、32K 和 128K。测试使用自适应 DSpark block 8、2,048 token 草稿窗口、BF16 KV 和 GPU 优先的权重放置，主机权重预算为 5.25 GiB。128K 的 PG-19 prefill 和生成速度分别为 470.7 和 18.54 tok/s，file-edit 则分别为 470.9 和 49.71 tok/s。客户端通过 SSH 隧道连接，TTFT 包含传输时间。[PG-19 样本](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/minicpm_v4_7_mix_q3gud_im_dspark_adaptive_pg19_gfx1103_20261205.json) · [File-edit 样本](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/minicpm_v4_7_mix_q3gud_im_dspark_adaptive_file_edit_gfx1103_20261205.json)

11 月 21 日两块 GPU 的结果已撤下，因为 BF16 验证路径使用了过时的注意力执行计划。11 月 24 日修正 BF16 问题后的对照组单独标注，其中 file-edit 测试使用 256 token 的输出上限和固定的主机权重卸载量。

11 月 18 日在 32 GiB 内存的 Ryzen 9 7940HS 上重测了 `mix_q3gud_im`，使用 SnowLLM 0.3.21 和 kernels 0.3.13。两组都使用 DSpark block 8、BF16 KV、135,168 token 上下文、4,096 token 的 prefill chunk，并关闭前缀缓存。1K 和 8K 输入的生成速度在图模式下分别为 28.08 和 21.63 tok/s，在 eager 模式下分别为 27.50 和 21.18 tok/s。[图模式样本](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/minicpm_v4_7_35b_a3b_mix_q3gud_im_dspark8_graph_gfx1103_20261118_snowllm.json) · [Eager 样本](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/minicpm_v4_7_35b_a3b_mix_q3gud_im_dspark8_eager_gfx1103_20261118_snowllm.json)

10 月 29 日的 SnowLLM eager 和 llama.cpp 结果各自成组，覆盖 1K、8K、32K 和 120K 输入，采用早期的 HTTP 计时口径。图表中 llama.cpp 的 AL 取自保留请求的服务端日志，每步耗时由 AL 和生成速度估算。

### Inkling 2 Mini

11 月 25 日，32 GiB 的 780M 使用 UD-Q4_K_M、自适应 DSpark block 8、prompt lookup 和 BF16 KV，上下文配置为 33,792 token，两种负载均覆盖 1K、8K 和 32K。该配置在 128K 时的权重、KV 和运行时分配超过了 Windows 可用的显存和主机映射预算，因此没有该点。8060S 上的 UD-Q8_K_XL 是另一组测试，覆盖五档输入。

### LFM2.5-8B-A1B {#lfm25-780m}

Q4_K_M 测试使用 Q8_0 DSpark 草稿（block 9）和 BF16 KV，并开启思考模式。四档输入共用 128,000 token 上下文。最长输入为 127,744 token（124.75K），为输出留出 256 token。[运行配置和样本](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/lfm2_5_8b_a1b_q4_k_m_dspark9_gfx1103_snowllm_128k_20261117.json)
