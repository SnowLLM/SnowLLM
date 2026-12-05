# Benchmark methodology

The benchmark page groups measurements by GPU, model and engine. Each chart point represents a measured input length (`K = 1024`). The raw JSON files record the run configuration and samples. A sibling `.json.outdated` marker retires a run from the charts and from current performance comparisons. [Benchmark charts](https://snowllm.dev/benchmark/) · [Raw results](https://github.com/SnowLLM/SnowLLM/tree/main/benchmarks/runs)

## Running a benchmark

From the repository root, select a recipe and engine (`snowllm` or `llama`). On a machine using the shared withgpu scheduler, run the example under its lock.

```sh
ISL=8192 "$HOME/withgpu/withgpu" benchmarks/run.sh snowllm qwen3.6-35b-a3b-q4-k-xl
```

`run.sh` starts the server, runs the HTTP sweep and stops the server. Arguments after the recipe go to the server. Set `ISL` for input lengths, `OSL` for the output cap and `CONC` for concurrency. [Recipe commands](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/all_bench.sh)

## Workload

The default sweep uses 1K, 8K, 32K, 128K and 220K inputs. At each length, the client sends one request at a time, discards one warm-up and keeps four completed requests. PG-19 asks the model to summarize a passage at temperature zero with a 256-token output cap. File-edit asks for a local rename in `metrics.py` and normally uses a 1,024-token cap. Older file-edit comparisons with a 256-token cap are labeled separately. Input length includes the chat template. The input and output cap must fit the configured context. A missing point means no measurement is shown for that configuration.

File-edit includes excerpts of the benchmark checkout as context. Check the recorded corpus and prompt hashes, actual output lengths and finish reasons before comparing runs across revisions.

## Metrics

| Metric | Standard single-request HTTP measurement |
| --- | --- |
| TTFT (s) | Time from request start to the first streamed text or reasoning content, for the first retained request. |
| Prefill (tok/s) | Prompt tokens divided by TTFT for that same request. Includes transport overhead and reflects the server’s prefix cache state. |
| Decode (tok/s) | Median across retained requests. Each rate is `(usage.completion_tokens - 1) / seconds from first content to stream end`, including reasoning tokens. |
| AL | Mean tokens emitted per verification step, including the correction token. |
| Step time (ms) | Milliseconds per verification step. If the run omits step timing, the chart estimates it as `1000 × AL / decode tok/s`. |

For concurrent SnowLLM runs, step time uses the increase in engine decode seconds divided by the increase in batch decode steps over each retained repetition. The result is the median of the available repetitions. The engine timer includes GPU synchronization when launched with `--stats-exact`. Results record this setting in `runtime_config.stats_exact`. The Web UI flags comparisons with different or unknown timing modes. Concurrent runs without these counters have no step-time estimate.

When llama.cpp reports only an acceptance fraction, the chart estimates AL as `1 + maximum draft width × acceptance fraction`. Shorter proposals make this an upper bound. For historical comparisons, check the measurement field and engine settings. Older HTTP runs may count stream chunks, and runs labeled **Engine** use engine wall time. [HTTP client](https://github.com/SnowLLM/SnowLLM/blob/main/snowllm/benchmark/context.py)

## Radeon 8060S runs {#radeon-8060s}

The December MiniCPM-V 4.7 Q4_K_M retest uses adaptive DSpark block 8 with a 2,048-token draft window, BF16 KV, 8,192-token prefill chunks and four configured slots at single-request concurrency. It covers all five input lengths, with the standard 256-token PG-19 and 1,024-token file-edit output caps. [PG-19 samples](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/minicpm_v4_7_q4_k_m_dspark_adaptive_pg19_gfx1151_20261205.json) · [File-edit samples](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/minicpm_v4_7_q4_k_m_dspark_adaptive_file_edit_gfx1151_20261205.json)

Qwen4-35B-A3B UD-Q4_K_M with adaptive DFlash2 (maximum block 8) now has all five lengths for both workloads. The file-edit 1K result came from the first server process. The remaining lengths were run after restarting with the same settings and a client fix that retries the excerpt boundary when its tokenizer skips an exact length. [PG-19 samples](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/qwen4_35b_a3b_ud_q4_k_m_dflash2_radixark_pg19_gfx1151_20261205.json) · [File-edit samples](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/qwen4_35b_a3b_ud_q4_k_m_dflash2_radixark_file_edit_gfx1151_20261205.json)

Gemma 4 26B-A4B IT Q4_K_M was measured with no speculation and with adaptive MTP (up to 15), both with 226,304 tokens of context, BF16 KV, an 8,192-token prefill chunk and one slot. At 220K input, decode rose from 26.35 to 33.35 tok/s on PG-19 and from 26.33 to 108.03 tok/s on file-edit. All retained file-edit responses at that length produced 326 tokens in both runs. [MTP PG-19 samples](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/gemma4_26b_a4b_it_q4_k_m_mtp_adaptive_pg19_gfx1151_20261205.json) · [MTP file-edit samples](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/gemma4_26b_a4b_it_q4_k_m_mtp_adaptive_file_edit_gfx1151_20261205.json)

## Radeon 780M runs {#radeon-780m}

### MiniCPM-V 4.7 35B-A3B

The December mixed Q3 retest on the 32 GiB Ryzen 9 7940HS covers 1K, 8K, 32K and 128K in both workloads. It uses adaptive DSpark block 8, a 2,048-token draft window, BF16 KV and GPU-first placement with a 5.25 GiB host budget. At 128K, PG-19 measured 470.7 tok/s prefill and 18.54 tok/s decode. File-edit measured 470.9 tok/s prefill and 49.71 tok/s decode. The client connected over a local SSH tunnel, so TTFT includes transport. [PG-19 samples](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/minicpm_v4_7_mix_q3gud_im_dspark_adaptive_pg19_gfx1103_20261205.json) · [File-edit samples](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/minicpm_v4_7_mix_q3gud_im_dspark_adaptive_file_edit_gfx1103_20261205.json)

The November 21 runs on both GPUs were retired because BF16 verification used a stale attention plan. The November 24 BF16-fixed control remains labeled separately. Its file-edit run used a 256-token output cap and fixed host offload.

The November 18 retest on the 32 GiB Ryzen 9 7940HS system uses `mix_q3gud_im`, SnowLLM 0.3.21 and kernels 0.3.13. Both runs use DSpark block 8, BF16 KV, a 135,168-token context, 4,096-token prefill chunks and disabled prefix caching. At 1K and 8K, decode reaches 28.08 and 21.63 tok/s with graphs and 27.50 and 21.18 tok/s in eager mode. [Graph samples](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/minicpm_v4_7_35b_a3b_mix_q3gud_im_dspark8_graph_gfx1103_20261118_snowllm.json) · [Eager samples](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/minicpm_v4_7_35b_a3b_mix_q3gud_im_dspark8_eager_gfx1103_20261118_snowllm.json)

The October 29 SnowLLM eager and llama.cpp runs are shown as separate series, with inputs at 1K, 8K, 32K and 120K. They use the older HTTP timing method. The chart takes llama.cpp AL from the retained requests’ server logs and estimates step time from AL and decode rate.

### Inkling 2 Mini

The November 25 UD-Q4_K_M run on the 32 GiB 780M used adaptive DSpark block 8 with prompt lookup, BF16 KV and 33,792 tokens of configured context. It covers 1K, 8K and 32K in both workloads. The 128K point is absent because the weight, KV and runtime allocations exceeded the available Windows GPU and host-mapping budget for that configuration. UD-Q8_K_XL on the 8060S is a separate run and covers all five input points.

### LFM2.5-8B-A1B {#lfm25-780m}

The Q4_K_M run uses a Q8_0 DSpark draft (block 9), BF16 KV and thinking enabled. All four lengths use the same 128,000-token context. The longest input is 127,744 tokens (124.75K), leaving 256 for output. [Run configuration and samples](https://github.com/SnowLLM/SnowLLM/blob/main/benchmarks/runs/lfm2_5_8b_a1b_q4_k_m_dspark9_gfx1103_snowllm_128k_20261117.json)
