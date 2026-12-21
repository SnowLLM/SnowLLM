# 常见问题 {#faq}

## 1. 如何运行自定义微调模型？ {#_1-how-do-i-run-a-custom-fine-tuned-model}

先确认 SnowLLM 支持微调所用的原模型和所选权重格式。可在 [Web UI 中创建自定义模型配方](./guides/custom-models)，也可直接用命令行启动。

以基于 Qwen3.6-35B-A3B 的 [Occamy-1.0](https://huggingface.co/Accio-Lab/occamy-1.0) 为例，Q4_K_M GGUF 已验证可以生成文本：

```sh
hf download Accio-Lab/occamy-1.0-GGUF occamy-1.0-Q4_K_M.gguf --local-dir ~/models/Occamy-1.0-Q4_K_M
snowllm ~/models/Occamy-1.0-Q4_K_M --num-spec 0
```

Occamy 的 FP8 版本使用 FP32 缩放张量。SnowLLM 的 FP8 加载器目前要求 BF16 缩放张量，因此无法直接加载该版本。

## 2. 我的机器能运行多大模型？如何分配 GPU 内存？ {#_2-how-large-a-model-can-my-machine-run-how-should-i-allocate-gpu-memory}

先根据[模型和量化格式](./reference/models)估算权重占用，再为工作区和缓存留出空间。上下文、并发和显存上限的设置见[内存管理](./guides/memory-management)。

## 3. 如何选择量化精度？比特越低一定越快吗？ {#_3-how-do-i-choose-a-quantization-precision-is-lower-bit-quantization-always-faster}

不一定。低比特权重读取量更小，生成可能更快，但反量化可能拖慢 Prefill。用自己的负载比较速度和输出质量。

## 4. 如何调优推测解码？ {#_4-how-do-i-tune-speculative-decoding}

MTP 调 `--num-spec`，DFlash 和 DSpark 调 `--dflash-block`。示例和限制见[推测解码调优](./guides/performance#speculative-decoding)。

## 5. 为什么实测速度与公开测试不同？ {#_5-why-does-my-measured-speed-differ-from-the-published-benchmarks}

功耗限制、散热、上下文长度和草稿配置都会影响吞吐。请在相同条件下比较，见[性能调优](./guides/performance#power-limits)。

## 6. 为什么上下文变长后推理变慢？如何改善？ {#_6-why-does-inference-slow-down-with-longer-contexts-how-can-i-improve-it}

稠密注意力在生成时要读取历史 KV。先缩短不必要的历史消息，再按模型尝试[前缀缓存或 INT8 KV](./guides/performance#long-contexts)。

## 7. 支持哪些 API？能发送图片吗？ {#_7-which-apis-are-supported-can-i-send-images}

支持 OpenAI Chat Completions、Responses 和 Anthropic Messages。流式输出和工具调用均可用，图片输入依模型而定。默认地址和请求示例见 [HTTP API](./integrations/http-api)。

## 8. 如何指定模型文件存放位置？ {#_8-how-do-i-choose-where-model-files-are-stored}

默认是 `~/models`。可在 Web UI 设置中修改，或用 `SNOWLLM_MODELS` 覆盖。改路径不会移动已下载的文件。其他方法见[配置](./reference/configuration)。

## 9. Windows 出现 malloc 或 GPU 内存分配失败怎么办？ {#_9-why-does-windows-report-malloc-or-gpu-allocation-failures}

先检查 BIOS UMA 划分、系统提交内存和分页文件容量，设置步骤见 [Windows 额外设置](./guides/windows-pagefile)。
