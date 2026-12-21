# 下载模型 {#model-downloads}

## 选择模型 {#choosing-a-model}

在[官网模型目录](https://snowllm.dev/recipe/)挑选配方并复制下载命令。先确认[支持的模型、量化和输入格式](../reference/models)，再给权重、工作区和缓存留出内存。

## 下载配方 {#download-a-recipe}

```sh
snowllm recipes
snowllm pull b/qwen4-35b-a3b
```

默认使用在线目录。命令里的 `b/` 表示使用当前安装包内置的配方，但模型文件仍需下载。用 `snowllm recipes --bundle` 查看内置配方，或在 Web UI 中将「配方来源」切换为「内置」。

- 模型默认存放在 `~/models`。长期更改位置用 Web UI 设置、`models_dir` 或 `SNOWLLM_MODELS`，见[配置参考](../reference/configuration#environment-variables)。
- 单次下载可用 `snowllm pull RECIPE --dir PATH` 指定目录，再用 `snowllm RECIPE --dir PATH` 启动。
- 服务器不支持断点分块时可用 `--jobs 1` 顺序下载。使用 `--force` 重下时，磁盘要同时容纳新旧文件。

已有兼容权重时，可用 `snowllm /path/to/model` 启动本地模型。要在 Web UI 中为本地或 Hugging Face 上的微调权重创建配方，见[自定义模型](./custom-models)。

## MinerU

`b/mineru-vlm` 只提供 VLM API。`b/mineru` 包含版面、OCR、表格和公式等辅助模型，需安装 `snowllm[mineru]`。见 [MinerU 接入指南](../integrations/mineru)。
