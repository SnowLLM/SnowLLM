# MinerU {#mineru}

MinerU 可以仅调用 SnowLLM 的 VLM，也可以通过 `snowllm-mineru` 使用 VLM、版面、OCR、表格和公式整套模型。文档解析流程和界面均使用 MinerU 原生实现。

## 仅使用 VLM {#vlm-only}

下载并启动 VLM：

```sh
snowllm pull b/mineru-vlm
snowllm b/mineru-vlm
```

在 MinerU 中将 VLM API 地址改为 `http://127.0.0.1:8000`，模型名设为 `MinerU-VLM` 即可，无需 适配启动器。使用 OpenAI 客户端时，基础地址为 `http://127.0.0.1:8000/v1`。

## 使用整套模型 {#full-models}

完整配方包含 VLM 和 8 个 ONNX 辅助模型，覆盖版面、公式、OCR、印章和表格。服务端使用 Snow Tensor 和 HIP 执行推理，无需 PyTorch 或 Triton。

推理服务端和解析端都要安装相同版本的 SnowLLM 及 MinerU 扩展，使用 Python 3.11 至 3.14。

```sh
python -m pip install --upgrade --pre 'snowllm[mineru]'
```

启动整套模型服务；如果 server 已启动，也可通过 [Web UI](../webui) 加载 `b/mineru`：

```sh
snowllm b/mineru --max-gpu-mem 12GiB
```

首次启动会把 ONNX 配方下载到 `MinerU-4.1-ONNX`，保留原来的 `MinerU-4.1` 目录。解析端使用 CPU 处理 NumPy 数组，模型调用全部转发给服务端。服务端用 `onnx` 读取配方指定的模型。CPU 处理形状、索引元数据和循环控制，卷积、矩阵乘法、采样等张量计算使用 SnowLLM 当前的 HIP stream。权重和按形状规划的 Arena 工作区使用 SnowLLM 分配器，计入同一显存预算。

执行器只支持这 8 个模型用到的算子组合。上游 MinerU 解析包会间接安装 ONNX Runtime 和平台相关依赖，服务端不创建 ONNX Runtime 会话，遇到不支持的算子会报错。

可通过 `GET /v1/inference?model=MinerU` 查看各模型的 `provider` 字段，应为 `SnowLLMHIP`。在另一个终端启动适配器。

```sh
snowllm-mineru webui
```

默认连接 `http://127.0.0.1:8000`。指定服务地址和模型 ID：

```sh
snowllm-mineru --snowllm-url http://server:8000 --snowllm-model MinerU webui
```

也可用 `SNOWLLM_MINERU_URL` 和 `SNOWLLM_MINERU_MODEL` 设置。已有 server 需先加载整套模型。

## CLI 与解析 API {#api}

适配启动器 同样支持 MinerU 的解析命令和 API 服务：

```sh
snowllm-mineru parse report.pdf -o report.md --tier standard
snowllm-mineru api-server --host 127.0.0.1 --port 8002 --tier advanced
```

业务应用将 PDF 发到 MinerU 解析 API（此例为 `8002`），模型调用由 适配启动器 转发给 SnowLLM（默认 `8000`）。各命令参数见 `--help`，模型接口见 [HTTP API](./http-api#extensions)。
