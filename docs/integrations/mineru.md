# MinerU

MinerU can use SnowLLM for VLM inference alone, or use `snowllm-mineru` for the full VLM, layout, OCR, table and formula model bundle. Document parsing and interfaces use native MinerU implementations.

## VLM only

Download and start the VLM:

```sh
snowllm pull b/mineru-vlm
snowllm b/mineru-vlm
```

Set MinerU's VLM API address to `http://127.0.0.1:8000` and model name to `MinerU-VLM`. No adapter launcher is required. For an OpenAI client, use `http://127.0.0.1:8000/v1` as the base URL.

## Full model bundle

The full bundle includes the VLM and eight ONNX models for layout, formulas, OCR, seals and tables. The server runs them on Snow Tensor and HIP without PyTorch or Triton.

Install the same version with the MinerU extra on both the inference server and the parser host (Python 3.11–3.14).

```sh
python -m pip install --upgrade --pre 'snowllm[mineru]'
```

Start the full model service. For an existing server, load `b/mineru` through the [Web UI](../webui):

```sh
snowllm b/mineru --max-gpu-mem 12GiB
```

The first start downloads the ONNX bundle to `MinerU-4.1-ONNX` and leaves the previous `MinerU-4.1` directory intact. The adapter handles NumPy arrays on the CPU and delegates every model call to the server. The server reads the bundled models with `onnx`. The CPU handles shape and index metadata and loop control. Convolutions, matrix products, sampling and other tensor operations run on the current SnowLLM HIP stream. Weights and shape-planned Arena workspaces use the SnowLLM allocator and share its GPU memory budget.

The executor targets the operator combinations used by these eight models. The upstream MinerU parser pulls in ONNX Runtime and platform dependencies during installation. The server creates no ONNX Runtime sessions and raises an error on unsupported operators.

Check that `GET /v1/inference?model=MinerU` reports `SnowLLMHIP` in each component’s `provider` field. Launch the adapter in a second terminal.

```sh
snowllm-mineru webui
```

The default server address is `http://127.0.0.1:8000`. To select a server and model ID:

```sh
snowllm-mineru --snowllm-url http://server:8000 --snowllm-model MinerU webui
```

You can also set `SNOWLLM_MINERU_URL` and `SNOWLLM_MINERU_MODEL`. An existing server must have the full bundle loaded first.

## CLI and parsing API

The adapter launcher also supports MinerU's parsing commands and API service:

```sh
snowllm-mineru parse report.pdf -o report.md --tier standard
snowllm-mineru api-server --host 127.0.0.1 --port 8002 --tier advanced
```

Send PDFs to the MinerU parsing API (`8002` in this example). The adapter launcher forwards model calls to SnowLLM (port `8000` by default). See each command's `--help` for options and [HTTP API](./http-api#snowllm-extensions) for model endpoints.
