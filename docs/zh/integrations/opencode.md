# OpenCode

## 查询模型 ID {#find-the-model-id}

在 SnowLLM 中加载模型。等模型就绪后，查询推理端口：

```sh
curl http://127.0.0.1:8000/v1/models
```

在返回的 `data` 数组中找到要用的模型，复制它的 `id`，保留大小写。例如，`qwen3.8-flash-next-q3-k-xl` 配方默认提供的模型 ID 是 `Qwen3.8-Flash-Next`。

## 配置 OpenCode {#configure-opencode}

按 OpenCode 版本选择下方配置，写入项目根目录的 `opencode.json`。如果查到的 ID 与示例不同，请替换两处 `Qwen3.8-Flash-Next`：一处是 `models` 下的键，另一处是顶层 `model` 的值。顶层的值保留 `snowllm/` 前缀。

::: code-group

```json [OpenCode v2]
{
  "$schema": "https://opencode.ai/config.json",
  "model": "snowllm/Qwen3.8-Flash-Next",
  "providers": {
    "snowllm": {
      "name": "SnowLLM",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://127.0.0.1:8000/v1"
      },
      "models": {
        "Qwen3.8-Flash-Next": {
          "name": "Qwen3.8 Flash Next"
        }
      }
    }
  }
}
```

```json [OpenCode v1]
{
  "$schema": "https://opencode.ai/config.json",
  "model": "snowllm/Qwen3.8-Flash-Next",
  "provider": {
    "snowllm": {
      "name": "SnowLLM",
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "http://127.0.0.1:8000/v1"
      },
      "models": {
        "Qwen3.8-Flash-Next": {
          "name": "Qwen3.8 Flash Next"
        }
      }
    }
  }
}
```

:::

在项目目录启动 OpenCode，默认就会使用 `snowllm/Qwen3.8-Flash-Next`。也可以输入 `/models`，在 **SnowLLM** 下手动选择 **Qwen3.8 Flash Next**。

如果 SnowLLM 已启用推理认证，请在终端设置环境变量 `SNOWLLM_API_KEY`。查询模型时，在 curl 命令中加上 `-H "Authorization: Bearer $SNOWLLM_API_KEY"`；配置 OpenCode 时，在 `baseURL` 同一层加上 `"apiKey": "{env:SNOWLLM_API_KEY}"`。
