# OpenCode

## Find the model ID

Load a model in SnowLLM. Once it is ready, query the inference port:

```sh
curl http://127.0.0.1:8000/v1/models
```

In the response’s `data` array, copy the `id` of the model you want, including its capitalization. For example, the `qwen3.8-flash-next-q3-k-xl` recipe serves `Qwen3.8-Flash-Next` by default.

## Configure OpenCode

Add the configuration for your OpenCode version to `opencode.json` in your project root. If the ID you copied differs from the example, replace `Qwen3.8-Flash-Next` in both the `models` key and the top-level `model` value. Keep the `snowllm/` prefix in the top-level value.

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

Start OpenCode in the project directory. It will use `snowllm/Qwen3.8-Flash-Next` by default. To select it manually, open `/models` and choose **Qwen3.8 Flash Next** under **SnowLLM**.

If SnowLLM requires an inference key, set `SNOWLLM_API_KEY` in your shell, add `-H "Authorization: Bearer $SNOWLLM_API_KEY"` to the curl command, and add `"apiKey": "{env:SNOWLLM_API_KEY}"` alongside `baseURL` in the OpenCode configuration.
