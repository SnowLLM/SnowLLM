# Harness

## 查询模型 ID {#find-the-model-id}

::: tip 从 WebUI 复制配置
加载模型后，打开 [WebUI](../webui) 的 **设置 → 客户端配置模板**，复制配置并粘贴到复制按钮旁标注的文件。模板会自动填入推理地址和模型 ID。
:::

如果想在终端查询模型 ID，等模型就绪后访问推理端口。

```sh
curl http://127.0.0.1:8000/v1/models
```

在返回的 `data` 数组中找到要用的模型，复制它的 `id`，保留大小写。例如，`qwen3.8-flash-next-q3-k-xl` 配方默认提供的模型 ID 是 `Qwen3.8-Flash-Next`。

启用推理认证时，请为客户端设置 `SNOWLLM_API_KEY`。WorkBuddy 在界面中填写它的值。

## OpenCode {#opencode}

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

## Pi (pi.dev) {#pi}

将下面的配置合并到 `~/.pi/agent/models.json`。

```json
{
  "providers": {
    "snowllm": {
      "baseUrl": "http://127.0.0.1:8000/v1",
      "api": "openai-responses",
      "apiKey": "snowllm",
      "models": [
        {
          "id": "Qwen3.8-Flash-Next",
          "contextWindow": 409600,
          "reasoning": true,
          "thinkingLevelMap": {
            "off": "none",
            "minimal": null,
            "low": "low",
            "medium": "medium",
            "high": null,
            "xhigh": "xhigh",
            "max": null
          },
          "compat": {"supportsDeveloperRole": false}
        }
      ]
    }
  }
}
```

将 `baseUrl` 改为实际推理地址，保留 `/v1`。用 `/v1/models` 返回的 `id` 和 `context_length` 分别填写 `id` 和 `contextWindow`。示例中的思考档位适用于 Qwen3.8 Flash Next，更换模型时可以直接从 WebUI 复制对应的 Pi 模板。在 Pi 中用 `/model` 选择 `snowllm` 提供的模型。

启用推理认证时，将 `"apiKey": "snowllm"` 改为 `"apiKey": "$SNOWLLM_API_KEY"`，并在同一层加上 `"authHeader": true`。[Pi 配置参考](https://docs.pi.dev/latest/models-configuration)

用 `snowllm pi --bundle` 生成配置时，对于上下文不超过 16,384 个 token 的模型，CLI 将 `maxTokens` 设为上下文的一半。上下文为 8,192 时，输出上限为 4,096 个 token。再次运行命令会保留各模型已有的输出上限。

## DeepSeek Harness {#deepseek-harness}

将 YAML 合并到 `$DSH_HOME/cordis.patch.yml`，默认目录为 `~/.dsh`。在 **设置 → 模型**中选择 **SnowLLM** 提供的模型。`dsh-tui` 共用这份 provider 配置。[模型提供商文档](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/guide/providers.md)

## Codewhale（原 DeepSeek TUI） {#codewhale}

将 TOML 合并到 `~/.codewhale/config.toml`。模板会选用 SnowLLM 当前的默认模型。[Codewhale 配置文档](https://github.com/codewhale-hq/Codewhale/blob/main/docs/CONFIGURATION.md)

## WorkBuddy {#workbuddy}

在 **设置 → 模型 → 自定义模型**中填入模板给出的接口地址和一个模型名称。使用多个模型时，逐个添加。推理服务启用认证时，在 API Key 一栏填入 SnowLLM 推理 Key 的值。[腾讯模型配置文档](https://cloud.tencent.cn/document/product/1831/134445)

## Qwen Code {#qwen-code}

将 JSON 合并到 `~/.qwen/settings.json`。把 SnowLLM 模型添加到已有的 `modelProviders.openai` 列表，再用 `/model` 选择模型。[模型提供商文档](https://qwenlm.github.io/qwen-code-docs/en/users/configuration/model-providers/)

## OpenClaw {#openclaw}

将 JSON 合并到 `~/.openclaw/openclaw.json`。模板会注册 `snowllm` provider，并将 SnowLLM 当前默认模型设为新对话使用的模型。[自定义提供商文档](https://docs.openclaw.ai/gateway/config-tools/custom-providers)
