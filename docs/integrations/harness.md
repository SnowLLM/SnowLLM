# Harness

## Find the model ID

::: tip Copy the configuration from the Web UI
After loading a model, open **Settings → Client configuration templates** in the [Web UI](../webui). Copy the generated configuration and paste it into the file shown next to the copy button. The template already includes the inference address and model IDs.
:::

To look up the model ID from a terminal, query the inference port once the model is ready.

```sh
curl http://127.0.0.1:8000/v1/models
```

In the response’s `data` array, copy the `id` of the model you want, including its capitalization. For example, the `qwen3.8-flash-next-q3-k-xl` recipe serves `Qwen3.8-Flash-Next` by default.

With inference authentication enabled, set `SNOWLLM_API_KEY` for the client or enter its value in WorkBuddy.

The DeepSeek Harness, Codewhale, Qwen Code and OpenClaw examples use `Qwen3.8-Flash-Next` with a 32K context on the same machine as the client. Use the `id` and `context_length` reported by your server. If the client runs on another machine, replace `127.0.0.1` with the inference server’s address.

## OpenCode {#opencode}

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

## Pi (pi.dev) {#pi}

Merge this configuration into `~/.pi/agent/models.json`.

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

Set `baseUrl` to your inference address, including `/v1`. Set `id` and `contextWindow` to the model's `id` and `context_length` from `/v1/models`. The example includes the thinking levels for Qwen3.8 Flash Next. For another model, copy its Pi template from the Web UI. In Pi, use `/model` to select the model from the `snowllm` provider.

If inference authentication is enabled, replace `"apiKey": "snowllm"` with `"apiKey": "$SNOWLLM_API_KEY"` and add `"authHeader": true` to the provider. [Pi configuration reference](https://docs.pi.dev/latest/models-configuration)

When you generate this configuration with `snowllm pi --bundle`, the CLI sets `maxTokens` to half the context for models with a context of 16,384 tokens or fewer. An 8,192-token context gets a 4,096-token output cap. Running the command again preserves existing per-model caps.

## DeepSeek Harness {#deepseek-harness}

Merge the YAML snippet into `$DSH_HOME/cordis.patch.yml`. The default home is `~/.dsh`. In **Settings → Models**, select a model from the **SnowLLM** provider. The `dsh-tui` frontend uses that same provider configuration.

```yaml
- insert:
    - id: llm-pi-ai-snowllm
      name: "@deepseek-ai/dsh-llm-pi-ai/provider"
      config:
        provider: snowllm
        displayName: SnowLLM
        api: openai-completions
        baseURL: "http://127.0.0.1:8000/v1"
        headers: {Authorization: "Bearer snowllm"}
        compat: {supportsDeveloperRole: false, maxTokensField: max_tokens}
        models:
          - id: "Qwen3.8-Flash-Next"
            contextWindow: 32768
            reasoningEfforts: {"off":"none","low":"low","medium":"medium","xhigh":"xhigh"}
```

If inference authentication is enabled, replace the `headers` line with `apiKeyEnv: SNOWLLM_API_KEY`. [Provider guide](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/guide/providers.md)

## Codewhale (formerly DeepSeek TUI) {#codewhale}

Merge the TOML snippet into `~/.codewhale/config.toml`. Codewhale opens new sessions with the model named in `default_text_model`.

```toml
provider = "snowllm"
default_text_model = "Qwen3.8-Flash-Next"

[providers.snowllm]
base_url = "http://127.0.0.1:8000/v1"
auth_mode = "none"
context_window = 32768
```

If inference authentication is enabled, replace `auth_mode = "none"` with `api_key_env = "SNOWLLM_API_KEY"`. [Codewhale configuration](https://github.com/codewhale-hq/Codewhale/blob/main/docs/CONFIGURATION.md)

## WorkBuddy {#workbuddy}

In **Settings → Models → Custom model**, choose **Custom** and add one entry per model.

| Field | Example value |
| --- | --- |
| API URL | `http://127.0.0.1:8000/v1` |
| Model name | `Qwen3.8-Flash-Next` |
| API Key | Use the SnowLLM inference key when authentication is enabled. For a local server without authentication, use `snowllm` if the field is required. |
| Custom protocol | Off (default). WorkBuddy appends `/chat/completions`. |

[Tencent's model configuration guide](https://cloud.tencent.cn/document/product/1831/134445)

## Qwen Code {#qwen-code}

Merge the JSON snippet into `~/.qwen/settings.json`. Add the SnowLLM entries to the existing `modelProviders.openai` list, then use `/model` to select one.

```json
{
  "env": {
    "SNOWLLM_LOCAL_KEY": "snowllm"
  },
  "security": {
    "auth": {"selectedType": "openai"}
  },
  "model": {
    "name": "Qwen3.8-Flash-Next"
  },
  "modelProviders": {
    "openai": [
      {
        "id": "Qwen3.8-Flash-Next",
        "name": "Qwen3.8-Flash-Next",
        "baseUrl": "http://127.0.0.1:8000/v1",
        "envKey": "SNOWLLM_LOCAL_KEY",
        "generationConfig": {"contextWindowSize": 32768},
        "capabilities": {
          "reasoning": {
            "profile": "openai-effort",
            "efforts": ["low", "medium", "xhigh"],
            "defaultEffort": "medium"
          }
        }
      }
    ]
  }
}
```

If inference authentication is enabled, remove the example’s top-level `env` entry and set `envKey` to `SNOWLLM_API_KEY`. [Model provider guide](https://qwenlm.github.io/qwen-code-docs/en/users/configuration/model-providers/)

## OpenClaw {#openclaw}

Merge the JSON snippet into `~/.openclaw/openclaw.json`. It registers a `snowllm` provider and selects `snowllm/Qwen3.8-Flash-Next` for new chats.

```json
{
  "agents": {
    "defaults": {"model": {"primary": "snowllm/Qwen3.8-Flash-Next"}}
  },
  "models": {
    "providers": {
      "snowllm": {
        "baseUrl": "http://127.0.0.1:8000/v1",
        "api": "openai-completions",
        "auth": "none",
        "models": [
          {
            "id": "Qwen3.8-Flash-Next",
            "name": "Qwen3.8-Flash-Next",
            "contextWindow": 32768,
            "reasoning": true,
            "compat": {
              "supportsDeveloperRole": false,
              "supportedReasoningEfforts": ["none", "low", "medium", "xhigh"],
              "reasoningEffortMap": {"off": "none"}
            }
          }
        ]
      }
    }
  }
}
```

If inference authentication is enabled, replace `"auth": "none"` with `"apiKey": "${SNOWLLM_API_KEY}"`. [Custom provider guide](https://docs.openclaw.ai/gateway/config-tools/custom-providers)
