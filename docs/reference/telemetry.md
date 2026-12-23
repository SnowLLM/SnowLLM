---
title: Usage statistics
description: Usage telemetry, reporting, and opt-out.
---

# Usage statistics

SnowLLM reports usage statistics by default. Reports only include a one-time session ID, software version, OS, GPU architectures, model class, and usage counters; they **exclude** model IDs, Recipe IDs, and conversation content.

<a href="/status/" target="_self">View usage statistics →</a>

## Collected fields {#payload}

| Field | Meaning |
| --- | --- |
| `session_uuid` | In-memory UUIDv4; regenerated on restart. |
| `snowllm_version` | SnowLLM Runtime version. |
| `sandbox_version` | Launcher version, sent only by `snowllm-sandbox`. Older launchers omit this field. |
| `os` | `linux`, `wsl`, `windows`, or `macos`. |
| `gpu_arch` | AMD GPU architectures separated by `;`, preserving duplicates; `null` if unrecognized. |
| `uptime_s` | Seconds since service startup. |
| `load_count` | Load sequence number for this model instance. When idle, the total number of successful loads this session. |
| `model_class` | Current model architecture class, or `null` if unloaded. Qwen4-35B-A3B reports `Qwen4MoeForConditionalGeneration`. Qwen3.8-Flash-Next reports `Qwen4ExpForConditionalGeneration`. |
| `prefill_tokens` | Cumulative prefill tokens since loading, excluding prefix-cache hits. |
| `decode_tokens` | Cumulative accepted decode tokens since loading, excluding discarded speculative tokens. |

## Reporting {#sessions-and-reporting}

Reports are sent via HTTPS JSON POST to `https://status.snowllm.dev/` at startup, every 10 minutes, after each successful model load, and before unloading.

The Web UI and `snowllm load` report each model instance separately. Changing the default model preserves the load number and counters of each instance. Reloading a model assigns a new number.

In Sandbox, the host launcher sends reports. The Web UI Runtime keeps recent load and unload events in memory. The launcher reads new events through the local pipe every five seconds. Periodic reports still go out every ten minutes. The launcher attempts a final sample on graceful shutdown. Forced termination, network outages and bursts of events can cause missing reports.

[Telemetry source code](https://github.com/SnowLLM/SnowLLM/blob/main/src/snowllm/telemetry.py)

## Disable telemetry {#enablement-and-opt-out}

### Environment variable {#environment-variable}

Set before starting the service:

::: code-group

```sh [Linux / WSL / macOS]
export SNOWLLM_NO_USAGE_STATS=1
```

```powershell [Windows]
$env:SNOWLLM_NO_USAGE_STATS = "1"
```

:::

`DO_NOT_TRACK=1` also works.

### Marker file {#marker-file}

Alternatively, create an empty `do_not_track` file before starting the service:

| Configuration | File location |
| --- | --- |
| Linux / WSL / macOS | `${XDG_CONFIG_HOME:-$HOME/.config}/snowllm/do_not_track` |
| Windows | `%APPDATA%/SnowLLM/do_not_track` |
| Custom configuration | Beside the config file selected by `SNOWLLM_CONFIG` or the daemon’s `--config` |

All systems also check `~/.config/snowllm/do_not_track`. Default locations remain effective with custom configurations.
