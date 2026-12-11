# HTTP API

## Supported APIs

| API | Request endpoint |
| --- | --- |
| OpenAI Chat Completions | `POST /v1/chat/completions` |
| OpenAI Responses | `POST /v1/responses` |
| Anthropic Messages | `POST /v1/messages` |

All three support streaming and function tool calls. Image input requires a checkpoint with a vision tower; send data URLs, or enable HTTP(S) image fetching with `--allow-image-urls`.

Compatibility covers the implemented inference endpoints, not the entire upstream APIs. Responses is stateless. Resend the full conversation items in `input`. Requests using `item_reference` or `previous_response_id` return HTTP 400. Background requests, built-in tools, grammar-constrained JSON output and forced tool selection are unsupported.

Client base URLs:

- **OpenAI** (Chat Completions or Responses): `http://127.0.0.1:8000/v1`
- **Anthropic** (Messages): `http://127.0.0.1:8000`

## Authentication

When inference authentication is enabled, send `Authorization: Bearer <inference key>`
with inference requests. Anthropic Messages and its token-counting endpoint also
accept the inference key in `x-api-key`. An unauthenticated `GET /health` returns
only readiness. When management authentication is enabled, send
`Authorization: Bearer <management key>` to the management port.

See the [Web UI service management guide](../webui#service-management) for setup
flags, key files and HTTPS.

## First request

Once your model is ready, list the IDs on the inference port:

```sh
curl http://127.0.0.1:8000/v1/models
```

Copy the desired `id` from the `data` array into the request's `model` field, preserving its spelling and case. For example, the `qwen3.8-flash-next-q3-k-xl` recipe serves `Qwen3.8-Flash-Next` by default:

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-Flash-Next","messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

For complete client configurations, see [Harness](./harness).

## Sampling defaults

Chat Completions, Responses and Messages use the model’s general-purpose non-thinking recommendation when its chat template closes the thinking block before generation. An explicit request value takes precedence for that field, including zero. In the Web UI, leave a sampling field empty to use its default.

| Model | Temperature | Top P | Top K | Presence penalty | Repetition penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6 (27B and 35B-A3B), Qwen3.8 (27B and Flash-Next), Qwen4-35B-A3B | 0.7 | 0.80 | 20 | 1.5 | 1.0 |
| MiniCPM5-15B-A2.5B | 0.7 | 0.80 | 20 | 1.5 | 1.0 |
| MiniCPM-V-4.7-35B-A3B | 0.7 | 0.95 | 100 | 0 | 1.03 |

These models recommend disabling Min P filtering. MiniCPM-V 4.7’s official template defaults to non-thinking. For creative writing with MiniCPM5, the model card suggests overriding the presence penalty to 0.5. [Qwen4 model card](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices) · [MiniCPM5 model card](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B#quickstart) · [MiniCPM-V 4.7 model card](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B#recommended-sampling-parameters)

For each field, the server uses the first available value in this order:

1. The explicit request value.
2. The model’s non-thinking recommendation, when applicable.
3. The value stored in the GGUF or in `generation_config.json`.
4. The built-in general recommendation for the recognized model.
5. The API default.

All 15 bundled model recipes have general defaults. For example, Qwen4 falls back to temperature 1.0, Top P 0.95, Top K 20 and presence penalty 0.0 in thinking mode. Qwen3.6-35B-A3B recommends presence penalty 1.5 for general thinking tasks. LFM2.5-8B-A1B falls back to temperature 0.2, Top K 80 and repetition penalty 1.05 when its GGUF omits those fields. Raw text completions use the general defaults. Unrecognized models use their checkpoint and API defaults. [Qwen3.6-35B-A3B model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B#best-practices) · [LFM2.5 model card](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B)

## YaRN model aliases

For Qwen3.6-27B, Qwen3.6-35B-A3B, Qwen3.8-27B and Qwen3.8-Flash-Next, `GET /v1/models` lists the base model ID and three YaRN presets when the runner supports scaling. Send the listed ID in the request's `model` field. All four IDs use the same weights, KV pool and per-request limit. The `context_length` field gives the actual input-plus-output limit for each ID.

For example, with Qwen3.6-35B-A3B and `--max-model-len 409600`:

| Request model ID | YaRN factor | `context_length` |
| --- | ---: | ---: |
| `Qwen3.6-35B-A3B` | 1.5625 | 409600 |
| `Qwen3.6-35B-A3B-256k` | 1 (native RoPE) | 409600 |
| `Qwen3.6-35B-A3B-512k` | 2 | 409600 |
| `Qwen3.6-35B-A3B-1m` | 1,000,000 / 262,144 | 409600 |

The base ID uses the startup factor. The suffixes select scaling targets of 262,144, 524,288 and 1,000,000 tokens. Requests accept both cases of the unit letter, so `-512K` and `-512k` select the same preset. The base name is case-sensitive. Responses use the advertised spelling. An unknown model ID returns HTTP 404. For example, a 300,000-token request fits the `-256k` alias above and uses native RoPE beyond its original context range. A 500,000-token request exceeds this instance's limit even with `-1m`. Models with fixed RoPE keep their configured IDs.

## API types and request formats

The three conversation APIs use the same model inference engine. Choose the protocol expected by your client.

| API | Input and output | Client |
| --- | --- | --- |
| Chat Completions | `messages` input; `choices[].message` output, or `choices[].delta` when streaming | OpenAI chat clients |
| Responses | `input` with optional `instructions`; `output` items, or Responses streaming events | OpenAI Responses clients |
| Messages | `messages` with a top-level `system` prompt; `content` blocks, or Messages streaming events | Anthropic clients |

::: code-group

```sh [Responses]
curl http://127.0.0.1:8000/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-Flash-Next","input":"Hello!","max_output_tokens":128,"stream":true}'
```

```sh [Messages]
curl http://127.0.0.1:8000/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-Flash-Next","messages":[{"role":"user","content":"Hello!"}],"max_tokens":128,"stream":true}'
```

:::

`POST /v1/completions` also accepts a text `prompt` and returns `choices[].text`. `POST /v1/messages/count_tokens` accepts the Messages request format and returns the input token count.

## SnowLLM extensions

The inference service defaults to port `8000`; the management service defaults to `8001`. Send model load and unload requests to the management port, and inference requests to the inference port.

| Request | Purpose |
| --- | --- |
| `GET /v1/models` | List ready model IDs |
| `GET /health` | Query service health |
| `GET /metrics` | Prometheus metrics; use `?format=json` for JSON |
| `POST /start_profile`, `POST /stop_profile` | Start and stop inference profiling |
| `GET /v1/inference?model=ID` | Describe auxiliary components and configuration |
| `POST /v1/inference/{component}?model=ID` | Run auxiliary inference with `application/x-npz` numeric tensors |
| `GET /daemon/status` | Query loading progress and management state |
| `POST /daemon/models/load` | Load a model with optional `id` and startup `options` |
| `POST /daemon/models/unload` | Unload a model by `id` |
| `POST /daemon/models/default` | Select the default model by `id` |

Select a resident model with the request's `model` field. Auxiliary endpoints use the `model` query parameter. The [MinerU adapter](./mineru) uses auxiliary endpoints for model inference; send PDFs to the native MinerU parsing API.

For example, load MinerU through the management service:

```sh
curl http://127.0.0.1:8001/daemon/models/load \
  -H 'Content-Type: application/json' \
  -d '{"model":"b/mineru","id":"documents","options":["--max-gpu-mem","12GiB"]}'
```

Loading is asynchronous. Wait for `ready` using `GET /daemon/status`, then use `documents` as the model ID. See [Web UI](../webui) for model management and port configuration.

### Profiling

Enable the torch profiler when starting the model. `--profiler-dir` is optional;
it defaults to `~/.cache/snowllm/profiler` on the server.

```sh
snowllm PATH --enable-profiler --profiler-dir /tmp/snowllm-traces
```

Use the inference port to capture a request, then stop and flush the trace:

```sh
curl -f -X POST http://127.0.0.1:8000/start_profile
curl -f http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","max_tokens":8}'
curl -f -X POST http://127.0.0.1:8000/stop_profile
```

Start returns `{"status":"profiling"}`. Stop returns
`{"status":"stopped","trace_dir":"/tmp/snowllm-traces"}` and writes a
`*.pt.trace.tar.gz` archive containing one `*.pt.trace.json` file in that directory.
Extract the JSON before opening it in a trace viewer. Repeat start/stop to capture another window.
Disabled profiling, duplicate starts, and stops without an active profile return HTTP 400.
With multiple models, start uses the default model's configuration and captures work
on its shared GPU worker; stop ends the active recording even if the default model changes.
For the Web UI, enable profiling in **Settings → Developer settings** and save.
Unload all models and load them again to start a new model worker with the saved setting.
Use `POST /daemon/profile/start` and `POST /daemon/profile/stop` on the management port to control recording.
Model load `options` can also enable profiling explicitly.
