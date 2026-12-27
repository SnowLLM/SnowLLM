# HTTP API

## 支持的 API {#supported-apis}

| API | 请求端点 |
| --- | --- |
| OpenAI Chat Completions | `POST /v1/chat/completions` |
| OpenAI Responses | `POST /v1/responses` |
| Anthropic Messages | `POST /v1/messages` |


三种 API 均支持流式输出和工具调用。图片输入需要带视觉模块的模型；可发送 data URL，或通过 `--allow-image-urls` 启用 HTTP(S) 图片下载。

Responses 不保存会话状态，请在每次请求的 `input` 中提供完整的对话历史。

客户端基础地址：

- **OpenAI**（Chat Completions / Responses）：`http://127.0.0.1:8000/v1`
- **Anthropic**（Messages）：`http://127.0.0.1:8000`

## 认证 {#authentication}

启用推理认证后，推理请求需携带 `Authorization: Bearer <推理 Key>`。Anthropic Messages 和对应的 token 计数接口也接受 `x-api-key` 中的推理 Key。未认证的 `GET /health` 只返回就绪状态。启用管理认证后，发往管理端口的请求使用 `Authorization: Bearer <管理 Key>`。

启动选项、Key 文件和 HTTPS 配置见 [WebUI 服务管理](../webui#service-management)。

## 第一个请求 {#first-request}

模型就绪后，在推理端口查询可用的模型 ID：

```sh
curl http://127.0.0.1:8000/v1/models
```

从返回的 `data` 数组中找到要用的模型，将它的 `id` 原样填入请求的 `model` 字段，保留大小写。例如，用 `qwen3.8-flash-next-q3-k-xl` 配方启动时，默认模型 ID 是 `Qwen3.8-Flash-Next`：

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-Flash-Next","messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

完整的客户端配置示例见 [Harness](./harness)。

## 工具调用 {#tool-calling}

默认使用 `auto`，模型可以直接回答。用 `none` 禁用工具。若要保证模型调用已声明的工具，请设置 `tool_choice`。若还要约束参数，请在对应函数上设置 `strict: true`。以下 Chat Completions 请求要求调用一次天气查询函数。

```json
{
  "messages": [{"role": "user", "content": "Check the weather in Paris."}],
  "tools": [{
    "type": "function",
    "function": {
      "name": "get_weather",
      "strict": true,
      "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": false
      }
    }
  }],
  "tool_choice": "required",
  "parallel_tool_calls": false
}
```

| API | 严格模式字段 | 至少调用一次 | 指定函数 |
| --- | --- | --- | --- |
| Chat Completions | `tools[].function.strict` | `"required"` | `{"type":"function","function":{"name":"get_weather"}}` |
| Responses | `tools[].strict` | `"required"` | `{"type":"function","name":"get_weather"}` |
| Messages | `tools[].strict`，参数放在 `input_schema` | `{"type":"any"}` | `{"type":"tool","name":"get_weather"}` |

开启严格模式后，`auto` 仍可直接回答。调用名称限于本次声明的工具，只有标记为严格模式的函数会按参数 Schema 生成。支持对象、数组、基本类型、枚举、必填字段和嵌套的 `anyOf`。严格对象默认禁止额外属性。暂不支持 `$ref` 和 `pattern` 等关键字，不支持的 Schema 会在生成前返回 HTTP 400。

Chat 和 Responses 用 `parallel_tool_calls: false` 限制最多一次调用。Messages 用 `tool_choice.disable_parallel_tool_use: true`。

指定函数时只调用该函数一次。严格模式、强制调用和指定函数均不能与 `vllm_xargs.no_repeat_ngram_size` 的正值同时使用，因为禁止重复可能阻止生成必需的 JSON 字段。

### 流式工具参数

设置 `stream: true` 后，按调用分别拼接参数。片段可能在字符串或转义序列中间断开。受模型输出格式影响，部分参数需要等到值或整个调用生成完毕后才能发出。

| API | 分组依据 | 拼接字段 |
| --- | --- | --- |
| Chat Completions | `delta.tool_calls[].index` | `function.arguments` |
| Responses | `item_id` | `response.function_call_arguments.delta` 事件的 `delta` |
| Messages | 内容块的 `index` | `input_json_delta` 的 `partial_json` |

即使开启严格模式，生成中的片段也只供预览。请等响应成功结束后再解析参数并执行工具。遇到错误、断流或长度限制时，丢弃未完成的调用。服务端不会为截断的 JSON 补齐括号。

客户端负责检查工具名称、参数和执行权限，再将结果回传。普通 `auto` 下，未声明但格式正确的调用也会传给客户端，方便将错误回传给模型纠正。

## 默认采样参数 {#sampling-defaults}

Chat Completions、Responses 和 Messages 都根据实际渲染的对话模板选择采样参数。如果模板在生成前已经关闭思考块，服务会采用该模型针对通用任务的非思考推荐值。请求显式传入的字段逐项优先，传入 0 也会生效。WebUI 中把采样字段留空即可采用默认值。

| 模型 | Temperature | Top P | Top K | Presence penalty | Repetition penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.6（27B、35B-A3B）、Qwen3.8（27B、Flash-Next）、Qwen4-35B-A3B | 0.7 | 0.80 | 20 | 1.5 | 1.0 |
| MiniCPM5-15B-A2.5B | 0.7 | 0.80 | 20 | 1.5 | 1.0 |
| MiniCPM-V-4.7-35B-A3B | 0.7 | 0.95 | 100 | 0 | 1.03 |

这些模型都推荐关闭 Min P 过滤。MiniCPM-V 4.7 的官方模板默认关闭思考。MiniCPM5 用于创意写作时，模型卡建议将 presence penalty 显式设为 0.5。[Qwen4 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices) · [MiniCPM5 模型卡](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B#quickstart) · [MiniCPM-V 4.7 模型卡](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B#recommended-sampling-parameters)

服务对每个字段按以下顺序取第一个可用值：

1. 请求显式传入的值。
2. 该模型的非思考推荐值（仅在非思考对话中适用）。
3. GGUF 或 `generation_config.json` 中记录的值。
4. 内置的该模型通用推荐值。
5. API 默认值。

15 个内置配方均有通用默认值。例如，Qwen4 在思考模式缺少元数据时使用 temperature 1.0、Top P 0.95、Top K 20、presence penalty 0.0。Qwen3.6-35B-A3B 的通用思考任务推荐 presence penalty 1.5。LFM2.5-8B-A1B 的 GGUF 缺少采样元数据时使用 temperature 0.2、Top K 80、repetition penalty 1.05。原始文本补全走通用默认值；未识别的模型沿用 checkpoint 和 API 默认值。[Qwen3.6-35B-A3B 模型卡](https://huggingface.co/Qwen/Qwen3.6-35B-A3B#best-practices) · [LFM2.5 模型卡](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B)

## YaRN 模型别名 {#yarn-model-aliases}

Qwen3.6-27B、Qwen3.6-35B-A3B、Qwen3.8-27B 和 Qwen3.8-Flash-Next 在推理后端支持缩放时，会在 `GET /v1/models` 中列出基础模型 ID 和三个 YaRN 档位。把列表中的 ID 填入请求的 `model` 字段即可选择倍率。四个 ID 共用模型权重、KV 缓存池和单请求上限。每项的 `context_length` 给出输入与输出合计可用的 token 数。

以按 `--max-model-len 409600` 启动的 Qwen3.6-35B-A3B 为例：

| 请求中的模型 ID | YaRN 倍率 | `context_length` |
| --- | ---: | ---: |
| `Qwen3.6-35B-A3B` | 1.5625 | 409600 |
| `Qwen3.6-35B-A3B-256k` | 1（原生 RoPE） | 409600 |
| `Qwen3.6-35B-A3B-512k` | 2 | 409600 |
| `Qwen3.6-35B-A3B-1m` | 1,000,000 / 262,144 | 409600 |

基础 ID 使用启动时确定的倍率。三个后缀分别按 262,144、524,288 和 1,000,000 tokens 计算倍率。请求中的单位字母兼容大小写，例如 `-512K` 和 `-512k` 选择同一档位。基础模型名区分大小写，响应使用模型列表中的拼写。无法识别的模型 ID 返回 HTTP 404。例如，输入与输出合计 300,000 tokens 的请求可以用表中的 `-256k`，此时超出原生上下文范围的部分也使用原生 RoPE。合计 500,000 tokens 的请求即使用 `-1m` 也会超过本实例上限。使用固定 RoPE 的模型保留原有 ID。

## API 类型与请求格式 {#api-types}

三种对话接口使用同一套模型推理能力，选择与客户端匹配的协议即可。

| 接口 | 输入与输出 | 适用场景 |
| --- | --- | --- |
| Chat Completions | 输入 `messages`，输出 `choices[].message`；流式输出使用 `choices[].delta` | 使用 OpenAI 聊天协议的客户端 |
| Responses | 输入 `input`，可用 `instructions` 设置指令；输出 `output` 项，流式输出使用 Responses 事件 | 使用 OpenAI Responses 协议的客户端 |
| Messages | 输入 `messages`，用顶层 `system` 设置系统提示；输出 `content` 内容块，流式输出使用 Messages 事件 | 使用 Anthropic 协议的客户端 |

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

此外提供 `POST /v1/completions`，使用 `prompt` 输入文本，返回 `choices[].text`；以及 `POST /v1/messages/count_tokens`，按 Messages 请求格式返回输入 token 数。

## SnowLLM 扩展接口 {#extensions}

推理服务默认监听 `8000`，模型管理服务默认监听 `8001`。加载和卸载模型的请求发往管理端口；推理请求发往推理端口。

| 请求 | 用途 |
| --- | --- |
| `GET /v1/models` | 列出已就绪的模型 ID |
| `GET /health` | 查询服务状态 |
| `GET /metrics` | Prometheus 指标；`?format=json` 返回 JSON |
| `POST /start_profile`、`POST /stop_profile` | 开始、停止推理 profiling |
| `GET /v1/inference?model=ID` | 获取辅助模型组件和配置 |
| `POST /v1/inference/{component}?model=ID` | 辅助模型推理，使用 `application/x-npz` 数值张量 |
| `GET /daemon/status` | 查询模型加载进度和管理状态 |
| `POST /daemon/models/load` | 加载模型，可指定 `id` 和启动参数 `options` |
| `POST /daemon/models/unload` | 按 `id` 卸载模型 |
| `POST /daemon/models/default` | 按 `id` 设置默认模型 |

多模型服务通过推理请求中的 `model` 字段选择模型；辅助模型接口通过查询参数 `model` 选择。辅助模型接口由 [MinerU 适配层](./mineru) 使用，不接收 PDF，也不生成 Markdown。

MinerU 辅助模型协议版本为 2。`components` 包含 ONNX 输入输出名、执行提供程序 `provider` 和运行时可提供的各设备节点数 `nodes`。请求按输入名发送 float32 数组。版面分析需要 `image`、`im_shape`、`scale_factor`，单输入模型也接受 `input`。OCR 识别返回 `mineru_rec_ids` 和 `mineru_rec_scores`。服务端和解析端适配器需要一起升级。

通过管理服务加载 MinerU 的请求如下。

```sh
curl http://127.0.0.1:8001/daemon/models/load \
  -H 'Content-Type: application/json' \
  -d '{"model":"b/mineru","id":"documents","options":["--max-gpu-mem","12GiB"]}'
```

加载是异步操作，通过 `GET /daemon/status` 等待模型变为 `ready`，再使用 `documents` 作为模型 ID。模型管理、端口与访问方式见 [Web UI](../webui)。

### Profiling {#profiling}

启动模型时启用 torch profiler。`--profiler-dir` 可省略，默认使用服务端的
`~/.cache/snowllm/profiler` 目录。

```sh
snowllm PATH --enable-profiler --profiler-dir /tmp/snowllm-traces
```

向推理端口发送请求，限定采集窗口，再停止并写出 trace：

```sh
curl -f -X POST http://127.0.0.1:8000/start_profile
curl -f http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","max_tokens":8}'
curl -f -X POST http://127.0.0.1:8000/stop_profile
```

开始时返回 `{"status":"profiling"}`；停止时返回
`{"status":"stopped","trace_dir":"/tmp/snowllm-traces"}`，并在该目录写出
`*.pt.trace.tar.gz` 压缩包，内含一个 `*.pt.trace.json` 文件，解压后可用 trace 查看器打开。
可以重复开关，采集多个窗口。未启用 profiling、重复开始、
未开始就停止均返回 HTTP 400。多模型服务使用默认模型的配置启动采集，覆盖其共享
GPU worker 上的工作；即使默认模型改变，停止接口仍会结束正在运行的采集。
在 Web UI 的**设置 → 开发者设置**中启用性能分析并保存。卸载全部模型后重新加载，
新模型进程就会应用已保存的设置。向管理端口发送 `POST /daemon/profile/start` 和
`POST /daemon/profile/stop` 可控制采集。也可以通过模型加载请求的 `options` 显式启用 profiling。
