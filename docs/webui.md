# Web UI

[Quick start](./getting-started/quick-start) · [Configuration reference](./reference/configuration)

Open the browser interface to download models, chat, and change settings.
The local service stays running in your terminal without loading a model:

```sh
snowllm webui                                  # foreground, opens the local Web UI
snowllm webui --no-browser                     # terminal/headless use
```

Running `snowllm` with no arguments shows the available entry points.

In **Settings → Client configuration templates**, copy configurations for OpenCode v1/v2, Pi, DeepSeek Harness, Codewhale (formerly DeepSeek TUI), Qwen Code, and OpenClaw. WorkBuddy shows the values to enter in its custom model settings. Templates use the current inference address and loaded model IDs, and include context and thinking settings where the client format supports them. Merge file-based templates into the file shown next to the copy button. When inference authentication is enabled, templates refer to `SNOWLLM_API_KEY`.

## Manage models

From another terminal:

```sh
snowllm webui config --models-dir ~/models      # save the download/model root
snowllm webui pull qwen3.6-35b-a3b-fp8           # download in the background
snowllm webui logs --download                   # last 64 KiB of download output
snowllm status                                  # model and download status
snowllm load qwen3.6-35b-a3b-fp8 --max-model-len 32k
snowllm webui logs                             # last 64 KiB of inference output
snowllm unload
```

## Browser interface

- **Overview:** check the engine, resident models, and current task. Open **Load model** to configure one or more models, then use **View submitted load task** to follow the operation.
- If a selected recipe has missing files, choose **Download** in the load dialog. Once the download finishes, choose **Load model** to use the settings you entered.
- **Models:** download recipes, keep multiple checkpoints loaded, choose a default model, save per-model load settings and manage storage. Downloads show progress and can resume after stopping. Each load card has **Copy CLI command** to copy a shell command for loading that model into the current Web UI service with its selected settings.
- **Chat:** each browser-local session keeps its model, draft and sampling settings. Switch, export or delete conversations in the sidebar. In smaller windows, open **History** in the chat header. Replies keep generating when you switch sessions and can be stopped individually. Retry from the last message after a failure or interruption. Regeneration keeps the previous answer until a replacement finishes. Use the **Thinking** dropdown below the message input to choose a mode supported by the model. Open **Settings** in the chat header for sampling and response metrics.
- **Language:** English and Simplified Chinese follow the browser language; select manually in Settings.

Chat highlights fenced code in model replies once the closing fence arrives. Use a language tag such as `python`, `cpp`, `hip`, `js`, `bash` or `sql`. The palette follows the system color scheme. Blocks without a recognized tag and very large blocks stay in plain text. **Copy code** copies the code without the label or formatting. All highlighting assets ship with SnowLLM.

In **Settings → Disk offload**, enter a directory on the server or use **Browse**. The next model load writes expert files under `experts/` and packed vision weights under `vision/`. Clear the field to restore the defaults. Existing files stay in their original location. V4.1 reads its Engram tables from the model directory. Use **Settings → Developer settings → MoE expert cache directories** to place expert files on multiple SSDs. Separate paths with a colon on Linux or a semicolon on Windows. Save, then unload all models and reload to apply. A `SNOWLLM_MOE_CACHE_DIRS` value set when starting the Web UI takes precedence. The disk budget and vision placement are selected in the load dialog.

Qwen3.8 Flash Next presets labeled **UD3 legacy** use the original UD3 weights. Automatic recommendations use UD3.1.

GGUF recipes with selectable projectors show a **Vision head** menu on the model card and in the load dialog. The card updates its download size and local availability for the selected head. Choose **Off** for text-only inference. Heads already on disk stay available, and switching heads reuses the target and draft weights in the same recipe directory.

The **Vision weight placement** menu in the load dialog controls the selected encoder. Choose **Stream from disk** to release its projection buffers between image requests, or **Keep on GPU** to reuse resident weights across requests. **Model default** streams chat encoders and keeps the MinerU VLM encoder on the GPU. The equivalent option is `--vision-placement auto|disk|gpu`.

For example, run `snowllm pull b/inkling-2-mini:ud-q4-k-m-dspark:vision=bf16` to download the bundled recipe with its BF16 projector, then `snowllm load b/inkling-2-mini:ud-q4-k-m-dspark:vision=bf16` to load it.

Conversations and UI preferences stay in the current browser. The UI needs no external frontend service; model downloads need network access unless configured locally.

Deletion requires confirmation. Loaded models, their drafters and symlinks are protected; stop downloads before deleting files.

### Local recipes {#local-recipes}

In **Models**, select **Create recipe** to add weights from the server or Hugging Face. See [Custom models](./guides/custom-models) for both examples. You can also choose **Copy recipe** on a model card or **Import JSON**. Switch the source to **Local recipes** to edit, export or delete a copy. A copy stays independent of catalogue updates and shares the existing weights.

In **Load model**, adjust the settings and select **Save as preset**. For a read-only recipe, choose a local recipe ID and a preset ID in one step. For a local recipe, enter a new preset ID or choose **Update selected preset**. The optional display name can contain spaces. **Save in browser** only remembers the load form in this browser. [Manage the same recipes from the CLI](./reference/cli#local-recipes).

## Conversation tools {#chat-tools}

Choose **Tools** below the chat input to enable tools. Your browser remembers the last selection for new conversations. Existing conversations keep their own selections.

By default, review each call and choose **Allow once** or **Decline**. Choose **Auto-approve in this chat** to allow this call and future calls to enabled tools in the same conversation. You can also turn **Auto-approve** on or off under **Tools**. This setting survives a refresh and starts off in each new conversation. Each reply can use up to two calls.

Both tools run locally in your browser without contacting external sites or requiring an API key.

- **Current time** (`get_current_time`) returns the date, time, UTC offset and time zone of the device running the browser. Try “Use the time tool to tell me my local time.”
- **Calculator** (`calculate`) accepts a named operation and one or two numbers. Try “Use the calculator to find the percentage increase from 80 to 100.” Look for `percent_change` with `a=80` and `b=100` before approving. The result is 25, meaning 25%.

| Arguments | Supported operations |
| --- | --- |
| `a` | `abs`, `sign`, `round`, `trunc`, `floor`, `ceil`, `sqrt`, `cbrt`, `exp`, `ln`, `log2`, `log10` |
| `a` | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `to_radians`, `to_degrees` |
| `a` and `b` | `add`, `subtract`, `multiply`, `divide`, `remainder`, `power`, `min`, `max`, `hypot`, `atan2`, `log_base`, `percent_of`, `percent_change` |

Trigonometric functions use radians. `log_base` uses base `b`, and `percent_of` calculates `a%` of `b`. The calculator does not evaluate expressions or code. JavaScript double-precision numbers are subject to rounding. Division by zero, non-real results and absolute input or output values above 9,007,199,254,740,991 return errors.

Expand a call to inspect its arguments and result. The browser saves both with the conversation and includes them in exports. The model receives tool results during the current reply. Subsequent turns use the conversation text. Timing and throughput cover the final generation only.

## Monitoring

**Overview → Resource history** is off by default. When enabled, the Web UI server samples every two seconds, even with no model loaded or browser open. It saves the last ten minutes beside the Web UI configuration every 30 seconds and on a normal shutdown, then restores the unexpired samples at startup. Turning recording off pauses sampling, and existing samples remain visible until they age out. It shows CPU and integrated GPU utilization and temperature, integrated GPU power, and used host RAM and integrated GPU memory. Hover or touch to inspect history. The ≈ symbol marks interpolated values. Select **Expand** to open a larger chart. Press Esc, click ×, or click outside the chart to close it.

GPU curves require an AMD integrated adapter identified by the Linux amdgpu or Windows AMD driver. On Windows, GPU memory shows the dedicated memory resident on the adapter across all processes, excluding shared system memory. Unavailable readings are omitted. New chats default to a maximum output of 32,768 tokens.

Overview shows the current operation and the next three queued tasks. Open **Tasks** for the full model and benchmark queue, inference requests, and recent results. Each task row offers details such as waiting reasons or errors, plus cancellation when available. Task records contain model and execution metadata, without prompts or replies.

**Inference requests** opens automatically when a benchmark has active requests. Each benchmark request shows its token counts and rates while it runs. To stop the run, cancel the benchmark itself. Only the overall benchmark appears in **Recent tasks**. You can still cancel ordinary inference requests individually.

Loads, unloads, and benchmarks execute in submission order; operations submitted while busy enter the queue. Inference retains its concurrent scheduler. Model operations drain affected requests, while a benchmark drains existing requests and reserves the entire inference service. New inference requests still receive HTTP 503 during a benchmark; model operations may queue behind it. You can cancel queued tasks. Once a load or unload starts, it runs to completion or failure. Running benchmarks can still be cancelled.

Assign an explicit model ID when loading to select that pending ID on the benchmark page and queue its test after loading. Model readiness, instance identity, and capacity are checked again before execution. A failed load prevents a dependent benchmark from starting. The queue accepts up to 64 pending operations, with a one-hour queue wait limit. The UI shows the latest 20 completed tasks; the service retains 100. Browser refreshes and disconnects do not stop management tasks. Restarting the service clears the task list without replaying pending operations; benchmark results remain on disk.

Chat replies show prefill and generation speed (tok/s), including thinking tokens. These figures exclude browser and network delays and remain visible after refreshing the conversation.

The overview also shows engine queue and cache statistics.

For external monitoring, use `/metrics` (Prometheus) or `/metrics?format=json` on the inference port. Statistics reset when a model is unloaded or the service restarts.

## Using multiple models {#model-lifecycle}

Load multiple models on the **Models** page and choose a default. To continue a conversation with another loaded model, select it in the chat header after generation stops. The next message uses the existing conversation history. Your draft and session settings stay in place. Choose a new default after unloading it.

Use the Web UI or `snowllm load` to add a model while keeping existing models resident. A process started with `snowllm MODEL` serves one model. The load command cannot add a model to that process.

Models on one GPU keep their own weights, KV caches and state, and take turns using a shared workspace. Before loading, the worker pauses admission on that GPU and waits for active requests to finish. Growing the workspace briefly requires space for both buffers. The worker then rebuilds HIP graphs tied to the old address, which can clear the prefix cache. Unloading a model frees its private storage. The workspace keeps its capacity until the last model using it is unloaded.

Manage individual models by ID from the terminal:

```sh
snowllm load /models/Large --id main -- --max-model-len 32k
snowllm load /models/Small --id helper -- --max-model-len 8k
snowllm status                 # inspect model IDs and loading progress
snowllm default helper        # choose the default model
snowllm unload main           # unload only main after its requests finish
snowllm unload helper --force # interrupt helper's requests and unload it
snowllm unload --all          # finish all requests, then unload all models
```

Loading and unloading run in the background; check completion with `snowllm status`.
Use `--id` when loading one model to assign its ID. Otherwise the model name is
used; check `models[].id` in the status output. Bare `snowllm unload` retains the
single-model behavior; with multiple models, specify an ID or `--all`. Add
`--force` to `--all` to interrupt all requests. The same commands are available
as `snowllm webui load|unload|default`.

When unloading, wait for the model's requests to finish or interrupt them. If one model fails to load, other loaded models remain available.

After a batch load fails, select **Adjust inference settings** to edit the failed model and submit it with the unattempted entries. Use **Retry loading** to retry those entries with their original settings. If inference fails for an individual model while its device is healthy, load it again with the same ID to replace the failed instance.

GPU models share the memory limit set during the first load. New models use the remaining space; context length and other settings can be set separately. Select GPU for now; NPU is not yet available.

Under **Inference settings → Disk offload limit**, enter a capacity such as `16GiB` to allow the loader to offload MoE expert weights as needed. Leave it blank to inherit the default. Models on the same GPU worker share this limit.

Under **Advanced settings → Weight placement**, enter the same map as the CLI, for example `*=gpu,experts[12]=host,experts[14-40]=disk`. Enter it without shell quotes. **GPU-cached experts per disk-offloaded layer** fixes how many expert slots each disk-backed layer keeps on GPU. Leave the fields blank to inherit the recipe and planner settings. [Place weights by layer](./guides/memory-management#layer-placement)

## Service addresses {#service-addresses}

| Use | Default address |
| --- | --- |
| Chat clients and API | `http://127.0.0.1:8000/v1` |
| Browser Web UI | `http://127.0.0.1:8001` |

If loading fails, check the logs, adjust the settings and try again.

## Loading multiple models {#loading-multiple-models}

Load the models you plan to use together to reduce repeated initialization. The form starts with one model card. Choose **+ Add model** for each additional model, configure each card independently, then choose **Load all models**. Any card can be removed while at least one remains. **Runtime** shows each loaded model's state, device, requests, memory and effective settings, with separate default-model and unload controls.

Or specify multiple models in the terminal:

```sh
snowllm load /models/Large /models/Small -- --max-model-len 32k
```

Options after the model list apply to every model; recipe defaults remain independent. Existing models may temporarily stop accepting new requests while loading. Wait for loading to finish before continuing.

Set `SNOWLLM_NO_LOAD_ADVICE=1` to hide loading advice.

## Configuration

Set model storage, the recipe catalogue and the kernel library in Settings. Directory/catalogue changes apply to future loads and downloads; unload all models before changing the library. Existing files are not moved.

See [Configuration](./reference/configuration) for JSON paths, overrides and CLI commands.

## Service management

Choose the inference and management addresses independently:

```sh
snowllm webui --host 127.0.0.1 --port 9000 --admin-host 127.0.0.1 --admin-port 9001
snowllm status --admin-port 9001
snowllm load --admin-port 9001 RECIPE --max-model-len 32k
snowllm webui logs --admin-port 9001
```

Both listeners default to loopback. For LAN access, pass the addresses to bind
or use `0.0.0.0` for all IPv4 interfaces. If management is exposed outside
loopback with no key, startup logs a warning and allows unauthenticated access.
Terminal management commands default to port 8001,
and their `--port` option is an alias for `--admin-port`. At daemon startup,
`--port` selects the inference listener.

Use `--enable-auth` to enable authentication on both listeners. Use
`--enable-webui-auth` or `--enable-api-auth` to enable it on just one.

```sh
snowllm webui --config ./server.json --host 0.0.0.0 --admin-host 0.0.0.0 --enable-auth
snowllm status --admin-api-key-file ./keys/admin.key
```

When authentication is enabled, SnowLLM generates a key if the selected file is
missing or empty, and reuses the key on later starts. The defaults are
`keys/inference.key` and `keys/admin.key` beside the configuration file.
When you enable authentication with a flag or JSON setting, startup prints the
path of each key file it uses. Web UI startup also prints the active keys in
plain text by default. Use `--no-show-keys` to hide the key values.

You can also supply existing key files. Add `--enable-auth` to initialize those paths if the files are missing or empty.

```sh
snowllm webui --host 0.0.0.0 --admin-host 0.0.0.0 \
  --api-key-file ~/.config/snowllm/inference.key \
  --admin-api-key-file ~/.config/snowllm/admin.key
snowllm status --admin-host 192.168.1.10 --admin-api-key-file ~/.config/snowllm/admin.key
```

Use a different key in each file. SnowLLM checks an explicit CLI file argument,
the key environment variable, the JSON file setting, and the default path in
that order. The environment variables are `SNOWLLM_API_KEY` for inference and
`SNOWLLM_ADMIN_API_KEY` for management. OpenAI-compatible clients send the
inference key as a Bearer token. Anthropic-compatible Messages clients may use
`x-api-key`. When a key is set, unauthenticated `/health` requests return only
readiness. Direct `snowllm PATH|RECIPE` serving also supports
`--enable-api-auth`. The `snowllm bench context` client accepts a key through
the environment variable or a file.

Open `http://SERVER_IP:8001`. If you configured a management key, enter username
`snowllm` and use the key as the password. Management commands, including
`snowllm bench run` and `snowllm bench list`, accept `--admin-api-key-file` or
`SNOWLLM_ADMIN_API_KEY`. The Web UI uses the management login for chat.

`--admin-host` selects the listening address. The management server does not
filter requests by hostname or browser origin. Use `--admin-url` to set the
Web UI link or the address used by management commands.

Starting a second daemon on the same management port reports the existing instance.
Both ports must be available before either listener starts serving. Ctrl+C
stops the service and its owned inference/download process trees; partial downloads
can be resumed with another pull. The browser opens after both listeners are
ready, or when connecting to an existing daemon, unless `--no-browser` is given.
When the management listener binds to `0.0.0.0` or `::`, the Web UI link uses the local IP selected by the OS routing table, falling back to loopback if no route is available. An explicit `--admin-url` takes precedence.
If opening the browser fails, the service continues and prints the URL.

## Benchmark {#benchmark}

Select a loaded model on the **Benchmark** page and choose input lengths, output cap, concurrency, warm-ups and measured repetitions. Choose PG-19 for passage summaries or File Edit to rename a local variable in `metrics.py` and return the complete file. Both use the standard HTTP client and the model's current inference settings. Input lengths include the chat template. Input plus output must fit the loaded context, and concurrency must fit its request slots.

The task waits for existing requests, then reserves inference exclusively. New inference requests are blocked until cleanup finishes; model loads and unloads may queue in the task center. Refreshing or closing the browser does not stop the task. Stopping it terminates its client and requests, preserves completed samples and restores serving. Cancelling while waiting for existing requests leaves those requests running.

History includes charts, comparison of two runs and JSON exports. Differences in configuration, incomplete runs and outdated records are shown explicitly. Full exports include settings, raw samples, model file metadata, the native library hash and logs. Result-only exports retain the existing benchmark row format. Records live in `benchmarks/<run_id>/` beside the daemon configuration file.

The chart and table group decode tok/s, step/s, ms/step and AL under **Decode**, and prefill tok/s and TTFT under **Prefill**. Hover, tap, or focus an input length in the chart to see each run's value at that length.

Decode throughput is the median of retained requests; TTFT and prefill use the first retained request. These HTTP client measurements include transport time and differ from the engine phase timings shown in chat.

```sh
snowllm bench run --model-id main --isl 1k,8k
snowllm bench run --model-id main --workload file-edit --isl 1k,8k --detach
snowllm bench list
snowllm bench show RUN_ID
snowllm bench cancel RUN_ID
snowllm bench export RUN_ID --out result.json
snowllm bench export RUN_ID --results-only --out rows.json
```

`run` waits by default; Ctrl+C requests cancellation. `--detach` returns the run ID immediately. Use `--admin-port` for another management port. Defaults match the standard sweep: 1K/8K/32K/128K/220K inputs, an output cap of 256 for PG-19 or 1,024 for File Edit, concurrency 1, one warm-up and four retained requests per point, and `thinking=auto`. Choose shorter lengths explicitly for smaller loaded contexts.
