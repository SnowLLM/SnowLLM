# pi.dev

Configure [Pi](https://pi.dev) to connect to a SnowLLM server:

```sh
snowllm pi --port 8000
snowllm pi --host 192.168.1.10 --port 8000
```

This writes all models from the recipe catalogue to `~/.pi/agent/models.json`, without requiring a running server or a loaded model. Context comes from each recipe's `max_model_len`, or the default when omitted. `--host` defaults to `localhost`; use the inference server's port.

For contexts of 16,384 tokens or less, SnowLLM sets Pi's output cap to half the context. An 8,192-token context gives Pi 4,096 tokens for the prompt and 4,096 for output. Running the command again preserves each model's existing `maxTokens`.

For LAN access, serve with `--host 0.0.0.0`. Model management uses a separate listener; see [Web UI](../webui).

## Manually test agent task completion

Install the Pi CLI, configure its provider as above, and load the model in SnowLLM. From the repository root, run:

```sh
python tests/manual/pi_agent_task.py --model Qwen3.8-Flash-Next
```

Use the served model ID. Pi reads an access log in a temporary directory, counts HTTP 5xx responses by path, and writes a JSON report. The test checks the tool execution order, report contents, original input, and normal completion. It runs only when invoked explicitly. Use `--timeout` to adjust the 180-second limit.
