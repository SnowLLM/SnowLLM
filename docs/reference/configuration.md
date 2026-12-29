# Configuration

The daemon creates its JSON configuration on first startup. The same file is read by `pull`, `recipes` and recipe-based direct serving.

## File location

| System | Default path |
| --- | --- |
| Linux | `~/.config/snowllm/config.json`, or `$XDG_CONFIG_HOME/snowllm/config.json` |
| Windows | `%APPDATA%/SnowLLM/config.json` |

Windows keeps an existing `~/.config/snowllm/config.json` until the new-location file exists. The daemon selects its configuration file in this order: `snowllm webui --config PATH`, `SNOWLLM_CONFIG`, then the system default.

```json
{
  "models_dir": "D:/Models"
}
```

The native and Sandbox Web UIs share this file and the same model directories by default. Restart Sandbox after changing model directories. Leave `recipes_url` unset to follow the official catalogue for the installed version. Set it to a URL or a local JSON file to keep a specific source.

Relative paths resolve against the configuration directory. UTF-8 paths and a UTF-8 BOM are supported.

## Web UI startup options {#webui-startup}

The same JSON file can configure Web UI addresses, ports, timeout and
authentication. Explicit startup flags take precedence. For example,
`snowllm webui --config ./server.json --admin-port 9002` changes the management
port for that run.

```json
{
  "host": "0.0.0.0",
  "port": 8000,
  "admin_host": "0.0.0.0",
  "admin_port": 9001,
  "no_browser": true,
  "enable_auth": true,
  "admin_api_key_file": "secrets/admin.key"
}
```

Other startup fields include `admin_url`, `load_timeout`, `enable_webui_auth`,
`enable_api_auth` and `api_key_file`. The individual JSON authentication
settings take precedence over `enable_auth`. Use `--no-enable-webui-auth` or
`--no-enable-api-auth` to disable authentication for that listener on a single
run. The `--browser` flag overrides `no_browser: true`.

With the authentication setting omitted, an explicit key file or key
environment variable enables authentication on its listener. When enabled,
SnowLLM initializes a missing or empty key file. Direct inference also reads
`enable_api_auth`, `enable_auth` and `api_key_file` from JSON. See
[Web UI service management](../webui#service-management) for key precedence.

## Multiple model directories

The existing `models_dir` string still selects one directory. Add an ordered list to search several locations:

```json
{
  "models_dir": "D:/Models",
  "models_dirs": ["D:/Models", "E:/ModelArchive"]
}
```

Downloads use the first directory; discovery and loading search all directories in order. An incomplete
copy does not hide a usable copy elsewhere. Only the first directory needs write access; existing models
are not moved. Web UI Settings accepts one directory per line. Browse changes the first directory;
Add directory appends a location.

Saving a list also writes its first entry to `models_dir` for older clients. Saving only `models_dir`
replaces the list with a single directory. `snowllm pull --dir PATH` keeps its existing behavior: it
downloads directly into that checkpoint directory, overriding the list.

## Recipe catalogue compatibility

| SnowLLM version | Default catalogue |
| --- | --- |
| 0.3.13 | `https://snowllm.dev/recipe.json` |
| 0.3.15–0.3.x | `https://snowllm.dev/recipe-v2.json` |
| 0.4.0.dev1+ | `https://snowllm.dev/recipe-v3.json` |

A v3 recipe can set a minimum SnowLLM version, such as `"requires": "0.4.1"`, on a model, variant, draft method, preset or legacy alias. Each configuration inherits the highest minimum that applies to it. If only one draft method needs a newer client, set `requires` on its entry in `specs`. With the generated online catalogue, older clients can show the required upgrade for that configuration and continue to use compatible entries.

Version 0.3.15 automatically switches saved default URLs to the new catalogue; custom URLs are preserved. On older clients, run `snowllm recipes --refresh` to clear catalogue errors caused by cached data.

A future release will remove compatibility with 0.3.13 and earlier. Upgrade to 0.3.15 or later.

## Overrides

Highest priority first:

| Setting | Precedence |
| --- | --- |
| Model roots | `--models-dir` / `--models-dirs` → `SNOWLLM_MODEL_DIRS` → `SNOWLLM_MODELS` → JSON `models_dirs` → JSON `models_dir` → `~/models` |
| Catalogue | `--catalogue` → `SNOWLLM_RECIPES_URL` → JSON `recipes_url` → built-in URL |
| Hugging Face | `HF_ENDPOINT` → JSON `hf_endpoint` → `https://huggingface.co` |
| Kernel library | `SNOWLLM_LIB` → JSON `library_path` → installed `snowllm-kernels` |

`--models-dir` and `--models-dirs` are available on `webui`, `pull` and `recipes` and are mutually exclusive. Put the recipe ID before `--models-dirs` when using `pull`. `--catalogue` is available on standalone `pull`, `recipes` and `pi`. Direct serving reads environment and JSON settings.

## Save settings

In **Settings → Developer settings**, set a Hugging Face mirror for subsequent repository lookups and downloads. Clear the field to restore the default. A token entered here is stored separately beside the configuration file in `config.json.hf-token`. The Web UI shows only whether a token is saved. Leave the field blank to keep it or select **Remove saved token**.

Web UI mirrors receive no token by default. To authorize a trusted mirror, enter its URL and your token, enable **Allow this mirror to receive my HF token** and save. Changing the address requires new authorization. The switch shares only the token entered here. Environment and cached credentials still follow the existing `HF_ENDPOINT` environment setting.

Add one or more HTTP(S) URLs or JSON paths on the machine running SnowLLM. Each source can be a recipe catalogue or a single v3 model definition. The list is saved in `recipe_sources`. Give a source an optional display name or leave the name blank to show its URL or file path in the menus. Renaming a source keeps its address unchanged. Choosing an official or custom source in Models or the load dialog updates the service's `recipes_url`. Removing the active custom source restores the official catalogue. The official catalogue, bundled recipes (`b/`) and local recipes (`local/`) are always available in the list.

Use Web UI Settings or, with the daemon running:

```sh
snowllm webui config --models-dir ~/models
snowllm webui config --models-dirs ~/models /mnt/model-archive
snowllm webui config --recipes-url https://example.com/recipes.json
snowllm webui config --library-path /path/to/build/lib/libsnowllm.so
snowllm webui config --library-path ""
```

Changes apply to future loads and downloads. Files are not moved; a library change requires another model load. Empty `recipes_url` or `library_path` removes the saved override. CLI/environment overrides still take precedence. Restart the daemon after editing JSON manually.

## Environment variables

| Variable | Purpose |
| --- | --- |
| `SNOWLLM_CONFIG` | Configuration file. |
| `SNOWLLM_API_KEY` | Inference API key for the server and `snowllm bench context`. |
| `SNOWLLM_ADMIN_API_KEY` | Management API key for the Web UI server and management CLI commands. |
| `SNOWLLM_MODELS` | Model root. |
| `SNOWLLM_MODEL_DIRS` | Ordered JSON array, for example `'["/models/fast", "/models/archive"]'`. The legacy `SNOWLLM_MODELS` value remains one path. |
| `SNOWLLM_RECIPES_URL` | Catalogue URL or local JSON file. |
| `SNOWLLM_LIB` | Kernel library override. |
| `SNOWLLM_NO_UPDATE_CHECK` | Set to `1` to disable startup update checks. |
| `SNOWLLM_NO_USAGE_STATS` | Set to `1` before service startup to disable [usage telemetry](./telemetry). |
| `DO_NOT_TRACK` | Set to `1` before service startup to disable usage telemetry. |
| `HF_ENDPOINT` | Hugging Face endpoint or mirror; download credentials are sent to this host. |
| `HF_TOKEN` | Download token; also falls back to `HUGGING_FACE_HUB_TOKEN` and the saved HF token. |
| `SNOWLLM_HOME` | Installer directory; defaults to `$XDG_DATA_HOME/snowllm` or `~/.local/share/snowllm`. |
| `SNOWLLM_BIN_DIR` | Installer command directory; defaults to `$XDG_BIN_HOME` or `~/.local/bin`. |
| `SNOWLLM_PYTHON` | Interpreter used by the installer. |

## Decode scheduling {#decode-scheduling}

Level 0 is the default. For eligible single requests, the GPU selects the next graph and decides when to stop. Concurrent requests, complex constraints and unsupported models use host scheduling.

| Level | Platform | Graph submission |
| --- | --- | --- |
| `0` / `hip` | Windows, Linux | CPU via HIP |
| `1` / `snowrt_host` | Native Linux | CPU via SnowRT |
| `2` / `snowrt_device` | Native Linux | GPU via SnowRT across decode steps |

Choose a level in **Settings → Experimental settings → Decode scheduling** in the Web UI. Save, unload all models and reload them. Setting `SNOWLLM_GRAPH_BACKEND` before startup overrides the Web UI. Use `off` to restore host scheduling.

Linux x86-64 installations include [SnowRT](https://pypi.org/project/snowrt/). Experimental Levels 1 and 2 require HSA interrupts, enabled by default. Level 2 also requires GPU access to the queue doorbell. For a custom SnowRT build, set `SNOWLLM_SNOWRT_LIB` to the absolute path of `libsnowrt.so`.

Check whether `models[].engine.accounting.device_decode_starts` in `GET /health` increases after a single request to confirm that the GPU scheduled successive steps.

## Update checks

Services check for updates once in the background after startup. Set `SNOWLLM_NO_UPDATE_CHECK=1` to disable startup checks.

- Native installations use pip in the current Python environment for version checks and release notes, following its index, mirror, proxy and authentication settings.
- The [Sandbox launcher](../guides/sandbox) checks PyPI for launcher updates. Upgrade the launcher with pip. The next launch synchronizes the managed Runtime to the bundled version, even when update notifications are off. If you set `SNOWLLM_RUNTIME`, keep SnowLLM in that environment at the exact Sandbox version.
