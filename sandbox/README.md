# SnowLLM Sandbox

`snowllm-sandbox` is an optional launcher for the regular `snowllm` Runtime. It uses the Python standard library and has no Python package dependencies. The regular `snowllm` command and installation stay available independently.

## Installation

Use a clean CPython 3.10–3.14 environment with pip and venv. On Linux install Bubblewrap (`bwrap`) and enable unprivileged user namespaces. On 64-bit Windows the experimental backend uses AppContainer and NTFS permissions. No Docker service is required. A backend error stops the launch.

```sh
python -m pip install snowllm-sandbox==0.1.0.dev2
snowllm-sandbox recipes --bundle
snowllm-sandbox webui --models-dir ./models --enable-auth
```

Sandbox `0.1.0.dev2` uses SnowLLM `0.4.8.dev5` by default. To keep using an existing `0.4.8.dev4` Runtime, pass `--runtime-version 0.4.8.dev4` when starting the launcher.

The terminal prints the key file locations. Open http://127.0.0.1:8001/ and sign in as `snowllm` with the management key. Download a model and load it from the Web UI. Use the separate inference key for http://127.0.0.1:8000/v1. Use separate `SNOWLLM_ADMIN_API_KEY` and `SNOWLLM_API_KEY` values or key files if you supply your own.

## Listener addresses

| Launcher listener | Options | Default |
| --- | --- | --- |
| Inference API for direct serving and Web UI | `--host`, `--port` | `127.0.0.1:8000` |
| Web UI and management API | `--admin-host`, `--admin-port` | `127.0.0.1:8001` |

Use different ports for the two listeners. The launcher binds these addresses on the host and forwards requests over pipes. Inside the sandbox both services bind to `127.0.0.1`. Linux reuses the port numbers in a separate network namespace. Windows selects separate internal ports.

For example, to offer inference on all IPv4 interfaces while keeping management local, run

```sh
snowllm-sandbox webui --host 0.0.0.0 --port 9000 --admin-host 127.0.0.1 --admin-port 9001 --enable-auth
snowllm-sandbox status --admin-host 127.0.0.1 --admin-port 9001 --admin-api-key-file PATH_TO_MANAGEMENT_KEY
```

Run the second command in another terminal using the printed management key path. Management commands also accept `--port` as an alias for `--admin-port`. The launcher warns when either listener binds to a non-loopback address without authentication. Anyone who can reach an unauthenticated management listener can download, load and unload models. Use `--enable-webui-auth` for management, `--enable-api-auth` for inference or `--enable-auth` for both. Use a trusted network or a secure tunnel for remote access. The launcher serves plain HTTP.

## CLI routing

| Command after `snowllm-sandbox` | Handler |
| --- | --- |
| `install`, `upgrade` | Terminal only. Provision a new private Runtime. |
| `recipes`, `pull` | Host. No Runtime required. |
| `webui` | Host serves the packaged UI and download endpoints. It forwards the other management requests to the isolated daemon. |
| `status`, `load`, `unload`, `default`, `webui logs`, `webui pull` | Local clients of the running management listener. Supply `--admin-api-key-file` or the management key environment variable when authenticated. |
| `MODEL [options]`, other commands | Run `snowllm` inside isolation. Forward the inference listener for direct serving. Windows allocates a separate internal port. |
| `-- ARGS...` | Pass arguments directly to isolated `snowllm` without opening listeners. |

For direct serving, download first. Use the same model roots across commands. By default the launcher uses the native model directory settings, falling back to `~/models`. Set `SNOWLLM_MODELS` or a JSON list in `SNOWLLM_MODEL_DIRS` to select dedicated directories. Downloads go to the first one. Use absolute paths for local checkpoints inside those roots. The sandbox has its own working directory.

```sh
snowllm-sandbox pull b/qwen3.8-flash-next-iq4-xs
snowllm-sandbox b/qwen3.8-flash-next-iq4-xs --port 8000
snowllm-sandbox -- --version
```

With the Web UI running you can also use `snowllm-sandbox load MODEL -- OPTIONS` in a second terminal. Options after the separator go to the model worker. The Web UI starts with the bundled catalogue unless you specify a trusted source with `--catalogue`, `SNOWLLM_RECIPES_URL` or the native configuration. Refresh fetches the configured or default catalogue. The browser submits a recipe ID. The host resolves its files, verifies available checksums, and owns progress, cancellation and resume. Local recipes, directory browsing and settings use the Runtime's own management API.

## Files visible in the Web UI

The directory picker shows the sandbox filesystem. For example, mounting `/srv/models` lets you browse its contents and move up to `/srv`. Other host folders there remain invisible unless mounted separately. Use `--models-dirs` at startup to expose multiple model directories. These mounts are read-only. The Runtime reports filesystem errors when an operation such as model deletion requires write access.

The Runtime keeps its settings, local recipes, logs and resource history in a private writable `webui/` directory under the managed Runtime directory. The resource history switch and saved samples survive restarts. This directory is shared across Runtime versions in the same installation. Keep it separate from model files, credentials and the launcher's own configuration. Treat its contents as untrusted Runtime data.

Settings saved in the browser apply inside the sandbox. Startup overrides for model roots and the catalogue still take precedence. Saving a path cannot mount new host directories. Local recipes can use files visible to the Runtime. Online repository lookups from the editor require network access and will fail in the offline Runtime. Use the launcher's catalogue downloads or provide local files.

## Runtime lifecycle

Run `snowllm-sandbox --help` to see the default SnowLLM version. Before launch, the launcher runs the Runtime's version command inside the sandbox with no model directories or catalogue mounted. The version identifies the running application. It does not authenticate the installed files.

If the Runtime is missing, cannot be verified or reports a different version, an interactive terminal offers to install a new environment and continue. The prompt shows the version, target and directory. Press Enter to decline. Without an interactive terminal, startup stops and prints an installation command. For unattended use or hardware other than the default `gfx1151`, run `snowllm-sandbox install --target gfx1151` first with the appropriate target.

Use `--runtime-version` for an exact SnowLLM release and `--runtime-dir` for the directory that holds managed environments. Both options apply to the current command. Repeat them on subsequent launches to keep using the same selection.

```sh
snowllm-sandbox install --target gfx1151 --runtime-version 0.4.8.dev4 --runtime-dir ./runtimes
snowllm-sandbox --runtime-version 0.4.8.dev4 --runtime-dir ./runtimes -- --version
snowllm-sandbox webui --runtime-version 0.4.8.dev4 --runtime-dir ./runtimes --enable-auth
```

The same options work with `upgrade` and direct model serving. Put them before the `--` separator. Arguments after it go to the Runtime. `snowllm-sandbox --version` prints only the launcher's version. Changing the Runtime leaves the launcher's Web UI and bundled catalogue unchanged.

Each installation step runs in a sandbox. The launcher creates a fresh venv offline. Only the download steps get network access. AMD publishes `rocm` 7.14.0 as a source archive. The downloader checks its pinned SHA-256 digest, then a separate offline process builds the wheel without access to the pip cache or pip configuration. All other packages require compatible wheels.

AMD packages use the AMD index. For SnowLLM and its dependencies, the downloader uses PyPI or your configured mirror. It reads one configuration file, preferring `PIP_CONFIG_FILE`, then the environment, user and system pip configurations in that order. Linux mounts the file read-only. Windows uses a temporary read-only copy of `pip.ini`. The downloader can read any credentials in that file. Use a dedicated configuration if needed. The installer keeps its own `pip-cache` under the managed Runtime directory.

Run `snowllm-sandbox upgrade --target gfx1151` to create a fresh environment for the launcher's default version. This requires compatible wheels for your platform.

For an unpublished build or an offline machine, provide a directory with one complete, resolved set of compatible wheels including SnowLLM, kernels, PyTorch and all dependencies. An optional trusted `sha256sum` manifest must cover every wheel by filename.

```sh
snowllm-sandbox install --wheelhouse ./wheels --sha256 ./SHA256SUMS
```

Wheel installation, `pip check` and `snowllm --version` run offline in separate sandbox processes. The launcher switches the `active` file only after validation, including an exact version match for offline installs. Previous environments remain for running sessions. Remove unused versions manually when all sessions have stopped.

The default state directory is `~/.local/share/snowllm/sandbox` (honoring `XDG_DATA_HOME`) or `%LOCALAPPDATA%\SnowLLM\sandbox`. Override it with `SNOWLLM_SANDBOX_HOME`. To use an existing venv built with the same base interpreter, set `SNOWLLM_RUNTIME` to that venv. The launcher checks its version inside the sandbox and never upgrades it. An explicit `--runtime-dir` takes precedence over both environment variables and selects managed installation.

## Runtime memory limit

Set `SNOWLLM_SANDBOX_MEMORY_MIB` to a positive integer in MiB before starting the launcher to cap each sandboxed process tree, including sandboxed installation steps. By default the launcher adds no memory quota. Choose a limit that covers the interpreter, libraries, metadata, host weights, caches, workspaces and temporary allocations. The engine's `--max-host-mem` controls host offload planning separately. The launcher, host downloads, other sandbox instances and GPU memory have separate resource usage.

* Linux needs a user systemd manager, `systemd-run` with `--expand-environment=no`, and a delegated cgroup v2 memory controller. The launcher creates a separate user scope and checks `memory.max` and `memory.swap.max=0` before executing Bubblewrap. This scope can be outside the launcher's own cgroup. Leave the option unset when a supervisor already limits the entire launcher tree and must retain control of that tree.
* Windows sets and checks the Job Object limit on total committed memory across the AppContainer process tree before creating the child.
* If the requested limit cannot be applied, startup fails. Exceeding the limit can cause allocation failures or terminate a worker. Set `SNOWLLM_TEST_SYSTEMD_SCOPE=1` when running the sandbox tests to exercise the Linux scope with a small CPU fixture.

## GGUF discovery and parsing

The host checks filenames and the presence of up to 256 parts. Inventory status does not validate the contents. Downloads can hash the file bytes. Only the Runtime parses GGUF metadata, so update the Runtime as well as the launcher to get both protections.

The reader limits each GGUF checkpoint across all its shards to 64 MiB of encoded header fields, 65,536 metadata pairs, 131,072 tensor descriptors and 4,194,304 array elements including nested elements. It accepts up to eight array levels, 8 MiB per string value and 1,024 bytes per key or tensor name. Decoded Python objects can use more memory than their encoded fields.

Before loading weights, the reader checks one to four positive dimensions, complete quantization blocks per row, signed 64-bit sizes and offsets, alignment, non-overlapping tensor ranges and file bounds. Each ordinary shard has its own payload. Byte-range parts share a single logical payload with the header in the first part. Checkpoints outside these limits are rejected.

## Security boundary

* The host follows HTTP(S) redirects and repository pagination across origins, including private mirrors and CDNs. Choose trusted catalogue sources and mirrors. Only the configured Hugging Face origin (scheme, hostname and port) receives the HF token. File URLs stay in the host catalogue. The Runtime receives a snapshot with file identifiers and checksums. Use private model directories with no concurrent untrusted writers. Linked model directories and junctions are not valid download destinations.
* The launcher checks resolved paths before sharing them. Keep the host configuration, management key, Hugging Face credentials, original catalogue and its cache outside the Runtime and model directories. Hard-linked management and Hugging Face credentials are rejected because a second name may be inside a shared directory. The launcher still passes a private copy of the inference key to the Runtime.
* The launcher limits each listener to 32 concurrent connections. A socket write that blocks for one second closes that channel. Each pipe frame has a one-second deadline including the wait for the writer. A timeout closes all channels and ends the Runtime session because a partial frame would corrupt the shared stream. This deadline does not limit inference time between frames.
* Metadata JSON is limited to 16 MiB per document. The management listener limits JSON requests to 1 MiB, or 64 MiB for chat completions. The launcher filters control characters from interactive Runtime output. Redirected output is raw.
* Trust the launcher, its Python installation, OS, package indexes, catalogue sources and model directory ownership. Use a dedicated launcher environment to avoid unrelated Python startup hooks. Keep credentials and unrelated files out of mounted directories. Do not activate the Runtime venv on the host.
* Bubblewrap isolates the process tree and filesystem. Only package downloads share the host network. The Runtime sees loopback, system binaries and libraries, a temporary home, read-only Runtime, recipe snapshot and model roots. GPU runs also expose system device information, ROCm when installed, KFD and AMD render nodes. The private Runtime is writable during installation. `SNOWLLM_SANDBOX_CPU=1` omits GPU mounts for Linux tests.
* Windows creates a fresh AppContainer profile for each process, grants internetClient only for package downloads, applies temporary access grants with `icacls`, and places the process tree in a kill-on-close job. The process tree uses a private desktop so Python DLLs can initialize in a non-interactive SSH session. Normal shutdown removes the grants and profile. A forced launcher termination may leave a profile or stale ACL entries. Windows still permits access to resources already available to AppContainers. Verify loopback inside the container, device access and permissions on the target machine before relying on this experimental backend.
* The host opens channels over anonymous pipes to the guest listeners. The guest cannot request outbound connections through this bridge. The management key and Hugging Face credentials stay on the host. The inference service receives its own key. The host serves packaged static assets and handles catalogue downloads. Other `/daemon/` requests go to the installed Runtime. Runtime installation is a terminal operation.
* The host samples health counters for best-effort usage telemetry. It sends only the session, platform, version, uptime, sampled load count, recognized model class, GPU architecture and token counts. Short sessions or model switches between samples can be missed. Set `SNOWLLM_NO_USAGE_STATS=1`, `DO_NOT_TRACK=1` or use the native `do_not_track` file to disable telemetry. The guest is an untrusted source of counters.
* The launcher imposes no CPU, GPU or disk quotas. The Runtime memory limit is optional. The kernel, GPU driver and client handling of inference responses remain part of the security boundary.

## Build and test

The launcher sources live in `src/snowllm_sandbox/`. Build from the repository root with `python -m pip wheel --no-deps ./sandbox`. The build backend packages the launcher with its shared Python modules, catalogue and static Web UI. The resulting source distribution builds independently. The two wheels own different files.

Review `src/snowllm_sandbox/` and `src/snowllm_common/` for the launcher Python code. The `COMMON` allowlist in `sandbox/backend.py` selects modules from `src/snowllm_common/`. Both wheels place these modules under their own package name, so neither requires a separate common distribution. The native package also looks in the shared directory when run from a checkout.

The launcher uses `hub/recipes.py` for catalogue and download operations and `hub/recipe_cli.py` for the terminal interface. It checks download paths and allowed recipe fields. Only the Runtime includes `hub/serving.py`, `limits.py` and `weight_map.py`. A custom recipe with invalid memory or placement settings can download successfully and fail validation when the Runtime reads it.

Run `python tests/test_sandbox.py` with setuptools, wheel and pip available. It builds from the source distribution and uses a local CPU fixture for isolation, installation, failed upgrades, CLI forwarding and Web UI downloads. The runtime integration test requires Bubblewrap on Linux or a Windows host.

On Windows 11 build 26300 with Python 3.12, the AppContainer checks passed over SSH on a Radeon 780M (gfx1103). A separate smoke test used the SnowLLM daemon, local HTTP downloads and authenticated loopback listeners. Interactive desktop sessions remain unverified.

On Ubuntu 26.04.1 with Python 3.14 and Bubblewrap 0.11.1, the sandbox detected a Radeon 8060S (gfx1151). Only the loopback interface was visible inside the network namespace.

On both systems, `snowllm-sandbox "b/lfm2.5-8b-a1b:q4-k-m-dspark"` served LFM2.5-8B-A1B with local weights and a prepared Runtime (SnowLLM 0.4.7, snowllm-kernels 0.4.4, PyTorch 2.12.0+rocm7.14.0). The bundled recipe used an 8192-token context, one request at a time and no weight offload. A short request through the forwarded `/v1/chat/completions` endpoint returned the correct answer with `finish_reason=stop`. Allow enough output tokens for both reasoning and the final answer.
