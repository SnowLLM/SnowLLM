# SnowLLM Sandbox

Run [SnowLLM](https://snowllm.dev/) in an isolated Python environment on Linux or Windows. The **launcher** (`snowllm-sandbox`) handles downloads and listens for requests on the host. The **Runtime** (`snowllm`) loads models and runs inference inside the sandbox without direct internet access.

The launcher uses only the Python standard library. Each Runtime has its own environment for SnowLLM, kernels, PyTorch and other dependencies.

[User guide](https://snowllm.dev/docs/guides/sandbox) · [中文指南](https://snowllm.dev/docs/zh/guides/sandbox) · [Supported APUs](https://snowllm.dev/docs/getting-started/installation#choose-your-apu-target)

## Quick start

Use a dedicated CPython 3.10–3.14 environment with pip and venv.

- **Linux x86_64** requires Bubblewrap (`bwrap`) and unprivileged user namespaces.
- **Windows 11 x64** uses AppContainer. Check [long path support](https://snowllm.dev/docs/guides/windows-pagefile#long-paths) before installation. The first launch can take longer while the launcher grants the sandbox read and execute permissions on the Runtime directory. Later launches reuse these permissions.

```sh
python -m pip install snowllm-sandbox
snowllm-sandbox webui
```

On first launch, check the proposed Runtime version, GPU target and directory. Enter `y` to install and continue, or press Enter to cancel. For unattended setup, run `snowllm-sandbox install` before starting the Web UI.

Run `snowllm-sandbox` to see the available commands, Sandbox ABI and active Runtime. Use `snowllm-sandbox --help` to skip the Runtime check.

## Manage Runtime versions

Once the service starts, the launcher checks PyPI for its own updates and the SnowLLM index for compatible managed Runtimes in the background. The terminal and Web UI show available versions and upgrade commands. Set `SNOWLLM_NO_UPDATE_CHECK=1` to disable startup checks.

The Sandbox ABI identifies the interface shared by the launcher and Runtime. The launcher checks that interface inside the sandbox before selecting a Runtime. Checking an installed version works offline and does not give the probe access to model directories or the recipe catalogue.

| Task | Command |
| --- | --- |
| Show the launcher version | `snowllm-sandbox --version` |
| Show the active Runtime version | `snowllm-sandbox -- --version` |
| Install a compatible Runtime | `snowllm-sandbox install` |
| Upgrade the Runtime | `snowllm-sandbox upgrade` |
| Include development releases | `snowllm-sandbox upgrade --pre` |
| Install or switch to a specific version | `snowllm-sandbox install --runtime-version VERSION` |
| Try a version for one launch | `snowllm-sandbox webui --runtime-version VERSION` |
| Reinstall the active version | `snowllm-sandbox install --force` |
| Remove the active version | `snowllm-sandbox uninstall` |
| Remove a specific version | `snowllm-sandbox uninstall --runtime-version VERSION` |

Replace `VERSION` with an exact release number. Use `--runtime-dir DIR` on each command to select a different managed directory.

### Select a release

By default, `install` and `upgrade` select the latest stable release for the launcher's ABI from [runtime-index.json](https://snowllm.dev/runtime-index.json). If that ABI has only development releases, a development launcher can select one by default. The index supplies version numbers only. Packages come from the configured package sources.

Automatic selection refuses downgrades. To roll back or bypass the index, specify `--runtime-version VERSION`. The launcher reuses an installed version if the target matches and validation succeeds. Otherwise, a new version gets its own directory. Installation updates the active selection only after validation. The next launch uses that selection.

### Reinstall or remove a version

Stop services using that version first. To change its GPU target or rebuild a damaged environment, use `install --force` with the desired `--target` and `--runtime-version`. The installer renames the existing directory to `VERSION.bak` and tries to restore it if installation fails. After an interruption, inspect the paths in the recovery instructions before moving any files.

**Uninstall deletes everything in the displayed version directory.** Press Enter to cancel. For non-interactive use, pass `--yes`. Removing the active version clears the selection. You can select another installed version with `install --runtime-version VERSION`.

The launcher, other versions, model storage, Web UI settings, local recipes and pip cache remain in place. Keep personal files outside Runtime directories.

## Serve a model from the terminal

You can list bundled recipes and download weights before installing a Runtime. The `b/` prefix selects a bundled recipe. This example uses the Q4_K_M preset of LFM2.5-8B-A1B with DSpark.

```sh
snowllm-sandbox recipes --bundle
snowllm-sandbox pull b/lfm2.5-8b-a1b:q4-k-m-dspark
snowllm-sandbox b/lfm2.5-8b-a1b:q4-k-m-dspark --port 8000
```

The last command starts a standalone inference server. If the Web UI is already using port 8000, load the model from the Web UI or run `snowllm-sandbox load b/lfm2.5-8b-a1b:q4-k-m-dspark` in another terminal.

| While the Web UI is running | Command |
| --- | --- |
| Check service and model status | `snowllm-sandbox status` |
| Start a download | `snowllm-sandbox webui pull RECIPE` |
| Read download logs | `snowllm-sandbox webui logs --download` |
| Load a model with inference options | `snowllm-sandbox load MODEL -- OPTIONS` |
| Choose the default model | `snowllm-sandbox default MODEL_ID` |
| Unload a model from memory | `snowllm-sandbox unload MODEL_ID` |

Use `snowllm-sandbox -- ARGS` to pass arguments directly to the isolated SnowLLM CLI without opening host listeners.

## Network and authentication

| Service | Default address | Address options | Enable authentication |
| --- | --- | --- | --- |
| Inference API | `127.0.0.1:8000` | `--host`, `--port` | `--enable-api-auth` |
| Web UI and management API | `127.0.0.1:8001` | `--admin-host`, `--admin-port` | `--enable-webui-auth` |

Use separate ports. This example makes inference available on all IPv4 interfaces, keeps management local and enables both keys.

```sh
snowllm-sandbox webui --host 0.0.0.0 --port 18000 --admin-port 18001 --enable-auth
```

The launcher prints the paths to generated key files. Sign in to the Web UI as `snowllm` with the contents of the management key file. Use the separate inference key in API clients. To check status from a second terminal, replace `KEY_FILE` with the management key path.

```sh
snowllm-sandbox status --admin-port 18001 --admin-api-key-file KEY_FILE
```

To supply your own keys, use `--admin-api-key-file` and `--api-key-file`, or set `SNOWLLM_ADMIN_API_KEY` and `SNOWLLM_API_KEY` to distinct values. The launcher serves plain HTTP. Anyone who can reach an unauthenticated management listener can change settings, download weights and load or unload models.

## Models, recipes and settings

Sandbox and the native Web UI share the host configuration and model directories by default. Downloads go to the first model directory. SnowLLM searches all configured directories when loading.

| Location | Linux default | Windows default |
| --- | --- | --- |
| Host configuration | `~/.config/snowllm/config.json` | `%APPDATA%\SnowLLM\config.json` |
| Models | `~/models` | `%USERPROFILE%\models` |
| Managed directory | `~/.local/share/snowllm/sandbox` | `%LOCALAPPDATA%\SnowLLM\sandbox` |

- **Models.** Use `--models-dir DIR` or `--models-dirs DIR1 DIR2` on Web UI startup. For multiple commands, set `SNOWLLM_MODELS` to one directory or `SNOWLLM_MODEL_DIRS` to a JSON array of paths. Restart Sandbox after changing directories. The file picker shows the sandbox filesystem. The Runtime can read mounted models. To delete weight files, use the host.
- **Runtime data.** Set `SNOWLLM_SANDBOX_HOME` to change the managed directory. On Linux the default honors `XDG_DATA_HOME`. Each managed directory has a shared `webui/` folder for Runtime settings, logs and resource history. Local recipes are stored in `webui/recipes/`, separately from native recipes.
- **External environments.** Set `SNOWLLM_RUNTIME` to an existing venv built with the same base interpreter. The launcher checks compatibility inside the sandbox. You maintain this environment yourself. An explicit `--runtime-dir` selects managed environments instead.

### Custom models

Under **Settings → Developer settings**, add a remote recipe catalogue or the absolute path to a JSON file on the host. You can give each source a display name. For the default catalogue, the launcher can fall back to its cache, locally installed recipes and bundled recipes if the network is unavailable.

- **Remote weights.** Add the JSON as a recipe source, select it under **Models**, then download the desired preset. The launcher handles network access. The recipe editor can inspect Hugging Face repositories by passing a read-only metadata snapshot to the offline Runtime.
- **Local weights.** Mount the directory containing the weights. Use **Models → Create recipe** or **Import JSON**. Check that each path in the recipe is visible inside the sandbox. A `local/` recipe runs in the offline Runtime and cannot fetch missing files from the internet.

See the [Occamy and MedGemma examples](https://snowllm.dev/docs/guides/custom-models) for downloadable recipes.

The Hugging Face endpoint and recipe sources are shared with the native Web UI. To authorize a mirror in the Web UI, enter the token and enable **Allow this mirror to receive my HF token**. Changing the mirror requires new authorization. Environment and cached credentials follow `HF_ENDPOINT`. See [configuration precedence](https://snowllm.dev/docs/reference/configuration#overrides).

## Installation details

The installer detects the GPU target. If it finds several targets or cannot identify one, specify yours explicitly. For a Radeon 780M, use `snowllm-sandbox install --target gfx1103`. Run `snowllm-sandbox install --help` for supported targets.

AMD packages come from the AMD index. SnowLLM and its dependencies use PyPI or your configured mirror. The downloader uses `PIP_CONFIG_FILE` if set. Otherwise, it takes the first configuration it finds in the Python environment, user directory or system directory, in that order. Linux mounts the file read-only. Windows supplies a temporary read-only copy of `pip.ini`. The downloader can read credentials in that file. Its cache lives in `pip-cache/` under the managed directory.

Only package download steps have network access during installation. The installer verifies the pinned digest of the ROCm source archive before building it offline, without access to the pip cache or configuration. Other packages require wheels. Wheel installation, the version probe and `pip check` run in separate offline processes.

### Offline installation

Prepare a directory with one complete set of wheels for your Python version, platform and GPU. Include SnowLLM, kernels, PyTorch and all dependencies.

```sh
snowllm-sandbox install --wheelhouse ./wheels --sha256 ./SHA256SUMS
```

The installer infers the Runtime version from the SnowLLM wheel filename and skips GPU detection and the online index. The optional `sha256sum` manifest must cover every wheel by filename. Use a manifest from a trusted source. The version and ABI checks establish compatibility only.

## Isolation and permissions

The launcher runs on the host. The Runtime and downloaded packages run inside isolation. If the isolation backend fails, startup stops. Keep the launcher in a dedicated environment and never activate a managed Runtime on the host.

| Component | Access |
| --- | --- |
| Launcher | Host listeners, shared settings, credentials, catalogue and model downloads |
| Offline metadata parser | Launcher code, Python standard library and supplied metadata, without model directories or HF credentials |
| Inference Runtime | GPU devices, read-only model directories and recipe snapshots, a writable Web UI state directory and the inference key |

Keep the management key, Hugging Face credentials, host configuration and catalogue files outside model and Runtime directories. Use private download directories without untrusted concurrent writers. The launcher rejects linked model directories and hard-linked management or Hugging Face credentials. Treat Runtime output and writable Web UI state as untrusted.

On Linux, Bubblewrap creates a separate network namespace with loopback. On Windows, each process tree runs in an AppContainer. Read and execute permissions for the Runtime and base Python installation persist across launches. Temporary grants cover model reads and Web UI state writes. Forced termination can leave temporary grants or profiles behind. Windows resources already available to AppContainers may remain accessible.

The launcher forwards requests to the guest services over pipes. The guest cannot use this bridge to open arbitrary outbound connections. Isolation still depends on the operating system, GPU driver and how clients handle model output.

### Files and requests

- An offline parser expands external recipes and selects files from repository listings. The launcher checks the returned entries and their destinations before downloading. It verifies available checksums. Only the Runtime parses GGUF headers, so a completed download can still fail validation at load time.
- Catalogue and weight downloads can follow redirects to other origins. The launcher strips authorization on cross-origin redirects. Repository pagination stays on the same origin and path. The recipe editor accepts redirects to the requested metadata path or its Hugging Face resolve-cache equivalent on the same origin.
- Metadata is limited to 16 MiB per document or parser reply and 64 MiB per repository listing. The management service accepts JSON requests up to 1 MiB, or 64 MiB for chat completions.
- Each listener accepts up to 32 concurrent connections. A stalled socket write closes that channel after one second. A pipe write timeout ends the session. These deadlines apply to writes, so inference can take longer between responses.

### Resource limits

Sandbox sets no CPU, GPU, disk or memory quotas by default. Set `SNOWLLM_SANDBOX_MEMORY_MIB` to a positive integer to limit memory for each sandboxed process tree, including installation steps. The engine's `--max-host-mem` separately controls host weight placement.

- Linux requires a user systemd manager, a delegated cgroup v2 memory controller and `systemd-run` with `--expand-environment=no`. Each process tree uses a separate scope with swap disabled. If a supervisor already manages the memory limit, leave this setting unset to retain its scope.
- Windows applies a Job Object limit to the total committed memory of the process tree.

Startup fails if the requested limit cannot be applied. Exceeding it can cause allocation failures or terminate a worker.

### Usage statistics

The launcher samples Runtime counters and reports a session ID, platform, Runtime version, uptime, load count, recognized model class, GPU architecture and token counts. Set `SNOWLLM_NO_USAGE_STATS=1` or `DO_NOT_TRACK=1` to opt out. The host also honors the native `do_not_track` file.

## Review, build and test

Review the launcher in `src/snowllm_sandbox/` and the shared modules selected by `sandbox/backend.py` from `src/snowllm_common/`. The launcher wheel contains its own copies of these modules, the Web UI assets and bundled recipes.

From the repository root, with pip, setuptools and wheel installed, run

```sh
python -m pip wheel --no-deps ./sandbox
python tests/test_sandbox.py
```

The tests build the launcher from its source distribution and use small CPU fixtures to exercise installation, upgrades, removal, CLI forwarding and Web UI downloads. Isolation tests require Bubblewrap on Linux or AppContainer on Windows.
