# SnowLLM Sandbox {#snowllm-sandbox}

AI-assisted code review can uncover software vulnerabilities faster. SnowLLM provides a lightweight sandbox to limit the impact on the host if someone exploits a vulnerability or compromises the software supply chain.

The **launcher** (`snowllm-sandbox`) runs on the host. The **Runtime** (`snowllm`) and its dependencies run inside the sandbox with limited access to host files. The Runtime has read-only access to model directories and no direct internet access.

## Install and start {#install}

Use a dedicated, writable Python 3.10–3.14 environment with pip and venv. Both the native and Sandbox packages provide the `snowllm` command. Install them in separate environments. Check the [supported AMD APU targets](../getting-started/installation#choose-your-apu-target).

- **Linux x86_64** requires Bubblewrap (`bwrap`) and unprivileged user namespaces.
- **Windows 11 x64** — We recommend enabling [long paths](./windows-pagefile#long-paths). The first launch may take longer while the launcher grants the AppContainer sandbox read and execute permissions on the Runtime directory. Later launches reuse these permissions.

Install the launcher and start the [Web UI](../webui).

```sh
python -m pip install snowllm-sandbox
snowllm webui
```

The first command installs the launcher and a bundled SnowLLM wheel of the same version. On first use, the launcher detects the GPU and installs the Runtime and its dependencies. This can download several GiB. The Web UI opens after validation. Commands such as `snowllm recipes`, `snowllm pull` and `snowllm status` work without initializing a Runtime.

For unattended setup, run `snowllm-sandbox install` in advance. If the launcher detects multiple GPUs or cannot identify a supported target, specify one explicitly, for example `snowllm-sandbox install --target gfx1103` for a Radeon 780M.

## Updates and maintenance {#runtime}

Stop any running service before updating. Run `python -m pip install -U snowllm-sandbox` in the same Python environment. The next command that needs the Runtime synchronizes it in place. Unchanged dependencies, including PyTorch and ROCm, can be reused. Use `snowllm-sandbox install` to synchronize immediately.

| Task | Command |
| --- | --- |
| Show Runtime status, versions, directory and disk usage | `snowllm-sandbox info` or `snowllm-sandbox` |
| Use a specific release | `python -m pip install snowllm-sandbox==VERSION` |
| Rebuild after an interrupted installation or a Python ABI change | `snowllm-sandbox install --force` |

Replace `VERSION` with a release that bundles its Runtime. Use separate Python environments for simultaneous versions. In-place updates keep no rollback copy. The launcher refuses to modify a Runtime in use.

### Uninstall {#uninstall}

Run `snowllm-sandbox uninstall` to remove the managed Runtime. Confirm the displayed path or pass `--yes` for non-interactive use. Model files, settings, local recipes and the download cache remain in place. To remove the launcher as well, run `python -m pip uninstall snowllm-sandbox` **after** removing the Runtime. Running pip alone leaves the Runtime on disk.

## Model directories and settings {#storage}

Sandbox and the native Web UI share the host configuration and model directories by default. Downloads go to the first directory. SnowLLM searches all configured directories when loading. Restart Sandbox after changing them.

| Default location | Linux | Windows |
| --- | --- | --- |
| Host configuration | `~/.config/snowllm/config.json` | `%APPDATA%\SnowLLM\config.json` |
| Models | `~/models` | `%USERPROFILE%\models` |
| Web UI data and pip cache | `~/.local/share/snowllm/sandbox` | `%LOCALAPPDATA%\SnowLLM\sandbox` |

The Runtime lives in `site-packages/.snowllm/venv` in the launcher's Python environment. The separate data directory above holds `pip-cache/`, Web UI settings, logs, resource history and local recipes in `webui/recipes/`. If you set `SNOWLLM_RUNTIME` to an environment you manage, its SnowLLM version must match the Sandbox version exactly. Sandbox never updates that environment.

Set `SNOWLLM_SANDBOX_HOME` or pass `--runtime-dir DIR` consistently to override both storage locations. See the [configuration reference](../reference/configuration).

## What the sandbox isolates {#isolation}

- The launcher installs each Runtime in its own environment. Download processes can access the network. Build and installation steps run offline.
- The Runtime can access the GPU devices it needs for inference. Sandbox applies no CPU, GPU, disk or memory quotas by default. To limit memory for each process tree, set `SNOWLLM_SANDBOX_MEMORY_MIB`.

For details on process communication and trust boundaries, see [Sandbox architecture](../development/sandbox).
