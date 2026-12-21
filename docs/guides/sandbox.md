# SnowLLM Sandbox {#snowllm-sandbox}

AI-assisted code review can uncover software vulnerabilities faster. SnowLLM provides a lightweight sandbox to limit the impact on the host if someone exploits a vulnerability or compromises the software supply chain.

The **launcher** (`snowllm-sandbox`) runs on the host. The **Runtime** (`snowllm`) and its dependencies run inside the sandbox with limited access to host files. The Runtime has read-only access to model directories and no direct internet access.

## Install and start {#install}

Use a dedicated Python 3.10–3.14 environment with pip and venv. Check the [supported AMD APU targets](../getting-started/installation#choose-your-apu-target).

- **Linux x86_64** requires Bubblewrap (`bwrap`) and unprivileged user namespaces.
- **Windows 11 x64** — We recommend enabling [long paths](./windows-pagefile#long-paths). The first launch may take longer while the launcher grants the AppContainer sandbox read and execute permissions on the Runtime directory. Later launches reuse these permissions.

Install the launcher and start the [Web UI](../webui).

```sh
python -m pip install snowllm-sandbox
snowllm-sandbox webui
```

On first launch, the terminal shows the proposed Runtime version, GPU target and installation directory. Enter `y` to install and continue.

::: tip Check your launcher
Run `snowllm-sandbox` to see available commands, the Sandbox ABI and the active Runtime. The version selection and removal instructions below apply to launchers that list `uninstall`. For earlier releases, check `snowllm-sandbox --help`.
:::

For unattended setup, run `snowllm-sandbox install` first. If the launcher detects multiple GPU targets or cannot identify a supported GPU, specify the target manually. For example, use `snowllm-sandbox install --target gfx1103` for the Radeon 780M.

## Upgrade or switch Runtimes {#runtime}

The launcher prefers the latest compatible stable release. Upgrades and version switches take effect on the next launch.

| Task | Command |
| --- | --- |
| Upgrade the Runtime | `snowllm-sandbox upgrade` |
| Install, switch or roll back to a version | `snowllm-sandbox install --runtime-version VERSION` |
| Use a version for one launch | `snowllm-sandbox webui --runtime-version VERSION` |
| Reinstall the active version | `snowllm-sandbox install --force` |

Replace `VERSION` with the full version number. Before reinstalling, stop any service using that version.

### Uninstall a Runtime {#uninstall}

| Task | Command |
| --- | --- |
| Remove the active version | `snowllm-sandbox uninstall` |
| Remove a specific version | `snowllm-sandbox uninstall --runtime-version VERSION` |

Stop any service using that version first. **Confirming deletes everything in the displayed version directory.** Press Enter to cancel. Non-interactive use requires `--yes`.

The launcher, other Runtimes, model directories, Web UI settings, local recipes and pip cache remain in place. Removing the active version clears the selection. Use `install --runtime-version VERSION` to select another installed version.

## Model directories and settings {#storage}

Sandbox and the native Web UI share the host configuration and model directories by default. Downloads go to the first directory. SnowLLM searches all configured directories when loading. Restart Sandbox after changing them.

| Default location | Linux | Windows |
| --- | --- | --- |
| Host configuration | `~/.config/snowllm/config.json` | `%APPDATA%\SnowLLM\config.json` |
| Models | `~/models` | `%USERPROFILE%\models` |
| Managed Runtimes | `~/.local/share/snowllm/sandbox` | `%LOCALAPPDATA%\SnowLLM\sandbox` |

Within the managed directory, `webui/` holds sandbox settings, logs and resource history. Local recipes live in `webui/recipes/`. All Runtimes in that directory share these files. The native Web UI has its own local recipe directory.

To change the managed directory, set `SNOWLLM_SANDBOX_HOME` or pass `--runtime-dir DIR` on both install and launch commands. See the [configuration reference](../reference/configuration) for other settings.

## What the sandbox isolates {#isolation}

- The launcher installs each Runtime in its own environment. Download processes can access the network. Build and installation steps run offline.
- The Runtime can access the GPU devices it needs for inference. Sandbox applies no CPU, GPU, disk or memory quotas by default. To limit memory for each process tree, set `SNOWLLM_SANDBOX_MEMORY_MIB`.

For details on process communication and trust boundaries, see [Sandbox architecture](../development/sandbox).
