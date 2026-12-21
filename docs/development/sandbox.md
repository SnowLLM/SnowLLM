# Sandbox architecture {#sandbox-architecture}

SnowLLM runs model loading and inference in a sandbox. The launcher uses the operating system’s isolation mechanisms to restrict the Runtime’s access to host files and networks.

- **Linux** uses [Bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`) to create separate mount and network namespaces for the Runtime. The launcher mounts model directories read-only, and the Runtime’s network namespace contains only the loopback interface.
- **Windows** uses [AppContainer](https://learn.microsoft.com/en-us/windows/win32/secauthz/appcontainer-isolation) for process isolation and NTFS permissions for file access. The launcher grants the Runtime read-only access to model directories and leaves internet access disabled.

For installation, upgrades and directory settings, see [Sandbox](../guides/sandbox).

## How the sandbox works {#architecture}

<SandboxArchitecture />

The launcher serves the Web UI and API on the host. It forwards inference requests to the sandboxed Runtime over anonymous pipes. When you download and load a model, the two processes handle different steps.

1. **Download weights.** The launcher uses the host's Hugging Face credentials to download files into the model directory.
2. **Load the model.** The Runtime has read-only access to model directories. It uses the GPU to load weights and run inference. It has no direct internet access.
3. **Return results.** The launcher receives the response over the pipes and forwards it to the client. The launcher also reports [usage statistics](../reference/telemetry).

During Runtime setup, dependency download processes can access the network. Builds, installation and version checks run in an offline sandbox.

## Trust boundaries {#trust}

Isolation relies on three components.

- **Operating system and GPU driver.** The sandbox shares the host kernel, and inference requires access to the GPU driver.
- **Python and its standard library.** The launcher uses the host interpreter and standard library with no third-party Python package dependencies. Install it in a clean Python environment.
- **Launcher.** `snowllm-sandbox` handles files, network access and credentials outside the sandbox. It contains about 4,500 lines of Python, excluding blank and comment-only lines. About 2,000 lines come from [`src/snowllm_sandbox/`](https://github.com/SnowLLM/SnowLLM/tree/main/src/snowllm_sandbox). The rest come from shared modules in [`src/snowllm_common/`](https://github.com/SnowLLM/SnowLLM/tree/main/src/snowllm_common). See the `COMMON` list in [`sandbox/backend.py`](https://github.com/SnowLLM/SnowLLM/blob/main/sandbox/backend.py).

<script setup>
import SandboxArchitecture from "../.vitepress/theme/SandboxArchitecture.vue"
</script>
