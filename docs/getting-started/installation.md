# Installation

## Requirements

- Linux x86_64 or Windows 11, an AMD Ryzen APU with one of the targets below. For WSL2, check [GPU access in WSL2](../guides/windows-pagefile#wsl2) first.
- ROCm **7.x**.
- Python **3.10 – 3.14**. This checkout uses precompiled HIP kernels for LLM inference.

## Choose your APU target

The [homepage selector](https://snowllm.dev/#install) generates commands for your target and OS.
Ryzen AI Max+ 395 has been tested; validation of other APUs is in progress.

| Target | APU family / integrated graphics |
| --- | --- |
| `gfx1151` | Ryzen AI Max 300 / 400 · Radeon 8040S–8065S |
| `gfx1150` | Ryzen AI 9 300 / 400 · Radeon 880M / 890M |
| `gfx1152` | Ryzen AI 5 / 7 300 / 400 · Radeon 820M / 840M / 860M |
| `gfx1153` | Ryzen AI 5 430 / 435, AI 7 445 · Radeon 840M |
| `gfx1103` | Ryzen 7040 / 8040 / 8000G / 200 · Radeon 740M / 760M / 780M |

Check the exact target for your processor in [AMD's APU selector](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html).

## Choose an installation method

| System | Installation method |
| --- | --- |
| Linux | [PyPI (pip)](#linux-wsl2-manual-installation), install script, or [Docker](#container) |
| WSL2 | [PyPI (pip)](#linux-wsl2-manual-installation) or install script |
| Windows 11 | [PyPI (pip)](#windows-manual-installation) or [Docker](#container) |

To install and run models in isolation, use [SnowLLM Sandbox](../guides/sandbox). The launcher detects the GPU and creates a separate environment for each Runtime version.

## Linux / WSL2: PyPI (pip) {#linux-wsl2-manual-installation}

For published versions use the [version-specific pip instructions](https://snowllm.dev/?how=pip#install). Older releases may require PyTorch. The current [MinerU integration](../integrations/mineru) runs the VLM and the auxiliary ONNX models with Snow Tensor and HIP.

Run these commands from the repository root in a clean Python environment. For a local kernel build, install the wheel matching the version in `pyproject.toml` first.

```sh
python -m pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ "rocm-sdk-core==7.14.0"
python -m pip install -e .
```

## Windows: PyPI (pip) {#windows-manual-installation}

For this checkout, run these commands in PowerShell from the repository root. For a local kernel build, install the matching Windows wheel first.

```powershell
python -m pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ "rocm-sdk-core==7.14.0"
python -m pip install -e .
```

Native Windows users should note the [Windows additional settings](../guides/windows-pagefile), including [long path support](../guides/windows-pagefile#long-paths), BIOS UMA allocation and the page file. On ordinary APUs, increasing UMA can make more memory available to inference.

If you are using WSL2 on a Windows machine, follow the Linux / WSL2 instructions above inside WSL2 instead.

## Change channels with pip

To install or update Dev on any supported system:

```sh
python -m pip install --upgrade --pre snowllm
```

To switch from Dev to Stable, select Stable and pip on the [homepage](https://snowllm.dev/?channel=stable&how=pip#install)
and run its version-pinned SnowLLM command. This also works when switching requires a downgrade.

## Linux / WSL2: install script

Run this command in your Linux or WSL2 shell. The install script does not support native Windows.

```sh
curl -fsSL https://snowllm.dev/install.sh | sh
```

The default channel is Stable. To install or update Dev:

```sh
curl -fsSL https://snowllm.dev/install.sh | sh -s -- --channel dev
```

To switch back to the latest Stable, including when it has a lower version number than the installed Dev:

```sh
curl -fsSL https://snowllm.dev/install.sh | sh -s -- --channel stable
```

The default target is `gfx1151`. For another APU, pass its target, for example:

```sh
curl -fsSL https://snowllm.dev/install.sh | sh -s -- --target gfx1150
```

`--channel` and `--target` can be combined.

- Checks the machine before downloading anything: GPU, driver access, Python, disk, network
- Installs into `~/.local/share/snowllm`, links `snowllm` into `~/.local/bin` (XDG or `SNOWLLM_*` overrides can change these paths)
- Re-run to upgrade. Remove with `curl -fsSL https://snowllm.dev/install.sh | sh -s -- --uninstall`.

## Run SnowLLM with Docker {#container}

::: tip Why use Docker?
The image includes Python and the ROCm runtime, so you can leave your host Python environment unchanged. When upgrading or rolling back SnowLLM, mount the same directories to reuse your models and configuration.

Mounting only the directories needed for models and configuration helps improve security by limiting which host files the container can read or modify.
:::

Choose your operating system and a [published image version](https://github.com/SnowLLM/SnowLLM/pkgs/container/snowllm/versions?filters%5Bversion_type%5D=tagged), then copy and run the commands below.

<DockerRun />

## Next step

[Download your first model and start chatting](./quick-start).
<script setup>
import DockerRun from "../.vitepress/theme/DockerRun.vue"
</script>
