# Installation

## Requirements

- Linux x86_64 or Windows 11, an AMD Ryzen APU with one of the targets below. WSL2 works;
  ROCm reaches the GPU there through `/dev/dxg`, so set it up with
  [AMD's WSL guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installryz/wsl/howto_wsl.html)
  first
- ROCm **7.x**.
- Python **3.10 – 3.14**, and ROCm builds of torch and torchvision — see below.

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
| Linux | [Container image](#container), install script, or manual installation |
| WSL2 | Install script or manual installation inside WSL2 |
| Windows 11 (native) | Manual installation only |

## Linux container image {#container}

One x86-64 image includes all five GPU targets listed above, Python 3.14 and ROCm PyTorch. The host supplies the AMD GPU driver. Python and PyTorch run inside the container.

```sh
docker pull ghcr.io/snowllm/snowllm:0.4.1
docker run --rm ghcr.io/snowllm/snowllm:0.4.1 --version
```

On x86-64 Windows, Docker Desktop with its WSL2 backend can also run the version check above. AMD GPU inference with this image has been verified on native Linux. Container inference on Windows with WSL2 awaits verification. The device paths below apply to native Linux.

SnowLLM 0.4.1 reads weights with io_uring. Both examples use jq to allow the two required system calls in a runtime-specific seccomp profile. Replace the checkpoint directory and GPU render node with paths on your host.

### Docker Engine (rootful)

```sh
curl -fsSLo docker-default.json https://raw.githubusercontent.com/moby/profiles/seccomp/v0.3.0/seccomp/default.json
jq '.syscalls += [{"names":["io_uring_setup","io_uring_enter"],"action":"SCMP_ACT_ALLOW"}]' \
  docker-default.json > snowllm-seccomp.json

docker run --rm \
  --device /dev/kfd --device /dev/dri/renderD128 \
  --security-opt "seccomp=$PWD/snowllm-seccomp.json" \
  -p 127.0.0.1:8000:8000 -v "/absolute/path/to/checkpoint:/model:ro" \
  ghcr.io/snowllm/snowllm:0.4.1 /model --host 0.0.0.0 --port 8000
```

### Podman (rootless)

Your account needs access to both devices. This example uses the default Podman seccomp profile supplied by your distribution.

```sh
jq '.syscalls += [{"names":["io_uring_setup","io_uring_enter"],"action":"SCMP_ACT_ALLOW"}]' \
  /usr/share/containers/seccomp.json > snowllm-seccomp.json

podman run --rm --runtime crun --group-add keep-groups \
  --device /dev/kfd --device /dev/dri/renderD128 \
  --security-opt "seccomp=$PWD/snowllm-seccomp.json" \
  -p 127.0.0.1:8000:8000 -v "/absolute/path/to/checkpoint:/model:ro" \
  ghcr.io/snowllm/snowllm:0.4.1 /model --host 0.0.0.0 --port 8000
```

In another terminal, run `curl http://127.0.0.1:8000/v1/models` to see the loaded model.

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

## Linux / WSL2: manual installation

Alternatively, install manually. Replace `device-gfx1151` with your target's extra
(for example, `device-gfx1150`). Torch and torchvision must come from AMD's index:

```sh
# https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html
pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ \
    "torch[device-gfx1151]==2.12.0+rocm7.14.0" \
    "torchvision==0.27.0+rocm7.14.0"
python -m pip install --upgrade snowllm
```

## Windows: manual installation

Native Windows supports **manual installation only**. Replace `device-gfx1151` with your selected target. Run the following commands in PowerShell or Command Prompt using your Python environment. Torch and torchvision must come from AMD's index:

```powershell
python -m pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ "torch[device-gfx1151]==2.12.0+rocm7.14.0" "torchvision==0.27.0+rocm7.14.0"
python -m pip install --upgrade snowllm
```

Native Windows users should note the [Windows additional settings](../guides/windows-pagefile), including BIOS UMA allocation and the page file. On ordinary APUs, increasing UMA can make more memory available to inference.

If you are using WSL2 on a Windows machine, follow the Linux / WSL2 instructions above inside WSL2 instead.

## Change channels with pip

To install or update Dev on any supported system:

```sh
python -m pip install --upgrade --pre snowllm
```

To switch from Dev to Stable, select Stable and pip on the [homepage](https://snowllm.dev/?channel=stable&how=pip#install)
and run its version-pinned SnowLLM command. This also works when switching requires a downgrade.

## Next step

[Download your first model and start chatting](./quick-start).
