# 安装 {#installation}

## 环境要求 {#requirements}

- Linux x86_64 或 Windows 11，使用下表 target 的 AMD Ryzen APU。也支持 WSL2；ROCm 在 WSL2 中通过 `/dev/dxg` 访问 GPU，请先按照 [AMD WSL 指南](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installryz/wsl/howto_wsl.html) 完成配置。
- ROCm **7.x**。
- Python **3.10 – 3.14**，以及 ROCm 版本的 torch 和 torchvision，见下文。

## 支持的 APU target {#choose-your-apu-target}

[官网选择器](https://snowllm.dev/?lang=zh_cn#install)会根据 target 和操作系统生成安装命令。
已在 Ryzen AI Max+ 395（`gfx1151`）和 Ryzen 9 7940HS（`gfx1103`）上实测。

| Target | APU 系列 / 核显 |
| --- | --- |
| `gfx1151` | Ryzen AI Max 300 / 400 · Radeon 8040S–8065S |
| `gfx1150` | Ryzen AI 9 300 / 400 · Radeon 880M / 890M |
| `gfx1152` | Ryzen AI 5 / 7 300 / 400 · Radeon 820M / 840M / 860M |
| `gfx1153` | Ryzen AI 5 430 / 435、AI 7 445 · Radeon 840M |
| `gfx1103` | Ryzen 7040 / 8040 / 8000G / 200 · Radeon 740M / 760M / 780M |

具体处理器对应的 target 可在 [AMD APU 选择器](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)中查询。

## 安装方式 {#choose-an-installation-method}

Linux 可直接使用[容器镜像](#container)。[pip 安装](#linux-wsl2-manual-installation)适用于 Linux、WSL2 和原生 Windows 11。[安装脚本](#linux-wsl2-install-script)适用于 Linux 和 WSL2。

## Linux 容器镜像 {#container}

同一个 x86-64 镜像包含上表五种 GPU target、Python 3.14 和 ROCm 版 PyTorch。宿主机需要 AMD GPU 驱动，Python 和 PyTorch 由容器提供。

```sh
docker pull ghcr.io/snowllm/snowllm:0.4.1
docker run --rm ghcr.io/snowllm/snowllm:0.4.1 --version
```

Windows x86-64 用户也可通过 Docker Desktop 的 WSL2 后端运行上面的版本检查。此镜像的 AMD GPU 推理已在原生 Linux 验证，Windows + WSL2 的容器推理尚待验证。下面的设备路径适用于原生 Linux。

SnowLLM 0.4.1 使用 io_uring 读取权重。下面两种启动方式都使用 jq，在对应运行时的 seccomp 配置中放行两个系统调用。将示例中的模型目录和 GPU render 节点换成本机路径。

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

当前账号需要能访问两个设备。以下命令使用发行版提供的 Podman 默认 seccomp 配置。

```sh
jq '.syscalls += [{"names":["io_uring_setup","io_uring_enter"],"action":"SCMP_ACT_ALLOW"}]' \
  /usr/share/containers/seccomp.json > snowllm-seccomp.json

podman run --rm --runtime crun --group-add keep-groups \
  --device /dev/kfd --device /dev/dri/renderD128 \
  --security-opt "seccomp=$PWD/snowllm-seccomp.json" \
  -p 127.0.0.1:8000:8000 -v "/absolute/path/to/checkpoint:/model:ro" \
  ghcr.io/snowllm/snowllm:0.4.1 /model --host 0.0.0.0 --port 8000
```

在另一个终端运行 `curl http://127.0.0.1:8000/v1/models`，查看服务加载的模型。

## 安装脚本 {#linux-wsl2-install-script}

在 Linux 或 WSL2 终端中运行：

```sh
curl -fsSL https://snowllm.dev/install.sh | sh
```

默认渠道是 Stable。安装或更新 Dev：

```sh
curl -fsSL https://snowllm.dev/install.sh | sh -s -- --channel dev
```

切回最新 Stable，支持稳定版版本号低于当前 Dev 的情况：

```sh
curl -fsSL https://snowllm.dev/install.sh | sh -s -- --channel stable
```

默认 target 为 `gfx1151`。其他 APU 请通过参数指定，例如：

```sh
curl -fsSL https://snowllm.dev/install.sh | sh -s -- --target gfx1150
```

`--channel` 和 `--target` 可以组合使用。

- 下载前检查 GPU、驱动访问权限、Python、磁盘和网络。
- 安装到 `~/.local/share/snowllm`，将 `snowllm` 链接到 `~/.local/bin`；XDG 或 `SNOWLLM_*` 设置可以覆盖这些路径。
- 再次运行即可升级。卸载命令：`curl -fsSL https://snowllm.dev/install.sh | sh -s -- --uninstall`。

## pip 安装 {#linux-wsl2-manual-installation}

::: tip 原生 Windows 用户
请参阅 [Windows 额外设置](../guides/windows-pagefile)，包括 BIOS UMA 划分和分页文件。普通 APU 可以通过增大 UMA，提高推理引擎可用的内存容量。
:::

将命令中的 `device-gfx1151` 替换为你的 APU target，例如 `device-gfx1150`。

先从 AMD 的软件源安装 ROCm 版 torch 和 torchvision，再安装 SnowLLM。

```sh
python -m pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ "torch[device-gfx1151]==2.12.0+rocm7.14.0" "torchvision==0.27.0+rocm7.14.0"
python -m pip install --upgrade snowllm
```

## 使用 pip 切换渠道 {#change-channels-with-pip}

安装开发版本：

```sh
python -m pip install --upgrade --pre snowllm
```

从 Dev 切回 Stable 时，在[官网](https://snowllm.dev/?lang=zh_cn&channel=stable&how=pip#install)选择 Stable 和 pip，
执行其中指定精确版本的 SnowLLM 安装命令；需要降级时也能完成切换。

## 下一步 {#next-step}

[下载第一个模型并开始聊天](./quick-start)。
