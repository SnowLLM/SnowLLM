# 安装 {#installation}

## 环境要求 {#requirements}

- Linux x86_64 或 Windows 11，使用下表 target 的 AMD Ryzen APU。使用 WSL2 时，先检查 [Windows 额外设置中的 WSL2 GPU 访问](../guides/windows-pagefile#wsl2)。
- ROCm **7.x**。
- Python **3.10 – 3.14**。当前源码使用预编译的 HIP 内核进行语言模型推理。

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

[PyPI（pip）安装](#linux-wsl2-manual-installation)适用于 Linux、WSL2 和原生 Windows 11。Linux 和 WSL2 也可使用[安装脚本](#linux-wsl2-install-script)。在 Linux 和 Windows 11 上，还可以通过 [Docker](#container) 启动 Web UI。

要在独立环境中安装和运行模型，请参阅[沙箱隔离](../guides/sandbox)。启动器会自动检测 GPU，并为每个 Runtime 版本创建独立环境。

## PyPI（pip）安装 {#linux-wsl2-manual-installation}

::: tip 原生 Windows 用户
请参阅 [Windows 额外设置](../guides/windows-pagefile)，包括[长路径支持](../guides/windows-pagefile#long-paths)、BIOS UMA 划分和分页文件。普通 APU 可以通过增大 UMA，提高推理引擎可用的内存容量。
:::

已发布版本请使用[官网按版本生成的命令](https://snowllm.dev/?lang=zh_cn&how=pip#install)。旧版本可能需要 PyTorch。当前 [MinerU 集成](../integrations/mineru) 通过 Snow Tensor 和 HIP 运行 VLM 和 ONNX 辅助模型。

安装当前源码时，请在独立的 Python 环境中进入仓库根目录。若使用本地编译的内核包，请先安装与 `pyproject.toml` 指定版本一致的 wheel。

```sh
python -m pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ "rocm-sdk-core==7.14.0"
python -m pip install -e .
```

原生 Windows 在 PowerShell 中执行以下命令。若使用本地内核包，请先安装匹配的 Windows wheel。

```powershell
python -m pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ "rocm-sdk-core==7.14.0"
python -m pip install -e .
```

## 使用 pip 切换渠道 {#change-channels-with-pip}

安装开发版本：

```sh
python -m pip install --upgrade --pre snowllm
```

从 Dev 切回 Stable 时，在[官网](https://snowllm.dev/?lang=zh_cn&channel=stable&how=pip#install)选择 Stable 和 pip，
执行其中指定精确版本的 SnowLLM 安装命令；需要降级时也能完成切换。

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

## 使用 Docker 运行 SnowLLM {#container}

::: tip 为什么选择 Docker？
镜像自带 Python 和 ROCm 运行时，无需改动主机上的 Python 环境。升级或回退 SnowLLM 时，挂载相同的目录即可沿用已有的模型和配置。

只挂载模型和配置所需的目录，可以限制容器对主机文件的读写范围，有助于提高安全性。
:::

选择操作系统和[已发布的镜像版本](https://github.com/SnowLLM/SnowLLM/pkgs/container/snowllm/versions?filters%5Bversion_type%5D=tagged)，然后复制并运行下方命令。

<DockerRun zh />

## 下一步 {#next-step}

[下载第一个模型并开始聊天](./quick-start)。
<script setup>
import DockerRun from "../../.vitepress/theme/DockerRun.vue"
</script>
