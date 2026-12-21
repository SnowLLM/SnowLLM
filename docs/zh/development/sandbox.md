# 沙箱架构 {#sandbox-architecture}

SnowLLM 将模型加载和推理放在沙箱内运行。启动器根据操作系统选择隔离方式，限制 Runtime 对主机文件和网络的访问。

- **Linux** 使用 [Bubblewrap](https://github.com/containers/bubblewrap)（`bwrap`）为 Runtime 创建独立的挂载和网络命名空间。启动器将模型目录以只读方式挂载到沙箱内，Runtime 的网络命名空间中只有回环接口。
- **Windows** 使用系统内置的 [AppContainer](https://learn.microsoft.com/zh-cn/windows/win32/secauthz/appcontainer-isolation) 隔离进程，通过 NTFS 权限控制文件访问。启动器只授予 Runtime 读取模型目录的权限，且不为它启用互联网访问权限。

安装、升级和目录配置见[沙箱隔离](../guides/sandbox)。

## 沙箱如何工作 {#architecture}

<SandboxArchitecture />

启动器在主机上提供 Web UI 和 API，通过匿名管道将推理请求转发给沙箱内的 Runtime。以下载并加载模型为例：

1. **下载权重。** 启动器使用主机上的 Hugging Face 凭据下载文件，写入模型目录。
2. **加载模型。** Runtime 以只读方式访问模型目录，使用 GPU 加载权重并执行推理。它无法直接访问外网。
3. **返回结果。** 启动器通过管道接收推理结果并转发给客户端。[使用统计](../reference/telemetry)也由启动器上报。

安装 Runtime 时，下载依赖的进程可以联网。构建、安装和版本检查在离线沙箱内完成。

## 信任边界 {#trust}

隔离主要依赖以下三部分。

- **操作系统和 GPU 驱动。** 沙箱与主机共享内核，推理进程仍需访问 GPU 驱动。
- **Python 及其标准库。** 启动器使用主机上的 Python 解释器和标准库，不依赖第三方 Python 包。建议在干净的 Python 环境中安装启动器。
- **启动器。** `snowllm-sandbox` 在沙箱外处理文件、网络和凭据。启动器约有 4,500 行 Python 代码（不含空行和纯注释行）。其中约 2,000 行来自 [`src/snowllm_sandbox/`](https://github.com/SnowLLM/SnowLLM/tree/main/src/snowllm_sandbox)，其余来自 [`src/snowllm_common/`](https://github.com/SnowLLM/SnowLLM/tree/main/src/snowllm_common) 中的共享模块。模块清单见 [`sandbox/backend.py`](https://github.com/SnowLLM/SnowLLM/blob/main/sandbox/backend.py) 中的 `COMMON`。

<script setup>
import SandboxArchitecture from "../../.vitepress/theme/SandboxArchitecture.vue"
</script>
