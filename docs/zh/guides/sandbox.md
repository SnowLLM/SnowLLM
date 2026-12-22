# 沙箱隔离 {#snowllm-sandbox}

AI 辅助代码审计加快了软件漏洞的发现速度。为减轻漏洞利用和软件供应链攻击对主机的影响，SnowLLM 提供了轻量级安全沙箱。

**启动器**（`snowllm-sandbox`）在主机上运行，**Runtime**（`snowllm`）及其依赖在沙箱内运行。沙箱限制 Runtime 对主机文件的访问。Runtime 以只读方式访问模型目录，无法直接访问外网。

## 安装与启动 {#install}

使用独立、可写的 Python 3.10–3.14 环境，确保已安装 pip 和 venv。原生版和沙箱版都提供 `snowllm` 命令，请分别安装在不同环境中。支持的 AMD APU 见 [APU target 列表](../getting-started/installation#choose-your-apu-target)。

- **Linux x86_64** 需要安装 Bubblewrap（`bwrap`），并允许普通用户创建用户命名空间。
- **Windows 11 x64** 推荐开启[长路径支持](./windows-pagefile#long-paths)。首次启动时，启动器需要为 AppContainer 沙箱设置 Runtime 目录的读取和执行权限，因此启动较慢。后续启动会复用这些权限。

安装启动器并打开 [Web UI](../webui)：

```sh
python -m pip install snowllm-sandbox
snowllm webui
```

启动器内置同版本的 SnowLLM wheel。首次启动 Web UI 时，启动器自动检测 GPU、安装 Runtime 及其依赖，校验通过后继续启动。首次安装可能需要下载数 GiB 文件。`snowllm recipes`、`snowllm pull` 和 `snowllm status` 等命令无需初始化 Runtime。

无人值守部署可先执行 `snowllm-sandbox install`。如果未检测到受支持的 GPU，或检测到了多个 target，可以手动指定。例如，Radeon 780M 使用 `snowllm-sandbox install --target gfx1103`。

## 升级与维护 {#runtime}

先停止正在运行的服务，然后在原 Python 环境中执行 `python -m pip install -U snowllm-sandbox`。下次执行需要 Runtime 的命令时，启动器会原地同步版本，复用 PyTorch、ROCm 等未变化的依赖。也可以运行 `snowllm-sandbox install` 立即同步。

| 操作 | 命令 |
| --- | --- |
| 查看状态、版本、目录和磁盘占用 | `snowllm-sandbox info` 或 `snowllm-sandbox` |
| 安装指定版本 | `python -m pip install snowllm-sandbox==VERSION` |
| 安装中断或 Python ABI 变化后重建 | `snowllm-sandbox install --force` |

将 `VERSION` 替换为内置 Runtime 的发行版本号。需要同时使用多个版本时，为每个版本创建独立的 Python 环境。原地升级不保留回滚副本。启动器会拒绝修改正在使用的 Runtime。

### 卸载 {#uninstall}

执行 `snowllm-sandbox uninstall`，核对路径后确认删除当前环境的 Runtime。非交互环境可加 `--yes`。模型、设置、本地配方和下载缓存都会保留。如果还要卸载启动器，**先删除 Runtime**，再执行 `python -m pip uninstall snowllm-sandbox`。单独运行 pip 卸载会保留 Runtime 文件。

## 模型目录与配置 {#storage}

Sandbox 与原版 Web UI 默认共用主机配置和模型目录。下载写入第一个模型目录，读取时会查找所有目录。更改模型目录后需重启 Sandbox。

| 默认位置 | Linux | Windows |
| --- | --- | --- |
| 主机配置 | `~/.config/snowllm/config.json` | `%APPDATA%\SnowLLM\config.json` |
| 模型目录 | `~/models` | `%USERPROFILE%\models` |
| Web UI 数据与 pip 缓存 | `~/.local/share/snowllm/sandbox` | `%LOCALAPPDATA%\SnowLLM\sandbox` |

Runtime 默认位于启动器所在 Python 环境的 `site-packages/.snowllm/venv`。表中的数据目录保存 `pip-cache/`、Web UI 设置、日志、资源历史和 `webui/recipes/` 中的本地配方。如果用 `SNOWLLM_RUNTIME` 指定自行管理的环境，其中的 SnowLLM 版本必须与 Sandbox 版本完全一致。Sandbox 不会更新该环境。

要同时更换 Runtime 和数据目录，设置 `SNOWLLM_SANDBOX_HOME`，或在安装、启动与维护命令中都传入 `--runtime-dir DIR`。更多设置见[配置参考](../reference/configuration)。

## 隔离范围 {#isolation}

- Runtime 安装在独立环境中。下载进程可以联网，构建与安装在离线沙箱内完成。
- Runtime 可以访问推理所需的 GPU 设备。默认不限制 CPU、GPU、磁盘和内存用量。可使用 `SNOWLLM_SANDBOX_MEMORY_MIB` 设置进程组的内存上限。

有关进程间通信和信任边界，参阅[沙箱架构](../development/sandbox)。
