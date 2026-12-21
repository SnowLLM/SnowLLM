# 沙箱隔离 {#snowllm-sandbox}

AI 辅助代码审计加快了软件漏洞的发现速度。为减轻漏洞利用和软件供应链攻击对主机的影响，SnowLLM 提供了轻量级安全沙箱。

**启动器**（`snowllm-sandbox`）在主机上运行，**Runtime**（`snowllm`）及其依赖在沙箱内运行。沙箱限制 Runtime 对主机文件的访问。Runtime 以只读方式访问模型目录，无法直接访问外网。

## 安装与启动 {#install}

使用独立的 Python 3.10–3.14 环境，确保已安装 pip 和 venv。支持的 AMD APU 见 [APU target 列表](../getting-started/installation#choose-your-apu-target)。

- **Linux x86_64** 需要安装 Bubblewrap（`bwrap`），并允许普通用户创建用户命名空间。
- **Windows 11 x64** 推荐开启[长路径支持](./windows-pagefile#long-paths)。首次启动时，启动器需要为 AppContainer 沙箱设置 Runtime 目录的读取和执行权限，因此启动较慢。后续启动会复用这些权限。

安装启动器并打开 [Web UI](../webui)：

```sh
python -m pip install snowllm-sandbox
snowllm-sandbox webui
```

首次启动时，终端会显示待安装的 Runtime 版本、GPU target 和安装目录。输入 `y` 确认，安装完成后会继续启动。

::: tip 确认启动器版本
运行 `snowllm-sandbox` 可查看支持的命令、Sandbox ABI 和当前 Runtime。本文的版本选择与卸载命令适用于帮助中列出 `uninstall` 的启动器。旧版本的命令以 `snowllm-sandbox --help` 为准。
:::

无人值守安装可先运行 `snowllm-sandbox install`。如果未检测到受支持的 GPU，或检测到多个 target，可手动指定。例如，Radeon 780M 使用 `snowllm-sandbox install --target gfx1103`。

## 升级与切换 Runtime {#runtime}

安装和升级时，启动器优先选择兼容的最新稳定版。升级或切换版本后，下次启动时生效。

| 操作 | 命令 |
| --- | --- |
| 升级 Runtime | `snowllm-sandbox upgrade` |
| 安装或切换版本（含回退） | `snowllm-sandbox install --runtime-version VERSION` |
| 仅本次启动使用指定版本 | `snowllm-sandbox webui --runtime-version VERSION` |
| 重装当前版本 | `snowllm-sandbox install --force` |

将 `VERSION` 替换为完整版本号。重装前请先停止使用该版本的服务。

### 卸载 Runtime {#uninstall}

| 操作 | 命令 |
| --- | --- |
| 卸载当前版本 | `snowllm-sandbox uninstall` |
| 卸载指定版本 | `snowllm-sandbox uninstall --runtime-version VERSION` |

请先停止使用该版本的服务。**确认后会删除所示版本目录中的全部文件**。直接按回车可取消，非交互环境需显式传入 `--yes`。

启动器、其他 Runtime、模型目录、Web UI 设置、本地配方和 pip 缓存都会保留。卸载当前版本后，默认选择会清空。可用 `install --runtime-version VERSION` 选择另一个已安装的版本。

## 模型目录与配置 {#storage}

Sandbox 与原版 Web UI 默认共用主机配置和模型目录。下载写入第一个模型目录，读取时会查找所有目录。更改模型目录后需重启 Sandbox。

| 默认位置 | Linux | Windows |
| --- | --- | --- |
| 主机配置 | `~/.config/snowllm/config.json` | `%APPDATA%\SnowLLM\config.json` |
| 模型目录 | `~/models` | `%USERPROFILE%\models` |
| Runtime 管理目录 | `~/.local/share/snowllm/sandbox` | `%LOCALAPPDATA%\SnowLLM\sandbox` |

管理目录下的 `webui/` 保存沙箱内的设置、日志和资源历史，`webui/recipes/` 保存本地配方。同一管理目录中的各版本共用这些数据。原版 Web UI 有独立的本地配方目录。

要更换管理目录，设置 `SNOWLLM_SANDBOX_HOME`，或在安装和启动命令中都传入 `--runtime-dir DIR`。更多设置见[配置参考](../reference/configuration)。

## 隔离范围 {#isolation}

- Runtime 安装在独立环境中。下载进程可以联网，构建与安装在离线沙箱内完成。
- Runtime 可以访问推理所需的 GPU 设备。默认不限制 CPU、GPU、磁盘和内存用量。可使用 `SNOWLLM_SANDBOX_MEMORY_MIB` 设置进程组的内存上限。

有关进程间通信和信任边界，参阅[沙箱架构](../development/sandbox)。
