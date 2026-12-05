# 运行第一个模型 {#run-your-first-model}

::: tip 模型存储
默认下载到 `~/models`。如果要使用其他磁盘，请在下载前通过设置修改模型目录。
:::

完成[安装](./installation)后，可以通过 Web UI 管理模型，也可以从命令行直接启动推理服务：

- **[使用 Web UI](#open-the-web-ui)** 会额外启动一个管理进程，提供浏览器界面并按需启动推理进程。加载、卸载模型和查看状态等主要管理操作也有对应的[命令](#manage-the-web-ui-from-another-terminal)，方便自动化脚本调用。
- **[直接启动推理服务](#use-the-terminal)** 在命令行指定要运行的模型，不启动 Web UI 管理进程。客户端可以直接连接推理 API。

根据可用内存选择模型。整机内存为 **128 GB** 时推荐 Qwen3.8 Flash Next，**64 GB** 时推荐 Qwen4-35B-A3B。其他配置可到[官网模型目录](https://snowllm.dev/recipe/)挑选合适的模型。

## 使用 Web UI {#open-the-web-ui}

::: tip 推荐使用 WebUI
可以在界面中配置模型加载参数，动态加载或卸载模型，并同时为多个模型提供推理服务。Web UI 还内置聊天窗口，支持查看资源用量和服务状态，以及运行性能测试。
:::

```sh
snowllm webui
```

在浏览器打开 `http://127.0.0.1:8001`。在「模型」页面下载并加载模型，再打开「聊天」。也可以在加载窗口点击「复制 CLI 命令」，复制带有所选参数的加载命令。无桌面环境可添加 `--no-browser`，不自动打开浏览器。

Web UI 和推理 API 默认都只监听本机，可分别设置绑定地址和端口。

| 服务 | 默认地址 | 绑定参数 |
| --- | --- | --- |
| Web UI 和管理接口 | `http://127.0.0.1:8001` | `--admin-host`、`--admin-port` |
| 推理 API | `http://127.0.0.1:8000` | `--host`、`--port` |

如果要从其他设备访问，可以让两个服务都监听 `0.0.0.0`。

```sh
# 如需开启认证，在命令末尾加上 --enable-auth
snowllm webui --admin-host 0.0.0.0 --host 0.0.0.0
```

从另一台设备打开服务器的 `8001` 端口访问 Web UI，API 客户端连接 `8000` 端口。

开启认证后，管理 Key 和推理 API Key 是两把不同的 Key。登录 Web UI 时，用户名填 `snowllm`，密码填管理 Key。API 客户端调用推理接口时使用推理 API Key。缺少 Key 时会自动生成，启动时默认显示生效的 Key。已有 Key 可分别通过 `--admin-api-key-file` 和 `--api-key-file` 指定。更多选项见 [Web UI 服务管理](../webui#service-management)。

### 通过命令行控制 Web UI {#manage-the-web-ui-from-another-terminal}

自动化脚本可以调用命令行来管理正在运行的 Web UI。保持 `snowllm webui` 运行，在另一个终端执行：

```sh
snowllm load b/qwen4-35b-a3b
snowllm status
```

`snowllm status` 显示 `ready` 后即可使用模型。用完后可运行 `snowllm unload` 卸载。参见[模型生命周期](../webui#model-lifecycle)。

## 直接启动推理服务 {#use-the-terminal}

在终端列出可用方案：

```sh
snowllm recipes
```

以下命令下载 Qwen4-35B-A3B（UD-Q4_K_M）并启动推理服务，需要使用支持 Qwen4 的 SnowLLM 和 SnowLLM-Kernels。

```sh
snowllm pull b/qwen4-35b-a3b
snowllm b/qwen4-35b-a3b
```

如果内存不足，可以选择更小的[受支持模型](../reference/models)。

复用端口前，请先按 Ctrl+C 停止直接推理服务。

## 接入客户端 {#connect-a-client}

API 地址、请求示例与 Pi 配置见[工具接入](../guides/integrations)。
