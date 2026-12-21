# 自定义模型 {#custom-models}

用户可以在 Web UI 中为自定义模型创建配方和预设，加载本地或 Hugging Face 上的**微调权重**。用于微调的模型、权重文件格式和量化格式均须在 [SnowLLM 的支持范围](../reference/models)内。

即使量化格式相同，部分层的权重精度也可能因量化方法而异，导致模型无法加载。如遇此类问题，请在 GitHub 上[提交 Issue](https://github.com/SnowLLM/SnowLLM/issues/new/choose)。

## 配方、资源和预设 {#recipes-resources-and-presets}

| 概念 | 定义 |
| --- | --- |
| 配方（Recipe） | 单个模型的配置，由唯一的配方 ID 标识，包含资源列表和一个或多个预设。 |
| 资源（Resource） | 加载模型所需的文件。每个配方至少包含一组主模型权重，也可包含同一模型的其他量化版本、草稿模型权重和视觉头。 |
| 预设（Preset） | 模型加载配置，包含一组主模型权重、可选的辅助资源及推理参数。 |

多个预设可共用同一组权重。例如，对于使用独立视觉头的 GGUF 模型，纯文本预设仅引用主模型权重，图文预设同时引用主模型权重和视觉头。主模型权重只需下载一次。

## 在 Web UI 中创建配方 {#create-a-recipe}

运行 `snowllm webui` 启动 [Web UI](../webui)，选择 **模型 → 创建配方**。

1. 在 **选择资源** 中填写配方 ID 和可选的显示名称。选择 **本地权重** 或 **Hugging Face**，添加主模型权重及所需的辅助资源，点击 **下一步**。
2. 在 **配置预设** 中点击 **添加预设**，填写预设名称，选择模型权重并设置推理参数。点击 **确认添加** 返回预设列表。第一个预设为默认预设。
3. 点击 **保存配方**。在 **完成** 页中，文件齐全的预设可直接加载。若缺少远程权重文件，点击 **下载** 获取所需文件。

本地配方保存在运行 SnowLLM 的主机上，与权重来源无关。原版 Web UI 和 [CLI](../reference/cli#local-recipes) 共用同一份配方。[沙箱](./sandbox#storage)将本地配方保存在独立目录中。

以下两个示例均用于文本生成。可下载配方文件，在 **模型 → 导入 JSON** 中选择文件并点击 **创建配方**，也可按示例步骤手动创建。每个配方均提供一个默认的投机解码预设和一个仅使用主模型的普通解码预设。

使用沙箱时，若需下载权重，请先在 **设置 → 开发者设置 → 配方来源** 中添加配方 JSON 的绝对路径，再到 **模型 → 配方来源** 选择该来源并下载。导入为本地配方后，离线 Runtime 无法自行下载权重。已有权重需放在沙箱可读取的模型目录中。

## 示例一：从 Hugging Face 下载并加载 Occamy-1.0 {#hugging-face-example}

[Occamy-1.0](https://huggingface.co/Accio-Lab/occamy-1.0) 基于 Qwen3.6-35B-A3B 微调。本例使用 Occamy 的 Q4_K_M 权重，搭配 Qwen3.6-35B-A3B 内置配方所用的 DFlash 草稿模型。两组权重来自不同的 Hugging Face 仓库。

<a href="../../recipes/occamy.json" download="occamy.json">下载配方 occamy.json</a>

1. 在 **模型 → 创建配方** 中，将配方 ID 设为 `occamy`，显示名称设为 `Occamy-1.0`。展开 **更多模型设置**，将 **API 模型名称** 设为 `occamy`。
2. 选择 **Hugging Face**，在「仓库 ID 或链接」中填写 `Accio-Lab/occamy-1.0-GGUF`，点击 **解析**。在「主模型权重」中找到 `occamy-1.0-Q4_K_M.gguf`，点击 **添加**。
3. 在同一输入框中填写 `z-lab/Qwen3.6-35B-A3B-DFlash`，再次点击 **解析**。在「投机解码权重」中添加 DFlash 草稿模型。两次解析的「版本」均可留空，配方会记录各仓库对应的提交版本。
4. 点击 **下一步 → 添加预设**，将预设名称设为 `Q4_K_M · DFlash`，选择 Q4_K_M 主权重，在「投机解码方法」中选择 DFlash。其余参数保留默认值，点击 **确认添加**。
5. 再次点击 **添加预设**，将预设名称设为 `Q4_K_M`，选择同一组主权重，将「投机解码方法」设为「关闭」。此预设仅加载主模型，适用于无需草稿模型的场景。
6. 点击 **确认添加 → 保存配方**。在「完成」页点击默认预设 `Q4_K_M · DFlash` 旁的 **下载**。下载完成后，在 **模型 → 配方来源 → 本地配方** 中选择 Occamy-1.0，点击 **加载模型**。

::: details 查看 occamy.json
<<< @/public/recipes/occamy.json
:::

## 示例二：加载本地 MedGemma 2 权重 {#local-example}

[MedGemma 2 26B-A4B IT](https://huggingface.co/google/medgemma-2-26B-A4B-it) 基于 Gemma 4 26B-A4B 微调。本例沿用 Gemma 4 26B-A4B 内置配方的自适应 MTP 设置，使用独立的 Q8_0 草稿模型。

<a href="../../recipes/medgemma-2-26b.json" download="medgemma-2-26b.json">下载配方 medgemma-2-26b.json</a>

将以下两个文件保存在运行 SnowLLM 的主机上。示例配方使用 `/models/` 目录。如使用其他目录，导入前将 JSON 中所有 `/models/` 替换为实际目录的绝对路径。

| 用途 | 文件 |
| --- | --- |
| MedGemma 2 主模型 | [medgemma-2-26B-A4B-it-Q4_K_M.gguf](https://huggingface.co/ggml-org/medgemma-2-26B-A4B-it-GGUF/blob/81e8c820099d82ce84cdc907dcc9618f9749e976/medgemma-2-26B-A4B-it-Q4_K_M.gguf) |
| Gemma 4 MTP 草稿模型 | [mtp-google_gemma-4-26B-A4B-it-Q8_0.gguf](https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF/blob/10f3b41bcf8d3047f4e136e7197ffc2dd1654c9d/mtp-google_gemma-4-26B-A4B-it-Q8_0.gguf) |

1. 在 **模型 → 创建配方** 中，将配方 ID 设为 `medgemma-2-26b`，显示名称设为 `MedGemma 2 26B-A4B IT`。展开 **更多模型设置**，将 **API 模型名称** 设为 `medgemma-2-26b`。
2. 选择 **本地权重 → 浏览**，选中主模型文件。在 **同目录下的可选资源** 中，点击 MTP 草稿模型旁的 **添加**。
3. 点击 **下一步 → 添加预设**，将预设名称设为 `Q4_K_M · MTP`，选择 Q4_K_M 主权重，在「投机解码方法」中选择上一步添加的 MTP 文件。
4. 展开 **投机解码**，将 **MTP 深度** 设为 `15`，开启 **自适应 MTP**、**提示文本复用** 和 **工具调用草稿**，点击 **确认添加**。
5. 再次点击 **添加预设**，将预设名称设为 `Q4_K_M`，选择同一组主权重，将「投机解码方法」设为「关闭」。点击 **确认添加 → 保存配方**。
6. 在「完成」页点击 `Q4_K_M · MTP` 旁的 **加载模型**。两个预设均直接引用本地文件。

引擎默认使用固定深度，每轮最多起草 2 个 token。为使草稿长度随主模型的验证结果调整，本例启用自适应 MTP，并沿用内置配方每轮最多 15 个 token 的上限。「提示文本复用」和「工具调用草稿」默认关闭，本例开启这两项功能，用于复用输入中的匹配文本和起草工具调用的固定格式。

::: details 查看 medgemma-2-26b.json
<<< @/public/recipes/medgemma-2-26b.json
:::
