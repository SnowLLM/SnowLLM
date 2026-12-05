# Windows 额外设置 {#windows-page-file}

::: tip APU 内存如何使用
BIOS 会按 UMA 设置从物理内存中静态预留一部分作为 GPU 专用显存，其余作为主机内存。SnowLLM 可以同时使用这两部分。

1. **分页文件**。Windows 需要足够的系统提交额度才能分配显存。必要时增大分页文件，避免因提交额度不足而分配失败。见[微软分页文件说明](https://learn.microsoft.com/zh-cn/troubleshoot/windows-client/performance/introduction-to-the-page-file)。
2. **共享 GPU 内存**。这部分来自主机内存，与 CPU 程序共用。Windows 默认最多允许 GPU 同时占用约 50% 的主机内存。这一比例不包括 UMA 预留的专用显存。Linux 不采用 Windows 的这条 50% 规则，实际可用量仍取决于驱动和系统资源。见 [Windows GPU 内存说明](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/)和 [Linux AMDGPU 驱动文档](https://docs.kernel.org/gpu/amdgpu/module-parameters.html)。
:::

## 分页文件 {#page-file}

<span id="choose-the-size"></span>如果推理因系统提交额度不足而失败，可将分页文件的初始大小和最大值都设为物理内存容量。32&nbsp;GB 填 `32768`&nbsp;MB，128&nbsp;GB 填 `131072`&nbsp;MB。

<div id="configure-windows-11"></div>

1. 按 **Win + R**，输入 `sysdm.cpl`，打开「高级 → 性能设置 → 高级 → 虚拟内存 → 更改」。
2. 取消自动管理，选择空间充足的磁盘，填写大小，点击「设置」后重启。

<span id="verify-after-restarting"></span>重启后，在「任务管理器 → 性能 → 内存 → 已提交」检查额度。分页文件不会增加物理显存。见[微软说明](https://learn.microsoft.com/zh-cn/troubleshoot/windows-client/performance/introduction-to-the-page-file)。

## BIOS UMA 设置 {#bios-uma}

::: warning UMA 分配
显存不足时，先检查 BIOS 中预留给 GPU 的 UMA 容量。Ryzen AI Max+ 395 和 Ryzen AI Max+ PRO 495 若已将 75% 的物理内存预留给 GPU，通常无需再调。其他 APU 如果预留偏低，可以适当提高。
:::

常见 BIOS 路径：**Advanced → AMD CBS → NBIO Common Options → GFX Configuration → UMA Frame Buffer Size**

部分 BIOS 需先将 `UMA Mode` 或 `iGPU Configuration` 设为 `UMA_SPECIFIED` 才能调整。菜单因厂商而异，参见[厂商示例](https://www.asrock.com/support/faq.asp?id=464)。保存后重启。

任务管理器中的专用 GPU 内存对应 UMA。共享 GPU 内存通常约为剩余内存的一半，实际可用量以驱动和引擎报告为准。

例如，32&nbsp;GB 的 Ryzen 9 7940HS（Radeon 780M）设为 16&nbsp;GB UMA 后，约有 8&nbsp;GB 共享 GPU 内存，两者合计约 24&nbsp;GB。MiniCPM-V 4.7 35B-A3B Q3 实测需要准备约 24&nbsp;GB 推理显存，具体取决于上下文等配置。
