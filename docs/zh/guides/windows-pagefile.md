# Windows 额外设置 {#windows-page-file}

使用 WSL2 时，还需在 Ubuntu 中[配置 GPU 访问](#wsl2)。

::: tip APU 内存如何使用
BIOS 会按 UMA 设置从物理内存中静态预留一部分作为 GPU 专用显存，其余作为主机内存。SnowLLM 可以同时使用这两部分。

1. **分页文件**。Windows 需要足够的系统提交额度才能分配显存。必要时增大分页文件，避免因提交额度不足而分配失败。见[微软分页文件说明](https://learn.microsoft.com/zh-cn/troubleshoot/windows-client/performance/introduction-to-the-page-file)。
2. **共享 GPU 内存**。这部分来自主机内存，与 CPU 程序共用。Windows 默认最多允许 GPU 同时占用约 50% 的主机内存。这一比例不包括 UMA 预留的专用显存。Linux 不采用 Windows 的这条 50% 规则，实际可用量仍取决于驱动和系统资源。见 [Windows GPU 内存说明](https://devblogs.microsoft.com/directx/gpus-in-the-task-manager/)和 [Linux AMDGPU 驱动文档](https://docs.kernel.org/gpu/amdgpu/module-parameters.html)。
:::

## 分页文件 {#page-file}

::: tip 显存超售
WDDM 允许程序分配的显存总量超过 GPU 专用显存容量，并根据访问情况在专用显存和系统内存之间动态迁移数据。如何为其他程序预留显存，见[性能调优 → Windows 下的显存上限](./performance#windows-gpu-memory)。
:::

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

## 启用 Windows 长路径 {#long-paths}

部分 ROCm 文件的路径较长。安装 SnowLLM 或[沙箱](./sandbox)中的 Runtime 时，如果完整路径超过 Windows 传统的 260 个字符限制，可能出现 `[WinError 206]` 或文件名过长的提示。

在 PowerShell 中检查当前设置。

```powershell
Get-ItemPropertyValue -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled
```

返回 `1` 表示已启用。若返回 `0` 或提示该属性不存在，请**以管理员身份打开 PowerShell**，运行以下命令。

```powershell
New-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -PropertyType DWord -Value 1 -Force
```

重新打开终端，运行第一条命令确认结果为 `1`，再重试安装。部分进程会缓存旧设置，必要时重启 Windows。此设置仅对支持长路径的应用生效，详见[微软说明](https://learn.microsoft.com/zh-cn/windows/win32/fileio/maximum-file-path-limitation)。

## WSL2 的 GPU 访问 {#wsl2}

WSL2 通过 Windows 显卡驱动访问 GPU。以下以 Ubuntu 24.04 x86_64 和 ROCm 7.14.0 为例。

1. **检查 Windows 驱动和 WSL 版本**。安装[兼容的 AMD 显卡驱动](https://rocm.docs.amd.com/en/docs-7.14.0/install/rocm.html)，在 PowerShell 中运行 [`wsl -l -v`](https://learn.microsoft.com/zh-cn/windows/wsl/basic-commands)，确认 Ubuntu 的 `VERSION` 为 `2`。
2. **检查 GPU 设备**。在 Ubuntu 中运行 `ls -l /dev/dxg /usr/lib/wsl/lib/libdxcore.so`。如果找不到其中任一文件，先检查上一步的驱动和 WSL 版本。
3. **安装 ROCDXG 和运行库**。在 Ubuntu 中运行：

   ```sh
   sudo apt update
   sudo apt install libatomic1 libgomp1 libnuma-dev
   wget https://github.com/ROCm/librocdxg/releases/download/v1.2.1/rocdxg-roct_1.2.1_amd64.deb
   sudo apt install ./rocdxg-roct_1.2.1_amd64.deb
   ```
4. **验证 GPU 运算**。按 [Linux / WSL2 安装说明](../getting-started/installation#linux-wsl2-manual-installation)安装当前源码，然后在同一 Python 环境中执行以下命令。

   ```sh
   python - <<'PYTHON'
   from snowllm import tensor as st
   print(st.cuda.get_device_name(0))
   print((st.arange(4, device="cuda") + 1).tolist())
   PYTHON
   ```

   如果输出 GPU 名称和 `[1, 2, 3, 4]`，说明 SnowLLM 已能使用 GPU，无需修改设备 ID。

::: tip WSL2 内存
在 Ubuntu 中运行 `free -h`，查看 `Mem` 行的总量和可用量。例如，32&nbsp;GB 内存预留 16&nbsp;GB UMA 后，实测 WSL2 默认可见约 7.6&nbsp;GiB 主机内存。增大 Windows 分页文件不会提高 [WSL2 内存上限](https://learn.microsoft.com/zh-cn/windows/wsl/wsl-config)。
:::

### WSL2 无法识别 GPU {#wsl2-780m}

如果第 4 步报错 `No WDDM adapters found`，请检查 ROCDXG 是否缺少该 GPU 的设备 ID 映射。`dids.conf` 每行填写四项，依次为 **PCI 设备 ID、GFX 主版本号、次版本号、步进号**。

以实测的 Ryzen 9 7940HS（Radeon 780M）为例：

1. **查设备 ID**。在 Windows 打开「设备管理器 → 显示适配器 → 选择 AMD 显卡 → 属性 → 详细信息 → 硬件 ID」。取 `DEV_` 后的四位十六进制数。例如，`VEN_1002&DEV_15BF` 对应 `0x15bf`。
2. **查 GPU 架构**。在[安装文档的 APU 对照表](../getting-started/installation#choose-your-apu-target)中确认型号对应的 target。Radeon 780M 对应 `gfx1103`，即主版本号 `11`、次版本号 `0`、步进号 `3`。
3. **补充映射**。如果 [ROCDXG 内置表](https://github.com/ROCm/librocdxg/blob/v1.2.1/shared/src/utils.cpp)和 `dids.conf` 都没有该设备 ID，在 Ubuntu 中用以下命令追加一行。请将引号内的示例值替换为前两步查到的值，同一设备 ID 只追加一次。

   ```sh
   echo '0x15bf,11,0,3' | sudo tee -a /opt/rocm/share/rocdxg/dids.conf
   ```

追加后重新运行第 4 步的验证命令。上述 780M 补充映射后通过了 GPU 运算测试。
