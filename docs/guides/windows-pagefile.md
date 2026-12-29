# Windows additional settings {#windows-page-file}

For WSL2, start with [GPU access in WSL2](#wsl2). The page file and BIOS settings below apply to the Windows host.

## Page file {#page-file}

::: tip GPU memory oversubscription
WDDM allows applications to allocate more GPU memory than the dedicated capacity. It moves data between dedicated GPU memory and system RAM based on access patterns. To leave room for other applications, see [Performance tuning → GPU memory limit on Windows](./performance#windows-gpu-memory).
:::

<span id="choose-the-size"></span>

Set the page file's initial and maximum sizes to the installed physical RAM capacity: `32768` MB for 32 GiB, or `131072` MB for 128 GiB.

<span id="configure-windows-11"></span>

1. Press **Win + R** and enter `sysdm.cpl`.
2. Open **Advanced → Performance Settings → Advanced → Virtual memory → Change**.
3. Clear automatic management, select a drive with enough free space, enter the custom size and select **Set**.
4. Confirm and restart Windows.

<span id="verify-after-restarting"></span>

After restarting, check **Task Manager → Performance → Memory → Committed**. A page file can relieve commit pressure but does not increase physical GPU memory. See [Microsoft's explanation](https://learn.microsoft.com/en-us/troubleshoot/windows-client/performance/introduction-to-the-page-file).

## BIOS UMA settings {#bios-uma}

<div class="warning custom-block">

**395/495 systems generally default to the maximum GPU memory allocation, so no special configuration is needed.** On **other APUs**, pay particular attention to BIOS UMA allocation: a low default can limit the GPU memory available for inference.

</div>

If GPU memory is insufficient, increase UMA to the manufacturer's supported maximum. A common BIOS path is:

**Advanced → AMD CBS → NBIO Common Options → GFX Configuration → UMA Frame Buffer Size**

Some BIOS versions require `UMA Mode` or `iGPU Configuration` to be set to `UMA_SPECIFIED` first. Menus vary by manufacturer; see this [manufacturer example](https://www.asrock.com/support/faq.asp?id=464). Save and restart.

Task Manager's **Dedicated GPU memory** corresponds to UMA. **Shared GPU memory** is commonly about half the RAM remaining after UMA reservation, depending on the manufacturer and driver:

```text
Inference memory ceiling ≈ dedicated memory (UMA) + shared memory
```

Ordinary APUs can commonly reserve up to **50%** of RAM for UMA. The GPU can also use half of the remaining RAM, bringing the combined ceiling to approximately **75%**.

Ryzen AI Max+ 395 and Ryzen AI Max+ PRO 495 support a higher UMA proportion. If the factory setting is already **75%**, adjustment is usually unnecessary. Check the manufacturer's settings for your machine.

Our **7940HS / Radeon 780M with 32 GiB RAM** used its maximum **16 GiB UMA** setting. Half the remaining 16 GiB gives about **8 GiB shared memory**, for **16 + 8 = 24 GiB** combined. Plan for approximately **24 GiB of inference memory for the tested MiniCPM-V 4.7 35B-A3B Q3 (`mix_q3gud_im`)**; actual usage varies with context and other settings. Check Task Manager and the engine's report for the available budget.

## Enable Windows long paths {#long-paths}

Some ROCm files have long paths. When installing SnowLLM or a [Sandbox](./sandbox) Runtime, a full path that exceeds the traditional Windows limit of 260 characters can cause `[WinError 206]` or a “filename too long” error.

Check the current setting in PowerShell.

```powershell
Get-ItemPropertyValue -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled
```

A value of `1` means long paths are enabled. If the value is `0` or the property is missing, **open PowerShell as administrator** and run the following command.

```powershell
New-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -PropertyType DWord -Value 1 -Force
```

Open a new terminal, run the first command again to confirm it returns `1`, then retry installation. Some processes cache the previous setting, so you may need to restart Windows. This setting applies only to applications that support long paths. See [Microsoft’s documentation](https://learn.microsoft.com/en-us/windows/win32/fileio/maximum-file-path-limitation).

## GPU access in WSL2 {#wsl2}

WSL2 uses the Windows graphics driver to access the GPU. These steps cover Ubuntu 24.04 x86_64 and ROCm 7.14.0.

1. **Check the Windows driver and WSL version.** Install a [compatible AMD graphics driver](https://rocm.docs.amd.com/en/docs-7.14.0/install/rocm.html). Run [`wsl -l -v`](https://learn.microsoft.com/en-us/windows/wsl/basic-commands) in PowerShell and confirm that Ubuntu shows `2` under `VERSION`.
2. **Check GPU access.** Run `ls -l /dev/dxg /usr/lib/wsl/lib/libdxcore.so` in Ubuntu. If either file is missing, recheck the driver and WSL version before continuing.
3. **Install ROCDXG and its dependencies** in Ubuntu.

   ```sh
   sudo apt update
   sudo apt install libatomic1 libgomp1 libnuma-dev
   wget https://github.com/ROCm/librocdxg/releases/download/v1.2.1/rocdxg-roct_1.2.1_amd64.deb
   sudo apt install ./rocdxg-roct_1.2.1_amd64.deb
   ```

4. **Verify GPU computation.** Follow the [Linux / WSL2 instructions](../getting-started/installation#linux-wsl2-manual-installation) to install this checkout. Run the following in the same Python environment.

   ```sh
   python - <<'PYTHON'
   from snowllm import tensor as st
   print(st.cuda.get_device_name(0))
   print((st.arange(4, device="cuda") + 1).tolist())
   PYTHON
   ```

   If you see the GPU name and `[1, 2, 3, 4]`, SnowLLM can use the GPU. No device ID changes are needed.

::: tip WSL2 memory
Run `free -h` in Ubuntu and check the total and available memory in the `Mem` row. On our 32 GiB system with 16 GiB reserved for UMA, WSL2 reported 7.6 GiB of host RAM with default settings. Increasing the Windows page file does not raise the [WSL2 memory limit](https://learn.microsoft.com/en-us/windows/wsl/wsl-config).
:::

### GPU not detected in WSL2 {#wsl2-780m}

If step 4 reports `No WDDM adapters found`, ROCDXG may lack a mapping for your GPU. Each line in `dids.conf` contains four fields in order: **PCI device ID, GFX major version, minor version and stepping**.

Here is how we determined the values for our Ryzen 9 7940HS with Radeon 780M.

1. **Find the device ID.** In Windows, open **Device Manager → Display adapters**, select your AMD GPU and open **Properties → Details → Hardware Ids**. Take the four hexadecimal digits after `DEV_`. For example, `VEN_1002&DEV_15BF` gives `0x15bf`.
2. **Identify the GPU architecture.** Look up your model in the [APU target table](../getting-started/installation#choose-your-apu-target). The Radeon 780M target is `gfx1103`, which gives major version `11`, minor version `0` and stepping `3`.
3. **Add the mapping.** If the device ID is missing from both the [ROCDXG built-in table](https://github.com/ROCm/librocdxg/blob/v1.2.1/shared/src/utils.cpp) and `dids.conf`, run the following command in Ubuntu. Replace the example values in quotes with the values from steps 1 and 2. Append each device ID only once.

   ```sh
   echo '0x15bf,11,0,3' | sudo tee -a /opt/rocm/share/rocdxg/dids.conf
   ```

Repeat the test in step 4. Our Radeon 780M passed the GPU test after we added this mapping.
