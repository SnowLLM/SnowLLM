# SPDX-License-Identifier: Apache-2.0
import argparse
import hashlib
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

PYTHON = "3.14.10"
PYTHON_SHA256 = "f54ba67c9951c3d773ea47d2bb095150c037c399f0423a968bcda22809241784"
ROCM = "7.14.0"
TARGETS = ("gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def prepare(work, version):
    package = work / "python.nupkg"
    url = f"https://api.nuget.org/v3-flatcontainer/python/{PYTHON}/python.{PYTHON}.nupkg"
    run("curl.exe", "-fsSL", "--retry", "4", "-o", package, url)
    if sha256(package) != PYTHON_SHA256:
        raise ValueError("CPython package checksum mismatch")
    with zipfile.ZipFile(package) as archive:
        archive.extractall(work)
    root = work / "SnowLLM"
    (work / "tools").rename(root)
    python = root / "python.exe"
    pip = [python, "-I", "-B", "-m", "pip", "--isolated", "--disable-pip-version-check",
           "--no-cache-dir", "install", "--no-compile", "--no-warn-script-location", "--timeout", "120"]
    devices = ",".join(f"device-{target}" for target in TARGETS)
    run(*pip, "--index-url", "https://repo.amd.com/rocm/whl-multi-arch/",
        f"torch[{devices}]==2.12.0+rocm{ROCM}", f"torchvision==0.27.0+rocm{ROCM}")
    run(*pip, "--only-binary=:all:", f"snowllm=={version}")

    # Generated console launchers embed the absolute build path.
    shutil.rmtree(root / "Scripts")
    core = root / "Lib/site-packages/_rocm_sdk_core"
    shutil.rmtree(core / "lib/llvm/bin")
    for tool in (core / "bin").iterdir():
        if tool.name.endswith((".exe", ".bat", "_helper", "hipdemangleatp")):
            tool.unlink()

    (root / "python314._pth").write_text("Lib\nDLLs\n.\nLib\\site-packages\nimport site\n")
    command = '@echo off\n"%~dp0python.exe" -I -B -m snowllm.cli '
    (root / "snowllm.cmd").write_text(command + "%*\n")
    (root / "WebUI.cmd").write_text(command + "webui\nif errorlevel 1 pause\n")
    (root / "README.txt").write_text(f"""SnowLLM {version} for Windows x64

Extract the entire SnowLLM folder to a short path on Windows 11.
An AMD graphics driver compatible with ROCm {ROCM} is required.
Double-click WebUI.cmd to start the web interface.
In PowerShell, run .\\snowllm.cmd --help for command line options.

Includes CPython {PYTHON} with pip, PyTorch, torchvision and the ROCm runtime
for {', '.join(TARGETS)}. Model weights are separate.
See LICENSE.txt for CPython and Lib\\site-packages for dependency notices.
""")
    return root


def pack(root, archive):
    # A large shared dictionary compresses the similar per-device MIOpen DLLs.
    group = "SnowLLM/Lib/site-packages/_rocm_sdk_libraries/bin/MIOpenCKGroupedConv_gfx*.dll"
    common = ["7z", "a", archive, "-mx=7", "-mmt=2", "-ms=on", "-mtm=off", "-mf=off"]
    run(*common, "-md=384m", group, cwd=root.parent)
    run(*common, "-md=128m", "-x!" + group, "-xr!__pycache__", root.name, cwd=root.parent)
    if archive.stat().st_size >= 2**31:
        raise ValueError("Windows archive exceeds the GitHub release asset limit")


def verify(archive, version, work):
    dest = work / "extracted"
    dest.mkdir()
    run("tar.exe", "-xf", archive, "-C", dest)
    root = dest / "SnowLLM"
    if any(root.rglob("*.pyc")):
        raise ValueError("Unexpected bytecode in the Windows archive")
    python = root / "python.exe"
    run(python, "-I", "-B", "-m", "pip", "--disable-pip-version-check", "check")
    run(python, "-I", "-B", "-c", """
import sys
from importlib.metadata import version
assert version('snowllm') == sys.argv[1]
for target in sys.argv[2:]:
    print(target, version('amd-torch-device-' + target), version('rocm-sdk-device-' + target))
""", version, *TARGETS)
    run(root / "snowllm.cmd", "--version", cwd=dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:\.dev[0-9]+)?", args.version):
        parser.error("expected a published SnowLLM version")
    output = Path("dist").resolve()
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        root = prepare(work, args.version)
        archive = work / f"SnowLLM-{args.version}-windows-x64.7z"
        pack(root, archive)
        shutil.rmtree(root)
        verify(archive, args.version, work)
        print(f"{sha256(archive)}  {archive.name}")
        shutil.move(archive, output / archive.name)
