# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    ("google/minimalloc", "4149a9120e3c8045213a31bc9c7a05dc7e6b7338", "."),
    ("abseil/abseil-cpp", "b75a3ff4afda9654649328e25555181759d7ad69", "external/abseil-cpp"),
    ("google/googletest", "391ce627def20c1e8a54d10b12949b15086473dd", "external/googletest"),
)


def extract(repo, rev, target):
    archive = ROOT / "build" / "minimalloc" / f"{repo.split('/')[-1]}-{rev}.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        staging = archive.with_suffix(".tmp")
        with staging.open("wb") as stream:
            subprocess.run(["gh", "api", f"repos/{repo}/tarball/{rev}"], stdout=stream, check=True)
        staging.replace(archive)

    with tarfile.open(archive) as source:
        prefix = source.getnames()[0] + "/"

        def strip_root(member, dest):
            if not member.name.startswith(prefix):
                return None
            return tarfile.data_filter(member.replace(name=member.name[len(prefix):]), dest)

        source.extractall(target, filter=strip_root)


def main():
    with TemporaryDirectory() as directory:
        for repo, rev, subdir in SOURCES:
            extract(repo, rev, Path(directory) / subdir)
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps",
                        "-w", str(ROOT / "build" / "minimalloc"), directory], check=True)


if __name__ == "__main__":
    main()
