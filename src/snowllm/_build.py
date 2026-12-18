# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import shutil

from setuptools.command.build_py import build_py


class BundleRecipes(build_py):
    def run(self):
        super().run()
        if self.editable_mode:
            return
        root = Path(__file__).resolve().parents[2]
        common = root / "src/snowllm_common"
        for path in common.rglob("*.py"):
            name = path.relative_to(common)
            if (root / "src/snowllm" / name).exists():
                raise FileExistsError(f"duplicate native module: {name}")
            self.copy_file(str(path), str(Path(self.build_lib) / "snowllm" / name))
        source = root / "recipes-v3"
        files = sorted(source.glob("*.json"))
        if not files:
            raise FileNotFoundError(f"no recipes to bundle in {source}")
        destination = Path(self.build_lib) / "snowllm/hub/bundle"
        if destination.exists():
            shutil.rmtree(destination)
        destination.mkdir(parents=True)
        for path in files:
            shutil.copyfile(path, destination / path.name)
        corpus = root / "benchmarks/data/pg19_context_bench.txt"
        data = Path(self.build_lib) / "snowllm/benchmark/data"
        data.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(corpus, data / corpus.name)
