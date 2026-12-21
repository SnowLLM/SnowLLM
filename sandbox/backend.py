# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import runpy
import shutil
import tempfile

from setuptools import build_meta

# Only these shared modules enter the launcher's private namespace.
COMMON = (
    'common.py', 'term.py', 'settings.py', 'host_memory.py',
    'access.py', 'locking.py', 'usage.py', 'targets.py', 'control.py',
    'model_files.py', 'safetensors_files.py', 'checkpoint/gguf/files.py',
    'hub/download.py', 'hub/inventory.py', 'hub/model_recipes.py',
    'hub/recipes.py', 'hub/recipe_cli.py',
)


def _build(build, output, settings):
    root = Path(__file__).resolve().parent
    output = str(Path(output).resolve())
    if (root / 'snowllm_sandbox/_version.py').is_file():
        return build(output, settings)
    with tempfile.TemporaryDirectory() as temp:
        stage = Path(temp)
        for name in ('README.md', 'pyproject.toml', 'backend.py', 'MANIFEST.in'):
            shutil.copyfile(root / name, stage / name)
        shutil.copyfile(root.parent / 'LICENSE', stage / 'LICENSE')
        package = stage / 'snowllm_sandbox'
        source = root.parent / 'src'
        shutil.copytree(source / package.name, package, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        common = source / 'snowllm_common'
        abi = runpy.run_path(str(common / '_version.py'))['SANDBOX_ABI']
        (package / '_version.py').write_text(f'SANDBOX_ABI = {abi}\n', encoding='utf-8')
        for name in COMMON:
            (package / name).parent.mkdir(exist_ok=True, parents=True)
            if (package / name).exists():
                raise FileExistsError(f'duplicate launcher module: {name}')
            shutil.copyfile(common / name, package / name)
        for name in ('hub', 'checkpoint', 'checkpoint/gguf'):
            (package / name / '__init__.py').touch()
        native = source / 'snowllm'
        models = runpy.run_path(str(native / 'models/__init__.py'))['supported']()
        # Some runtime classes differ from their checkpoint architecture names.
        models.extend(['DeepSeekV4ForCausalLM', 'DeepSeekV41ForCausalLM', 'Gemma4TextModel',
                       'InklingTextModel', 'TableClassifier', 'TableUNet', 'SLANet'])
        (package / '_models.py').write_text(f'MODELS = {models!r}\n', encoding='utf-8')
        recipes = package / 'hub/bundle'
        recipes.mkdir()
        for recipe in (root.parent / 'recipes-v3').glob('*.json'):
            shutil.copyfile(recipe, recipes / recipe.name)
        shutil.copytree(native / 'daemon/static', package / 'static')
        previous = Path.cwd()
        try:
            os.chdir(stage)
            return build(output, settings)
        finally:
            os.chdir(previous)


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    return _build(build_meta.build_wheel, wheel_directory, config_settings)


def build_sdist(sdist_directory, config_settings=None):
    return _build(build_meta.build_sdist, sdist_directory, config_settings)
