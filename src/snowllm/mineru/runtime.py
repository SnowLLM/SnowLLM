# SPDX-License-Identifier: Apache-2.0
import asyncio
from pathlib import Path

from .. import tensor as st
from .graphs import GraphCache
from .onnx import Session
from .wire import PROTOCOL


COMPONENTS = {
    'layout': 'Layout/PP-DocLayoutV2/inference.onnx',
    'formula': 'MFR/pp_formulanet_plus_m/PP-FormulaNet_plus-M.onnx',
    'ocr_det': 'OCR/paddleocr/ch_PP-OCRv6_tiny_det_infer.onnx',
    'ocr_rec': 'OCR/paddleocr/ch_PP-OCRv6_small_rec_infer.onnx',
    'seal_det': 'OCR/paddleocr/seal_PP-OCRv4_det_infer.onnx',
    'table_cls': 'Table/PP-LCNet_x1_0_table_cls.onnx',
    'table_unet': 'Table/unet.onnx',
    'table_slanet': 'Table/slanet-plus.onnx',
}


class MinerURuntime:
    def __init__(self, root, limits, *, enforce_eager=False):
        base = Path(root) / 'small-models'
        if not (base / COMPONENTS['layout']).is_file():
            raise FileNotFoundError('MinerU requires the ONNX bundle. Run snowllm pull b/mineru')
        self.assets = {}
        self.model_bytes = 0
        for relative in COMPONENTS.values():
            path = base / relative
            self.model_bytes += path.stat().st_size
            if not relative.startswith('Table/'):
                config = path.with_suffix('.yml') if path.stem == 'inference' else path.with_name(
                    path.stem.removesuffix('_infer') + '_inference.yml')
                self.assets[config.relative_to(base).as_posix()] = config.read_text(encoding='utf-8')
        self.limits = limits
        self.state = self.engine = self.loop = None
        self.closed = self.disposed = False
        self.tasks = set()
        self.models = {}
        self.graphs = GraphCache(lambda: self.limit, enabled=not enforce_eager)
        try:
            for name, path in COMPONENTS.items():
                self.models[name] = Session(base / path, recognize=name == 'ocr_rec', admit=self.graphs.admit)
            self.device_bytes = sum(model.weight_bytes for model in self.models.values())
        except ImportError as exc:
            self.close()
            raise RuntimeError('Install snowllm[mineru] with Python 3.11–3.14 to use GPU ONNX inference') from exc
        except BaseException:
            self.close()
            raise

    @property
    def limit(self):
        return self.limits.gpu_limit(st.cuda.get_device_properties(0).total_memory)

    def bind(self, state):
        self.state, self.engine = state, state.engine
        state.engine.mineru = self
        state.model.visual._memory_admit = self.graphs.admit
        state.model.visual._native_graph_cache = self.graphs
        state.model.visual._native_eager = True
        state.model.visual._native_graph_after = 3
        state.model.visual._native_graph_max_rows = 1024
        state.engine.engine.runtime_config.update(
            runtime='mineru', auxiliary_model_bytes=self.model_bytes,
            auxiliary_device_bytes=self.device_bytes,
            auxiliary_inference_path='/v1/inference')
        state.engine.memory['auxiliary_device'] = self.device_bytes
        for name in ('weights', 'total', 'load_peak'):
            if name in state.engine.memory:
                state.engine.memory[name] += self.device_bytes

    def start(self):
        self.loop = asyncio.get_running_loop()

    def check_cancelled(self):
        if self.closed:
            raise RuntimeError('auxiliary model service is closed')

    def gpu_call(self, function):
        self.check_cancelled()
        return function()

    def describe(self):
        components = {name: dict(checkpoint=COMPONENTS[name], **model.spec)
                      for name, model in self.models.items()}
        return dict(protocol=PROTOCOL, model=self.state.model_name, components=components, assets=self.assets)

    def forward(self, component, inputs):
        self.check_cancelled()
        if component not in self.models:
            raise ValueError(f'unknown auxiliary component: {component}')
        return self.models[component].run(inputs)

    async def infer(self, component, inputs):
        self.check_cancelled()
        task = asyncio.create_task(self.engine.call(lambda: self.forward(component, inputs)))
        self.tasks.add(task)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if not task.cancelled():
                task.exception()
            raise
        finally:
            self.tasks.discard(task)

    def cancel(self):
        self.closed = True

    async def aclose(self):
        self.closed = True
        if self.tasks:
            await asyncio.gather(*tuple(self.tasks), return_exceptions=True)

    def close(self):
        if self.disposed:
            return
        self.disposed = self.closed = True
        self.graphs.clear()
        self.models.clear()
        self.state = self.engine = None
