# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ... import device_alloc, ops, snow, tensor as st
from ..._platform import gpu_memory_snapshot
from ...engine.host_io import MappedBuffer
from ...errors import SnowLLMError
from ...ops._common import _chk, _stream
from ...tensor import scheduling

if TYPE_CHECKING:
    from ...engine.request import Request
    from ...engine.runner import Runner
    from .ple import PleTable


class DevicePle:
    @classmethod
    def reserve(cls, runner: Runner, table: PleTable) -> DevicePle | None:
        from ...engine.device_decode import device_decode_enabled
        if (not device_decode_enabled(runner) or not getattr(runner.model, '_device_ple_enabled', True)
                or not runner.ple_mods
                or table.quant != 'IQ4_NL' or not table.byte_ranges):
            return None
        geo = table.geo
        if (geo.ngram_size, geo.ple_heads, geo.ple_head_dim, table.row_bytes) != (3, 16, 128, 72):
            return None
        if (len(geo.ngram_multipliers) != 3 or len(geo.ngram_vocab_sizes) != 16
                or len(geo.ngram_offsets) != 16 or min(geo.ngram_vocab_sizes) <= 0
                or min(geo.ngram_offsets) < 0):
            raise SnowLLMError("invalid PLE n-gram metadata")
        return cls(table, runner.gpu_util, min(runner.num_spec + 1, 32))

    def __init__(self, table: PleTable, gpu_util: float, width: int):
        self.table = table
        g = table.geo
        self.gpu_util = gpu_util
        self.table_bytes = table.rows * table.row_bytes
        self.data: st.Tensor | None = None
        self.raw = snow.empty(width, g.ple_heads * table.row_bytes, dtype=st.uint8, device='cuda')
        self.params = snow.tensor([g.ple_eos_token_id, *g.ngram_multipliers, *g.ngram_vocab_sizes,
                                   *g.ngram_offsets], dtype=st.int64, device='cuda')
        self.history = MappedBuffer(st.int64)
        self.history.reserve(3)

    @property
    def resident_bytes(self) -> int:
        return self.data.nbytes if self.data is not None else 0

    def unload(self) -> None:
        self.history.write([0, -1, -1], fixed=True)
        self.data = None

    def load(self) -> bool:
        if self.data is not None:
            return True
        if self.raw.is_meta or ops.drying() is not None:
            return False
        memory = gpu_memory_snapshot()
        if self.table_bytes > memory.allowance(int(self.gpu_util * memory.total)):
            return False
        try:
            data = snow.empty(self.table_bytes, dtype=st.uint8, device='cuda')
        except (st.OutOfMemoryError, device_alloc.SegmentError) as exc:
            device_alloc.check_optional_failure(exc)
            return False
        self._upload(data)
        self.data = data
        return True

    def _upload(self, data: st.Tensor) -> None:
        # The normal gather buffer is idle at startup. Each upload finishes before the next read.
        self.table._copied.synchronize()
        staging = self.table._staging.host
        if staging is None or not staging.numel():
            raise SnowLLMError("missing PLE staging buffer")
        view = memoryview(staging.numpy())
        cursor = 0
        for path, offset, size in self.table.byte_ranges:
            with path.open('rb', buffering=0) as source:
                source.seek(offset)
                while size:
                    n = source.readinto(view[:min(len(view), size)])
                    if not n or cursor + n > data.nbytes:
                        raise SnowLLMError(f"invalid PLE payload in {path}")
                    st.cuda.memcpy(data.data_ptr() + cursor, staging.data_ptr(), n)
                    size -= n
                    cursor += n
        if cursor != data.nbytes:
            raise SnowLLMError("incomplete PLE payload")

    def prepare(self, request: Request) -> None:
        if self.data is None:
            raise SnowLLMError("device PLE table is not loaded")
        past = [-1, -1, *request.tail(3)[:-1]]
        self.history.write([self.data.data_ptr(), past[-1], past[-2]], fixed=True)

    def capture(self, runner: Runner, input_ids: st.Tensor):
        _chk(input_ids, 'input_ids', st.int64, 1)
        return self._capture(runner, input_ids)

    def capture_mtp(self, runner: Runner, input_ids: st.Tensor, tokens: st.Tensor, cached: st.Tensor):
        width = input_ids.numel()
        if not 1 <= width <= self.raw.shape[0] or not tokens.numel():
            raise SnowLLMError("MTP PLE inputs exceed the reserved window")
        _chk(input_ids, 'input_ids', st.int64, width)
        _chk(tokens, 'tokens', st.int32, tokens.numel())
        _chk(cached, 'cached', st.int64, 1)
        return self._capture(runner, input_ids, tokens, cached)

    def _capture(self, runner, input_ids, tokens=None, cached=None):
        fn = scheduling.ple_rows(mtp=tokens is not None)
        width = input_ids.numel()
        # Capture and warmup do not consume a request or require the table to be loaded.
        history = self.history.write([0, -1, -1], fixed=True)
        args = [t.data_ptr() for t in (self.params, history, input_ids, self.raw)]
        if tokens is not None:
            args.extend((tokens.data_ptr(), cached.data_ptr(), tokens.numel(), width))
        runtime = runner.runtime
        _, prepared_bytes, _ = runtime._ple_layout(runner, width, False)
        rows = np.zeros((width, self.table.geo.ple_heads), dtype=np.int64)

        def run():
            scheduling.check(fn(*args, _stream()))
            runtime._gather(runner, rows, 0, width, width if prepared_bytes else 0, self.raw)

        return run
