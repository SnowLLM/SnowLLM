# SPDX-License-Identifier: Apache-2.0
from contextlib import ExitStack
import os
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np

if 'SNOWLLM_LIB' not in os.environ:
    from snowllm_kernels import LIB
    os.environ['SNOWLLM_LIB'] = str(LIB)

from _tensor_reference import equal
from snowllm import _capi, ops, snow, tensor as st
from snowllm.engine.runner import Runner
from snowllm.checkpoint.gguf.dequant import dequantize
from snowllm.models.qwen4exp.runtime import Qwen4ExpRuntime
from snowllm.models.qwen4exp.ple import PleTable
from snowllm.models.embedding_table import _row_reader
from snowllm.models.embedding_stream import IQ4ReadStream


def main():
    _capi.select_geometry(_capi.GEO_QWEN38_FLASH_NEXT)
    rng = np.random.default_rng(817)
    data = rng.integers(0, 256, (129, 90), dtype=np.uint8)
    scales = rng.normal(size=(129, 5)).astype(np.float16)
    data.reshape(-1, 18)[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    rows = rng.integers(0, len(data), (64, 16), dtype=np.int64)
    rows[:, 1] = rows[:, 0]
    next_rows = rows[:29, ::-1].copy()
    release = threading.Event()

    with tempfile.TemporaryDirectory() as directory, ExitStack() as cleanup:
        path = Path(directory) / 'table.gguf'
        path.write_bytes(bytes(192) + data.tobytes())
        reader = _row_reader(path, 192, len(data), 90)
        cleanup.callback(reader.close)

        class DelayedReader:
            def close(self):
                pass

            def read(self, ids, target):
                if not release.wait(20):
                    raise TimeoutError('consumer submission blocked on the file read')
                reader.read(ids, target)

        geo = SimpleNamespace(ple_heads=16, ple_head_dim=160, ple_embed_dim=2560,
                              ngram_offsets=(0,), ngram_vocab_sizes=(len(data),))
        table = PleTable.__new__(PleTable)
        table._init_rows(geo, len(data), 90, 'IQ4_NL', DelayedReader())
        stream = table.file_stream = IQ4ReadStream.create(table.reader, len(rows), geo.ple_heads * table.row_bytes)
        assert stream is not None, 'required read gate missing from native wheel'
        try:
            table.reserve_gather(len(rows), packed=True)
            prepared = snow.empty(len(rows), geo.ple_embed_dim, dtype=st.float32, device='cuda')
            packed = snow.empty(ops.ple_prepared_bytes(len(rows)), dtype=st.uint8, device='cuda')
            runner = object.__new__(Runner)
            runner.runtime = Qwen4ExpRuntime()
            runner.ple_table, runner.ple_gather_buffer = table, prepared
            runner.ple_emb = packed.view(st.bfloat16).view(-1, geo.ple_embed_dim)
            main_stream = st.cuda.current_stream()
            stream.stream.wait_stream(main_stream)
            current = table.row_ids(len(rows))
            np.copyto(current, rows)
            slot = stream.take(current)
            with st.cuda.stream(stream.stream):
                runner.runtime._gather(runner, rows, 0, len(rows), len(rows), slot.device)
                ready = stream.stream.record_event()
            ahead = table.row_ids(len(next_rows), reading=slot)
            assert not np.shares_memory(current, ahead)
            np.copyto(ahead, next_rows)
            stream.prefetch(ahead)
            main_stream.wait_event(ready)
            assert not ready.query(), 'GPU consumed the rows before the file read finished'
            release.set()
            reference = st.from_numpy(data[rows].copy()).cuda()
            expected = dequantize(reference.flatten(), 'IQ4_NL', rows.size * 160,
                                  st.float32).reshape(len(rows), -1)
            expected_packed = st.empty_like(packed)
            ops.ple_pack_fp32(expected, expected_packed, 0, len(rows))
            assert equal(expected, prepared) and equal(packed, expected_packed)
            table.gather(rows, raw=slot.device, packed_out=packed)
            assert equal(packed, expected_packed)
            stream.release(slot)
            pending = stream.pending
            current = table.row_ids(len(next_rows))
            assert not np.shares_memory(current, ahead)
            np.copyto(current, next_rows)
            slot = stream.take(current)
            assert slot is pending
            main_stream.wait_event(slot.copied)
            assert equal(slot.device[:len(next_rows)], data[next_rows].reshape(len(next_rows), -1))
            ahead = table.row_ids(len(rows), reading=slot)
            assert not np.shares_memory(ahead, slot.rows)
            np.copyto(ahead, rows)
            stream.prefetch(ahead)
            stream.release(slot)
            current = table.row_ids(len(next_rows))
            assert not np.shares_memory(current, ahead)
            np.copyto(current, next_rows)
            slot = stream.take(current)
            assert slot.rows is current
            stream.release(slot)

            class FailedReader:
                def read(self, ids, target):
                    raise OSError('injected read failure')

            stream.reader = FailedReader()
            slot = stream.take(rows)
            try:
                stream.release(slot)
            except OSError as exc:
                assert str(exc) == 'injected read failure' and stream.error is exc
            else:
                raise AssertionError('missing file read error')
        finally:
            release.set()
            table.close()
    print('PASS', st.cuda.get_device_name(), type(reader).__name__,
          'delayed read, consumer event, IQ4_NL, packed bytes, lookahead reuse/mismatch, failed read')


if __name__ == '__main__':
    main()
