# SPDX-License-Identifier: Apache-2.0
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from snowllm import tensor as st
from snowllm.checkpoint.gguf import GGUF

TEST_TAGS = ('hip_shim', 'unit', 'numerical')


class MtpExportTests(unittest.TestCase):
    def test_split_gate_up_and_gamma_across_shards(self):
        script = Path(__file__).resolve().parents[1] / 'scripts' / 'make-mtp-gguf.py'
        spec = importlib.util.spec_from_file_location('make_mtp_gguf', script)
        export = importlib.util.module_from_spec(spec)
        with patch.object(sys, 'path', sys.path.copy()):
            spec.loader.exec_module(export)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wm = {}
            def write(name, values):
                header, data = {}, bytearray()
                for key, value in values.items():
                    wm[key] = name
                    start = len(data)
                    data.extend(value.tobytes())
                    header[key] = dict(shape=value.shape, dtype='BF16' if value.dtype == st.bfloat16 else 'F32',
                                       data_offsets=[start, len(data)])
                raw = json.dumps(header).encode()
                raw += b' ' * (-len(raw) % 8)
                (root / name).write_bytes(len(raw).to_bytes(8, 'little') + raw + data)

            pair = np.arange(48, dtype=np.float32).reshape(2, 6, 4).astype(st.bfloat16)
            gamma = np.arange(8, dtype=np.float32) / 4
            write('a.safetensors', {'mtp.layers.0.mlp.experts.gate_up_proj': pair})
            write('b.safetensors', {key: gamma for key, _, _ in export.TOP})
            (root / 'model.safetensors.index.json').write_text(json.dumps(dict(weight_map=wm)))
            with patch.object(sys, 'argv', [str(script), directory, directory]), contextlib.redirect_stdout(io.StringIO()):
                export.main()
            out = root / 'mtp-BF16.gguf'
            reader = GGUF(out)
            payload = out.read_bytes()
            for name, expected in [('mtp.ffn_gate_exps.weight', pair[:, :3]),
                                   ('mtp.ffn_up_exps.weight', pair[:, 3:]),
                                   ('mtp.norm.weight', gamma+1), ('mtp.fc.weight', gamma.astype(st.bfloat16))]:
                offset = reader.file_offset(name)
                self.assertEqual(reader[name].shape, expected.shape)
                self.assertEqual(payload[offset:offset+expected.nbytes], expected.tobytes())
