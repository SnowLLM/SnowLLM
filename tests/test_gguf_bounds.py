# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from struct import pack
import tempfile
import unittest
from unittest.mock import patch

from snowllm.checkpoint import gguf
from snowllm.errors import SnowLLMError

TEST_TAGS = ('cpu', 'unit')


def string(value):
    return pack('<Q', len(value)) + value


def tensor(name=b'w', dims=(1,), offset=0, kind=0):
    return string(name) + pack(f'<I{len(dims)}QIQ', len(dims), *dims, kind, offset)


def checkpoint(tensors=(), fields=(), payload=b''):
    data = pack('<4sIQQ', b'GGUF', 3, len(tensors), len(fields))
    data += b''.join(fields) + b''.join(tensors)
    return data + bytes(-len(data) % 32) + payload


class GGUFBounds(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'test.gguf'

    def reject(self, data, reason):
        self.path.write_bytes(data)
        with self.assertRaisesRegex(SnowLLMError, reason):
            gguf.GGUF(self.path)

    def test_header_limits_before_decoding(self):
        self.reject(b'', 'empty')
        self.reject(b'GGUF', 'truncated')
        for n, k, reason in [(gguf.MAX_GGUF_TENSORS + 1, 0, 'tensor count'),
                             (0, gguf.MAX_GGUF_KV + 1, 'metadata count')]:
            self.reject(pack('<4sIQQ', b'GGUF', 3, n, k), reason)
        key = string(b'key')
        self.reject(checkpoint(fields=[key + pack('<IQ', gguf.STRING, gguf.MAX_GGUF_STRING_BYTES + 1)]),
                    'string exceeds')
        for kind in (gguf.U8, gguf.ARRAY, gguf.STRING):
            field = key + pack('<IIQ', gguf.ARRAY, kind, gguf.MAX_GGUF_ARRAY_ITEMS + 1)
            self.reject(checkpoint(fields=[field]), 'element limit')
        for value in (pack('<II', gguf.U32, 0), pack('<II', gguf.U32, 3), pack('<If', gguf.F32, 32.)):
            self.reject(checkpoint(fields=[string(b'general.alignment') + value]), 'alignment')

    def test_nested_arrays(self):
        field = string(b'key') + pack('<I', gguf.ARRAY)
        inner = pack('<IQ', gguf.ARRAY, 1)
        leaf = pack('<IQ', gguf.STRING, 1) + string(b'value')
        with patch.object(gguf, 'MAX_GGUF_ARRAY_DEPTH', 2):
            self.path.write_bytes(checkpoint(fields=[field + inner + leaf]))
            self.assertEqual(gguf.GGUF(self.path).kv['key'], [['value']])
            self.reject(checkpoint(fields=[field + inner * 2 + leaf]), 'nesting')
        with patch.object(gguf, 'MAX_GGUF_ARRAY_ITEMS', 1):
            self.reject(checkpoint(fields=[field + inner + leaf]), 'element limit')

    def test_limits_accumulate_across_shards(self):
        field = string(b'key') + pack('<IIQBB', gguf.ARRAY, gguf.U8, 2, 1, 2)
        first = self.path.with_name('test-00001-of-00002.gguf')
        second = self.path.with_name('test-00002-of-00002.gguf')
        for path, name in [(first, b'a'), (second, b'b')]:
            path.write_bytes(checkpoint([tensor(name)], [field], b'abcd'))
        self.assertEqual(gguf.GGUF(first).kv['key'], [1, 2])
        for key, limit, reason in [('MAX_GGUF_ARRAY_ITEMS', 3, 'element limit'),
                                   ('MAX_GGUF_KV', 1, 'metadata count'),
                                   ('MAX_GGUF_TENSORS', 1, 'tensor count'),
                                   ('MAX_GGUF_HEADER_BYTES', first.stat().st_size, 'byte limit')]:
            with self.subTest(key=key), patch.object(gguf, key, limit), self.assertRaisesRegex(SnowLLMError, reason):
                gguf.GGUF(first)
        first.write_bytes(first.read_bytes()[:-1])
        with self.assertRaisesRegex(SnowLLMError, 'truncated'):
            gguf.GGUF(first)

    def test_tensor_bounds(self):
        for spec, reason in [(tensor(dims=()), 'rank'), (tensor(dims=(1,) * 5), 'rank'),
                             (tensor(dims=(0,)), 'dimensions'), (tensor(dims=(1 << 62, 2)), 'dimensions'),
                             (tensor(dims=(1 << 62,)), 'byte size'), (tensor(offset=1), 'unaligned'),
                             (tensor(offset=1 << 63), 'out-of-range'), (tensor(dims=(2,)), 'truncated')]:
            with self.subTest(reason=reason):
                self.reject(checkpoint([spec], payload=b'abcd'), reason)
        self.reject(checkpoint([tensor(b'a'), tensor(b'b')], payload=bytes(64)), 'overlapping')
        self.path.write_bytes(checkpoint([tensor(b'b', offset=32), tensor(b'a')], payload=bytes(32) + b'abcd'))
        self.assertEqual(gguf.GGUF(self.path).read('b'), b'abcd')

    def test_byte_ranges_validate_combined_length(self):
        first, second = (self.path.with_suffix(f'.gguf.part{i}-of-2') for i in (1, 2))
        field = string(b'split.count') + pack('<II', gguf.U32, 1)
        first.write_bytes(checkpoint([tensor()], [field], b'ab'))
        second.write_bytes(b'cd')
        g = gguf.GGUF(first)
        self.assertEqual(g.read('w'), b'abcd')
        with self.assertRaisesRegex(SnowLLMError, 'exceeds tensor'):
            g.read('w', 2, 3)
        second.write_bytes(b'c')
        with self.assertRaisesRegex(SnowLLMError, 'truncated'):
            gguf.GGUF(first)

    def test_single_file_split_metadata(self):
        for key in (b'split.count', b'split.tensors.count'):
            field = string(key) + pack('<II', gguf.U32, 2)
            self.reject(checkpoint([tensor()], [field], b'abcd'), 'does not match')


if __name__ == '__main__':
    unittest.main()
