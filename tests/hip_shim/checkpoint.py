# SPDX-License-Identifier: Apache-2.0
import json
import math
from pathlib import Path
from struct import pack

from snowllm.checkpoint import gguf


def string(value):
    raw = value.encode()
    return pack('<Q', len(raw)) + raw


SCALAR = {int: gguf.I64, float: gguf.F32, bool: gguf.BOOL}


def field(value):
    if isinstance(value, str):
        return pack('<I', gguf.STRING) + string(value)
    if isinstance(value, list):
        kind = SCALAR[type(value[0])]
        return pack('<IIQ', gguf.ARRAY, kind, len(value)) + pack('<' + gguf._SCALAR[kind][1] * len(value), *value)
    kind = SCALAR[type(value)]
    return pack('<I', kind) + pack(gguf._SCALAR[kind], value)


def checkpoint(path, variant, projection=None):
    meta = json.loads(Path(__file__).with_name(variant + '.json').read_text())
    vocab = meta.pop('vocab')
    arch = meta['general.architecture']
    prefix = 'v.blk' if arch == 'clip' else 'blk'
    if projection is not None:
        meta['clip.vision.projection_dim'] = projection
    kinds = {q.name: n for n, q in gguf.TYPES.items()}
    tensors = []
    for name, quant, shape, layers in meta.pop('tensors'):
        if projection is not None and name.startswith('mm.2.'):
            shape[0] = projection
        if isinstance(layers, str):
            layers = range(*map(int, layers.split(':')))
        for i in layers or [None]:
            key = name if i is None else f'{prefix}.{i}.{name}'
            tensors.append((key, kinds[quant], shape))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        f.write(gguf.MAGIC + pack('<IQQ', 3, len(tensors), len(meta) + 2 * bool(vocab)))
        for k, v in meta.items():
            f.write(string(k) + field(v))
        if vocab:
            f.write(string('tokenizer.ggml.tokens') + pack('<IIQ', gguf.ARRAY, gguf.STRING, vocab))
            # One printable ASCII character per token, with no BPE merges.
            for i in range(vocab):
                token = chr(i + 33) if i < 94 else f'<{i}>'
                f.write(string('<|image_pad|>' if i == 248056 else token))
            f.write(string('tokenizer.ggml.merges') + pack('<IIQ', gguf.ARRAY, gguf.STRING, 0))
        offset = 0
        for key, kind, shape in tensors:
            f.write(string(key) + pack('<I' + 'Q' * len(shape) + 'IQ', len(shape), *reversed(shape), kind, offset))
            offset += gguf.TYPES[kind].nbytes(math.prod(shape))
            offset += -offset % 32
        # Only the header is backed by storage, even for a full-size model.
        f.truncate(f.tell() + (-f.tell() % 32) + offset)
    return meta.get(f'{arch}.embedding_length')


def describe(path):
    from collections import defaultdict
    import re

    g = gguf.GGUF(path)
    fields = {'general.architecture', 'general.type', 'tokenizer.ggml.model', 'tokenizer.ggml.pre',
              'tokenizer.ggml.eos_token_id', 'tokenizer.ggml.bos_token_id'}
    meta = {'vocab': len(g.get('tokenizer.ggml.tokens', []))}
    meta.update((k, v) for k, v in g.kv.items() if k.startswith(g.arch + '.') or k in fields)
    groups = defaultdict(list)
    for name, tensor in g.tensors.items():
        m = re.fullmatch(r'(?:v\.)?blk\.(\d+)\.(.*)', name)
        indices = groups[m[2] if m else name, tensor.quant.name, tensor.shape]
        if m:
            indices.append(int(m[1]))

    def layers(indices):
        values = sorted(indices)
        strides = {b - a for a, b in zip(values, values[1:])}
        if len(values) >= 3 and len(strides) == 1:
            return f'{values[0]}:{values[-1]+1}:{strides.pop()}'
        return values or None

    headers = [f'  {json.dumps(k)}: {json.dumps(v)},' for k, v in meta.items()]
    rows = ['    ' + json.dumps([*key, layers(indices)]) for key, indices in sorted(groups.items())]
    return '\n'.join(['{', *headers, '  "tensors": [', ',\n'.join(rows), '  ]', '}', ''])


if __name__ == '__main__':
    import sys
    print(describe(Path(sys.argv[1])), end='')
