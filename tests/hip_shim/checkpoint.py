# SPDX-License-Identifier: Apache-2.0
import json
import math
from pathlib import Path
from struct import pack

from snowllm.checkpoint import gguf


FIXTURES = Path(__file__).with_name('fixtures')


def indices(values):
    return range(*map(int, values.split(':'))) if isinstance(values, str) else values


def safetensors(root, key):
    from itertools import product

    data = json.loads((FIXTURES / (key + '.json')).read_text())
    root.mkdir(parents=True, exist_ok=True)
    if data['config']:
        (root / 'config.json').write_text(json.dumps(data['config']))
    sizes = dict(BF16=2, F32=4, I64=8, F8_E4M3=1, F8_E8M0=1)
    header = {}
    offset = 0
    for template, dtype, shape, *axes in data['tensors']:
        for pos in product(*map(indices, axes)):
            name = template.format(*pos)
            end = offset + sizes[dtype] * math.prod(shape)
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
            offset = end
    raw = json.dumps(header).encode()
    raw += b' ' * (-len(raw) % 8)
    with (root / 'model.safetensors').open('xb') as f:
        f.write(pack('<Q', len(raw)) + raw)
        f.truncate(f.tell() + offset)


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


def markers(arch, meta):
    if meta.get('qwen35moe.rope.section_order') == 'zyxt':
        return ('<|image_pad|>', '<|video_pad|>', '<image>', '</image>', '<slice>', '</slice>', 'Ċ')
    if arch == 'deepseek41':
        return ('<｜deepseek_image｜>',)
    if arch == 'inkling2_loop':
        return ('<|message_model|>', '<|end_message|>', '<|content_thinking|>', '<|content_text|>',
                '<|content_invoke_tool_json|>', '<|unused_200054|>')
    if arch in ('glm5-next', 'gemma4'):
        return ('<|image|>',)
    return ('<|image_pad|>',) if arch.startswith('qwen') else ()


def vq_headers(f, start, name, size, meta):
    layer = int(name.split('.')[1])
    experts = meta['deepseek4.mtp.expert_count' if name.startswith('mtp.') else 'deepseek4.expert_count']
    hidden = meta['deepseek4.embedding_length']
    ff = meta['deepseek4.expert_feed_forward_length']
    # The 1017 VQ layout uses 13-bit indices only in the first 14 target layers.
    words = 8192 if name.startswith('blk.') and layer < 14 else 4096
    book = 16 + experts * 24
    pos = book + words * 8
    offsets = []
    for i in range(experts * 3):
        offsets.append(pos)
        rows, cols = (hidden, ff) if i % 3 == 2 else (ff, hidden)
        f.seek(start + pos)
        f.write(pack('<4sHHIIIIQ', b'DQV3', 8, words, rows, cols, 3 if words == 8192 else 1, 12, book))
        pos += 32 + rows * 2 + rows * cols * (13 if words == 8192 else 12) // 64 + 8
    assert pos == size
    f.seek(start)
    f.write(pack('<4sIII', b'DQVL', 3, layer, experts) + pack(f'<{len(offsets)}Q', *offsets))


def checkpoint(path, variant, projection=None, *, startup=False):
    meta = json.loads((FIXTURES / (variant + '.json')).read_text())
    vocab = meta.pop('vocab')
    arch = meta['general.architecture']
    if arch == 'deepseek41':
        meta['deepseek41.engram.token_map'] = [i % meta['deepseek41.engram.compressed_vocab_size'] for i in range(vocab)]
    prefix = 'v.blk' if arch == 'clip' else 'blk'
    if projection is not None:
        meta['clip.vision.projection_dim'] = projection
    kinds = {q.name: n for n, q in gguf.TYPES.items()}
    kinds['VQ'] = 42
    tensors = []
    for name, quant, shape, layers in meta.pop('tensors'):
        if projection is not None and name.startswith('mm.2.'):
            shape[0] = projection
        for i in indices(layers) or [None]:
            key = name if i is None else f'{prefix}.{i}.{name}'
            tensors.append((key, kinds[quant], shape, quant))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        f.write(gguf.MAGIC + pack('<IQQ', 3, len(tensors), len(meta) + 2 * bool(vocab)))
        for k, v in meta.items():
            f.write(string(k) + field(v))
        if vocab:
            f.write(string('tokenizer.ggml.tokens') + pack('<IIQ', gguf.ARRAY, gguf.STRING, vocab))
            if startup:
                special = markers(arch, meta)
                f.write(b''.join(map(string, special)) + string('') * (vocab - len(special)))
            else:
                # One printable ASCII character per token, with no BPE merges.
                for i in range(vocab):
                    token = chr(i + 33) if i < 94 else f'<{i}>'
                    f.write(string('<|image_pad|>' if i == 248056 else token))
            f.write(string('tokenizer.ggml.merges') + pack('<IIQ', gguf.ARRAY, gguf.STRING, 0))
        offset = 0
        blobs = []
        primes = None
        for key, kind, shape, quant in tensors:
            f.write(string(key) + pack('<I' + 'Q' * len(shape) + 'IQ', len(shape), *reversed(shape), kind, offset))
            if key == 'engram.primes':
                primes = offset
            if quant == 'VQ':
                blobs.append((offset, key, math.prod(shape)))
            offset += math.prod(shape) if quant == 'VQ' else gguf.TYPES[kind].nbytes(math.prod(shape))
            offset += -offset % 32
        # Back only headers and the small CPU tables read during startup.
        start = f.tell() + (-f.tell() % 32)
        f.truncate(start + offset)
        if primes is not None:
            f.seek(start + primes)
            f.write(pack('<48q', *([17] * 48)))
        for pos, key, size in blobs:
            vq_headers(f, start + pos, key, size, meta)
    return meta.get(f'{arch}.embedding_length')


def describe(path):
    from collections import defaultdict
    import re

    g = gguf.GGUF(path)
    fields = {'general.architecture', 'general.type', 'tokenizer.ggml.model', 'tokenizer.ggml.pre',
              'tokenizer.ggml.eos_token_id', 'tokenizer.ggml.bos_token_id',
              'tokenizer.ggml.mask_token_id', 'tokenizer.ggml.padding_token_id'}
    meta = {'vocab': len(g.get('tokenizer.ggml.tokens', []))}
    for k, v in g.kv.items():
        if (k.startswith(g.arch + '.') or k in fields) and not k.endswith('.engram.token_map'):
            meta[k] = Path(v).name if k.endswith('.table_path') else v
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


def describe_safetensors(root):
    from collections import defaultdict
    from itertools import product
    import re
    from struct import unpack

    config_path = root / 'config.json'
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    for key in ('auto_map', 'transformers_version', '_name_or_path', 'torch_dtype'):
        config.pop(key, None)
    config.get('quantization_config', {}).pop('modules_to_not_convert', None)
    groups = defaultdict(list)
    for path in sorted(root.glob('*.safetensors')):
        with path.open('rb') as f:
            size, = unpack('<Q', f.read(8))
            if size > 100_000_000:
                raise ValueError(f'oversized safetensors header in {path}')
            header = json.loads(f.read(size))
        for name, meta in header.items():
            if name == '__metadata__':
                continue
            parts = re.split(r'(?<=\.)(\d+)(?=\.)', name)
            key = '{}'.join(parts[::2]), meta['dtype'], tuple(meta['shape'])
            groups[key].append(tuple(map(int, parts[1::2])))
    if not groups:
        raise ValueError(f'no safetensors weights in {root}')
    rows = []
    for key, positions in sorted(groups.items()):
        axes = [sorted(set(axis)) for axis in zip(*positions)]
        if sorted(positions) != list(product(*axes)):
            raise ValueError(f'non-rectangular or duplicate tensor indices for {key}')
        ranges = [f'{a[0]}:{a[-1]+1}' if len(a) > 2 and a[-1] - a[0] + 1 == len(a) else a for a in axes]
        rows.append(json.dumps([*key, *ranges]))
    settings = json.dumps(config, indent=2).replace('\n', '\n  ')
    return '{\n  "config": ' + settings + ',\n  "tensors": [\n    ' + ',\n    '.join(rows) + '\n  ]\n}'


if __name__ == '__main__':
    import sys
    path = Path(sys.argv[1])
    print(describe_safetensors(path) if path.is_dir() else describe(path).rstrip())
