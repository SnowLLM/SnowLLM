# SPDX-License-Identifier: Apache-2.0

import numpy as np

from .. import snow
from .. import tensor as st
from ..ops import onnx as hip
from ..ops.image import activation
from ..tensor import ops

_DTYPES = {1: st.float32, 6: st.int32, 7: st.int64, 9: st.bool}
_BINARY = {
    'Add': 'add',
    'Mul': 'mul',
    'Sub': 'sub',
    'Div': 'div',
    'Pow': 'pow',
    'Mod': 'remainder',
    'Less': 'lt',
    'LessOrEqual': 'le',
    'GreaterOrEqual': 'ge',
    'Equal': 'eq',
    'And': 'bitwise_and',
}
_REDUCE = {'ReduceMean': 'mean', 'ReduceSum': 'sum', 'ReduceMin': 'amin', 'ReduceMax': 'amax'}


def device(value):
    if isinstance(value, st.Tensor):
        return value
    return snow.to_device(st.from_numpy(np.asarray(value)))


def dims(value):
    if isinstance(value, st.Tensor):
        raise TypeError('expected host shape metadata')
    return tuple(int(n) for n in np.ravel(value))


def scalar(value):
    if isinstance(value, st.Tensor):
        raise TypeError('expected a host scalar')
    return np.asarray(value).item()


def where(mask, yes, no):
    if not any(isinstance(v, st.Tensor) for v in (mask, yes, no)):
        return np.where(mask, yes, no)
    mask, yes, no = map(device, (mask, yes, no))
    shape = np.broadcast_shapes(mask.shape, yes.shape, no.shape)
    return ops._point('masked_fill', no, mask, yes, out=hip.empty(shape, yes.dtype))


def apply(name, args, a):
    x = args[0]
    data = any(isinstance(v, st.Tensor) for v in args)
    if name == 'Identity':
        return x
    if name == 'Shape':
        return np.asarray(x.shape[slice(a.get('start'), a.get('end'))], np.int64)
    if name == 'Cast':
        dtype = _DTYPES[a['to']]
        return x.to(dtype=dtype) if data else np.asarray(x, dtype=dtype)
    if name == 'ConstantOfShape':
        value = a.get('value', np.array([0], np.float32))
        if value.dtype.kind == 'f':
            return snow.full(dims(x), value.item(), device='cuda', dtype=value.dtype)
        return np.full(dims(x), value.item(), dtype=value.dtype)
    if name == 'Range':
        return np.arange(*map(scalar, args), dtype=x.dtype)
    if name == 'Reshape':
        shape = dims(args[1])
        if not a.get('allowzero'):
            shape = tuple(n or x.shape[i] for i, n in enumerate(shape))
        return x.reshape(shape)
    if name == 'Expand':
        shape = np.broadcast_shapes(x.shape, dims(args[1]))
        return x.expand(shape) if data else np.broadcast_to(x, shape)
    if name == 'Tile':
        repeats = dims(args[1])
        if not data:
            return np.tile(x, repeats)
        for axis, count in enumerate(repeats):
            if count != 1:
                x = st.cat((x,) * count, axis)
        return x
    if name == 'Transpose':
        return x.permute(a['perm']) if data else x.transpose(a['perm'])
    if name in ('Squeeze', 'Unsqueeze'):
        axes = dims(args[1]) if len(args) > 1 else a.get('axes')
        if axes is None:
            return x.squeeze()
        insert = name == 'Unsqueeze'
        rank = x.ndim + len(axes) if insert else x.ndim
        for axis in sorted((v % rank for v in axes), reverse=not insert):
            if insert:
                x = x.unsqueeze(axis) if data else np.expand_dims(x, axis)
            else:
                x = x.squeeze(axis)
        return x
    if name == 'Slice':
        specs = [dims(v) if v is not None else None for v in args[1:]]
        start, end = specs[:2] if specs else (a['starts'], a['ends'])
        axes = specs[2] if len(specs) > 2 else a.get('axes')
        steps = specs[3] if len(specs) > 3 else None
        key = [slice(None)] * x.ndim
        for i, axis in enumerate(axes or range(len(start))):
            key[axis] = slice(start[i], end[i], steps[i] if steps else 1)
        return x[tuple(key)]
    if name == 'Split':
        axis = a['axis']
        sizes = dims(args[1]) if len(args) > 1 else a.get('split', [x.shape[axis] // a['count']] * a['count'])
        return x.split(sizes, axis) if data else tuple(np.split(x, np.cumsum(sizes)[:-1], axis))
    if name == 'Concat':
        return st.cat(tuple(map(device, args)), a['axis']) if data else np.concatenate(args, a['axis'])
    if name == 'Gather':
        axis = a.get('axis', 0) % x.ndim
        idx = args[1]
        if not data:
            return np.take(x, idx, axis)
        if not isinstance(idx, st.Tensor):
            idx = np.where(idx < 0, idx + x.shape[axis], idx)
        shape = x.shape[:axis] + idx.shape + x.shape[axis + 1 :]
        return st.index_select(device(x), axis, device(idx).reshape(-1)).reshape(shape)
    if name == 'Pad' and a.get('mode', b'constant') == b'constant':
        pads = dims(args[1])
        shape = [v + pads[i] + pads[i + x.ndim] for i, v in enumerate(x.shape)]
        out = snow.full(
            shape,
            scalar(args[2]) if len(args) > 2 and args[2] is not None else 0,
            dtype=x.dtype,
            device='cuda',
        )
        out[tuple(slice(p, p + n) for p, n in zip(pads, x.shape))].copy_(x)
        return out
    if name == 'Where':
        return where(*args)
    if name == 'Not':
        return x.eq(False) if data else np.logical_not(x)
    if name in _BINARY:
        op = _BINARY[name]
        if not data:
            if name == 'Div' and x.dtype.kind in 'iu':
                return np.floor_divide(*args)
            return np.asarray(getattr(np, ops._numpy_names.get(op, op))(*args))
        fn = getattr(ops, op)
        if name == 'Div' and x.dtype.kind in 'iu':
            fn = ops.floor_divide
        return fn(*map(device, args))
    if name in ('Max', 'Min'):
        y = args[1]
        if not data:
            return (np.maximum if name == 'Max' else np.minimum)(x, y)
        x, y = device(x), device(y)
        return where(x.ge(y) if name == 'Max' else x.le(y), x, y)
    if name in _REDUCE:
        axes = dims(args[1]) if len(args) > 1 else a.get('axes')
        axis = tuple(axes) if axes else None
        keep = bool(a.get('keepdims', 1))
        if not data:
            return np.asarray(getattr(np, _REDUCE[name])(x, axis=axis, keepdims=keep))
        return getattr(ops, _REDUCE[name])(x, axis, keep)
    if name == 'OneHot':
        depth = int(scalar(args[1]))
        off, on = args[2].reshape(-1)
        return where(device(x).unsqueeze(-1).eq(snow.arange(depth, device='cuda')), on, off)
    if name in ('Conv', 'ConvTranspose', 'AveragePool', 'MaxPool'):
        return hip.spatial(name, tuple(map(device, args)), a)
    if name == 'GlobalAveragePool':
        return st.mean(x, (2, 3), True)
    if name == 'GridSample':
        if a.get('align_corners') or a.get('padding_mode') != b'zeros' or a.get('mode') != b'bilinear':
            raise ValueError(f'unsupported MinerU GridSample attributes {a}')
        grid = args[1]
        return hip.launch(name, hip.empty(x.shape[:2] + grid.shape[1:3]), x, grid, params=(1,))
    if name == 'Resize':
        mode = (a['mode'], a['coordinate_transformation_mode'])
        if (
            mode not in ((b'linear', b'pytorch_half_pixel'), (b'nearest', b'asymmetric'))
            or a.get('nearest_mode') != b'floor'
        ):
            raise ValueError(f'unsupported MinerU Resize attributes {a}')
        shape = dims(args[3]) if len(args) > 3 else tuple(int(i * s) for i, s in zip(x.shape, args[2]))
        return hip.launch(name, hip.empty(shape), x, params=(int(a['mode'] == b'linear'),))
    if name == 'BatchNormalization':
        x, scale, bias, mean, var = map(device, args)
        gain = scale * (var + a.get('epsilon', 1e-5)).rsqrt()
        return activation(x, None, gain, bias - mean * gain)
    if name == 'LayerNormalization':
        axis = a['axis'] % x.ndim
        if axis != x.ndim - 1:
            raise ValueError('MinerU LayerNormalization requires the last axis')
        centered = x - st.mean(x, axis, True)
        inverse = (st.mean(centered.square(), axis, True) + a.get('epsilon', 1e-5)).rsqrt()
        return centered * inverse * args[1] + args[2]
    if name == 'Einsum' and a['equation'] == b'bhmd,bhnd->bhmn':
        return hip.matmul(x, args[1].transpose(-1, -2))
    if name == 'MatMul':
        return hip.matmul(*map(device, args))
    if name == 'Softmax':
        return st.softmax(x, a['axis'])
    if name in ('Relu', 'Sigmoid', 'HardSwish', 'Tanh'):
        return activation(x, name.lower())
    if name == 'HardSigmoid':
        return st.clamp(x * a.get('alpha', 0.2) + a.get('beta', 0.5), 0.0, 1.0)
    if name == 'Clip':
        return st.clamp(x, *(scalar(v) for v in args[1:]))
    if name == 'Erf':
        return hip.launch(name, hip.empty(x.shape), x)
    if name in ('Sqrt', 'Abs', 'Log', 'Exp', 'Floor', 'Cos', 'Sin'):
        return getattr(ops, name.lower())(x)
    if name == 'TopK':
        axis = a.get('axis', -1)
        # The layout graph sorts integer class IDs and ranks in the range 0..300.
        scores = x.float() if x.dtype.kind in 'iu' else x
        values, indices = st.topk(scores, int(scalar(args[1])), axis, bool(a.get('largest', 1)))
        return (values if scores is x else st.gather(x, axis, indices)), indices
    if name == 'ArgMax':
        axis = a.get('axis', 0)
        ids = st.topk(x, 1, axis)[1]
        return ids if a.get('keepdims', 1) else ids.squeeze(axis)
    if name == 'CumSum':
        return st.cumsum(x, int(scalar(args[1])))
    if name == 'GatherElements':
        return st.gather(x, a['axis'], args[1])
    if name in ('GatherND', 'ScatterND', 'ScatterElements'):
        if a.get('batch_dims') or a.get('reduction', b'none') != b'none':
            raise ValueError(f'unsupported MinerU {name} attributes {a}')
        return hip.indexed(name, *map(device, args), axis=a.get('axis', -1))
    raise ValueError(f'unsupported MinerU ONNX operator {name}')
