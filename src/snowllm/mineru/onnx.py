# SPDX-License-Identifier: Apache-2.0
from collections import Counter
from functools import partial

import numpy as np

from .. import tensor as st
from .._capi import lib
from ..ops.arena import Arena
from .operators import apply, device, where


def _run(arena, fn, admit):
    key = ('mineru',)
    if arena.buf is None:
        arena.plan(key, 1, fn, lifetimes='references')
        # Only the packed plan runs on the device. Discard the dry run's linear offsets.
        arena.reset()
        arena.high = arena.planner.high
        admit(arena.high)
        arena.freeze()
        arena.planner.buf = arena.buf
    arena.planner.begin(key)
    try:
        with arena.activate():
            return fn()
    finally:
        arena.end_plan()


class Graph:
    def __init__(self, graph, weights):
        from onnx import helper, numpy_helper

        self.inputs = [v.name for v in graph.input]
        self.outputs = [v.name for v in graph.output]
        self.constants = {}
        self.steps = []
        self.captures = set()
        defined = set(self.inputs)
        for item in graph.initializer:
            self.constants[item.name] = numpy_helper.to_array(item)
            defined.add(item.name)
        self.uses = Counter(self.outputs)
        metadata = set()
        for node in graph.node:
            if node.domain not in ('', 'ai.onnx'):
                raise ValueError(f'unsupported MinerU ONNX domain {node.domain}')
            kind = node.op_type
            attrs = {
                v.name: Graph(v.g, weights) if v.HasField('g') else helper.get_attribute_value(v)
                for v in node.attribute
            }
            names, outputs = tuple(node.input), tuple(node.output)
            dependencies = set(names) - {''}
            for value in attrs.values():
                if isinstance(value, Graph):
                    dependencies.update(value.captures)
            self.captures.update(dependencies - defined)
            defined.update(outputs)
            if kind == 'Resize':
                metadata.update(names[1:])
            if kind == 'OneHot':
                metadata.add(names[2])
            if kind == 'Split':
                attrs['count'] = len(outputs)
            if kind == 'Constant':
                self.constants[outputs[0]] = numpy_helper.to_array(attrs['value'])
                continue
            if kind == 'ConstantOfShape' and 'value' in attrs:
                attrs['value'] = numpy_helper.to_array(attrs['value'])
            self.steps.append((kind, names, outputs, attrs, dependencies))
            self.uses.update(dependencies)
        for name, array in self.constants.items():
            if (
                array.dtype.kind == 'f'
                and array.ndim
                and array.size > 1
                and name in self.uses
                and name not in metadata
            ):
                weights.append((self.constants, name, array))
        self.captures.update(set(self.outputs) - defined)

    def walk(self, env, uses, steps):
        for kind, names, outputs, attrs, dependencies in steps:
            args = tuple(env[v] if v else None for v in names)
            try:
                if kind == 'If':
                    values = [branch.evaluate(env) for branch in (attrs['then_branch'], attrs['else_branch'])]
                    result = tuple(where(args[0], y, n) for y, n in zip(*values, strict=True))
                else:
                    result = apply(kind, args, attrs)
            except Exception as exc:
                exc.add_note(
                    f'MinerU ONNX {kind} {outputs} {[(v.shape, str(v.dtype)) for v in args if v is not None]}'
                )
                raise
            for name, value in zip(outputs, result if isinstance(result, tuple) else (result,), strict=True):
                if uses[name]:
                    env[name] = value
            for name in dependencies:
                uses[name] -= 1
                if not uses[name]:
                    env.pop(name, None)
        return env

    def evaluate(self, outer, inputs=()):
        env = {key: outer[key] for key in self.captures}
        env.update(self.constants)
        env.update(zip(self.inputs, inputs, strict=True))
        self.walk(env, self.uses.copy(), self.steps)
        return tuple(env[name] for name in self.outputs)

    def loop(self, outer, args, admit):
        limit, condition, *state = args
        # The previous iteration owns the inputs until this iteration finishes.
        buffers = [None, None]
        last = [None, None]
        for i in range(int(limit.item())):
            if not condition.item():
                break
            slot = i % 2
            signature = tuple((v.shape, v.dtype, isinstance(v, st.Tensor)) for v in state)
            if last[slot] != signature:
                buffers[slot] = Arena()
                last[slot] = signature
            iteration = np.array(i, np.int64)

            step = partial(self.evaluate, outer, (iteration, condition, *state))
            condition, *state = _run(buffers[slot], step, admit)
        return state

    def execute(self, inputs, admit):
        env = dict(self.constants)
        env.update(inputs)

        def first():
            values = env.copy()
            values.update({k: device(v) for k, v in inputs.items()})
            return self.walk(values, self.uses.copy(), self.steps[:stop])

        stop = next((i for i, step in enumerate(self.steps) if step[0] == 'Loop'), len(self.steps))
        env = _run(Arena(), first, admit)
        if stop < len(self.steps):
            _, names, outputs, attrs, _ = self.steps[stop]
            state = attrs['body'].loop(env, [env[name] for name in names], admit)
            env.update(zip(outputs, state, strict=True))
            tail = self.steps[stop + 1 :]
            if tail:
                env = _run(Arena(), lambda: self.walk(env.copy(), self.uses.copy(), tail), admit)
        return [env[name] for name in self.outputs]


class Session:
    def __init__(self, path, *, admit, recognize=False):
        import onnx

        if not hasattr(lib, 'snowllm_onnx_op'):
            raise RuntimeError('MinerU requires snowllm-kernels with native HIP ONNX support')
        self.admit = admit
        model = onnx.load(path, load_external_data=False)
        self.inputs = {
            v.name: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
            for v in model.graph.input
        }
        metadata = {v.key: v.value for v in model.metadata_props}
        weights = []
        self.graph = Graph(model.graph, weights)
        self.spec = {
            'provider': 'SnowLLMHIP',
            'inputs': list(self.inputs),
            'outputs': self.graph.outputs,
            'metadata': metadata,
        }
        self.recognize = recognize
        if recognize:
            self.spec['num_classes'] = model.graph.output[0].type.tensor_type.shape.dim[2].dim_value
            self.spec['outputs'] = ['mineru_rec_ids', 'mineru_rec_scores']
        del model
        sizes = [((t.nbytes + Arena.ALIGN - 1) // Arena.ALIGN) * Arena.ALIGN for _, _, t in weights]
        self.weight_bytes = sum(sizes)
        admit(self.weight_bytes)
        buffer = st.empty(self.weight_bytes, device='cuda', dtype=st.uint8)
        pos = 0
        for (values, key, t), size in zip(weights, sizes, strict=True):
            view = buffer[pos : pos + t.nbytes].view(t.dtype).view(t.shape)
            values[key] = view.copy_(st.from_numpy(t))
            pos += size

    def run(self, values):
        if len(self.inputs) == 1 and set(values) == {'input'}:
            values = {next(iter(self.inputs)): values['input']}
        if values.keys() != self.inputs.keys():
            raise ValueError(f'expected ONNX inputs {list(self.inputs)}')
        batch = None
        for name, value in values.items():
            shape = self.inputs[name]
            if (
                value.dtype != 'float32'
                or value.ndim != len(shape)
                or min(value.shape) <= 0
                or any(isinstance(dim, int) and dim != n for dim, n in zip(shape, value.shape))
                or batch is not None
                and value.shape[0] != batch
            ):
                raise ValueError(f'expected float32 {name} with shape {shape} and matching batch')
            batch = value.shape[0]
        outputs = self.graph.execute(values, self.admit)
        if self.recognize:
            scores, ids = _run(Arena(), lambda: st.topk(outputs[0], 1, 2), self.admit)
            outputs = [ids.squeeze(2), scores.squeeze(2)]
        return {
            name: value.cpu().numpy() if isinstance(value, st.Tensor) else value
            for name, value in zip(self.spec['outputs'], outputs, strict=True)
        }
