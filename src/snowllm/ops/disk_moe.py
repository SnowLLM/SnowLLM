# SPDX-License-Identifier: Apache-2.0
from . import _workspace
import contextlib
import ctypes
import dataclasses
import functools
import os
import struct
import tempfile
import threading
import weakref
from contextvars import ContextVar
from pathlib import Path

from snowllm import tensor as st

from .. import _hip_memory, snow
from .._capi import ABI_VERSION, SnowLLMError, check, lib
from .._platform import pinned_tensor_bytes
from ..checkpoint import _cache_io
from ..checkpoint.expert_cache import ALIGN as IQ_HEADER, IQDiskCache, expert_cache_directories
from ..capacity import release_host, reserve_host
from ._common import _p, _stream, drying, empty_bytes, host_memory, zero_bytes
from .allocation import result_tensor, scratch_buffer
from .inference import _weights, inference_moe_workspace_bytes
from .moe import KQuantExpertWeight, LowBitExpertWeight, _expert_sizes
from .operation import operator, workspace_capacity

_build = ContextVar('disk_expert_build', default=None)
_planning_disk = ContextVar('planning_disk', default=False)


@contextlib.contextmanager
def plan_expert_workspace(store):
    token = _planning_disk.set(bool(getattr(store, 'active', False) and
                                    getattr(store, 'adaptive_layout', True)))
    try:
        yield
    finally:
        _planning_disk.reset(token)


def planning_disk():
    return _planning_disk.get()


def expert_workspace_bytes(rows, *, cache_rows=None):
    # Until placement is fixed any layer can use either backend, including a full prefill.
    if planning_disk():
        return max(inference_moe_workspace_bytes(rows), _cache_workspace_bytes(rows))
    if cache_rows is None:
        return inference_moe_workspace_bytes(rows)
    return _cache_workspace_bytes(min(rows, cache_rows))


def _cache_workspace_bytes(rows):
    return workspace_capacity(('disk_moe',), rows, _workspace.moe_cache) if rows else 0


@contextlib.contextmanager
def building(store):
    token = _build.set(store)
    try:
        yield
    finally:
        _build.reset(token)


@contextlib.contextmanager
def planning_copy():
    store = _build.get()
    with building(Store(*store.options) if isinstance(store, Store) else store):
        yield


def align(n, boundary=512):
    return -(-n // boundary) * boundary


@dataclasses.dataclass(frozen=True)
class Plane:
    width: int
    groups: int = 1
    padding: int = 0
    tail: int = 0

    def size(self, count):
        return self.groups * self.pitch(count) + self.tail

    def pitch(self, count):
        return self.width * count + self.padding


@dataclasses.dataclass(frozen=True)
class Layout:
    experts: int
    gate: tuple
    down: tuple
    prefix: int = 0
    vq: bool = False
    original: int = 0
    batch_rows: int = 0
    ids_per_row: int = 0
    full_prefill: bool = False

    def native_rows(self, mode):
        if mode == 'all' or ABI_VERSION >= 101 or hasattr(lib, 'snowllm_moe_disk_batch_down'):
            return self.batch_rows
        return 0

    def planes(self, mode):
        return self.down if mode == 'down' else self.gate + self.down

    def size(self, mode, count):
        return self.prefix + sum(p.size(count) for p in self.planes(mode))

    def record(self, mode):
        return sum(align(p.width * p.groups) for p in self.planes(mode))


def weight_plane(tensor, count, kind, index, fmt=0, columns=0, stride=0):
    values = (ctypes.c_int64 * 4)()
    if lib.snowllm_disk_weight_plane(kind, fmt, index, tensor.nbytes, count, columns, stride, values):
        raise SnowLLMError('invalid disk expert weight layout')
    return Plane(*values)


def standard_planes(weight, scale, count, columns):
    buffers = tensors(weight, scale)
    if isinstance(weight, LowBitExpertWeight):
        return tuple(weight_plane(t, count, 1, i, weight.fmt, columns, weight.stride)
                     for i, t in enumerate(buffers))
    kind = 2 if isinstance(weight, KQuantExpertWeight) else 0
    return tuple(weight_plane(t, count, kind, i) for i, t in enumerate(buffers))


def tensors(weight, scale):
    if isinstance(weight, LowBitExpertWeight):
        return [t for t in (weight.p0, weight.p1, weight.p2) if t is not None]
    if isinstance(weight, KQuantExpertWeight):
        return [weight.quant, weight.meta]
    return [t for t in (weight, scale) if t is not None]


def compact_weight(original, buffers, capacity, role):
    if isinstance(original, LowBitExpertWeight):
        _, stride = _expert_sizes('lowbit', original.fmt, capacity, role)
        return LowBitExpertWeight(*(buffers + [None])[:3], stride, original.fmt)
    if isinstance(original, KQuantExpertWeight):
        return KQuantExpertWeight(*buffers, original.fmt)
    return buffers[0].view(original.dtype)


def cache_layout(specs, mode, counts):
    offsets, size = {}, 0
    for layer, layout in specs.items():
        count = counts[layer] if isinstance(counts, dict) else counts
        sections = {}
        sizes = ({'blob': [layout.size(mode, count)]} if layout.vq else
                 dict(down=[p.size(count) for p in layout.down]))
        if not layout.vq and mode == 'all':
            sizes['gate_up'] = [p.size(count) for p in layout.gate]
        for role, lengths in sizes.items():
            sections[role] = []
            for length in lengths:
                at = align(size)
                sections[role].append((at, length))
                size = at + length
        offsets[layer] = sections
    return offsets, size


class Catalog:
    def __init__(self):
        self.layers = {}
        self.load_sizes = {}

    def add(self, layer, layout):
        self.layers[layer] = layout


def load_buffer(layer, role, key, size):
    build = _build.get()
    if isinstance(build, Catalog):
        build.load_sizes.setdefault(layer, {})[role, key] = size
    elif (isinstance(build, Store) and build.active and layer in build.unpacked
          and build.dry == (drying() is not None)):
        region = build.load_offsets.get(layer, {}).get((role, key))
        if region is not None:
            at, planned = region
            if size != planned:
                raise SnowLLMError('disk expert packing buffer changed after planning')
            if build.load_slab is None:
                with host_memory(False):
                    build.load_slab = empty_bytes(build.load_bytes)
            return build.load_slab.narrow(0, at, size)
    return None


def gguf_load_buffer(name, size):
    if _build.get() is None:
        return None
    parts = name.split('.')
    if len(parts) == 4 and parts[0] == 'blk' and parts[1].isdigit() and parts[3] == 'weight':
        role = {'ffn_gate_exps': 'gate_up', 'ffn_up_exps': 'gate_up',
                'ffn_gate_up_exps': 'gate_up', 'ffn_down_exps': 'down'}.get(parts[2])
        from ..models.placement import current_placement
        layer = int(parts[1])
        if role and current_placement() in (('experts', layer), ('experts.' + role, layer)):
            return load_buffer(layer, role, name, size)
    return None


def packed_buffer(role, key, count, size):
    if _build.get() is not None:
        from ..models.placement import current_placement
        scope = current_placement()
        if scope is not None and scope[0] in ('experts', 'experts.' + role):
            from .._capi import build_geometry
            if count == build_geometry().moe_num_experts:
                buf = load_buffer(scope[1], role, key, size)
                if buf is not None:
                    return buf
    return empty_bytes(size)


@functools.cache
def _copy2d():
    fn = _hip_memory._runtime().hipMemcpy2DAsync
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                   ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


class Records:
    offset = 0

    def __init__(self, layout, mode, output, count):
        self.planes = layout.planes(mode)
        self.size = layout.record(mode)
        self.output, self.count = output, count

    def pack(self, stage, slot, stream, source, count):
        host = stage.data_ptr()
        for p, t in zip(self.planes, source, strict=True):
            device = t.data_ptr() + slot * p.width
            _hip_memory._check(_copy2d()(host, p.width, device, p.pitch(count), p.width, p.groups,
                                       2, stream), 'pack disk expert')
            host += align(p.width * p.groups)

    def ranges(self, expert):
        yield self.file, self.offset + expert * self.size, 0, self.size

    def destinations(self):
        at = 0
        for p, t in zip(self.planes, self.output, strict=True):
            yield t.data_ptr(), at, p.width, p.pitch(self.count), p.groups
            at += align(p.width * p.groups)

    patches = ()
    patch_value = 0


def file_handle(file):
    if os.name == 'nt':
        import msvcrt
        return msvcrt.get_osfhandle(file.fileno())
    return file.fileno()


def array(dtype, values):
    return (dtype * len(values))(*values)


class Store:
    def __init__(self, catalog, dmap, topk, mode, count, target, batch_limit=None, cache_policy=None,
                 disk_limit=None, adaptive_layout=False, graph_bytes=0):
        self.adaptive_layout = adaptive_layout
        self.host_layers = [i for i in catalog.layers if dmap and any(
            dmap.on_host(g, i) for g in ('experts.gate_up', 'experts.down'))]
        self.specs = {i: layout for i, layout in catalog.layers.items()
                      if i not in self.host_layers and (dmap is None or dmap.on_disk(i))}
        self.active = bool(self.specs)
        self.host_bytes = dmap.host_bytes if dmap else 0
        self.offload_target = target
        self.disk_cache = None
        self.iq_cache = IQDiskCache()
        self.options = (catalog, dmap, topk, mode, count, target, batch_limit, cache_policy, disk_limit,
                        adaptive_layout, graph_bytes)
        self.topk = topk
        if not catalog.layers:
            raise SnowLLMError('this model has no routed experts to offload')
        self.experts = next(iter(catalog.layers.values())).experts
        if not 1 <= topk <= self.experts or mode not in ('all', 'down', 'auto'):
            raise SnowLLMError('invalid disk expert routing or cache mode')
        if count > self.experts:
            raise SnowLLMError(f'expert cache capacity exceeds {self.experts}')
        if count and count < topk:
            raise SnowLLMError(f'this disk expert path needs at least top-k ({topk}) cache slots')
        if any(s.vq for s in self.specs.values()) and mode == 'down':
            raise SnowLLMError('VQ disk offload requires all or auto mode')
        from ..defaults import DEFAULT_PREFILL_CHUNK
        if batch_limit is None:
            batch_limit = DEFAULT_PREFILL_CHUNK
        reserve_temporary = True
        def overflow(m, counts):
            sections, size = {}, 0
            if not reserve_temporary:
                return sections, size
            for i, layout in self.specs.items():
                c = counts[i] if isinstance(counts, dict) else counts
                if c >= layout.experts:
                    continue
                if layout.native_rows(m) and hasattr(lib, 'snowllm_disk_proxy_overflow'):
                    slots = layout.experts - c
                elif layout.full_prefill and hasattr(lib, 'snowllm_disk_proxy_materialize') and batch_limit > c // topk:
                    slots = layout.experts
                else:
                    continue
                offsets, length = cache_layout({i: layout}, m, slots)
                sections[i] = (slots, offsets[i])
                size = max(size, length)
            return sections, size
        def offloaded(m, counts):
            _, allocated = cache_layout(self.specs, m, counts)
            return sum(s.original or s.size(m, self.experts) for s in self.specs.values()) - allocated
        def savings(m, c):
            if c == self.experts:
                return 0
            return offloaded(m, c) - overflow(m, c)[1]
        def capacity(m, amount):
            lo, hi = topk - 1, self.experts + 1
            # A complete temporary view becomes unnecessary once every route in this chunk fits.
            boundary = batch_limit * topk
            if topk < boundary <= self.experts:
                if savings(m, boundary) >= amount:
                    lo = boundary
                else:
                    hi = boundary
            while hi - lo > 1:
                n = (lo + hi) // 2
                if savings(m, n) >= amount:
                    lo = n
                else:
                    hi = n
            return lo
        if mode == 'auto':
            amount = target if target else savings('all', count)
            mode = ('down' if not any(s.vq for s in self.specs.values()) and
                    savings('down', topk) >= amount else 'all')
            count = capacity(mode, amount)
        if target:
            count = capacity(mode, target)
            if count < topk:
                reserve_temporary = False
                count = capacity(mode, target)
            if count < topk:
                raise SnowLLMError(f'requested {target} bytes of disk offload, maximum {savings(mode, topk)}')
            # Graphs are optional. Never change offload mode or exceed the disk limit for them.
            if graph_bytes > 0:
                preferred = capacity(mode, target + graph_bytes)
                if preferred >= topk and (disk_limit is None or offloaded(mode, preferred) <= disk_limit):
                    count = preferred
        self.mode, self.capacity = mode, count
        self.capacities = dict.fromkeys(self.specs, count)
        if (cache_policy is not None and mode == 'all' and self.specs
                and hasattr(lib, 'snowllm_disk_proxy_layer_slots')):
            baseline = savings(mode, count)
            def fits(counts):
                return savings(mode, counts) >= baseline
            candidate = cache_policy.capacities(self.specs, count, topk, self.experts, batch_limit, fits)
            # Extra spill space can increase the offloaded weight bytes at equal net savings.
            if disk_limit is None or offloaded(mode, candidate) <= disk_limit:
                self.capacities = candidate
        self.max_capacity = max(self.capacities.values(), default=count)
        self.overflow_offsets, self.overflow_bytes = overflow(mode, self.capacities)
        self.disk_saved_bytes = savings(mode, self.capacities) if count < self.experts else 0
        self.disk_weight_bytes = self.disk_saved_bytes + self.overflow_bytes
        self.saved_bytes = self.disk_saved_bytes + self.host_bytes
        self.active = self.active and count < self.experts
        self.ids_per_row = topk
        self.record_bytes = max((s.record(mode) for s in self.specs.values()), default=0)
        self.graph_native = hasattr(lib, 'snowllm_disk_proxy_graph_buffers')
        self.host_staging_bytes = 0
        if self.active:
            self.load_offsets, self.load_bytes, self.load_slab = {}, 0, None
            self.unpacked = set(self.specs)
            for layer in self.specs:
                regions, end = {}, 0
                for key, length in catalog.load_sizes.get(layer, {}).items():
                    if mode == 'all' or key[0] == 'down':
                        at = align(end)
                        regions[key] = (at, length)
                        end = at + length
                self.load_offsets[layer] = regions
                self.load_bytes = max(self.load_bytes, end)
            self.offsets, size = cache_layout(self.specs, mode, self.capacities)
            with host_memory(False):
                self.slab = zero_bytes(size)
                self.overflow_slab = zero_bytes(self.overflow_bytes) if self.overflow_bytes else None
            self.ids_per_row = max(topk, *(layout.ids_per_row for layout in self.specs.values()))
            self.graph_width = min(self.ids_per_row, min(self.capacities.values())) if self.graph_native else 0
            self.batch_rows = max(batch_limit if self.full_view(i) else s.native_rows(mode)
                                  for i, s in self.specs.items())
            self.batch_rows = min(self.batch_rows, batch_limit)
            self.route_rows = max(self.max_capacity // topk, self.batch_rows)
            self.stage_count = max(2, self.graph_width)
            maps = 1 + bool(self.batch_rows) + bool(self.overflow_bytes)
            self.host_staging_bytes = (
                pinned_tensor_bytes(self.stage_count * self.record_bytes)
                + pinned_tensor_bytes(self.route_rows * self.ids_per_row * 4)
                + maps * pinned_tensor_bytes((self.experts + 1) * 4)
                + (pinned_tensor_bytes((self.graph_width + 1) * 4) if self.graph_native else 0))
        self.dry = drying() is not None
        self.lock = threading.Lock()
        self.resources = contextlib.ExitStack()
        self._close = weakref.finalize(self, self.resources.close)
        if self.active:
            self.directories = expert_cache_directories() or (Path.home() / '.cache' / 'snowllm' / 'experts',)
        if self.active and not self.dry:
            try:
                self._open()
            except BaseException:
                self._close()
                raise

    def full_view(self, layer):
        region = self.overflow_offsets.get(layer)
        return region is not None and region[0] == self.specs[layer].experts

    def temporary_buffers(self, layer, role):
        regions = self.overflow_offsets[layer][1]
        return [self.overflow_slab.narrow(0, at, length) for at, length in regions[role]]

    def buffers(self, layer, role):
        return [self.slab.narrow(0, at, length) for at, length in self.offsets[layer][role]]

    def _open(self):
        if not hasattr(lib, 'snowllm_disk_proxy_create'):
            raise SnowLLMError('disk offload requires SnowLLM-Kernels with the native disk proxy')
        reserve_host(self.host_staging_bytes, mapped=True)
        self.resources.callback(release_host, self.host_staging_bytes, mapped=True)
        self.ids = snow.empty(self.route_rows * self.ids_per_row, dtype=st.int32, pin_memory=True)
        self.mapping = snow.empty(self.experts + 1, dtype=st.int32, pin_memory=True)
        self.hit_map = snow.empty_like(self.mapping, pin_memory=True) if self.batch_rows else None
        self.cold_map = snow.empty_like(self.mapping, pin_memory=True) if self.overflow_bytes else None
        self.records = snow.empty((self.stage_count, self.record_bytes), dtype=st.uint8, pin_memory=True)
        self.stages = self.records[:2].unbind()
        self.graph_slots = (snow.empty(self.graph_width + 1, dtype=st.int32, pin_memory=True)
                            if self.graph_native else None)
        self.io = st.cuda.Stream()
        # Keep host pointers and the transfer stream alive until the worker has joined.
        self.resources.callback(lambda *keepalive: None, self.ids, self.mapping, self.hit_map, self.cold_map, self.records, self.graph_slots, self.io)
        self.proxy = lib.snowllm_disk_proxy_create(self.experts, self.max_capacity, _p(self.ids),
            _p(self.mapping), self.ids.numel(), *map(_p, self.stages), self.record_bytes, self.io.cuda_stream)
        if not self.proxy:
            raise SnowLLMError('cannot start the disk expert proxy thread')
        self.files = {}
        self.read_fds = set()
        self.resources.callback(lib.snowllm_disk_proxy_destroy, self.proxy)
        if self.graph_native:
            check(lib.snowllm_disk_proxy_graph_buffers(self.proxy, _p(self.records), self.graph_width,
                                                       _p(self.graph_slots)), 'graph expert staging')
        self.consumed = st.cuda.Event()
        self.resources.callback(self.consumed.synchronize)

    def close(self):
        with self.lock:
            self._close()
            self.slab = self.load_slab = self.stages = self.records = self.graph_slots = None
            self.ids = self.mapping = self.hit_map = self.cold_map = self.overflow_slab = self.io = None

    def check_open(self):
        if not self._close.alive:
            raise SnowLLMError('disk expert store is closed')

    @contextlib.contextmanager
    def execution(self):
        from .trace import simulating
        from ..engine.graphs import expert_capture
        if self.dry or expert_capture(self) or simulating():
            yield
            return
        with self.lock:
            self.check_open()
            stream = st.cuda.current_stream()
            stream.wait_event(self.consumed)
            try:
                yield
            finally:
                self.consumed.record(stream)

    def layer(self, i, layout, backend=None):
        if layout != self.specs[i]:
            raise SnowLLMError(f'layer {i} expert layout changed after planning')
        return (backend or OffloadMoE)(self, i)

    @property
    def expert_cache_bytes(self):
        if not self.active:
            return 0
        # VQ reads the checkpoint directly. IQ files include their own headers.
        return self.iq_cache.capacity + sum(
            layout.experts * layout.record(self.mode)
            for i, layout in self.specs.items() if not layout.vq and i not in self.iq_cache.layers)

    def _release_layer(self, layer):
        self.unpacked.discard(layer)
        if not self.unpacked:
            self.load_slab = None

    def _directory(self, layer):
        return self.directories[layer % len(self.directories)]

    def spool(self, layer, records, source, count):
        try:
            self._spool(layer, records, source, count)
        finally:
            self._release_layer(layer)

    def _spool(self, layer, records, source, count):
        if self.dry:
            return
        directory = self._directory(layer)
        directory.mkdir(parents=True, exist_ok=True)
        records.file = self.resources.enter_context(tempfile.TemporaryFile(dir=directory, buffering=0))
        stream = st.cuda.current_stream()
        views = [memoryview(stage.numpy())[:records.size] for stage in self.stages]
        ready = [st.cuda.Event(), st.cuda.Event()]
        try:
            for step in range(self.experts + 1):
                if step < self.experts:
                    slot = step % 2
                    records.pack(self.stages[slot], step, stream.cuda_stream, source, count)
                    ready[slot].record(stream)
                if step:
                    slot = (step - 1) % 2
                    ready[slot].synchronize()
                    _cache_io.write_all(records.file.fileno(), views[slot], (step - 1) * records.size)
            if hasattr(os, 'POSIX_FADV_DONTNEED') and hasattr(os, 'fdatasync'):
                # Release newly packed pages before writing the next layer.
                fd = records.file.fileno()
                os.fdatasync(fd)
                _cache_io.drop_pages(fd)
        except BaseException:
            stream.synchronize()
            raise

    def register_iq(self, layer, records, gguf, gate, down):
        self._release_layer(layer)
        if not hasattr(lib, 'snowllm_disk_pack_iq'):
            raise SnowLLMError('IQ expert offload requires SnowLLM-Kernels with startup IQ packing support')
        directory = self._directory(layer)
        sources = []
        streams = []
        for part in ('gate', 'up', 'down'):
            name = f'blk.{layer}.ffn_{part}_exps.weight'
            size, remainder = divmod(gguf[name].nbytes, self.experts)
            if remainder:
                raise SnowLLMError(f'invalid expert size for {name}')
            streams.append((name, size))
            for path, offset, length in gguf.ranges(name, 0, size * self.experts):
                info = path.stat()
                sources.append((name, str(path.resolve()), info.st_dev, info.st_ino, info.st_size,
                                info.st_mtime_ns, info.st_ctime_ns, offset, length))
        arch = st.cuda.get_device_properties(st.cuda.current_device()).gcnArchName
        planes = [(p.width, p.groups) for p in records.planes]
        self.iq_cache.plan(directory, layer, self.experts, records.size,
                           (ABI_VERSION, arch, gate, down, planes, sources))
        if self.dry:
            return None
        records.file, state = self.iq_cache.open(layer, self.resources)
        records.offset = IQ_HEADER
        self.iq_cache.complete(layer, records.file, state, functools.partial(
            self._pack_iq, records, gguf, streams, gate, down))
        return self.register(records)

    def _pack_iq(self, records, gguf, streams, gate, down, missing):
        from ..checkpoint.reader import note_bytes
        raw_size = sum(size for _, size in streams)
        if raw_size > self.record_bytes or len(records.planes) != 6 or streams[0][1] != streams[1][1]:
            raise SnowLLMError('invalid IQ expert staging layout')
        planes = array(ctypes.c_int64, [v for plane in records.destinations() for v in plane])
        # Reuse the planned pinned records in pairs so the next read overlaps the shuffle.
        depth = min(len(missing), self.stage_count // 2)
        views = [memoryview(stage.numpy()) for stage in self.records[:2 * depth]]
        ready = [st.cuda.Event() for _ in range(depth)]
        with contextlib.ExitStack() as resources:
            files = {}
            try:
                for step in range(len(missing) + depth):
                    i = step % depth
                    if step >= depth:
                        ready[i].synchronize()
                        yield views[depth + i][:records.size]
                    if step >= len(missing):
                        continue
                    expert = missing[step]
                    at = 0
                    for name, size in streams:
                        for path, offset, length in gguf.ranges(name, size * expert, size):
                            if path not in files:
                                files[path] = resources.enter_context(path.open('rb', buffering=0))
                            source = files[path]
                            source.seek(offset)
                            end = at + length
                            while at < end:
                                n = source.readinto(views[i][at:end])
                                if not n:
                                    raise SnowLLMError(f'{path.name}: truncated IQ expert {expert} in {name}')
                                at += n
                    if at != raw_size:
                        raise SnowLLMError(f'invalid IQ source ranges for expert {expert}')
                    note_bytes(at)
                    check(lib.snowllm_disk_pack_iq(gate, down, _p(self.records[i]), raw_size,
                          _p(self.records[depth + i]), records.size, planes, self.io.cuda_stream),
                          'pack disk IQ expert')
                    ready[i].record(self.io)
            finally:
                self.io.synchronize()

    def register(self, records):
        if self.dry:
            return None
        starts, spans = [0], []
        for expert in range(self.experts):
            for file, offset, at, size in records.ranges(expert):
                fd = file.fileno()
                if hasattr(os, 'posix_fadvise') and fd not in self.read_fds:
                    # Router misses are random. Sequential readahead fetches adjacent unused experts.
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
                    except OSError:
                        pass
                    self.read_fds.add(fd)
                spans.extend((file_handle(file), offset, at, size))
            starts.append(len(spans) // 4)
        planes = [v for plane in records.destinations() for v in plane]
        args = (self.proxy, array(ctypes.c_int32, starts),
            array(ctypes.c_int64, spans), len(spans) // 4, array(ctypes.c_int64, planes),
            len(planes) // 5, array(ctypes.c_int64, records.patches), len(records.patches), records.patch_value)
        if records.count != self.max_capacity:
            native = lib.snowllm_disk_proxy_layer_slots(*args, records.count)
        else:
            native = lib.snowllm_disk_proxy_layer(*args)
        if native < 0:
            raise SnowLLMError('invalid disk expert source spans or transfer layout')
        return native

    def check_graph(self):
        check(lib.snowllm_disk_proxy_graph_status(self.proxy), 'graph disk expert read')

    def acquire(self, layer, count, remap):
        from .trace import simulating
        if self.dry or simulating():
            return
        from ..engine.graphs import expert_capture
        graph = expert_capture(self)
        if graph is not None and not self.graph_native:
            graph.boundary(functools.partial(self.acquire, layer, count, remap))
            return
        check(lib.snowllm_disk_proxy_submit(self.proxy, layer.native, count, remap, _stream()),
              f'layer {layer.index} disk expert read')


class OffloadMoE:
    gate: "st.Tensor | KQuantExpertWeight | LowBitExpertWeight"
    down: "st.Tensor | KQuantExpertWeight | LowBitExpertWeight"
    gate_scale: "st.Tensor | None"
    down_scale: "st.Tensor | None"

    def __init__(self, store, layer):
        self.store, self.index = store, layer
        self.batch_rows = min(store.specs[layer].native_rows(store.mode), store.batch_rows)
        self.full = store.full_view(layer)
        self.capacity = store.capacities[layer]
        self.cache_rows = self.capacity // store.topk
        self.rows = store.batch_rows if self.full else self.batch_rows or self.cache_rows
        self.graph_rows = self.rows

    def chunk_rows(self, rows):
        if self.full and rows > self.cache_rows and not self.store.dry:
            from ..engine.graphs import expert_capture
            if expert_capture(self.store) is None and st.cuda.is_current_stream_capturing():
                return self.cache_rows
        return min(rows, self.rows)

    def stats(self):
        hits, misses = ctypes.c_int64(), ctypes.c_int64()
        with self.store.lock:
            self.store.check_open()
            if self.store.graph_native:
                self.store.check_graph()
            check(lib.snowllm_disk_proxy_stats(self.store.proxy, self.native, ctypes.byref(hits),
                                               ctypes.byref(misses)), 'disk expert cache statistics')
        return hits.value, misses.value

    def workspace_bytes(self, rows):
        return expert_workspace_bytes(rows, cache_rows=self.rows)

    def set_full_planes(self, records):
        values = [v for plane in records.destinations() for v in plane]
        self.full_planes = array(ctypes.c_int64, values)

    def materialize(self, count, ids=None):
        from .trace import simulating
        if self.store.dry or simulating():
            return
        if ids is not None:
            self.store.ids[:count].view_as(ids).copy_(ids, non_blocking=True)
        def gather():
            check(lib.snowllm_disk_proxy_materialize(self.store.proxy, self.native, count,
                  _p(self.store.hit_map), self.full_planes, len(self.full_planes) // 5, _stream()),
                  'stage selected experts for prefill')
        from ..engine.graphs import expert_capture
        graph = expert_capture(self.store)
        if graph is None:
            gather()
        else:
            graph.boundary(gather)

    def remap(self, ids):
        from .trace import simulating
        if self.store.dry or ids.is_meta or simulating():
            return
        host = self.store.ids[:ids.numel()].view_as(ids)
        host.copy_(ids, non_blocking=True)
        self.store.acquire(self, ids.numel(), True)
        ids.copy_(host, non_blocking=True)

    @operator
    def forward(self, hidden, router, shared_gate, shared_down, out=None, workspace=None,
                token_ids=None, tid2eid=None, *, arena=None):
        out = result_tensor(out, hidden, arena=arena)
        need = self.workspace_bytes(len(hidden)) if workspace is None else 0
        with scratch_buffer(workspace, need, hidden.device, arena) as ws:
            if self.batch_rows and len(hidden) > self.graph_rows:
                from ..engine.graphs import expert_capture
                if graph := expert_capture(self.store):
                    graph.boundary(functools.partial(self._forward, hidden, router, shared_gate, shared_down,
                                                     out, ws, token_ids, tid2eid))
                    return out
            with self.store.execution():
                self._forward(hidden, router, shared_gate, shared_down, out, ws, token_ids, tid2eid)
        return out

    @operator
    def forward_norm(self, x, residual, gamma, hidden_row, eps, router, shared_gate, shared_down,
                     out=None, workspace=None, *, residual_out=None, arena=None):
        from . import rmsnorm_residual
        norm = rmsnorm_residual(x, residual, gamma, out=hidden_row, eps=eps,
                                residual_out=residual_out, arena=arena)
        return self.forward(norm, router, shared_gate, shared_down, out=out, workspace=workspace, arena=arena)

    def _forward(self, hidden, router, shared_gate, shared_down, out, workspace, token_ids, tid2eid):
        store = self.store
        if hidden.shape != out.shape or hidden.dtype != st.bfloat16 or out.dtype != hidden.dtype:
            raise SnowLLMError('disk MoE expects matching BF16 input and output')
        if workspace.nbytes < self.workspace_bytes(len(hidden)):
            raise SnowLLMError('insufficient disk MoE workspace')
        weights = _weights((self.gate, self.gate_scale), (self.down, self.down_scale),
                           (shared_gate, self.shared_gate_scale), (shared_down, self.shared_down_scale))
        if self.full:
            full_weights = _weights(*self.full_pairs, (shared_gate, self.shared_gate_scale),
                                    (shared_down, self.shared_down_scale))
        width = self.chunk_rows(len(hidden)) or 1
        for at in range(0, len(hidden), width):
            x = hidden[at:at + width]
            tokens = token_ids[at:at + len(x)] if token_ids is not None else None
            ids = getattr(store, 'ids', None)
            if self.batch_rows:
                down_only = store.mode == 'down'
                launch = lib.snowllm_moe_disk_batch
                if ABI_VERSION < 101 and down_only:
                    launch = lib.snowllm_moe_disk_batch_down
                flags = (int(down_only),) if ABI_VERSION >= 101 else ()
                check(launch(getattr(store, 'proxy', None), getattr(self, 'native', -1),
                    weights, _p(x), _p(router), _p(tokens), _p(tid2eid), _p(ids),
                    _p(getattr(store, 'hit_map', None)), _p(out[at:]), _p(workspace), len(x),
                    self.capacity, *flags, _stream()), 'schedule disk experts')
                continue
            check(lib.snowllm_moe_cache_route(_p(x), _p(router), _p(tokens), _p(tid2eid),
                  _p(ids), _p(workspace), len(x), _stream()), 'route disk experts')
            full = self.full and len(x) > self.cache_rows
            if full:
                self.materialize(len(x) * store.ids_per_row)
            else:
                store.acquire(self, len(x) * store.ids_per_row, False)
            check(lib.snowllm_moe_disk_execute(full_weights if full else weights, _p(x),
                  None if full else _p(getattr(store, 'mapping', None)),
                  _p(out[at:]), _p(workspace), len(x), store.experts if full else self.capacity, store.mode == 'all',
                  _stream()), 'execute disk experts')


def binding(layer):
    store = _build.get()
    if isinstance(store, Catalog):
        return store
    if store is not None and store.active and layer in store.specs and store.dry == (drying() is not None):
        return store
    return None


def disk_iq_weights(gguf, layer, formats):
    from .moe import LOWBIT_FORMATS
    build = binding(layer)
    if (not isinstance(build, Store) or build.mode != 'all' or not build.graph_native
            or gguf.arch != 'deepseek41' or not hasattr(lib, 'snowllm_disk_iq_supported')):
        return None
    gate = LOWBIT_FORMATS.get(formats['ffn_gate_exps.weight'])
    down = LOWBIT_FORMATS.get(formats['ffn_down_exps.weight'])
    if gate is None or down is None or not lib.snowllm_disk_iq_supported(gate, down):
        return None
    if formats['ffn_gate_exps.weight'] != formats['ffn_up_exps.weight']:
        raise SnowLLMError(f'layer {layer} needs matching gate and up expert formats')

    def weight(role, fmt):
        _, stride = _expert_sizes('lowbit', fmt, build.capacities[layer], role)
        return LowBitExpertWeight(*build.buffers(layer, role), stride, fmt)

    return weight('gate_up', gate), weight('down', down)


def bind_standard(module, layer, *, gguf=None):
    build = binding(layer)
    if build is None or layer is None:
        return module
    from .._capi import build_geometry
    geo = build_geometry()
    e = geo.moe_num_experts
    gate, down = module.gate_up, module.down
    gs, ds = getattr(module.backend, 'gate_scale', None), getattr(module.backend, 'down_scale', None)
    embedded = isinstance(gate, st.Tensor) and module.shared_gate_up is None
    count = geo.moe_num_slabs if embedded else e
    batch_rows = 0
    if hasattr(lib, 'snowllm_moe_disk_batch_rows'):
        shared = ((gate, gs), (down, ds)) if embedded and count > e else (
            (module.shared_gate_up, None), (module.shared_down, None))
        weights = _weights((gate, gs), (down, ds), *shared)
        batch_rows = lib.snowllm_moe_disk_batch_rows(weights)
    packed_count = build.capacities[layer] if gguf is not None else count
    layout = Layout(e, standard_planes(gate, gs, packed_count, 2 * geo.moe_inter),
                    standard_planes(down, ds, packed_count, geo.hidden), batch_rows=batch_rows,
                    ids_per_row=geo.moe_topk_all, full_prefill=True)
    if isinstance(build, Catalog):
        build.add(layer, layout)
        return module
    if not hasattr(lib, 'snowllm_moe_disk_execute'):
        raise SnowLLMError('disk experts require SnowLLM-Kernels with snowllm_moe_disk_execute')
    cache = build.layer(layer, layout)
    if cache.batch_rows and hasattr(lib, 'snowllm_moe_disk_graph_rows'):
        mapped_storage = build.mode == 'all' and layer in build.overflow_offsets
        cache.graph_rows = lib.snowllm_moe_disk_graph_rows(weights, cache.capacity, mapped_storage)
    source, output, full_buffers, full_pairs = [], [], [], []
    for role, original, scale, shared, scale_attr in (
            ('gate_up', gate, gs, 'shared_gate_up', 'gate_scale'),
            ('down', down, ds, 'shared_down', 'down_scale')):
        src = tensors(original, scale)
        shared_scale = None
        if embedded and count > e:
            # Separate the always-active shared slab before compacting routed IDs.
            part = [t.reshape(count, -1)[e:] for t in src]
            if build.mode == 'all' or role == 'down':
                part = [snow.empty(t.shape, dtype=t.dtype, device=t.device).copy_(t) for t in part]
            setattr(module, shared, part[0])
            shared_scale = part[1] if scale is not None else None
        setattr(cache, 'shared_' + scale_attr, shared_scale)
        cached = build.mode == 'all' or role == 'down'
        if cached:
            dst = build.buffers(layer, role)
            packed = compact_weight(original, dst, cache.capacity, role)
            scale = dst[-1].view(scale.dtype) if scale is not None else None
            source.extend(src)
            output.extend(dst)
        else:
            packed = original
        if cache.full:
            if cached:
                tmp = build.temporary_buffers(layer, role)
                full_buffers.extend(tmp)
                full_pairs.append((compact_weight(original, tmp, e, role),
                                   tmp[-1].view(scale.dtype) if scale is not None else None))
            else:
                full_pairs.append((original, scale))
        setattr(cache, 'gate' if role == 'gate_up' else 'down', packed)
        setattr(cache, scale_attr, scale)
    cache.records = Records(layout, build.mode, output, cache.capacity)
    if gguf is not None:
        cache.native = build.register_iq(layer, cache.records, gguf, gate.fmt, down.fmt)
    else:
        build.spool(layer, cache.records, source, count)
        cache.native = build.register(cache.records)
    if cache.full:
        cache.full_pairs = full_pairs
        cache.set_full_planes(Records(layout, build.mode, full_buffers, e))
    elif layer in build.overflow_offsets and not build.dry:
        width, regions = build.overflow_offsets[layer]
        buffers = [build.overflow_slab.narrow(0, at, size) for role in ('gate_up', 'down')
                   for at, size in regions.get(role, ())]
        planes = [v for plane in Records(layout, build.mode, buffers, width).destinations() for v in plane]
        check(lib.snowllm_disk_proxy_overflow(build.proxy, cache.native, array(ctypes.c_int64, planes),
              len(planes) // 5, width, _p(build.cold_map)), 'register prefill expert workspace')
    module.backend = cache
    return module


def inkling_buffers(proj):
    return [t for t in (proj.weight, proj.scale, proj.meta, *(proj.compact or ())) if t is not None]


class OffloadInklingMoE(OffloadMoE):
    def project(self, module, x, ids, prefill):
        with self.store.execution():
            return self.project_chunks(module, x, ids, prefill, self)

    @staticmethod
    def project_chunks(module, x, ids, prefill, cache=None):
        from .metadata import copy_tensor
        width = len(x) if cache is None or planning_disk() else cache.chunk_rows(len(x))
        down_only = cache is not None and cache.store.mode == 'down'

        def project(part):
            inputs, routes = x[part], ids[part]
            wide = cache is not None and cache.full and len(inputs) > cache.cache_rows
            if wide:
                cache.materialize(routes.numel(), routes)
                activated, plan = module.activate(inputs, routes, prefill, gate_up=cache.full_gate)
                down = cache.full_down
            else:
                if cache is not None and not down_only:
                    cache.remap(routes)
                activated, plan = module.activate(inputs, routes, prefill)
                down = module.down
            # Down-only remapping changes the expert order after gate/up used the logical IDs.
            if down_only and not wide:
                cache.remap(routes)
            if down_only or getattr(module, 'adaptive_layout', False):
                plan = snow.cond(down_only and not wide,
                                 lambda: module.plan(routes, prefill, down.scale is not None),
                                 lambda: plan)
            return down(activated, routes, prefill, plan=plan)

        def many():
            states = snow.empty(len(x), module.topk, x.shape[-1], device=x.device, dtype=x.dtype)
            def write(part):
                copy_tensor(states[part], project(part))
            snow.for_chunks(len(x), width, write)
            return states

        return snow.cond(len(x) <= width, lambda: project(slice(0, width)), many)


def bind_inkling(module, layer):
    store = _build.get()
    module.adaptive_layout = isinstance(store, Store) and store.active and store.adaptive_layout
    build = binding(layer)
    if build is None:
        return
    e = module.router.shape[0]
    def planes(proj):
        return tuple(weight_plane(t, e, 2 if proj.meta is not None else 0, i)
                     for i, t in enumerate(inkling_buffers(proj)))
    layout = Layout(e, planes(module.gate_up), planes(module.down), full_prefill=True)
    if isinstance(build, Catalog):
        build.add(layer, layout)
        return
    cache = build.layer(layer, layout, OffloadInklingMoE)
    source, output, full_buffers = [], [], []
    for role in ('gate_up', 'down'):
        proj = getattr(module, role)
        if role == 'gate_up' and build.mode == 'down':
            cache.full_gate = proj
            continue
        src = inkling_buffers(proj)
        def projection(dst, slots):
            packed = [b.view(t.dtype) for b, t in zip(dst, src, strict=True)]
            if proj.meta is None:
                packed[0] = packed[0].reshape(slots, *proj.weight.shape[1:])
            return dataclasses.replace(proj, weight=packed[0],
                scale=packed[1] if proj.scale is not None else None,
                meta=packed[1] if proj.meta is not None else None,
                compact=tuple(packed[-2:]) if proj.compact is not None else None, slots=slots)
        dst = build.buffers(layer, role)
        setattr(module, role, projection(dst, cache.capacity))
        if cache.full:
            wide = build.temporary_buffers(layer, role)
            setattr(cache, 'full_gate' if role == 'gate_up' else 'full_down', projection(wide, e))
            full_buffers.extend(wide)
        source.extend(src)
        output.extend(dst)
    if cache.full:
        cache.set_full_planes(Records(layout, build.mode, full_buffers, e))
    cache.records = Records(layout, build.mode, output, cache.capacity)
    build.spool(layer, cache.records, source, e)
    cache.native = build.register(cache.records)
    return cache


class OffloadVQMoE(OffloadMoE):
    def chunk_rows(self, rows):
        return super().chunk_rows(min(rows, 65535 // (self.store.topk + 1)))

    def launch(self, config, args, book):
        store = self.store
        if config.rows > self.chunk_rows(config.rows) or config.topk != store.topk:
            raise SnowLLMError('VQ route batch exceeds the planned disk expert slots')
        args = (ctypes.byref(config), *args, _p(book), _p(store.ids))
        with store.execution():
            check(lib.snowllm_vq_moe_disk(*args, 0, _stream()), 'route VQ disk experts')
            wide = self.full and config.rows > self.cache_rows
            if wide:
                self.materialize(config.rows * config.topk)
                self.full_blob[:self.records.prefix].copy_(self.records.blob[:self.records.prefix])
                args = (args[0], _p(self.full_blob), *args[2:])
            else:
                store.acquire(self, config.rows * config.topk, True)
            check(lib.snowllm_vq_moe_disk(*args, 2 if wide else 1, _stream()), 'execute VQ disk experts')


class VQRecords:
    def __init__(self, store, gguf, name, layout):
        self.gguf, self.name, self.layout, self.store = gguf, name, layout, store
        e = layout.experts
        self.book = align(16 + e * 3 * 8)
        self.prefix = align(self.book + layout.matrices[0].codewords * 8)
        self.offsets, size = [], 0
        for m in layout.matrices[:3]:
            self.offsets.append(size)
            size += align(m.end - m.offset, 8)
        self.size = align(size)

        self.patches = tuple(at + 24 for at in self.offsets)
        self.patch_value = self.book

    def ranges(self, expert):
        for at, matrix in zip(self.offsets, self.layout.matrices[expert * 3:expert * 3 + 3]):
            for path, offset, length in self.gguf.ranges(self.name, matrix.offset, matrix.end - matrix.offset):
                files = self.store.files
                if path not in files:
                    files[path] = self.store.resources.enter_context(path.open('rb', buffering=0))
                yield files[path], offset, at, length
                at += length

    def destinations(self):
        yield self.blob.data_ptr() + self.prefix, 0, self.size, self.size, 1


def vq_blob(rd, name, layout, layer):
    store = binding(layer)
    if store is not None:
        records = VQRecords(store, rd.gguf, name, layout)
        spec = Layout(layout.experts, (), (Plane(records.size),), records.prefix, vq=True, original=layout.nbytes,
                      full_prefill=True)
        if isinstance(store, Catalog):
            store.add(layer, spec)
        else:
            if not hasattr(lib, 'snowllm_vq_moe_disk'):
                raise SnowLLMError('VQ disk offload requires SnowLLM-Kernels with snowllm_vq_moe_disk')
            cache = store.layer(layer, spec, OffloadVQMoE)
            cache.records = records
            records.count = cache.capacity
            size = records.prefix + cache.capacity * records.size
            blob, = store.buffers(layer, 'blob')
            records.blob = blob
            if cache.full:
                cache.full_blob, = store.temporary_buffers(layer, 'blob')
                planes = (cache.full_blob.data_ptr() + records.prefix, 0, records.size, records.size, 1)
                cache.full_planes = array(ctypes.c_int64, planes)
            if not store.dry:
                header = bytearray(records.prefix)
                header[:16] = rd.gguf.read(name, 0, 16)
                matrix = layout.matrices[0]
                codebook = rd.gguf.read(name, matrix.codebook, matrix.codewords * 8)
                header[records.book:records.book + len(codebook)] = codebook
                for expert in range(layout.experts):
                    base = records.prefix + (expert if cache.full else expert % cache.capacity) * records.size
                    struct.pack_into('<3Q', header, 16 + expert * 24, *(base + n for n in records.offsets))
                blob[:len(header)].copy_(st.frombuffer(header, dtype=st.uint8))
            cache.native = store.register(records)
            return blob, dataclasses.replace(layout, nbytes=size), cache
    blob = empty_bytes(layout.nbytes)
    rd.raw(name, out=blob)
    return blob, layout, None
