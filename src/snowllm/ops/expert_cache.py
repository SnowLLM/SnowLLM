# SPDX-License-Identifier: Apache-2.0
from . import _workspace
import ctypes
from pathlib import Path

from snowllm import tensor as st

from .. import snow
from .._capi import ABI_VERSION, SnowLLMError, check, lib
from .._platform import pinned_tensor_bytes
from ..expert_lru import ExpertLRU, cache_config, offload_config
from ..checkpoint.expert_cache import ExpertDiskCache, align
from . import moe
from ._common import _p, _stream, drying, empty_bytes, host_memory, zero_bytes
from .inference import _weight, _weights
from .trace import planning
from .operation import operator, workspace_capacity
from .allocation import activate

_SHARED, _REDUCE, _ROUTED, _SHARED_REDUCE = range(4)


def _sizes(fmt, count, role):
    return moe._expert_sizes(*fmt, count, role)[0]


def _layout(fmt, count, role):
    sizes, stride = moe._expert_sizes(*fmt, count, role)
    segments, at = [], 0
    for size in sizes:
        at = -(-at // 512) * 512
        segments.append((at, size))
        at += size
    return segments, at, stride


def _spill_layout(gu, dn, count, mode):
    offset = 0
    if mode == 'all':
        gate_size = _layout(gu, count, 'gate_up')[1]
        offset = (gate_size + 511) // 512 * 512
    return offset, offset + _layout(dn, count, 'down')[1]


def allocate_weight(fmt, count, role, buffer=None):
    segments, size, stride = _layout(fmt, count, role)
    buffer = zero_bytes(size) if buffer is None else buffer
    if buffer.numel() < size:
        raise SnowLLMError('expert shuffle buffer is smaller than its planned layout')
    planes = [buffer[at:at + size] if size else None for at, size in segments]
    kind, code = fmt
    if kind == 'kquant':
        return moe.KQuantExpertWeight(*planes, code)
    return moe.LowBitExpertWeight(*planes, stride, code)


def _specs(rd, geo):
    specs = {}
    experts = geo.moe_num_experts
    for i in range(geo.num_layers):
        if geo.is_hashed(i) or f'blk.{i}.ffn_gate_tid2eid.weight' in rd.gguf:
            continue
        if f'blk.{i}.ffn_exps_vq.blob' in rd.gguf:
            raise SnowLLMError('VQ records require the native disk expert proxy')
        names = tuple(f'blk.{i}.ffn_{part}_exps.weight' for part in ('gate', 'up', 'down'))
        tensors = [rd.gguf[n] for n in names]
        if any(t.shape[0] != experts or t.nbytes % experts for t in tensors):
            raise SnowLLMError(f'blk.{i}: invalid routed expert tensor shape')
        fmts = []
        for tensor in tensors:
            name = tensor.quant.name
            if name in moe.LOWBIT_FORMATS:
                fmts.append(('lowbit', moe.LOWBIT_FORMATS[name]))
            elif name in moe.KQUANT_FORMATS:
                fmts.append(('kquant', moe.KQUANT_FORMATS[name]))
            else:
                raise SnowLLMError(f'{tensor.name}: MoE LRU does not support {name}')
        if fmts[0] != fmts[1] or fmts[0][0] != fmts[2][0]:
            raise SnowLLMError(f'blk.{i}: MoE LRU needs matching gate/up and one routed storage family')
        spans = tuple((str(rd.gguf.file_of(n)).encode(), rd.gguf.file_offset(n), t.nbytes // experts)
                      for n, t in zip(names, tensors))
        specs[i] = (fmts[0], fmts[2], spans)
    return specs


def _buffers(specs, mode, packed):
    raw = scratch = 0
    for gu, dn, spans in specs.values():
        roles = (('gate_up', gu), ('down', dn)) if mode == 'all' else (('down', dn),)
        sizes = [_layout(fmt, 1, role)[1] for role, fmt in roles]
        raw = max(raw, sum(s[2] for s in (spans if mode == 'all' else spans[2:])))
        scratch = max(scratch, *sizes)
        if packed:
            raw = max(raw, sum(map(align, sizes)))
    return raw, scratch


class ExpertStore:
    def __init__(self, rd, geo, capacity=0, mode='all', offload=None, device_map=None):
        if offload is None and not 1 <= capacity <= geo.moe_num_experts:
            raise SnowLLMError(f'moe_cache_experts must be 1..{geo.moe_num_experts}')
        if _workspace.moe_cache is None or not all(
                hasattr(lib, 'snowllm_moe_cache_' + name) for name in ('route', 'copy', 'execute_phase')):
            raise SnowLLMError('MoE LRU needs SnowLLM-Kernels with expert-cache entry points')
        if not hasattr(lib, 'snowllm_file_reader_readv'):
            raise SnowLLMError('MoE LRU needs SnowLLM-Kernels with batched file reading')
        if mode not in ('all', 'down', 'auto'):
            raise SnowLLMError('moe_cache_mode must be all, down or auto')
        specs = _specs(rd, geo)
        def on_host(role, layer):
            return device_map is not None and device_map.on_host('experts.' + role, layer)
        self.host_layers = tuple(i for i in specs if on_host('gate_up', i) or on_host('down', i))
        self.host_bytes = sum(sum(_sizes(fmt, geo.moe_num_experts, role))
                              for i, (gu, dn, _) in specs.items()
                              for role, fmt in (('gate_up', gu), ('down', dn)) if on_host(role, i))
        self.specs = {i: spec for i, spec in specs.items() if i not in self.host_layers
                      and (device_map is None or device_map.on_disk(i))}
        self.resident_layers = tuple(i for i in range(geo.num_layers)
                                     if i not in self.specs and i not in self.host_layers)
        self.fixed_bytes = sum(sum(_sizes(fmt, geo.moe_num_experts, role))
                               for i in specs if i not in self.specs for role, fmt in
                               (('gate_up', specs[i][0]), ('down', specs[i][1])) if not on_host(role, i))
        self.experts, self.topk = geo.moe_num_experts, geo.moe_topk
        self.disk_cache = ExpertDiskCache.from_env()
        self.buffers = {m: _buffers(self.specs, m, self.disk_cache is not None)
                        for m in (('all', 'down') if mode == 'auto' else (mode,))}
        self.wide_prefill = ABI_VERSION >= 101 or hasattr(lib, 'snowllm_moe_disk_batch_down')
        self.resident_bytes = sum(sum(_sizes(gu, self.experts, 'gate_up')) +
                                  sum(_sizes(dn, self.experts, 'down'))
                                  for gu, dn, _ in specs.values())
        self.reader = self._file_reader = self.stream = self.io_stream = None
        self.offload_target = offload
        self.active = bool(self.specs)
        if not self.active:
            if offload:
                raise SnowLLMError(f'disk cache planning: requested {offload} bytes, maximum 0 bytes; '
                                   'hash and shared experts stay resident')
            self.mode, self.capacity = 'all', self.experts
            self.saved_bytes, self.disk_saved_bytes, self.host_staging_bytes = self.host_bytes, 0, 0
            self.disk_weight_bytes = 0
            return
        if offload and self.wide_prefill:
            requested_mode = 'all' if mode == 'auto' else mode
            if self.resident_bytes - self.host_bytes - self.allocation_bytes(requested_mode, 1) < offload:
                self.wide_prefill = False
        if offload is None:
            mode, capacity = cache_config(mode, capacity, self.experts, self.allocation_bytes)
        else:
            try:
                mode, capacity = offload_config(mode, self.experts, offload,
                                                self.resident_bytes - self.host_bytes,
                                                self.allocation_bytes)
            except ValueError as exc:
                raise SnowLLMError(f'disk cache planning: {exc}') from exc
        self.saved_bytes = self.resident_bytes - self.allocation_bytes(mode, capacity)
        self.disk_saved_bytes = self.saved_bytes - self.host_bytes
        raw, scratch = self.buffers[mode]
        spill = self.spill_bytes(mode, capacity)
        self.disk_weight_bytes = self.disk_saved_bytes + raw * min(capacity, self.topk) + scratch + spill
        if mode == 'down' and not all(hasattr(lib, 'snowllm_moe_cache_' + name)
                                      for name in ('gate_up', 'down')):
            raise SnowLLMError('down LRU needs SnowLLM-Kernels with split expert execution')
        self.mode, self.overlap = mode, True
        self.capacity, self.experts = capacity, geo.moe_num_experts
        self.topk, self.all = geo.moe_topk, geo.moe_topk + geo.moe_num_shared
        self.rows = int(lib.snowllm_paged_prefill_max_tokens())
        self.packed = {}
        identities = {}
        raw, scratch = self.buffers[mode]
        host_packed = 0
        for i, (gu_fmt, dn_fmt, spans) in self.specs.items():
            if self.disk_cache is not None:
                roles = (('gate_up', gu_fmt, spans[:2]), ('down', dn_fmt, spans[2:]))
                packed, offset = [], 0
                for role, fmt, sources in roles:
                    if mode == 'down' and role == 'gate_up':
                        continue
                    segments, size, _ = _layout(fmt, 1, role)
                    source_info = []
                    for path, start, length in sources:
                        if path not in identities:
                            file = Path(path.decode()).resolve()
                            stat = file.stat()
                            identities[path] = (str(file), stat.st_size, stat.st_mtime_ns,
                                                stat.st_dev, stat.st_ino)
                        source_info.append((identities[path], start, length))
                    identity = dict(abi=lib.snowllm_abi_version(), fmt=fmt, layout=segments,
                                    geometry=(geo.hidden, geo.moe_inter),
                                    source=source_info)
                    record = self.disk_cache.plan(i, role, size, self.experts, identity)
                    packed.append((role, fmt, offset, size, record))
                    offset += record
                    host_packed = max(host_packed, record)
                self.packed[i] = tuple(packed)
        self.io_experts = min(capacity, self.topk)
        self.raw_stride = raw
        with host_memory(False):
            self.raw = empty_bytes(raw * self.io_experts)
            self.scratch = empty_bytes(scratch)
            self.spill = zero_bytes(spill) if spill else None
        self.parts = 3 if mode == 'all' else 1
        count = self.parts * self.io_experts
        if self.disk_cache is not None:
            count = max(count, len(self.disk_cache.directories) * len(next(iter(self.packed.values()))) * self.io_experts)
        self.io_paths = (ctypes.c_char_p * count)()
        self.io_offsets = (ctypes.c_int64 * count)()
        self.io_sizes = (ctypes.c_int64 * count)()
        self.io_destinations = (ctypes.c_void_p * count)()
        striped = self.disk_cache is not None and len(self.disk_cache.directories) > 1
        reader_config = (16, 512 << 10, 24) if striped else (8, 4 << 20, 12)
        nbytes = (pinned_tensor_bytes(host_packed) + pinned_tensor_bytes(self.rows * self.all * 4)
                  + pinned_tensor_bytes((self.experts + 1) * 4))
        self.host_staging_bytes = nbytes + reader_config[1] * reader_config[2]
        if drying() is None:
            import weakref
            from ..capacity import check_host, reserve_host, release_host
            from ._common import host_pinned_bytes
            check_host(self.host_staging_bytes, host_pinned_bytes())
            reserve_host(nbytes, mapped=True)
            self._host_reservation = weakref.finalize(self, release_host, nbytes, mapped=True)
        self.host_ids = snow.empty(self.rows, self.all, dtype=st.int32,
                                    pin_memory=drying() is None)
        self.host_map = snow.empty(self.experts + 1, dtype=st.int32,
                                    pin_memory=drying() is None)
        self.host_ids_array = (ctypes.c_int32 * self.host_ids.numel()).from_address(self.host_ids.data_ptr())
        self.host_map_array = (ctypes.c_int32 * self.host_map.numel()).from_address(self.host_map.data_ptr())
        self.host_packed = None
        if host_packed:
            # The packed record is already included in host_staging_bytes.
            self.host_packed = (st.empty(host_packed, dtype=st.uint8, device='meta_cpu') if drying() is not None
                                else snow.empty(host_packed, dtype=st.uint8, pin_memory=True))
        if drying() is None:
            self.io_stream = st.cuda.Stream()
            self.route_ready = st.cuda.Event()
            self.io_ready = st.cuda.Event()
            self.hits_done = st.cuda.Event()
            from ..checkpoint.reader import FileReader
            self._file_reader = FileReader(*reader_config)
            from concurrent.futures import ThreadPoolExecutor
            self.proxy = ThreadPoolExecutor(max_workers=1, thread_name_prefix='expert-reader',
                initializer=st.cuda.set_device, initargs=(st.cuda.current_device(),))
            self.reader = self._file_reader._r

    def spill_bytes(self, mode, count):
        if not self.wide_prefill or count >= self.experts:
            return 0
        width = self.experts - count
        return max((_spill_layout(gu, dn, width, mode)[1] for gu, dn, _ in self.specs.values()), default=0)

    def allocation_bytes(self, mode, count):
        weights = sum((sum(_sizes(gu, self.experts, 'gate_up')) if mode == 'down'
                       else _layout(gu, count, 'gate_up')[1]) + _layout(dn, count, 'down')[1]
                      for gu, dn, _ in self.specs.values())
        raw, scratch = self.buffers[mode]
        return self.fixed_bytes + weights + raw * min(count, self.topk) + scratch + self.spill_bytes(mode, count)

    def _read(self, count):
        result = self.proxy.submit(lib.snowllm_file_reader_readv, self.reader, self.io_paths,
            self.io_offsets, self.io_sizes, self.io_destinations, count, _stream())
        check(result.result(), 'read disk experts')

    def load_many(self, layer, assignments, gate_up, down, capacity=None):
        capacity = self.capacity if capacity is None else capacity
        if self.disk_cache is not None:
            ready, missing = [], []
            for expert, slot in assignments:
                records = [self.disk_cache.lookup(layer, role, expert)
                           for role, *_ in self.packed[layer]]
                if all(record is not None for record in records):
                    ready.append((expert, slot, records))
                else:
                    missing.append((expert, slot))
            self._load_packed(layer, ready, gate_up, down, capacity)
            assignments = missing
        _, _, spans = self.specs[layer]
        if self.mode == 'down':
            spans = spans[2:]
        for start in range(0, len(assignments), self.io_experts):
            batch = assignments[start:start + self.io_experts]
            tensors = []
            for i, (expert, _) in enumerate(batch):
                raw, at = [], i * self.raw_stride
                for part, (path, offset, size) in enumerate(spans):
                    tensor = self.raw[at:at + size]
                    j = self.parts * i + part
                    self.io_paths[j] = path
                    self.io_offsets[j] = offset + expert * size
                    self.io_sizes[j] = size
                    self.io_destinations[j] = _p(tensor)
                    raw.append(tensor)
                    at += size
                tensors.append(raw)
            self._read(self.parts * len(batch))
            for (expert, slot), raw in zip(batch, tensors):
                self._insert(layer, raw, slot, gate_up, down, expert, capacity)

    def _load_packed(self, layer, assignments, gate_up, down, capacity):
        for start in range(0, len(assignments), self.io_experts):
            batch = assignments[start:start + self.io_experts]
            count = 0
            for i, (_, _, records) in enumerate(batch):
                for (_, _, offset, _, _), record in zip(self.packed[layer], records):
                    for path, file_offset, size, destination in record:
                        self.io_paths[count] = path
                        self.io_offsets[count] = file_offset
                        self.io_sizes[count] = size
                        self.io_destinations[count] = self.raw.data_ptr() + i * self.raw_stride + offset + destination
                        count += 1
                        self.disk_cache.read_bytes += size
            self._read(count)
            for i, (_, slot, _) in enumerate(batch):
                for role, fmt, offset, size, _ in self.packed[layer]:
                    begin = i * self.raw_stride + offset
                    temp = allocate_weight(fmt, 1, role, self.raw[begin:begin + size])
                    self._copy(temp, gate_up if role == 'gate_up' else down, role, slot, capacity)

    def _insert(self, layer, raw, slot, gate_up, down, expert, capacity):
        gu_fmt, dn_fmt, _ = self.specs[layer]
        for role, fmt, target in (('gate_up', gu_fmt, gate_up), ('down', dn_fmt, down)):
            if self.mode == 'down' and role == 'gate_up':
                continue
            temp = allocate_weight(fmt, 1, role, self.scratch)
            if self.disk_cache is not None:
                self.scratch[:_layout(fmt, 1, role)[1]].zero_()
            data = (temp.quant, temp.meta) if fmt[0] == 'kquant' else (temp.p0, temp.p1, temp.p2)
            inputs = raw if self.mode == 'down' else raw[:2] if role == 'gate_up' else raw[2:]
            moe._pack_expert(fmt[0], role, inputs, data, 1, fmt[1])
            self._copy(temp, target, role, slot, capacity)
            if self.disk_cache is not None and expert is not None:
                size = _layout(fmt, 1, role)[1]
                record = align(size)
                self.host_packed[:record].zero_()
                self.host_packed[:size].copy_(self.scratch[:size], non_blocking=True)
                st.cuda.current_stream().synchronize()
                self.disk_cache.publish(layer, role, expert,
                    memoryview(self.host_packed.numpy())[:record])

    def _copy(self, source, target, role, slot, capacity):
        source_desc, target_desc = _weight(source), _weight(target)
        check(lib.snowllm_moe_cache_copy(ctypes.byref(source_desc), ctypes.byref(target_desc),
            int(role == 'down'), capacity, slot, _stream()), 'insert cached expert')

    @property
    def expert_cache_bytes(self):
        if not self.active or self.disk_cache is None:
            return 0
        return sum(bundle['record'] * bundle['experts'] for bundle in self.disk_cache.bundles.values())

    def close(self):
        if self.reader is not None:
            if self.stream is not None:
                self.stream.synchronize()
            if self.io_stream is not None:
                self.io_stream.synchronize()
            self.proxy.shutdown(wait=True)
            self._file_reader.close()
            self.reader = None

    def __del__(self):
        if getattr(self, 'reader', None) is not None:
            self.close()


class CachedExperts:
    def __init__(self, store, layer, gate_up=None):
        self.store, self.layer = store, layer
        gu_fmt, dn_fmt, _ = store.specs[layer]
        with host_memory(False):
            if store.mode == 'down' and gate_up is None:
                raise SnowLLMError('down LRU requires resident gate_up weights')
            self.gate_up = gate_up if gate_up is not None else allocate_weight(gu_fmt, store.capacity, 'gate_up')
            self.down = allocate_weight(dn_fmt, store.capacity, 'down')
        if store.spill is not None:
            width = store.experts - store.capacity
            offset, _ = _spill_layout(gu_fmt, dn_fmt, width, store.mode)
            self.spill_gate = self.gate_up
            if store.mode == 'all':
                self.spill_gate = allocate_weight(gu_fmt, width, 'gate_up', store.spill)
            self.spill_down = allocate_weight(dn_fmt, width, 'down', store.spill[offset:])
        self.lru = ExpertLRU(store.capacity, store.experts)
        self.refresh_weight_pointers()

    def refresh_weight_pointers(self):
        self.weights = self.weights_key = None

    @property
    def gate(self):
        return self.gate_up

    def workspace_bytes(self, rows):
        from .disk_moe import expert_workspace_bytes, planning_disk
        if planning_disk():
            return expert_workspace_bytes(rows)
        return workspace_capacity('moe_cache', rows, _workspace.moe_cache)

    def _wide(self, needed, hidden, shared_gate, shared_down, out, workspace):
        store = self.store
        rows = len(hidden)
        down = store.mode == 'down'
        width = store.experts - store.capacity
        recent = needed[-store.capacity:]
        hits = {e: self.lru.resident[e] for e in needed if e in self.lru.resident}
        cold = {e: i for i, e in enumerate(e for e in needed[:-store.capacity] if e not in hits)}
        self.lru.hits += len(needed) - len(recent) - len(cold)
        self.lru.misses += len(cold)

        def execute(weights, capacity, mapping, phase):
            ctypes.memset(store.host_map_array, 255, ctypes.sizeof(store.host_map_array))
            store.host_map_array[store.experts] = store.experts
            for expert, slot in mapping.items():
                store.host_map_array[expert] = slot
            args = (_p(store.host_map), _p(out), _p(workspace), rows, capacity)
            if down:
                check(lib.snowllm_moe_cache_down(weights, *args, phase == _REDUCE, _stream()), 'project cached down experts')
            else:
                check(lib.snowllm_moe_cache_execute_phase(weights, _p(hidden), *args, phase, _stream()),
                      'project cached experts')

        store.route_ready.record(store.stream)
        execute(self.weights, store.capacity, hits, _SHARED)
        store.hits_done.record(store.stream)
        try:
            with activate(None), st.cuda.stream(store.io_stream):
                if cold:
                    store.io_stream.wait_event(store.route_ready)
                    store.load_many(self.layer, list(cold.items()), self.spill_gate, self.spill_down, width)
                store.io_stream.wait_event(store.hits_done)
                def load(pending):
                    store.load_many(self.layer, pending, self.gate_up, self.down)
                retained = self.lru.acquire(recent, load, batched=True)
                store.io_ready.record(store.io_stream)
        except BaseException:
            store.io_stream.synchronize()
            store.hits_done.synchronize()
            raise
        store.hits_done.synchronize()
        store.stream.wait_event(store.io_ready)
        missing = {e: slot for e, slot in retained.items() if e not in hits}
        if cold:
            spill = _weights((self.spill_gate, None), (self.spill_down, None),
                             (shared_gate, None), (shared_down, None))
            execute(spill, width, cold, _ROUTED if missing else _REDUCE)
        if missing or not cold:
            if cold:
                store.stream.synchronize()
            execute(self.weights, store.capacity, missing, _REDUCE)

    @operator
    def forward(self, hidden, router, shared_gate, shared_down, out, workspace,
                token_ids=None, tid2eid=None):
        from ..engine.graphs import expert_capture
        store = self.store
        if graph := expert_capture(store):
            graph.boundary(lambda: self.forward(hidden, router, shared_gate, shared_down, out,
                                                workspace, token_ids, tid2eid))
            return
        rows = hidden.shape[0]
        if not rows:
            return
        if rows > store.rows:
            raise SnowLLMError('MoE batch exceeds its startup routing capacity')
        if workspace.nbytes < self.workspace_bytes(rows):
            raise SnowLLMError('MoE cache workspace is smaller than its planned layout')
        key = (self.gate_up, self.down, shared_gate, shared_down)
        if self.weights_key != key:
            self.weights = _weights((self.gate_up, None), (self.down, None),
                                    (shared_gate, None), (shared_down, None))
            self.weights_key = key
        weights = self.weights
        trace = planning()
        if not trace:
            if store.reader is None:
                raise SnowLLMError('the MoE expert store is closed')
            stream = st.cuda.current_stream()
            if store.stream is not None and stream != store.stream:
                store.stream.synchronize()
            store.stream = stream
        check(lib.snowllm_moe_cache_route(_p(hidden), _p(router), _p(token_ids), _p(tid2eid),
            _p(store.host_ids), _p(workspace), rows, _stream()), 'route cached experts')
        down_only = store.mode == 'down'
        if down_only:
            if not trace:
                store.route_ready.record(store.stream)
            check(lib.snowllm_moe_cache_gate_up(weights, _p(hidden), _p(workspace), rows,
                _stream()), 'execute resident gate_up')
        if trace:
            groups = [()]
        else:
            if down_only and store.overlap:
                store.route_ready.synchronize()
            else:
                store.stream.synchronize()
            needed = list(dict.fromkeys(e for e in reversed(
                store.host_ids_array[:rows * store.all]) if e < store.experts))
            needed.reverse()
            if len(needed) > store.capacity and store.spill is not None:
                self._wide(needed, hidden, shared_gate, shared_down, out, workspace)
                return
            groups = [needed[at:at + store.capacity] for at in range(0, len(needed), store.capacity)]
        for index, group in enumerate(groups):
            computed = set()
            shared_computed = False
            if not trace:
                if index:
                    store.stream.synchronize()
                def load(pending):
                    nonlocal shared_computed
                    if not down_only and store.overlap and len(groups) == 1:
                        missing = {e for e, _ in pending}
                        computed.update(e for e in group if e not in missing)
                        ctypes.memset(store.host_map_array, 255, ctypes.sizeof(store.host_map_array))
                        store.host_map_array[store.experts] = store.experts
                        for expert in computed:
                            store.host_map_array[expert] = self.lru.resident[expert]
                        check(lib.snowllm_moe_cache_execute_phase(weights, _p(hidden), _p(store.host_map),
                            _p(out), _p(workspace), rows, store.capacity, _SHARED, _stream()),
                            'execute cache hits and shared expert')
                        shared_computed = True
                        store.hits_done.record(store.stream)
                        try:
                            # IO uses independently reserved cache and staging buffers.
                            with activate(None), st.cuda.stream(store.io_stream):
                                store.load_many(self.layer, pending, self.gate_up, self.down)
                                store.io_ready.record(store.io_stream)
                        except BaseException:
                            store.io_stream.synchronize()
                            store.hits_done.synchronize()
                            raise
                        # The miss pass reuses the pinned map submitted by the hit pass.
                        store.hits_done.synchronize()
                        store.stream.wait_event(store.io_ready)
                        return
                    if down_only and store.overlap:
                        if index:
                            store.io_stream.wait_stream(store.stream)
                        else:
                            store.io_stream.wait_event(store.route_ready)
                        with activate(None), st.cuda.stream(store.io_stream):
                            store.load_many(self.layer, pending, self.gate_up, self.down)
                            store.io_ready.record(store.io_stream)
                        store.stream.wait_event(store.io_ready)
                    else:
                        store.load_many(self.layer, pending, self.gate_up, self.down)
                mapping = self.lru.acquire(group, load, batched=True)
                ctypes.memset(store.host_map_array, 255, ctypes.sizeof(store.host_map_array))
                store.host_map_array[store.experts] = store.experts
                for expert, slot in mapping.items():
                    if expert not in computed:
                        store.host_map_array[expert] = slot
            args = (weights,) if down_only else (weights, _p(hidden))
            finish = index == len(groups) - 1
            if down_only:
                execute, phase = lib.snowllm_moe_cache_down, int(finish)
            elif ABI_VERSION < 101 and not shared_computed:
                execute, phase = lib.snowllm_moe_cache_execute, int(finish)
            else:
                execute = lib.snowllm_moe_cache_execute_phase
                # An overlapped load already ran the shared experts.
                phase = (_REDUCE if shared_computed else _SHARED_REDUCE) if finish else _ROUTED
            check(execute(*args, _p(store.host_map), _p(out), _p(workspace), rows,
                store.capacity, phase, _stream()),
                'execute cached experts')
