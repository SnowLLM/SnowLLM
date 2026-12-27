# SPDX-License-Identifier: Apache-2.0
import contextlib
from dataclasses import dataclass
import warnings
import weakref
from collections import Counter, defaultdict

from .. import device_alloc, host_alloc, tensor as st
from ..models import placement
from ..ops.trace import ALIGN, PlanMismatch
from ..snow.layout import pack
from ..tensor import core


WEIGHT_ALIGN = 64 << 10
_WORKSPACE = object()


@dataclass(frozen=True)
class WeightLedger:
    device: int
    peak_device: int
    host: int
    pinned_host: int
    peak_host: int
    mapped_host_bytes: int


class WeightTrace:
    def __init__(self):
        self.events = []
        self.host = set()
        self.movable = set()
        self.mapped = set()
        self.padded = {}
        self.aliases = defaultdict(list)

    def finish(self, dry):
        # No tensor, reader, or storage pointer survives in the trace. Events
        # use the original storage ID, including a release at the last alias.
        self.live = frozenset(dry._live)
        self.events = tuple(self.events)
        self.aliases = {tag: tuple(views) for tag, views in self.aliases.items()}

    def assignments(self, mapped):
        ids = defaultdict(list)
        for tag, scope, n, _ in self.events:
            # Pinned scheduler and reader buffers use a separate allocator.
            if n > 0 and (tag not in self.host or self.padded[tag]):
                ids[scope, n].append((tag, tag in mapped or tag in self.host))
        return {key: tuple(reversed(tags)) for key, tags in ids.items()}

    def project(self, dmap, automatic, unified):
        from ..ops._common import _host_buffer_size, pinned_tensor_bytes
        # Only retained, eligible weights move. Packing temporaries stay on
        # the device, even in a scope whose persistent weights are mapped.
        mapped = {tag for tag, scope, n, _ in self.events
                  if n > 0 and tag in self.live and tag in self.movable
                  and tag not in self.host and dmap.on_host(*scope)}
        host = self.host | mapped
        events = []
        device = peak = pinned = host_peak = logical = mapping = moved = 0
        for tag, scope, n, _ in self.events:
            events.append((tag, scope, n, device))
            if not n:
                continue
            if tag in host:
                align = _host_buffer_size if self.padded.get(tag, True) else pinned_tensor_bytes
                amount = align(abs(n)) * (1 if n > 0 else -1)
                pinned += amount
                logical += n
                host_peak = max(host_peak, pinned)
                if tag in mapped or tag in self.mapped:
                    mapping += amount
                if tag in mapped:
                    moved += n
            else:
                device += n
                peak = max(peak, device)
        if moved != dmap.host_bytes:
            raise PlanMismatch(f'planned {dmap.host_bytes} host weight bytes, traced {moved}')
        ledger = WeightLedger(device, peak, logical, pinned, host_peak, mapping)
        plan = WeightPlan(ledger, automatic, unified=unified, trace=self, events=events, host=host)
        plan.storage_ids = self.assignments(mapped)
        return plan, ledger


class WeightPlan:
    def __init__(self, dry, automatic, *, unified=False, trace=None, events=None, host=None):
        self.storage_ids = None
        self.trace = trace
        self.sizes = {}
        self.padding = Counter()
        self.slots = defaultdict(list)
        self.movable_bytes = {}
        self.scratch_bytes = 0
        self.device = dry.device
        self.peak_device = dry.peak_device
        if trace is None:
            return
        if events is None:
            events, host = trace.events, trace.host
        # Only placements that can still move after loading need independent slabs.
        groups = {}
        for tag, scope, n, _ in events:
            if n <= 0 or tag not in trace.live or tag in host:
                continue
            if tag in trace.movable:
                self.movable_bytes[scope] = self.movable_bytes.get(scope, 0) + n
            groups[tag] = scope if automatic and not unified and tag in trace.movable else None
        counts = Counter(groups.values())
        packed = {tag: group for tag, group in groups.items() if unified or counts[group] > 1}
        offsets = {}
        for tag, _, n, _ in events:
            if tag not in packed:
                continue
            group = packed[tag]
            offset = self.sizes.get(group, 0)
            # Preserve 64 KiB offsets for large matrices without spacing small vectors a page apart.
            align = WEIGHT_ALIGN if n >= WEIGHT_ALIGN else ALIGN
            pad = -offset % align
            self.padding[group] += pad
            offset += pad
            self.sizes[group] = offset + n
            offsets[tag] = offset

        # Walk backwards so later releases get the tail before their shorter-lived inputs.
        borrowed = {}
        active = {}
        prefix = self.sizes.get(None, 0)
        for tag, _, n, _ in reversed(events):
            if n > 0:
                active.pop(tag, None)
                if tag in packed and packed[tag] is None:
                    prefix = offsets[tag]
            elif n < 0 and prefix and tag not in host:
                end = min(active.values(), default=self.sizes[None])
                offset = (end + n) // ALIGN * ALIGN
                if offset >= prefix:
                    active[tag] = borrowed[tag] = offset

        # Only the temporaries that cannot borrow unwritten weights need workspace.
        scratch, self.scratch_bytes = pack(
            (tick, tag, abs(n), ALIGN) for tick, (tag, _, n, _) in enumerate(events)
            if n and tag not in trace.live and tag not in borrowed and tag not in host)

        pending = dict(self.sizes)
        extra = 0
        for tag, scope, n, before in events:
            self.peak_device = max(self.peak_device, before + extra)
            if n < 0:
                if tag in borrowed:
                    extra -= n
                continue
            if not n or tag in host:
                continue
            slot = None
            if tag in packed:
                slot = (packed[tag], offsets[tag], False)
            elif tag in borrowed:
                slot = (None, borrowed[tag], True)
            elif tag in scratch:
                slot = (_WORKSPACE, scratch[tag], True)
            # Equal-sized allocations in a placement scope share one ordinal sequence.
            self.slots[scope, n].append(slot)
            if tag in packed or tag in borrowed:
                extra += pending.pop(slot[0], 0) - n
            self.peak_device = max(self.peak_device, before + n + extra)
        self.device += extra
        self.peak_device = max(self.peak_device, self.device)
        for key, slots in list(self.slots.items()):
            if not any(slots):
                del self.slots[key]
            else:
                slots.reverse()

    @contextlib.contextmanager
    def materialize(self, workspace=None, *, buffer=None):
        if workspace is not None:
            if not workspace.is_cuda or workspace.dtype != st.uint8 or not workspace.is_contiguous():
                raise ValueError('weight workspace must be a contiguous GPU uint8 tensor')
            if workspace.nbytes < self.scratch_bytes:
                raise ValueError(f'weight workspace needs {self.scratch_bytes} bytes, got {workspace.nbytes}')
            if self.scratch_bytes and workspace.data_ptr() % ALIGN:
                raise ValueError(f'weight workspace must be {ALIGN}-byte aligned')
        if self.storage_ids is None and not self.sizes and (workspace is None or not self.scratch_bytes):
            yield {}
            return
        slabs = {_WORKSPACE: workspace}
        padding = {}
        if buffer is not None:
            if (not buffer.is_cuda or buffer.dtype != st.uint8 or not buffer.is_contiguous()
                    or self.sizes != {None: buffer.nbytes} or buffer.data_ptr() % ALIGN):
                raise PlanMismatch('weight allocation differs from the reserved GPU region')
            slabs[None] = buffer
            padding[None] = self.padding[None]
        placed = []
        borrowed = {None: weakref.WeakValueDictionary(), _WORKSPACE: weakref.WeakValueDictionary()}
        written = 0
        stream = st.cuda.current_stream(workspace.device.index) if workspace is not None else None
        remaining = {key: slots.copy() for key, slots in self.slots.items()}
        planned = self.storage_ids is not None
        ids = {key: list(tags) for key, tags in (self.storage_ids or {}).items()}
        retained = {}
        temporaries = {}

        def check_stream(device):
            nonlocal stream
            current = st.cuda.current_stream(device)
            if stream is not None and current != stream:
                st.cuda.synchronize(device)
            stream = current

        def provide_bytes(n, explicit_host):
            block = provide(n, st.device('cuda', st.cuda.current_device()), ops_alloc=True,
                            explicit_host=explicit_host)
            return st.Tensor(block, (n,), (1,), st.uint8)

        def provide(n, dev, *, ops_alloc=False, explicit_host=False):
            if not planned:
                return gpu(n, dev)
            scope = placement.current_placement()
            queue = ids.get((scope, n))
            if not queue:
                raise PlanMismatch(f'unplanned weight allocation of {n} bytes at {scope}')
            tag, host = queue.pop()
            movable = ops_alloc and scope is not None
            if movable != (tag in self.trace.movable) or explicit_host != (tag in self.trace.host):
                raise PlanMismatch(f'weight storage {tag} changed allocation kind at {scope}')
            if host:
                from ..ops._common import _pinned
                block = _pinned(st.empty, n).untyped_storage()
            else:
                block = gpu(n, dev)
                if block is None:
                    with core.device_storage(None):
                        block = st.empty(n, dtype=st.uint8, device=dev).untyped_storage()
            if block.device != dev or block.nbytes() != n or block.mapped_host != host:
                raise PlanMismatch(f'weight storage {tag} has wrong size or device at {scope}')
            refs = retained if tag in self.trace.live else temporaries
            refs[tag] = weakref.ref(block)
            return block

        def gpu(n, dev):
            nonlocal written
            if workspace is not None and dev != workspace.device:
                raise ValueError('weight workspace and weights must be on the same GPU')
            slots = remaining.get((placement.current_placement(), n))
            if not slots or (slot := slots.pop()) is None:
                if buffer is not None and n:
                    raise PlanMismatch(f'unplanned GPU weight allocation of {n} bytes at {placement.current_placement()}')
                return None
            group, offset, temporary = slot
            if group not in slabs:
                try:
                    with core.device_storage(None):
                        slabs[group] = st.empty(self.sizes[group], dtype=st.uint8, device=dev)
                    padding[group] = self.padding[group]
                except st.OutOfMemoryError as exc:
                    # A contiguous range may be unavailable even if the weights fit.
                    device_alloc.check_optional_failure(exc)
                    slabs[group] = None
            slab = slabs[group]
            if slab is None:
                return None
            if dev != slab.device:
                raise ValueError('weight plan spans multiple GPU devices')
            if group in borrowed:
                # An extra live view or a changed allocation order must never alias a write.
                if (group is None and temporary and offset < written) or any(
                        offset < start + live.nbytes() and start < offset + n
                        for start, live in borrowed[group].items()):
                    if planned or buffer is not None:
                        raise PlanMismatch(f'weight lifetime overlaps a live region at offset {offset}')
                    warnings.warn('Weight lifetime differs from dry run, allocating separately', RuntimeWarning)
                    return None
                check_stream(dev.index)
                if not temporary:
                    written = max(written, offset + n)
            # Keep independent logical storages so aliases and offload use local offsets.
            block = core.Storage(slab.data_ptr() + offset, n, dev, owner=slab)
            if temporary:
                borrowed[group][offset] = block
            else:
                placed.append(weakref.ref(block))
            return block

        try:
            from ..ops._common import weight_provider
            scope = weight_provider(provide_bytes) if planned else contextlib.nullcontext()
            with scope, core.device_storage(provide):
                yield padding
            if planned:
                missing = [tag for queue in ids.values() for tag, _ in queue]
                missing.extend(tag for tag, ref in retained.items() if ref() is None)
                escaped = [tag for tag, ref in temporaries.items() if ref() is not None]
                if missing or escaped:
                    raise PlanMismatch(f'weight storage mismatch: missing {missing[:8]}, live temporaries {escaped[:8]}')
            if borrowed[_WORKSPACE]:
                raise PlanMismatch(f'{len(borrowed[_WORKSPACE])} live temporaries escaped the weight workspace')
            unused = sum(1 for slots in remaining.values() for slot in slots
                         if slot is not None and (workspace is not None or slot[0] is not _WORKSPACE))
            expired = sum(ref() is None for ref in placed)
            if unused or expired or borrowed[None]:
                message = (f'Weight layout differs from dry run: {unused} unused slots, '
                           f'{expired} released weights, {len(borrowed[None])} live temporaries')
                if buffer is not None:
                    raise PlanMismatch(message)
                warnings.warn(message, RuntimeWarning)
        finally:
            slabs.clear()
            if workspace is not None:
                check_stream(workspace.device.index)


def plan_weights(dry, build, *, automatic=False, unified=False):
    if not host_alloc.enabled():
        dry.weight_trace = WeightTrace()
    model = build()
    trace = dry.weight_trace
    if trace is not None:
        trace.finish(dry)
    dry.weight_trace = None
    return model, WeightPlan(dry, automatic, unified=unified, trace=trace)
