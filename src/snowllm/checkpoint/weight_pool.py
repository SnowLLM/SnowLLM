# SPDX-License-Identifier: Apache-2.0
import contextlib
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


class WeightTrace:
    def __init__(self):
        self.events = []
        self.host = set()
        self.movable = set()


class WeightPlan:
    def __init__(self, dry, automatic, *, unified=False):
        self.sizes = {}
        self.padding = Counter()
        self.slots = defaultdict(list)
        self.movable_bytes = {}
        self.scratch_bytes = 0
        self.device = dry.device
        self.peak_device = dry.peak_device
        trace, dry.weight_trace = dry.weight_trace, None
        if trace is None:
            return
        events = trace.events
        # Only placements that can still move after loading need independent slabs.
        groups = {}
        for tag, scope, n, _ in events:
            if n <= 0 or dry._live.get(tag) != (n, False):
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
            elif n < 0 and prefix and tag not in trace.host:
                end = min(active.values(), default=self.sizes[None])
                offset = (end + n) // ALIGN * ALIGN
                if offset >= prefix:
                    active[tag] = borrowed[tag] = offset

        # Only the temporaries that cannot borrow unwritten weights need workspace.
        scratch, self.scratch_bytes = pack(
            (tick, tag, abs(n), ALIGN) for tick, (tag, _, n, _) in enumerate(events)
            if n and tag not in dry._live and tag not in borrowed and tag not in trace.host)

        pending = dict(self.sizes)
        extra = 0
        for tag, scope, n, before in events:
            self.peak_device = max(self.peak_device, before + extra)
            if n < 0:
                if tag in borrowed:
                    extra -= n
                continue
            if not n or tag in trace.host:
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
        if not self.sizes and (workspace is None or not self.scratch_bytes):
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

        def check_stream(device):
            nonlocal stream
            current = st.cuda.current_stream(device)
            if stream is not None and current != stream:
                st.cuda.synchronize(device)
            stream = current

        def provide(n, dev):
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
                    if buffer is not None:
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
            with core.device_storage(provide):
                yield padding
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
    return model, WeightPlan(dry, automatic, unified=unified)
