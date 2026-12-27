# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import contextlib
import contextvars
import ctypes
import enum
import functools
import mmap
import os
import weakref
from collections.abc import Callable, Iterator, Sequence

from .. import _capi, _hip_memory
from .._capi import SnowLLMError, check, lib
from .._platform import (WINDOWS, WINDOWS_PAGEFILE_HINT, pinned_tensor_bytes,
                         prepare_host_commit)

from snowllm import tensor as st


class Path(enum.IntEnum):
    PREFILL = 0
    DECODE = 2


def _kv_block_sizes() -> tuple[int, ...]:
    n = lib.snowllm_kv_block_sizes(None, 0)
    buf = (ctypes.c_int64 * n)()
    lib.snowllm_kv_block_sizes(buf, n)
    return tuple(int(x) for x in buf)


SAMPLING_MAX_K = lib.snowllm_sampling_max_k()
KV_BLOCK_SIZES = _kv_block_sizes()

_capi.assert_single_hip_runtime()


def _stream() -> int:
    stream = st.cuda.current_stream().cuda_stream
    from .trace import tracing
    from .allocation import active_arena
    trace = tracing()
    if trace is not None:
        trace.check_stream(stream)
    elif (arena := active_arena()) is not None:
        arena.planner.check_stream(stream)
    return stream


def synchronize() -> None:
    _capi.synchronize(_stream())


def _p(t: st.Tensor | None) -> int:
    return 0 if t is None else t.data_ptr()


class WeightArgs:
    def __init__(self, *args):
        self.args = list(args)
        # Keep optional pointer slots in ABI order even when their value is null.
        self._slots = tuple(i for i, arg in enumerate(args)
                            if arg is None or isinstance(arg, st.Tensor))
        self.t = tuple(args[i] for i in self._slots)
        self.refresh_weight_pointers()

    def refresh_weight_pointers(self):
        for i, tensor in zip(self._slots, self.t, strict=True):
            self.args[i] = _p(tensor)


def _overlaps(a: st.Tensor, b: st.Tensor) -> bool:
    if a.device.type == "meta" or b.device.type == "meta" or not a.numel() or not b.numel():
        return False
    def span(t):
        return (1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))) * t.element_size()
    return _p(a) < _p(b) + span(b) and _p(b) < _p(a) + span(a)


def _chk_dense(t: st.Tensor, name: str) -> None:
    if not t.is_contiguous():
        raise SnowLLMError(f"{name}: the kernel indexes it as memory, and {tuple(t.stride())} is "
                           f"not the stride of a dense {tuple(t.shape)}")


def _chk(t: st.Tensor, name: str, dtype: st.dtype, *shape: int) -> None:
    if t.dtype != dtype:
        raise SnowLLMError(f"{name}: expected {dtype}, got {t.dtype}")
    if not t.is_cuda and not (_dry is not None and t.device.type == "meta"):
        raise SnowLLMError(f"{name}: expected a CUDA tensor, got {t.device}")
    if not t.is_contiguous():
        raise SnowLLMError(f"{name}: must be contiguous")
    if shape and tuple(t.shape) != shape:
        raise SnowLLMError(f"{name}: expected shape {shape}, got {tuple(t.shape)}")


def _chk_rows(t: st.Tensor, name: str, dtype: st.dtype) -> None:
    if t.dtype != dtype:
        raise SnowLLMError(f"{name}: expected {dtype}, got {t.dtype}")
    if not t.is_cuda and not (_dry is not None and t.device.type == "meta"):
        raise SnowLLMError(f"{name}: expected a CUDA tensor, got {t.device}")
    if t.dim() != 2 or t.stride(1) != 1:
        raise SnowLLMError(f"{name}: must be a 2-D row-strided tensor, got shape "
                           f"{tuple(t.shape)} stride {t.stride()}")


residual_io_available = _capi.ABI_VERSION >= 103


def _residual_args(x: st.Tensor, residual: st.Tensor | None,
                   dst: st.Tensor | None = None) -> tuple[int, ...]:
    if residual is None:
        if dst is not None:
            raise SnowLLMError("residual_out requires an input residual")
        return (0, 0, 0, 0) if residual_io_available else (0,)
    if dst is None:
        dst = residual
    if not residual_io_available:
        if dst is not residual:
            raise SnowLLMError("separate residual output requires ABI 103")
        _chk(residual, "residual", st.bfloat16, *x.shape)
        return (_p(residual),)
    _check_residual_rows(x, residual, dst)
    return _p(residual), _p(dst), residual.stride(0), dst.stride(0)


def _check_residual_rows(x: st.Tensor, src: st.Tensor, dst: st.Tensor) -> None:
    _check_residual(x, src, "residual")
    if dst is not src:
        _check_residual(x, dst, "residual_out")


def _check_residual(x: st.Tensor, t: st.Tensor, name: str) -> None:
    _chk_rows(t, name, st.bfloat16)
    if t.shape != x.shape or t.stride(0) < x.shape[1]:
        raise SnowLLMError(f"{name} must have non-overlapping rows matching {x.shape}")


def _projection_norm(x: st.Tensor, residual: st.Tensor | None, gamma: st.Tensor | None,
                     residual_out: st.Tensor | None = None) -> tuple[int, ...]:
    if gamma is None:
        if residual_out is not None:
            raise SnowLLMError("residual_out requires normalization")
        return (*_residual_args(x, None), 0)
    _chk(gamma, "gamma", st.bfloat16, x.shape[1])
    return (*_residual_args(x, residual, residual_out), _p(gamma))


def _chk_norm_x(t: st.Tensor, dtype: st.dtype) -> None:
    if t.dtype != dtype:
        raise SnowLLMError(f"x: expected {dtype}, got {t.dtype}")
    if not t.is_cuda and not (_dry is not None and t.device.type == "meta"):
        raise SnowLLMError(f"x: expected a CUDA tensor, got {t.device}")
    if t.dim() < 2 or t.stride(-1) != 1 or (t.dim() > 2 and not t.is_contiguous()):
        raise SnowLLMError(f"x: must be row-strided in its last axis and contiguous above it, got "
                           f"shape {tuple(t.shape)} stride {t.stride()}")
    if t.stride(-2) % 8:
        raise SnowLLMError(f"x: row stride must be a multiple of 8 (got {t.stride(-2)})")


_host_alloc = False
HOST_ALIGN = 1 << 16
HOST_HUGE_PAGE = 2 << 20
_host_pinned = 0
_allocation_observer = None
_weight_provider = contextvars.ContextVar('weight_provider', default=None)


@contextlib.contextmanager
def weight_provider(provider):
    token = _weight_provider.set(provider)
    try:
        yield
    finally:
        _weight_provider.reset(token)


@contextlib.contextmanager
def observe_allocations(observer):
    global _allocation_observer
    previous, _allocation_observer = _allocation_observer, observer
    try:
        yield
    finally:
        _allocation_observer = previous


def _observe(tensor):
    if _allocation_observer is not None:
        _allocation_observer(tensor)
    return tensor


@contextlib.contextmanager
def host_memory(on: bool = True) -> Iterator[None]:
    global _host_alloc
    was, _host_alloc = _host_alloc, bool(on)
    try:
        yield
    finally:
        _host_alloc = was


def host_pinned_bytes() -> int:
    from .. import host_alloc
    return _host_pinned + host_alloc.allocated_bytes()


_mapped: list = []
_ranges: list = []
_mapping_attempt = contextvars.ContextVar('mapping_attempt', default=None)


@contextlib.contextmanager
def capture_host_mappings(*, reuse=False):
    if reuse and (parent := _mapping_attempt.get()) is not None:
        yield parent
        return
    owned = []
    token = _mapping_attempt.set(owned)
    try:
        yield owned
    finally:
        _mapping_attempt.reset(token)


@contextlib.contextmanager
def mapped_weights():
    from ..errors import fatal_gpu_message
    parent = _mapping_attempt.get()
    with capture_host_mappings() as owned:
        fatal = False
        try:
            with host_memory():
                yield
        except BaseException as exc:
            fatal = fatal_gpu_message(exc)
            raise
        finally:
            if not fatal:
                release_unused_host_mappings(owned)
            if parent is not None:
                parent.extend(owned)


def release_unused_host_mappings(owned):
    global _host_pinned
    dead = [item for item in owned if item[0]() is None]
    if not dead:
        return
    st.cuda.synchronize()
    for item in dead:
        _, owner, span, size = item
        buf, base = owner
        _hip_memory.unregister(base)
        _mapped.remove(owner)
        _ranges.remove(span)
        buf.close()
        _host_pinned -= size
        owned.remove(item)


class _THPBuffer:
    """Own a posix_memalign allocation, released with free rather than munmap."""

    def __init__(self, size: int) -> None:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.posix_memalign.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
                                       ctypes.c_size_t]
        libc.posix_memalign.restype = ctypes.c_int
        libc.free.argtypes = [ctypes.c_void_p]
        libc.free.restype = None
        libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        libc.madvise.restype = ctypes.c_int
        ptr = ctypes.c_void_p()
        error = libc.posix_memalign(ctypes.byref(ptr), HOST_HUGE_PAGE, size)
        if error:
            raise OSError(error, os.strerror(error))
        self.address = ptr.value
        self.close = weakref.finalize(self, libc.free, ptr)
        try:
            if libc.madvise(ptr, size, mmap.MADV_HUGEPAGE):
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error))
            # Trigger allocation before HIP pins the pages.
            for offset in range(0, size, HOST_HUGE_PAGE):
                ctypes.c_ubyte.from_address(self.address + offset).value = 0
        except BaseException:
            self.close()
            raise


def _host_buffer_size(n: int) -> int:
    if WINDOWS:
        return -(-(n + HOST_ALIGN) // mmap.PAGESIZE) * mmap.PAGESIZE
    return ((n + HOST_HUGE_PAGE - 1) // HOST_HUGE_PAGE * HOST_HUGE_PAGE
            if os.environ.get('SNOWLLM_HOST_PAGES', 'default') == 'thp' and n >= HOST_HUGE_PAGE
            else n + HOST_ALIGN)


def _host_buffer(n: int) -> tuple[mmap.mmap | _THPBuffer, int, int]:
    pages = os.environ.get("SNOWLLM_HOST_PAGES", "default")
    if pages not in ("default", "thp"):
        raise SnowLLMError("SNOWLLM_HOST_PAGES must be 'default' or 'thp'")
    if pages == "thp" and n >= HOST_HUGE_PAGE:
        if not hasattr(mmap, "MADV_HUGEPAGE"):
            raise SnowLLMError("SNOWLLM_HOST_PAGES=thp requires Linux transparent huge pages")
        # Request aligned memory directly; libc owns any allocation overhead.
        size = _host_buffer_size(n)
        buf = _THPBuffer(size)
        return buf, buf.address, size
    size = _host_buffer_size(n)
    prepare_host_commit(size)
    buf = mmap.mmap(-1, size)
    base = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    return buf, base, size


def _register(n: int) -> st.Tensor:
    buf, base, size = _host_buffer(n)
    skip = -base % HOST_ALIGN
    try:
        mapped = _hip_memory.register(base, size)
    except BaseException:
        buf.close()
        raise
    try:
        tensor = st.from_pointer(mapped + skip, (n,), st.uint8, "cuda", owner=buf, mapped_host=True)
    except BaseException:
        try:
            _hip_memory.unregister(base)
        finally:
            buf.close()
        raise
    # Keep registration and CPU storage alive for asynchronous native launches.
    owner, span = (buf, base), (mapped + skip, mapped + skip + n)
    _mapped.append(owner)
    _ranges.append(span)
    if (owned := _mapping_attempt.get()) is not None:
        owned.append((weakref.ref(tensor.untyped_storage()), owner, span, size))
    return tensor


def host_mapped(t: st.Tensor) -> bool:
    from .. import host_alloc
    p = t.data_ptr()
    return any(lo <= p < hi for lo, hi in _ranges) or host_alloc.contains(p)


def _pinned(fn: Callable[..., st.Tensor], n: int) -> st.Tensor:
    global _host_pinned
    n = int(n)
    from ..capacity import check_host
    # Reclaim expired packing buffers before charging the next allocation, as in dry_load.
    if owned := _mapping_attempt.get():
        release_unused_host_mappings(owned)
    check_host(_host_buffer_size(n), host_pinned_bytes())
    try:
        got = _register(n)
    except SnowLLMError:
        raise
    except (RuntimeError, OSError, ValueError, st.AcceleratorError) as e:
        raise SnowLLMError(
            f"a device-mapped weight of {n / (1 << 20):.1f} MiB would not pin, with "
            f"{_host_pinned / (1 << 30):.2f} GiB already pinned. The host is out of room. Lower "
            f"--max-model-len so less has to move, name fewer groups or layers on --device-map, "
            f"or free system RAM.") from e
    _host_pinned += _host_buffer_size(n)
    return got.zero_() if fn is st.zeros else got


class DryLoad:
    def __init__(self) -> None:
        self._live: dict[int, tuple[int, bool]] = {}
        self._tag: dict[int, int] = {}
        self._refs: list = []
        self._next = 0
        self.placement: tuple[str, int | None] | None = None
        self.weight_trace = None
        self.projection_formats = set()
        self._placements: dict[int, tuple[str, int | None]] = {}
        self._storage_tags: dict[int, int] = {}
        self._storages: dict[int, int] = {}
        self._host_padding: dict[int, bool] = {}
        self._aliases: dict[int, set[int]] = {}
        self._peak_device = 0
        self._peak_host = 0
        self._device = self._host = self._pinned_host = self._mapped_host = 0

    def _account(self, tag: int, n: int, host: bool, sign: int) -> None:
        if host:
            reserved = _host_buffer_size(n) if self._host_padding.get(tag, True) else pinned_tensor_bytes(n)
            self._host += sign * n
            self._pinned_host += sign * reserved
            if tag in self._placements:
                self._mapped_host += sign * reserved
        else:
            self._device += sign * n

    def note(self, t: st.Tensor, host: bool = False, *, host_padding: bool = True) -> st.Tensor:
        storage = t.untyped_storage()
        key = storage._cdata
        tag = self._storage_tags.get(key)
        if tag is None:
            # meta() can mark the new storage as host after this initial note.
            self._peak_device = max(self._peak_device, self.device)
            tag, self._next = self._next, self._next + 1
            if self.weight_trace is not None:
                self.weight_trace.events.append((tag, self.placement, storage.nbytes(), self._device))
            self._storage_tags[key] = tag
            self._storages[tag] = key
            self._aliases[tag] = set()
            self._live[tag] = (storage.nbytes(), host)
            self._host_padding[tag] = host_padding
            self._account(tag, storage.nbytes(), host, 1)
        else:
            n, was_host = self._live[tag]
            if n != storage.nbytes():
                self._peak_device = max(self._peak_device, self.device)
            self._account(tag, n, was_host, -1)
            if host:
                self._host_padding[tag] = host_padding
            self._live[tag] = (storage.nbytes(), host or was_host)
            self._account(tag, *self._live[tag], 1)
        self._peak_host = max(self._peak_host, self.pinned_host)
        if id(t) not in self._tag:
            self._tag[id(t)] = tag
            self._aliases[tag].add(id(t))
            if self.weight_trace is not None:
                self.weight_trace.aliases[tag].append(
                    (t.storage_offset(), tuple(t.shape), tuple(t.stride()), t.dtype))
            self._refs.append(weakref.ref(t, functools.partial(self._died, tag, id(t))))
        if host and self.weight_trace is not None:
            self.weight_trace.host.add(tag)
            self.weight_trace.padded[tag] = host_padding
            if self.placement is not None:
                self.weight_trace.mapped.add(tag)
        if host and self.placement is not None:
            if tag not in self._placements:
                self._mapped_host += (_host_buffer_size(storage.nbytes())
                                     if self._host_padding[tag] else pinned_tensor_bytes(storage.nbytes()))
            self._placements[tag] = self.placement
        return t

    def _died(self, tag: int, key: int, _ref: weakref.ref) -> None:
        self._peak_device = max(self._peak_device, self.device)
        self._tag.pop(key, None)
        self._aliases[tag].discard(key)
        if not self._aliases[tag]:
            if self.weight_trace is not None:
                self.weight_trace.events.append((tag, None, -self._live[tag][0], self._device))
            self._aliases.pop(tag)
            self._account(tag, *self._live.pop(tag), -1)
            self._host_padding.pop(tag)
            self._placements.pop(tag, None)
            self._storage_tags.pop(self._storages.pop(tag))

    def meta(self, shape: Sequence[int], dtype: st.dtype,
             host: bool = False, *, host_padding: bool = True, movable=False) -> st.Tensor:
        t = self.note(st.empty(tuple(int(s) for s in shape), dtype=dtype, device="meta"),
                      host, host_padding=host_padding)
        if movable and self.weight_trace is not None and self.placement is not None:
            self.weight_trace.movable.add(self._tag[id(t)])
        return t

    @property
    def device(self) -> int:
        return self._device

    def device_sizes(self, since=0, *, exclude=None, parent=None):
        skip = self._tag.get(id(exclude))
        return tuple(n for tag, (n, host) in self._live.items()
                     if tag >= since and tag != skip and n and not host
                     and (parent is None or self._storages[tag] not in parent._storage_tags))

    @property
    def peak_device(self) -> int:
        return max(self._peak_device, self.device)

    @property
    def host(self) -> int:
        return self._host

    @property
    def pinned_host(self) -> int:
        return self._pinned_host

    @property
    def peak_host(self) -> int:
        return max(self._peak_host, self.pinned_host)

    @property
    def mapped_host_bytes(self) -> int:
        return self._mapped_host

    def placed_bytes(self) -> dict[tuple[str, int | None], int]:
        out = {}
        for tag, (n, host) in self._live.items():
            if host and tag in self._placements:
                key = self._placements[tag]
                out[key] = out.get(key, 0) + n
        return out


    def operation(self, name, args, out):
        from .trace import tracing
        if (trace := tracing()) is not None:
            trace.tensor_call(args, out)


_dry: DryLoad | None = None


def drying() -> DryLoad | None:
    return _dry


@contextlib.contextmanager
def dry_alloc() -> Iterator[DryLoad]:
    global _dry
    was, _dry = _dry, DryLoad()
    try:
        with st.observe(_dry):
            yield _dry
    finally:
        _dry = was


def _device_bytes(allocate: Callable, n: int) -> st.Tensor:
    from ..snow.storage import buffer
    try:
        tensor = buffer(int(n))
        return _observe(tensor.zero_() if allocate is st.zeros else tensor)
    except st.OutOfMemoryError as exc:
        if WINDOWS:
            error = st.OutOfMemoryError(f"{exc}\n{WINDOWS_PAGEFILE_HINT}")
            error.requested_device_bytes = int(n)
            raise error from exc
        exc.requested_device_bytes = int(n)
        raise


def zero_bytes(n: int) -> st.Tensor:
    from .allocation import active_arena
    arena = active_arena()
    if arena is not None and not _host_alloc:
        return arena.workspace(int(n)).zero_()
    if _dry is not None:
        return _dry.meta((int(n),), st.uint8, _host_alloc, movable=True)
    if n and (provide := _weight_provider.get()) is not None:
        return _observe(provide(int(n), _host_alloc).zero_())
    if _host_alloc:
        return _observe(_pinned(st.zeros, n))
    return _device_bytes(st.zeros, n)


def empty_bytes(n: int) -> st.Tensor:
    from .allocation import active_arena
    arena = active_arena()
    if arena is not None and not _host_alloc:
        return arena.workspace(int(n))
    if _dry is not None:
        return _dry.meta((int(n),), st.uint8, _host_alloc, movable=True)
    if n and (provide := _weight_provider.get()) is not None:
        return _observe(provide(int(n), _host_alloc))
    if _host_alloc:
        return _observe(_pinned(st.empty, n))
    return _device_bytes(st.empty, n)


def empty_shaped(shape: Sequence[int], dtype: st.dtype) -> st.Tensor:
    from .allocation import active_arena
    arena = active_arena()
    if arena is not None and not _host_alloc:
        return arena.new(*shape, dtype=dtype)
    if _dry is not None:
        return _dry.meta(shape, dtype, _host_alloc, movable=True)
    n = 1
    for s in shape:
        n *= int(s)
    storage = empty_bytes(n * dtype.itemsize)
    return _observe(storage.view(dtype).view(*shape))


def empty_shaped_like(t: st.Tensor) -> st.Tensor:
    return empty_shaped(t.shape, t.dtype)


_BF16, _FP8, _FP8_SCALE = -1, -2, -3
_PHYSICAL, _PROJECTION, _DRAFT = 1, 2, 3


def _pack_matrix(base, src, out, n, k, fmt=_BF16, meta=None, *, mode=_PHYSICAL, draft=None):
    if _capi.ABI_VERSION >= 98:
        check(lib.snowllm_pack_weight(_p(src), None, _p(out), _p(meta), None, n, k, fmt, -1,
                                      mode, _stream()), "pack_weight")
        return
    args = [] if draft is None else [int(draft)]
    if meta is not None:
        args.append(fmt)
    args.extend((_p(src), _p(out)))
    if meta is not None:
        args.append(_p(meta))
    if mode == _PHYSICAL and base != 'lm_head_kquant_shuffle_weight':
        args.extend((n, k))
    check(getattr(lib, "snowllm_" + base)(*args, _stream()), base)


def _shuffle(w: st.Tensor, base: str, k: int | None = None) -> st.Tensor:
    k = w.shape[-1] if k is None else k
    if k <= 0 or w.numel() % k:
        raise SnowLLMError(f"{base}: invalid weight width {k}")
    buf = empty_bytes(lib.snowllm_shuffle_bytes(w.numel() * w.element_size()))
    _pack_matrix(base, w, buf, w.numel() // k, k, _FP8 if w.dtype is st.uint8 else _BF16,
                 mode=_PROJECTION)
    return buf


_geo: _capi.BuildGeometry | None = None


def select_geometry(geo: int) -> None:
    global _geo
    _capi.select_geometry(geo)
    _geo = None


def geometry_id() -> int:
    return _capi.geometry_id()


def geometry_name(geo: int) -> str:
    return _capi.geometry_name(geo)


def geo() -> _capi.BuildGeometry:
    global _geo
    if _geo is None:
        _geo = _capi.build_geometry()
    return _geo


class KQuantProjWeight:
    def __init__(self, quant: st.Tensor, meta: st.Tensor, fmt: int) -> None:
        self.quant, self.meta, self.fmt = quant, meta, fmt
        if _dry is not None:
            _dry.projection_formats.add(fmt)

    @property
    def _snowllm_tensors(self):
        return self.quant, self.meta


def _kquant_sizes(fmt, n, k):
    if _capi.ABI_VERSION < 99:
        return (lib.snowllm_kquant_quant_bytes(fmt, n, k), lib.snowllm_kquant_meta_bytes(fmt, n, k),
                lib.snowllm_kquant_gguf_bytes(fmt, n, k))
    sizes = (ctypes.c_int64 * 3)()
    check(lib.snowllm_kquant_weight_sizes(fmt, n, k, sizes), "kquant_weight_sizes")
    return tuple(sizes)


def _proj_shuffle_kquant(blocks: st.Tensor, fmt: int, n: int, k: int,
                         base: str) -> KQuantProjWeight:
    _chk(blocks, base, st.uint8)
    codes, metadata, want = _kquant_sizes(fmt, n, k)
    if blocks.numel() != want:
        raise SnowLLMError(f"{base}: expected {want} bytes of GGUF blocks for a [{n}, {k}] weight "
                           f"at format {fmt}, got {blocks.numel()}")
    quant = empty_bytes(codes)
    meta = empty_bytes(metadata)
    _pack_matrix(base, blocks, quant, n, k, fmt, meta, mode=_PROJECTION)
    if base in ('linear_in_proj_qz_shuffle_w_kquant', 'qkv_proj_shuffle_w_kquant'):
        from .flash import flash_prepare_weight
        quant, meta, fmt = flash_prepare_weight(1, quant, meta, fmt, n, k)
    return KQuantProjWeight(quant, meta, fmt)


def _passthru(sym: str, fn=None) -> Callable[..., int]:
    if fn is None:
        fn = getattr(lib, "snowllm_" + sym)
    if sym.endswith(('_scratch_bytes', '_workspace_bytes', '_ws_bytes', '_plan_elems')):
        def query(rows, *args, reserve=False):
            from .operation import workspace_capacity
            return workspace_capacity(sym, rows, fn, *args, reserve=reserve)
        return query
    return lambda *a: fn(*a)

