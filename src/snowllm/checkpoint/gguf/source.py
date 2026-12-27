# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import pathlib
from collections.abc import Callable, KeysView

from snowllm import tensor as st

from ... import ops, snow
from ..._capi import SnowLLMError, check, lib, read_device_range
from ..._platform import release_device_cache
from ..reader import FileReader, TensorMapping, cast_weight, note_bytes
from . import GGUF, part_number
from .sequential import _ACTIVE
from .files import SIDECARS, models_in, gguf_dir, find_gguf, gguf_files
from . import qwen4exp as qwen4exp_names
from .dequant import dequantize, fp8_32x32, supported, supported_names
from .names import (
    LAYER,
    MTP_PREFIX,
    Mtp,
    PAIRED,
    TOP,
    VISION_BLOCK,
    VISION_PATCH,
    VISION_PREFIX,
    VISION_TOP,
    mtp_of,
    temporal_slices,
    translate,
    unpermute,
)

KQUANT_ID = {"Q2_K": 2, "Q3_K": 3, "Q4_K": 4, "Q5_K": 5, "Q6_K": 6, "Q8_0": 8,
             "IQ4_NL": 20, "IQ4_XS": 23, "IQ3_S": 21, "Q5_0": 50, "Q5_1": 51, "Q2_0": 52}


def routed_format(names, allowed_k):
    if len(set(names)) != 1:
        return None
    name = names[0]
    fmt = KQUANT_ID.get(name)
    if fmt in allowed_k:
        return "kquant", fmt
    if name.startswith("IQ") and name in ops.LOWBIT_FORMATS:
        return "lowbit", ops.LOWBIT_FORMATS[name]
    return None


def routed_formats(rd, gate, up, down):
    names = [rd.gguf[n].quant.name for n in (gate, up, down)]
    allowed = (4, 6, 8, 20, 23)
    gu, dw = routed_format(names[:2], allowed), routed_format(names[2:], allowed)
    if gu is None or dw is None:
        raise SnowLLMError(f"{gate}: unsupported or mismatched routed expert formats {names}")
    return gu, dw


def routed_staging_bytes(rd, layers):
    need = 0
    for i in layers:
        gate, up, down = (rd.gguf[f"blk.{i}.ffn_{op}_exps.weight"].nbytes for op in ("gate", "up", "down"))
        need = max(need, gate + up, down)
    return need


def pack_routed_expert(fmt, blocks, count, *, down=False):
    kind, code = fmt
    if kind == "lowbit":
        shuffle = ops.moe_lowbit_shuffle_down if down else ops.moe_lowbit_shuffle_gate_up_split
    else:
        shuffle = ops.moe_kquant_shuffle_down if down else ops.moe_kquant_shuffle_gate_up
    return shuffle(*blocks, code, count)


RESHAPE = {
    "mlp.shared_expert_gate.weight": (1, -1),
    "linear_attn.conv1d.weight": (-1, 1, 4),
}


def sidecars_in(root: pathlib.Path, prefix: str, pattern: str = "*") -> list[pathlib.Path]:
    return sorted(p for p in gguf_files(root, pattern)
                  if p.name.lower().startswith(prefix) and part_number(p.name) in (None, 1))


def find_mtp_gguf(root: str | pathlib.Path, selected: str | None = None) -> pathlib.Path | None:
    root = pathlib.Path(root)
    if selected is not None:
        path = root / selected
        if not path.is_file():
            raise SnowLLMError(f"selected MTP head is missing: {path}")
        return path
    got = sidecars_in(root, "mtp-") or sidecars_in(root, "mtp-", "*/*")
    return got[0] if got else None


def find_dspark_gguf(root: str | pathlib.Path) -> pathlib.Path | None:
    got = sidecars_in(pathlib.Path(root), "dspark-")
    if len(got) > 1:
        raise SnowLLMError(f"{root} holds {len(got)} DSpark drafters and picking one by name "
                           f"would be luck: {', '.join(p.name for p in got)}. Name the one you "
                           f"want instead of the directory.")
    if got:
        return got[0]
    models = [p for p in models_in(pathlib.Path(root)) if part_number(p.name) in (None, 1)]
    if len(models) == 1:
        g = GGUF(models[0])
        if g.get("{arch}.variant") == "v41_flash" and g.get("{arch}.mtp.tower_count"):
            return models[0]
    return None


def find_mmproj(root: str | pathlib.Path, selected: str | None = None) -> pathlib.Path | None:
    if selected is not None:
        path = pathlib.Path(root) / selected
        if not path.is_file():
            raise SnowLLMError(f"selected vision head is missing: {path}")
        return path
    got = sidecars_in(pathlib.Path(root), "mmproj-")
    return got[0] if got else None


def vision_state(rd: "GGUFReader") -> TensorMapping:
    g = rd.gguf
    names = {VISION_PREFIX + hf: name for hf, name in VISION_TOP.items()}
    patch = VISION_PREFIX + "patch_embed.proj.weight"
    names[patch] = VISION_PATCH
    for i in range(int(g.need("clip.vision.block_count"))):
        for hf, name in VISION_BLOCK.items():
            names[f"{VISION_PREFIX}blocks.{i}.{hf}"] = f"v.blk.{i}.{name}"
    def read(key):
        if key == patch:
            return snow.stack([rd.tensor(VISION_PATCH if i == 0 else f"{VISION_PATCH}.{i}")
                                for i in range(temporal_slices(g))], dim=2)
        return rd.tensor(names[key])
    return TensorMapping(names, read)


class GGUFReader(FileReader):
    def __init__(self, path: pathlib.Path, queue_depth: int = 8, chunk_bytes: int = 4 << 20,
                 num_buffers: int = 12) -> None:
        self.gguf = GGUF(path)
        qwen4exp_names.projection_views(self.gguf)
        self.path = str(path).encode()
        self._paths = [str(p).encode() for p in self.gguf.parts]
        self._slab: st.Tensor | None = None
        super().__init__(queue_depth, chunk_bytes, num_buffers)

    def raw(self, name: str, out: st.Tensor | None = None) -> st.Tensor:
        t = self.gguf[name]
        dry = ops.drying()
        reads = _ACTIVE.get()
        key = self.path, name
        if dry is not None and reads is not None and reads.recording:
            reads.requests.append((key, tuple(self.gguf.ranges(name))))
        if out is None:
            from ...ops.disk_moe import gguf_load_buffer
            out = gguf_load_buffer(name, t.nbytes)
        if dry is not None and out is None:
            return dry.meta((t.nbytes,), st.uint8)
        if out is None:
            buf = snow.empty(t.nbytes, dtype=st.uint8, device="cuda")
        elif (out.numel() != t.nbytes or out.dtype is not st.uint8 or not out.is_contiguous()
              or (dry is None and not out.is_cuda)):
            raise SnowLLMError(f"{name}: destination is {out.numel()} {out.dtype} bytes, "
                               f"want {t.nbytes} uint8")
        else:
            buf = out
        if dry is not None:
            return buf
        if reads is not None and reads.copy(key, buf):
            note_bytes(t.nbytes)
            return buf
        dest = 0
        for path, offset, size in self.gguf.ranges(name):
            check(read_device_range(self._r, str(path).encode(), offset, size,
                                               buf.data_ptr() + dest,
                                               st.cuda.current_stream().cuda_stream),
                  f"file_reader_read({name})")
            dest += size
        note_bytes(t.nbytes)
        return buf

    def reserve_transient(self, nbytes: int) -> None:
        self._slab = None if nbytes <= 0 else \
            snow.empty(int(nbytes), dtype=st.uint8, device="cuda")

    def transient(self, *names: str) -> list[st.Tensor]:
        if self._slab is None:
            return [self.raw(n) for n in names]
        want = sum(self.gguf[n].nbytes for n in names)
        if want > self._slab.numel():
            raise SnowLLMError(f"the transient slab holds {self._slab.numel() >> 20} MiB and "
                               f"{', '.join(names)} want {want >> 20} MiB; whoever called "
                               f"reserve_transient did not size it for this group")
        out, off = [], 0
        for n in names:
            nb = self.gguf[n].nbytes
            out.append(self.raw(n, out=self._slab[off:off + nb]))
            off += nb
        return out

    def drop_transient(self) -> None:
        if self._slab is not None:
            self._slab = None
            if ops.drying() is None:
                release_device_cache()

    def tensor(self, name: str, dtype: st.dtype = st.bfloat16, *, out=None) -> st.Tensor:
        t = self.gguf[name]
        if out is not None:
            if out.shape != t.shape or out.dtype != dtype or not out.is_contiguous():
                raise SnowLLMError(f"{name}: expected a contiguous {t.shape} {dtype} destination")
            if t.quant.dtype_name == dtype.name:
                self.raw(name, out=out.view(-1).view(st.uint8))
                return out
        if t.quant.name == "FP8_32X32":
            return fp8_32x32(self.raw(name), t.shape, dtype, out=out)
        if t.quant.name in ("I32", "I64"):
            src = self.raw(name).view(getattr(st, t.quant.dtype_name)).view(t.shape)
            if out is None:
                if src.dtype == dtype:
                    return src
                out = snow.empty(t.shape, dtype=dtype, device=src.device)
            return out.copy_(src)
        dst = None if out is None else out.view(-1)
        value = dequantize(self.raw(name), t.quant.name, t.numel, dtype, out=dst)
        return value.view(t.shape) if out is None else out

    def keys(self) -> KeysView[str]:
        return self.gguf.tensors.keys()



def translator(g: GGUF,
               side: GGUF | None = None) -> Callable[[str, Mtp], tuple[tuple[str, ...], str] | None]:
    if g.arch == qwen4exp_names.ARCH:
        p = qwen4exp_names.mtp_prefix(side if side is not None else g)
        return lambda key, _mtp: qwen4exp_names.translate(key, p)
    return translate


class GGUFWeightSource:
    def __init__(self, rd: GGUFReader, cfg: dict, mtp_rd: GGUFReader | None = None) -> None:
        self.rd = rd
        self.mtp_rd = mtp_rd
        self._side_prefix = (qwen4exp_names.mtp_prefix(mtp_rd.gguf)
                             if mtp_rd is not None and rd.gguf.arch == qwen4exp_names.ARCH
                             else None)
        self.mtp = mtp_of(rd.gguf)
        self.translate = translator(rd.gguf, mtp_rd.gguf if mtp_rd is not None else None)
        self.n_key = cfg["linear_num_key_heads"]
        self.n_value = cfg["linear_num_value_heads"]
        self.key_dim = self.n_key * cfg["linear_key_head_dim"]
        for r in self._readers():
            self._check_formats(r)

    def _readers(self) -> list[GGUFReader]:
        return [r for r in (self.rd, self.mtp_rd) if r is not None]

    def _rd(self, name: str) -> GGUFReader | None:
        if name.startswith(MTP_PREFIX) or (self._side_prefix and name.startswith(self._side_prefix)):
            return self.mtp_rd
        if self.mtp_rd is not None and name not in self.rd.gguf:
            return self.mtp_rd
        return self.rd

    @staticmethod
    def _check_formats(rd: GGUFReader) -> None:
        formats = {t.quant.name for key, t in rd.gguf.tensors.items()
                   if not (t.quant.name == "IQ1_S" and key.endswith(
                       (".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight")))}
        bad = sorted(name for name in formats if not supported(name))
        if bad:
            raise SnowLLMError(
                f"{rd.gguf.path.name} stores weights as {', '.join(bad)}, which SnowLLM "
                f"cannot read. {', '.join(supported_names())} are the ones it can.")
        if 'Q2_0' in formats and (not hasattr(lib, 'snowllm_kquant_supported')
                                 or not lib.snowllm_kquant_supported(KQUANT_ID['Q2_0'])):
            raise SnowLLMError('Q2_0 weights need a SnowLLM-Kernels build with Q2_0 support; '
                               'upgrade or rebuild the native library')


    def has(self, key: str) -> bool:
        names = self.translate(key, self.mtp)
        if names is None:
            return False
        return all((r := self._rd(n)) is not None and n in r.gguf for n in names[0])

    def is_fp8(self, key: str) -> bool:
        return False

    def rows(self, key: str) -> int:
        n = self._names(key)[0][0]
        return self._rd(n).gguf[n].shape[0]

    def read(self, key: str, out: st.Tensor | None = None) -> st.Tensor:
        names, kind = self._names(key)
        if kind in ("", "rows") and out is not None and out.dtype == st.bfloat16 and out.is_contiguous():
            tensors = [self._rd(n).gguf[n] for n in names]
            if sum(t.numel for t in tensors) != out.numel():
                raise SnowLLMError(f"{key}: destination has the wrong element count")
            flat, start = out.view(-1), 0
            for name, tensor in zip(names, tensors):
                self._rd(name).tensor(name, out.dtype, out=flat[start:start + tensor.numel].view(tensor.shape))
                start += tensor.numel
            return out
        if kind == "pair" and out is not None:
            half = out.shape[1] // 2
            for name, dst in zip(names, (out[:, :half], out[:, half:])):
                dst.copy_(self._rd(name).tensor(name, out.dtype))
            return out

        parts = [self._one(n, key, kind) for n in names]
        v = (parts[0] if len(parts) == 1
             else snow.cat(parts, dim=0 if kind == "rows" else 1))
        if out is None:
            return v
        if out.numel() != v.numel():
            raise SnowLLMError(f"{key}: destination holds {out.numel()} elements, the checkpoint "
                               f"has {v.numel()} ({tuple(v.shape)})")
        out.copy_(v.view(out.shape))
        return out

    def read_dequant(self, key: str) -> st.Tensor:
        return self.read(key)

    def read_f32(self, key: str) -> st.Tensor:
        names, kind = self._names(key)
        parts = [self._convention(self._rd(n).tensor(n, st.float32), kind) for n in names]
        v = snow.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        return cast_weight(v)

    def quant_names(self, key: str) -> list[str]:
        names, _ = self._names(key)
        return [self._rd(n).gguf[n].quant.name for n in names]

    def concat(self, dst: st.Tensor, prefix: str, names: list[str]) -> int:
        off = 0
        for n in names:
            rows = self.rows(prefix + n)
            self.read(prefix + n, out=dst[off:off + rows])
            off += rows
        return off

    def visual_keys(self) -> list[str]:
        return []


    GEMM_FORMATS = (2, 3, 4, 5, 6, 8, 20, 21, 23, 50, 51)

    def kquant_format(self, key: str) -> int | None:
        names, _ = self._names(key)
        fmts = {self._rd(n).gguf[n].quant.name for n in names}
        if len(fmts) != 1:
            return None
        one = KQUANT_ID.get(fmts.pop())
        return one if one in self.GEMM_FORMATS else None

    def blocks(self, key: str) -> list[st.Tensor]:
        names, _ = self._names(key)
        return [self._rd(n).raw(n) for n in names]


    PROJ_FORMATS = (3, 4, 5, 6, 8, 20, 21, 23, 50, 51)

    def _blocks_one(self, name: str, kind: str) -> st.Tensor | None:
        raw = self._rd(name).raw(name)
        rows, _ = self._rd(name).gguf[name].shape
        if kind in ("", "vperm_t"):
            return raw
        if kind in ("vperm", "qkv"):
            b = raw.view(rows, -1)
            if kind == "vperm":
                return unpermute(b, self.n_key, self.n_value).reshape(-1)
            return self._qkv(b).view(-1)
        return None

    def kquant_concat(self, keys: list[str]) -> tuple[st.Tensor, int] | None:
        out, fmt = [], None
        for key in keys:
            names, kind = self._names(key)
            for n in names:
                one = KQUANT_ID.get(self._rd(n).gguf[n].quant.name)
                if one not in self.PROJ_FORMATS or (fmt is not None and one != fmt):
                    return None
                b = self._blocks_one(n, kind)
                if b is None:
                    return None
                fmt = one
                out.append(b)
        return (out[0] if len(out) == 1 else snow.cat(out)), fmt

    def routed_format(self, key: str):
        names, _ = self._names(key)
        return routed_format([self._rd(n).gguf[n].quant.name for n in names], self.GEMM_FORMATS)

    def kquant_experts(self, layer_prefix: str) -> bool:
        p = layer_prefix + "mlp.experts."
        return (self.routed_format(p + "gate_up_proj") is not None
                and self.routed_format(p + "down_proj") is not None)


    def _names(self, key: str) -> tuple[tuple[str, ...], str]:
        got = self.translate(key, self.mtp)
        if got is None:
            raise SnowLLMError(f"a GGUF checkpoint has no counterpart for {key!r}")
        names, kind = got
        for n in names:
            r = self._rd(n)
            if r is None:
                raise SnowLLMError(f"{key!r} needs the MTP sidecar, which this checkpoint "
                                   f"does not carry (scripts/make-mtp-gguf.py writes one)")
            if n not in r.gguf:
                raise SnowLLMError(f"{r.gguf.path.name} has no tensor {n!r} (for {key})")
        return names, kind

    def _one(self, name: str, key: str, kind: str) -> st.Tensor:
        wide = kind in ("gamma", "a_log")
        v = self._rd(name).tensor(name, st.float32 if wide else st.bfloat16)
        v = self._convention(v, kind)
        for suffix, shape in RESHAPE.items():
            if key.endswith(suffix):
                v = v.reshape(shape)
        return cast_weight(v, st.bfloat16)

    def _qkv(self, v):
        head = 2 * self.key_dim
        out = snow.empty(v.shape, dtype=v.dtype, device=v.device)
        out[:head].copy_(v[:head])
        unpermute(v[head:], self.n_key, self.n_value, out=out[head:])
        return out

    def _convention(self, v: st.Tensor, kind: str) -> st.Tensor:
        if kind == "gamma":
            return v.sub_(1.0)
        if kind == "a_log":
            return unpermute(v.neg_().log_(), self.n_key, self.n_value)
        if kind == "vperm":
            return unpermute(v, self.n_key, self.n_value)
        if kind == "vperm_t":
            return unpermute(v, self.n_key, self.n_value, dim=1)
        if kind == "qkv":
            return self._qkv(v)
        return v


def hf_keys(g: GGUF, n_layers: int) -> set[str]:
    out = {k for k, (n, _) in TOP.items() if n in g}
    mtp = mtp_of(g)
    out |= {k for k, (n, _) in mtp.top.items() if mtp.prefix + n in g}
    for prefix, hf_prefix in ([(f"blk.{i}.", f"model.language_model.layers.{i}.")
                               for i in range(n_layers)]
                              + [(mtp.prefix, "mtp.layers.0.")]):
        for hf, (name, _) in LAYER.items():
            if prefix + name in g:
                out.add(hf_prefix + hf)
        for hf, names in PAIRED.items():
            if all(prefix + n in g for n in names):
                out.add(hf_prefix + hf)
    return out
