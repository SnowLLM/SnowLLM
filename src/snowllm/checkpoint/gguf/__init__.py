# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import bisect
import contextlib
import mmap
import os
import pathlib
import struct

from ... import _include_common
from ...errors import SnowLLMError

_include_common(__path__, "checkpoint/gguf")

from .files import _RANGE_RE, part_number, split_parts, unsharded_name

MAGIC = b"GGUF"
VERSIONS = (2, 3)
DEFAULT_ALIGNMENT = 32
MAX_GGUF_HEADER_BYTES = 64 << 20
MAX_GGUF_STRING_BYTES = 8 << 20
MAX_GGUF_NAME_BYTES = 1024
MAX_GGUF_ARRAY_ITEMS = 4 << 20
MAX_GGUF_ARRAY_DEPTH = 8
MAX_GGUF_KV = 65536
MAX_GGUF_TENSORS = 131072
MAX_GGUF_DIMS = 4
MAX_INT64 = (1 << 63) - 1

(U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64) = range(13)

_SCALAR = {
    U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i",
    F32: "<f", BOOL: "<?", U64: "<Q", I64: "<q", F64: "<d",
}


def model_dir(path: pathlib.Path) -> pathlib.Path:
    return path.parent if path.is_file() else path


class Quant:
    def __init__(self, name: str, block: int, size: int, torch_dtype: str | None = None) -> None:
        self.name, self.block, self.size, self.torch_dtype = name, block, size, torch_dtype

    def nbytes(self, numel: int) -> int:
        if numel % self.block:
            raise SnowLLMError(f"{numel} elements is not a whole number of {self.name} blocks "
                               f"({self.block} elements each)")
        return numel // self.block * self.size

    def __repr__(self) -> str:
        return f"<Quant {self.name}>"


TYPES = {
    0: Quant("F32", 1, 4, "float32"),
    1: Quant("F16", 1, 2, "float16"),
    2: Quant("Q4_0", 32, 18),
    3: Quant("Q4_1", 32, 20),
    6: Quant("Q5_0", 32, 22),
    7: Quant("Q5_1", 32, 24),
    8: Quant("Q8_0", 32, 34),
    9: Quant("Q8_1", 32, 40),
    10: Quant("Q2_K", 256, 84),
    11: Quant("Q3_K", 256, 110),
    12: Quant("Q4_K", 256, 144),
    13: Quant("Q5_K", 256, 176),
    14: Quant("Q6_K", 256, 210),
    15: Quant("Q8_K", 256, 292),
    16: Quant("IQ2_XXS", 256, 66),
    17: Quant("IQ2_XS", 256, 74),
    18: Quant("IQ3_XXS", 256, 98),
    19: Quant("IQ1_S", 256, 50),
    20: Quant("IQ4_NL", 32, 18),
    21: Quant("IQ3_S", 256, 110),
    22: Quant("IQ2_S", 256, 82),
    23: Quant("IQ4_XS", 256, 136),
    24: Quant("I8", 1, 1, "int8"),
    25: Quant("I16", 1, 2, "int16"),
    26: Quant("I32", 1, 4, "int32"),
    27: Quant("I64", 1, 8, "int64"),
    28: Quant("F64", 1, 8, "float64"),
    29: Quant("IQ1_M", 256, 56),
    30: Quant("BF16", 1, 2, "bfloat16"),
    34: Quant("TQ1_0", 256, 54),
    35: Quant("TQ2_0", 256, 66),
    39: Quant("MXFP4", 32, 17),
    40: Quant("NVFP4", 64, 36),
    41: Quant("Q1_0", 128, 18),
    42: Quant("Q2_0", 64, 18),
    44: Quant("FP8_32X32", 1024, 1025),
}

LEGACY_VQ = Quant("VQ", 1, 1)


class Tensor:
    def __init__(self, name: str, dims: tuple[int, ...], quant: Quant, offset: int) -> None:
        self.name = name
        self.dims = dims
        self.shape = tuple(reversed(dims))
        self.quant = quant
        self.offset = offset
        self.numel = 1
        for d in dims:
            if d <= 0 or d > MAX_INT64 // self.numel:
                raise SnowLLMError(f"{name}: invalid GGUF tensor dimensions {dims}")
            self.numel *= d
        if quant.name == "FP8_32X32":
            if len(dims) != 2:
                raise SnowLLMError(f"{name}: FP8_32X32 requires a matrix")
            self.nbytes = self.numel + -(-dims[0] // 32) * -(-dims[1] // 32)
        else:
            if not dims or dims[0] % quant.block:
                raise SnowLLMError(f"{name}: incomplete {quant.name} block in GGUF tensor row")
            self.nbytes = quant.nbytes(self.numel)
        if self.nbytes > MAX_INT64:
            raise SnowLLMError(f"{name}: GGUF tensor byte size exceeds int64")

    @property
    def rows(self) -> int:
        return self.numel // self.dims[0]

    @property
    def K(self) -> int:
        return self.dims[0]

    def __repr__(self) -> str:
        return f"<Tensor {self.name} {self.shape} {self.quant.name}>"


class _HeaderBudget:
    def __init__(self):
        self.bytes = MAX_GGUF_HEADER_BYTES
        self.items = MAX_GGUF_ARRAY_ITEMS
        self.pairs = MAX_GGUF_KV


class _Cursor:
    def __init__(self, buf: memoryview, budget: _HeaderBudget) -> None:
        self.buf, self.at = buf, 0
        self.budget = budget

    def take(self, n: int) -> memoryview:
        if self.at + n > self.budget.bytes:
            raise SnowLLMError("GGUF header exceeds the byte limit")
        if self.at + n > len(self.buf):
            raise SnowLLMError("GGUF header ends in the middle of a field; the file is truncated")
        out = self.buf[self.at:self.at + n]
        self.at += n
        return out

    def scalar(self, fmt: str) -> int | float | bool:
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self, limit: int = MAX_GGUF_STRING_BYTES) -> str:
        size = self.scalar("<Q")
        if size > limit:
            raise SnowLLMError(f"GGUF string exceeds {limit} bytes")
        return bytes(self.take(size)).decode("utf-8", "replace")

    def value(self, kind: int, depth: int = 0) -> str | int | float | bool | list:
        if kind == STRING:
            return self.string()
        if kind == ARRAY:
            if depth >= MAX_GGUF_ARRAY_DEPTH:
                raise SnowLLMError("GGUF array nesting limit exceeded")
            elem = self.scalar("<I")
            count = self.scalar("<Q")
            if count > self.budget.items:
                raise SnowLLMError("GGUF array element limit exceeded")
            self.budget.items -= count
            if elem == STRING:
                return [self.string() for _ in range(count)]
            if elem == ARRAY:
                return [self.value(ARRAY, depth + 1) for _ in range(count)]
            fmt = _SCALAR.get(elem)
            if fmt is None:
                raise SnowLLMError(f"GGUF array of unknown value type {elem}")
            n = struct.calcsize(fmt)
            with self.take(n * count) as raw:
                return list(struct.unpack(f"<{count}{fmt[1]}", raw))
        fmt = _SCALAR.get(kind)
        if fmt is None:
            raise SnowLLMError(f"GGUF value of unknown type {kind}")
        return self.scalar(fmt)


class GGUF:
    def __init__(self, path: str | pathlib.Path) -> None:
        self.path = pathlib.Path(path)
        self.parts = split_parts(self.path)
        self.byte_ranges = _RANGE_RE.match(self.path.name) is not None
        self._ends = []
        self.kv: dict = {}
        self.tensors: dict[str, Tensor] = {}
        self._vq_layouts = {}
        self._bf16_exact = {}
        self.data_start: list[int] = []
        self._part: dict[str, int] = {}
        budget = _HeaderBudget()
        for i, p in enumerate(self.parts[:1] if self.byte_ranges else self.parts):
            with open(p, "rb") as f:
                size = os.fstat(f.fileno()).st_size
                if not size:
                    raise SnowLLMError(f"{p.name}: empty GGUF file")
                if self.byte_ranges:
                    self._ends.append(size)
                    for other in self.parts[1:]:
                        self._ends.append(self._ends[-1] + other.stat().st_size)
                if not budget.bytes:
                    raise SnowLLMError("GGUF header exceeds the byte limit")
                length = min(size, budget.bytes)
                with mmap.mmap(f.fileno(), length, access=mmap.ACCESS_READ) as mm, memoryview(mm) as buf:
                    self._parse(_Cursor(buf, budget), p, i, self._ends[-1] if self.byte_ranges else size)
        self._check_split()

    def _parse(self, c: _Cursor, path: pathlib.Path, part: int, size: int) -> None:
        if bytes(c.take(4)) != MAGIC:
            raise SnowLLMError(f"{path} does not start with {MAGIC.decode()}, so it is not a "
                               f"GGUF file")
        version = c.scalar("<I")
        if version not in VERSIONS:
            raise SnowLLMError(f"{path} is GGUF v{version}; this reader understands "
                               f"{', '.join(map(str, VERSIONS))}")
        n_tensors = c.scalar("<Q")
        n_kv = c.scalar("<Q")
        if n_tensors > MAX_GGUF_TENSORS - len(self.tensors):
            raise SnowLLMError(f"{path.name}: GGUF tensor count limit exceeded")
        if n_kv > c.budget.pairs:
            raise SnowLLMError(f"{path.name}: GGUF metadata count limit exceeded")
        c.budget.pairs -= n_kv

        kv: dict = {}
        for _ in range(n_kv):
            key = c.string(MAX_GGUF_NAME_BYTES)
            kv[key] = c.value(c.scalar("<I"))

        alignment = kv.get("general.alignment", DEFAULT_ALIGNMENT)
        if type(alignment) is not int or not 0 < alignment < (1 << 32) or alignment & (alignment - 1):
            raise SnowLLMError(f"{path}: invalid GGUF general.alignment")

        tensors = []
        for _ in range(n_tensors):
            name = c.string(MAX_GGUF_NAME_BYTES)
            rank = c.scalar("<I")
            if not 1 <= rank <= MAX_GGUF_DIMS:
                raise SnowLLMError(f"{name}: invalid GGUF tensor rank {rank}")
            dims = tuple(c.scalar("<Q") for _ in range(rank))
            kind = c.scalar("<I")
            quant = TYPES.get(kind)
            # Legacy VQ blob tensors reuse Q2_0's numeric type ID.
            if kind == 42 and name.endswith(".ffn_exps_vq.blob") and len(dims) == 1:
                quant = LEGACY_VQ
            if quant is None:
                raise SnowLLMError(f"{path}: tensor {name!r} has ggml type {kind}, which "
                                   f"SnowLLM does not read")
            if name in self.tensors:
                raise SnowLLMError(f"{path.name} and {self.parts[self._part[name]].name} both "
                                   f"carry a tensor named {name!r}")
            offset = c.scalar("<Q")
            if offset % alignment:
                raise SnowLLMError(f"{name}: unaligned GGUF tensor offset")
            tensor = Tensor(name, dims, quant, offset)
            tensors.append(tensor)
            self.tensors[name] = tensor
            self._part[name] = part

        c.budget.bytes -= c.at
        if part == 0:
            self.version, self.alignment, self.kv = version, alignment, kv
        data_start = c.at + (-c.at % alignment)
        self.data_start.append(data_start)
        available = min(size, MAX_INT64) - data_start
        end = 0
        tensors.sort(key=lambda t: t.offset)
        for t in tensors:
            if t.offset < end:
                raise SnowLLMError(f"{path.name}: overlapping GGUF tensor {t.name}")
            if t.nbytes > available - t.offset:
                raise SnowLLMError(f"{path.name}: truncated or out-of-range GGUF tensor {t.name}")
            end = t.offset + t.nbytes

    def _check_split(self) -> None:
        shards = 1 if self.byte_ranges else len(self.parts)
        want = self.kv.get("split.count", shards)
        if type(want) is not int or want != shards:
            raise SnowLLMError(f"{self.path.name}: split.count does not match the GGUF parts")
        total = self.kv.get("split.tensors.count")
        if total is not None and (type(total) is not int or total != len(self.tensors)):
            raise SnowLLMError(f"{self.path.name}: split.tensors.count does not match the GGUF tensors")

    def part_of(self, name: str) -> int:
        self[name]
        return self._part[name]

    def file_of(self, name: str) -> pathlib.Path:
        return self.parts[self.part_of(name)]

    def file_offset(self, name: str) -> int:
        return self.data_start[self._part[name]] + self[name].offset

    def ranges(self, name: str, offset: int = 0, count: int | None = None):
        t = self[name]
        count = t.nbytes - offset if count is None else count
        if offset < 0 or count < 0 or offset + count > t.nbytes:
            raise SnowLLMError(f"{name}: read exceeds tensor payload")
        at = self.file_offset(name) + offset
        if not self.byte_ranges:
            yield self.file_of(name), at, count
            return
        while count:
            part = bisect.bisect_right(self._ends, at)
            start = self._ends[part - 1] if part else 0
            size = min(count, self._ends[part] - at)
            yield self.parts[part], at - start, size
            at, count = at + size, count - size

    def read(self, name: str, offset: int = 0, count: int | None = None) -> bytes:
        result = bytearray()
        for path, at, size in self.ranges(name, offset, count):
            with path.open("rb") as file:
                file.seek(at)
                data = file.read(size)
            if len(data) != size:
                raise SnowLLMError(f"{path.name}: truncated tensor {name}")
            result.extend(data)
        return bytes(result)

    def is_bf16_exact(self, name: str) -> bool:
        quant = self[name].quant.name
        if quant != "F32":
            return quant == "BF16"
        if name not in self._bf16_exact:
            # Use the same checkpoint bits for format selection during planning and loading.
            payload = self.read(name)
            self._bf16_exact[name] = not (any(payload[0::4]) or any(payload[1::4]))
        return self._bf16_exact[name]

    def vq_layout(self, name):
        from ..vq import VQBlob
        if name not in self._vq_layouts:
            files = {}
            with contextlib.ExitStack() as opened:
                def read(offset, count):
                    parts = []
                    for path, at, size in self.ranges(name, offset, count):
                        if path not in files:
                            file = opened.enter_context(path.open('rb', buffering=0))
                            if hasattr(os, 'posix_fadvise'):
                                try:
                                    os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
                                except OSError:
                                    pass
                            files[path] = file
                        file = files[path]
                        file.seek(at)
                        parts.append(file.read(size))
                    return b''.join(parts)
                self._vq_layouts[name] = VQBlob.read(read, self[name].nbytes)
        return self._vq_layouts[name]

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def __getitem__(self, name: str) -> Tensor:
        try:
            return self.tensors[name]
        except KeyError:
            raise SnowLLMError(f"{self.path.name} has no tensor {name!r}") from None

    def get(self, key: str, default: object = None) -> str | int | float | bool | list | None:
        return self.kv.get(key.replace("{arch}", self.arch), default)

    def need(self, key: str) -> str | int | float | bool | list:
        v = self.get(key)
        if v is None:
            raise SnowLLMError(f"{self.path.name} carries no {key.replace('{arch}', self.arch)!r}, "
                               f"so its shape cannot be read from the file")
        return v

    @property
    def arch(self) -> str:
        return self.kv.get("general.architecture", "")

    def __repr__(self) -> str:
        split = f", {len(self.parts)} parts" if len(self.parts) > 1 else ""
        return (f"<GGUF {self.path.name} v{self.version} {self.arch} "
                f"{len(self.tensors)} tensors, {len(self.kv)} kv{split}>")


def optional_int(g: GGUF, key: str) -> int | None:
    value = g.get(key)
    return None if value is None else int(value)


def summarize(g: GGUF) -> str:
    per: dict[str, list[int]] = {}
    for t in g.tensors.values():
        row = per.setdefault(t.quant.name, [0, 0])
        row[0] += 1
        row[1] += t.nbytes
    rows = sorted(per.items(), key=lambda kv: -kv[1][1])
    total = sum(v[1] for _, v in rows)
    out = [f"{g.path.name}: {len(g.tensors)} tensors, {total / (1 << 30):.2f} GiB of weights"]
    for name, (count, nbytes) in rows:
        out.append(f"  {name:<6} {count:>5} tensors  {nbytes / (1 << 30):>7.2f} GiB  "
                   f"{100 * nbytes / total:>5.1f}%")
    return "\n".join(out)


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        g = GGUF(arg)
        print(g)
        print(summarize(g))
        for k, v in g.kv.items():
            if isinstance(v, list):
                v = f"[{len(v)} items] {v[:8]}{' ...' if len(v) > 8 else ''}"
            print(f"  {k} = {str(v)[:160]}")
        for t in g.tensors.values():
            print(f"  {t.name:<48} {str(t.shape):<24} {t.quant.name:<6} "
                  f"@{t.offset} +{t.nbytes}")
