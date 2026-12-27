# SPDX-License-Identifier: Apache-2.0
from . import cuda, random
from .cuda import AcceleratorError, OutOfMemoryError
from .core import (Tensor, dtype, device, boolean as bool, uint8, int8, int16, int32, int64,
                   bfloat16, float8_e4m3fn, float16, float32, float64, observe,
                   from_numpy, from_pointer, frombuffer, empty)
from .dlpack import from_dlpack, to_dlpack
from .random import Generator

from . import nn
from .ops import (empty_like, zeros, zeros_like, ones, ones_like, full, tensor, arange, linspace,
                  meshgrid, rand, cat, stack, add, sub, mul, pow, abs, sin, cos, amax, sum, mean,
                  vector_norm, addcmul, gelu, floor, clamp, clamp_min, ldexp, bitwise_right_shift,
                  bitwise_and, eq, ge, lt, gather, index_select, topk, softmax, cumsum, promote_types)
from math import inf
from numpy import finfo


def get_default_dtype():
    return float32
