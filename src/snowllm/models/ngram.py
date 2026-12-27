# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

import numpy as np


def row_buffer(count: int, heads: int, out: np.ndarray | None) -> np.ndarray:
    if out is None:
        return np.empty((count, heads), dtype=np.int64)
    if out.shape != (count, heads) or out.dtype != np.int64:
        raise ValueError(f"expected int64 row IDs of shape ({count}, {heads})")
    return out


def windows(tokens: np.ndarray | Sequence[int], history: np.ndarray | Sequence[int] | None, order: int, pad: int, *,
            map_token: Callable[[int], int] | None = None) -> Iterator[tuple[slice, np.ndarray, list[int]]]:
    past = [] if history is None else list(history[-(order - 1):])
    # Bound host scratch independently of prefill length. Keep only the last order-1 tokens.
    size = min(512, len(tokens))
    if not size:
        return
    buf = np.empty((size, order), dtype=np.int64)
    for start in range(0, len(tokens), size):
        end = min(start + size, len(tokens))
        ctx = buf[:end - start]
        if map_token is None:
            ctx[:, 0] = tokens[start:end]
        else:
            for i in range(start, end):
                ctx[i - start, 0] = map_token(tokens[i])
        prefix = [pad] * (order - 1 - len(past)) + past
        for k in range(1, order):
            ctx[:k, k] = prefix[-k:][:len(ctx)]
            ctx[k:, k] = ctx[:-k, 0]
        past = (past + ctx[-(order - 1):, 0].tolist())[-(order - 1):]
        yield slice(start, end), ctx, past


def hash_one(tokens: np.ndarray | Sequence[int], multipliers: Sequence[int] | np.ndarray,
             sizes: Sequence[int] | np.ndarray, offsets: Sequence[int] | np.ndarray,
             out: np.ndarray | memoryview | list[int], *, start: int = 0, wrap: bool) -> None:
    # A single decode token needs no context matrix or temporary row array.
    heads = len(sizes) // (len(tokens) - 1)
    mixed = tokens[0] * multipliers[0]
    at = 0
    for order in range(1, len(tokens)):
        mixed ^= tokens[order] * multipliers[order]
        if wrap:
            mixed &= (1 << 64) - 1
        for index in range(at, at + heads):
            out[start + index] = mixed % sizes[index] + offsets[index]
        at += heads


def hash_rows(ctx: np.ndarray, multipliers: Sequence[int] | np.ndarray, sizes: Sequence[int] | np.ndarray,
              offsets: Sequence[int] | np.ndarray, out: np.ndarray, *, wrap: bool) -> None:
    if not len(ctx):
        return
    if len(ctx) == 1:
        return hash_one(ctx[0].tolist(), multipliers, sizes, offsets, out[0], wrap=wrap)
    if wrap:
        dtype = np.uint64
        ctx = ctx.view(np.uint64)
    else:
        # Engram uses Python integer products. Only use int64 when no product can overflow.
        bound = max(1, abs(int(ctx.min())), abs(int(ctx.max()))) * max(abs(int(m)) for m in multipliers)
        dtype = np.int64 if bound < 1 << 63 else object

    mixed = np.multiply(ctx, np.asarray(multipliers, dtype=dtype))
    np.bitwise_xor.accumulate(mixed, axis=1, out=mixed)
    orders = ctx.shape[1] - 1
    vocab = np.asarray(sizes, dtype=dtype).reshape(orders, -1)
    rows = (out.view(np.uint64) if wrap else out).reshape(len(ctx), orders, -1)
    np.remainder(mixed[:, 1:, None], vocab, out=rows, casting="unsafe")
    np.add(rows, np.asarray(offsets, dtype=rows.dtype).reshape(vocab.shape), out=rows)
