# SPDX-License-Identifier: Apache-2.0
import numpy as np

from snowllm import tensor as st


def array(x):
    return x.cpu().numpy() if isinstance(x, st.Tensor) else np.asarray(x)


def assert_close(actual, expected, *, rtol=None, atol=None, equal_nan=False):
    a, b = array(actual), array(expected)
    np.testing.assert_equal(a.shape, b.shape)
    np.testing.assert_equal(a.dtype, b.dtype)
    if a.dtype == st.bfloat16:
        tolerance = .016
        a, b = a.astype(np.float32), b.astype(np.float32)
    elif a.dtype.kind in 'biu':
        np.testing.assert_array_equal(a, b)
        return
    else:
        tolerance = 1.3e-6
    np.testing.assert_allclose(a, b, rtol=tolerance if rtol is None else rtol,
                               atol=1e-5 if atol is None else atol, equal_nan=equal_nan)


def randn(*shape, generator, device=None, dtype=st.float32):
    if isinstance(shape[0], tuple):
        shape = shape[0]
    values = generator.standard_normal(shape, dtype=np.float32)
    return st.from_numpy(values.astype(dtype, copy=False)).to(device=device)


def softmax(x, axis=-1):
    v = np.exp(x - x.max(axis=axis, keepdims=True))
    return v / v.sum(axis=axis, keepdims=True)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def equal(x, y):
    return np.array_equal(array(x), array(y))


def full_like(x, value):
    return st.empty_like(x).fill_(value)


def normal_factory(seed):
    generator = np.random.default_rng(seed)
    def normal(*shape, dtype=st.float32, device='cpu'):
        return randn(*shape, device=device, dtype=dtype, generator=generator)
    return normal
