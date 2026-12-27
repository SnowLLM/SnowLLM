# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
from unittest.mock import patch

TEST_TAGS = ('gpu', 'unit', 'checkpoint', 'numerical')


def run_hip(path, name, feed):
    from snowllm import _capi
    from snowllm import tensor as st
    from snowllm.mineru.onnx import Session

    stream = st.cuda.Stream()
    assert stream.cuda_stream != st.cuda.current_stream().cuda_stream
    admitted, allocated, streams = [], [], set()
    malloc = st.cuda.malloc
    launch = _capi.lib.snowllm_onnx_op

    def record_malloc(size, *args, **kwargs):
        if size and not kwargs.get('pinned'):
            allocated.append(size)
        return malloc(size, *args, **kwargs)

    def record_launch(*args):
        streams.add(args[-1])
        return launch(*args)

    before = st.cuda.memory_allocated()
    with (
        st.cuda.stream(stream),
        patch.object(st.cuda, 'malloc', record_malloc),
        patch.object(_capi.lib, 'snowllm_onnx_op', record_launch),
    ):
        gpu = Session(path, recognize=name == 'ocr_rec', admit=admitted.append)
        actual = gpu.run(feed)
    assert streams == {stream.cuda_stream}, streams
    assert allocated == admitted, (allocated[:16], admitted[:16])
    assert st.cuda.memory_allocated() - before == gpu.weight_bytes

    count = len(allocated)
    assert gpu.spec['provider'] == 'SnowLLMHIP'
    del gpu
    assert st.cuda.memory_allocated() == before
    return actual, count


def main():
    import numpy as np
    import onnxruntime as ort

    from snowllm.mineru.runtime import COMPONENTS

    root = Path(os.environ.get('SNOWLLM_MINERU_DIR', '~/models/MinerU-4.1-ONNX')).expanduser()
    shapes = {
        'layout': (1, 3, 800, 800),
        'formula': (1, 1, 384, 384),
        'ocr_det': (2, 3, 128, 160),
        'ocr_rec': (2, 3, 48, 320),
        'seal_det': (1, 3, 96, 128),
        'table_cls': (2, 3, 224, 224),
        'table_unet': (1, 3, 96, 128),
        'table_slanet': (1, 3, 64, 96),
    }
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    for name, relative in COMPONENTS.items():
        path = root / 'small-models' / relative
        reference = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
        image = np.random.default_rng(7).standard_normal(shapes[name]).astype(np.float32)
        if name == 'formula':
            image.fill(1)
        if name == 'layout':
            feed = {
                'image': image,
                'im_shape': np.full((1, 2), 800, np.float32),
                'scale_factor': np.ones((1, 2), np.float32),
            }
        else:
            feed = {reference.get_inputs()[0].name: image}
        expected = reference.run(None, feed)
        if name == 'ocr_rec':
            (probs,) = expected
            expected = (probs.argmax(2), probs.max(2))
        actual, count = run_hip(path, name, feed)
        for received, wanted in zip(actual.values(), expected, strict=True):
            assert received.dtype == wanted.dtype
            if wanted.dtype.kind == 'f':
                np.testing.assert_allclose(received, wanted, rtol=5e-3, atol=5e-3)
            else:
                np.testing.assert_array_equal(received, wanted)
        print('PASS', name, 'SnowLLMHIP', count, 'planned allocations', flush=True)
        del reference


if __name__ == '__main__':
    main()
