# SPDX-License-Identifier: Apache-2.0
import gc
import unittest
import weakref

import numpy as np

from _test_tags import tags
from snowllm import tensor as st

TEST_TAGS = ('cpu', 'unit')


class DLPackTests(unittest.TestCase):
    def test_first_axis_slice_matches_tuple_index(self):
        data = st.from_numpy(np.arange(24).reshape(4, 6))[1:, ::2].T
        for key in (slice(None), slice(1, 3), slice(-20, -1), slice(4, 2)):
            view, ref = data[key], data[key, ...]
            self.assertIs(view.untyped_storage(), data.untyped_storage())
            self.assertEqual(view.storage_offset(), ref.storage_offset())
            self.assertEqual(view.stride(), ref.stride())
            self.assertEqual(view.tolist(), ref.tolist())
        with self.assertRaises(IndexError):
            st.tensor(1)[:]

    def test_readonly_storage_survives_views_and_requires_writable_copy(self):
        value = st.frombuffer(bytes(range(10)), dtype=st.uint8)[1::2]
        self.assertFalse(value.numpy().flags.writeable)
        with self.assertRaises(ValueError):
            value.numpy().setflags(write=True)
        with self.assertRaises(ValueError):
            value.zero_()
        with self.assertRaises(ValueError):
            value.copy_(value.clone())
        with self.assertRaises(BufferError):
            value.__dlpack__()
        with self.assertRaises(BufferError):
            st.from_dlpack(value, copy=False)
        result = st.from_dlpack(value)
        self.assertNotEqual(result.data_ptr(), value.data_ptr())
        result.zero_()
        self.assertEqual(value.tolist(), [1, 3, 5, 7, 9])

    def test_index_assignment_updates_destination(self):
        value = st.zeros(4, 2)
        rows = st.tensor([3, 0])
        value[rows] = st.tensor([[1., 2.], [3., 4.]])
        self.assertEqual(value.tolist(), [[3, 4], [0, 0], [0, 0], [1, 2]])
        value[rows] = 9.
        self.assertEqual(value[rows].tolist(), [[9, 9], [9, 9]])
        with self.assertRaises(IndexError):
            value[:, rows] = 0

    def test_numpy_borrows_strided_offset_storage(self):
        data = np.arange(35, dtype=np.int32).reshape(5, 7)
        source = st.from_dlpack(data)
        tensor = source[1::2, 2:].transpose(0, 1)
        self.assertEqual(tensor.__dlpack_device__(), (1, 0))
        ref = weakref.ref(tensor)
        view = np.from_dlpack(tensor)
        del tensor, source
        self.assertIsNotNone(ref())
        self.assertTrue(np.shares_memory(view, data))
        data[1, 2] = 62
        np.testing.assert_array_equal(view, data[1::2, 2:].T)
        del view
        gc.collect()
        self.assertIsNone(ref())

    def test_numpy_producer_held_until_last_alias(self):
        data = np.arange(40, dtype=np.float32).reshape(5, 8).T
        ref = weakref.ref(data)
        tensor = st.from_dlpack(data)
        view = tensor[1:3].numpy()
        view[0, 0] = -2.0
        self.assertEqual(data[1, 0], -2.0)
        del tensor, data
        gc.collect()
        self.assertIsNotNone(ref())
        del view
        gc.collect()
        self.assertIsNone(ref())

    def test_consume_once_and_release_unused_capsule(self):
        for version in (None, (0, 8), (1, 0), (1, 3)):
            t = st.from_numpy(np.arange(12, dtype=np.float32))
            ref = weakref.ref(t)
            capsule = t.__dlpack__(max_version=version)
            unused = t.__dlpack__(max_version=version)
            borrowed = st.from_dlpack(capsule)
            self.assertEqual(t.data_ptr(), borrowed.data_ptr())
            with self.assertRaises(ValueError):
                st.from_dlpack(capsule)
            del t, borrowed, capsule
            gc.collect()
            self.assertIsNotNone(ref())
            del unused
            gc.collect()
            self.assertIsNone(ref())

    def test_types_scalars_and_empty(self):
        for dtype in (st.bool, st.uint8, st.int8, st.int16, st.int32, st.int64, st.float16,
                      st.bfloat16, st.float32, st.float64, st.float8_e4m3fn):
            for shape in ((), (0, 3), (2, 1)):
                tensor = st.empty(shape, dtype=dtype)
                out = st.from_dlpack(st.to_dlpack(tensor))
                self.assertEqual((out.dtype, out.shape, out.stride()), (dtype, shape, tensor.stride()))
                self.assertEqual(out.data_ptr(), tensor.data_ptr())

    def test_copy_and_unsupported_exports(self):
        source = np.arange(10, dtype=np.int32)
        t = st.from_numpy(source)
        copied = st.from_dlpack(t, copy=True)
        self.assertNotEqual(copied.data_ptr(), t.data_ptr())
        np.testing.assert_array_equal(copied.numpy(), source)
        with self.assertRaises(BufferError):
            t.__dlpack__(dl_device=(10, 0), copy=False)
        with self.assertRaises(BufferError):
            t.__dlpack__(stream=9)
        with self.assertRaises(BufferError):
            st.from_dlpack(source[::-1])
        with self.assertRaises(BufferError):
            st.empty(4, device='meta').__dlpack__()

    @tags('gpu')
    def test_hip_cross_stream_and_offset(self):
        producer, consumer = st.cuda.Stream(), st.cuda.Stream()
        data = np.arange(64, dtype=np.int32).reshape(4, 16)
        with st.cuda.stream(producer):
            tensor = st.from_numpy(data).cuda()
            self.assertEqual(tensor.__dlpack_device__(), (10, st.cuda.current_device()))
            capsule = tensor[1::2].__dlpack__(stream=consumer.cuda_stream, max_version=(1, 0))
        with st.cuda.stream(consumer):
            borrowed = st.from_dlpack(capsule)
            self.assertEqual(borrowed.data_ptr(), tensor[1:].data_ptr())
            np.testing.assert_array_equal(borrowed.cpu().numpy(), data[1::2])
            self.assertEqual(st.from_dlpack(tensor).data_ptr(), tensor.data_ptr())


if __name__ == '__main__':
    unittest.main()
