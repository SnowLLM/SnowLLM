# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from _tensor_reference import array, equal, normal_factory
from snowllm import _capi, ops, tensor as st

TEST_TAGS = ('gpu', 'unit', 'numerical')


class MtpNormProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not ops.mtp_norm_project_available:
            raise unittest.SkipTest('requires native MTP norm projection')
        _capi.select_geometry(_capi.GEO_QWEN38_FLASH_NEXT)
        randn = normal_factory(73)
        cls.width=_capi.build_geometry().hidden
        cls.weight = ops.gemm_bf16_shuffle_b(
            randn(cls.width,cls.width,device='cuda',dtype=st.bfloat16)*.01,
            cls.width,cls.width)

    def test_stream_gamma_tails_aliasing_and_graph(self):
        randn = normal_factory(74)
        E=self.width
        for streams in (1,4):
            gamma = randn(streams*E,device='cuda',dtype=st.bfloat16)*.2+1
            for rows in (1,3,32,33,128,129,2051):
                for prefill in ((False,True) if rows in (32,33) else (False,)):
                    with self.subTest(streams=streams,rows=rows,prefill=prefill):
                        shape = (rows,E) if streams==1 else (rows,streams,E)
                        source = randn(shape,device='cuda',dtype=st.bfloat16)
                        normalized = st.empty_like(source)
                        if streams==1:
                            ops.rmsnorm(source,gamma,normalized,1e-6)
                        else:
                            ops.qwen4exp_hc_norm(source,gamma,normalized,1e-6)
                        ws_bytes = ops.mtp_norm_project_workspace_bytes(rows,streams,E,prefill=prefill)
                        storage = st.full((ws_bytes+512,),173,device='cuda',dtype=st.uint8)
                        workspace = storage[256:-256]
                        expected = st.empty(rows*streams,E,device='cuda',dtype=st.bfloat16)
                        legacy_ws=st.empty(ops.gemm_bf16_a_ws_bytes(rows*streams,E),device='cuda',dtype=st.uint8)
                        ops.gemm_bf16_a(normalized.view(rows*streams,E),self.weight,expected,
                            rows*streams,E,E,legacy_ws)
                        value = source.clone()
                        out = value.view(rows*streams,E)
                        def run():
                            value.copy_(source)
                            ops.mtp_norm_project(value,gamma,self.weight,out,workspace,streams,
                                                 1e-6,prefill=prefill)
                        run()
                        self.assertTrue(equal(out,expected))
                        graph = st.cuda.CUDAGraph()
                        with st.cuda.graph(graph):
                            run()
                        for _ in range(2):
                            graph.replay()
                            self.assertTrue(equal(out,expected))
                        np.testing.assert_array_equal(array(storage[:256]), 173)
                        np.testing.assert_array_equal(array(storage[-256:]), 173)


if __name__=='__main__':
    unittest.main()
