# SPDX-License-Identifier: Apache-2.0

from ... import ops, tensor as st
from ...ops._common import _chk, _stream
from ...tensor import scheduling
from ..host_io import HostArena


class DeviceVerifyInputs:
    def __init__(self, messages: HostArena, width: int, page: int):
        self.page = page
        self.message = messages.reserve("verify64", 2 + 2 * width)
        self.result = messages.reserve("verify_result", width + 3)

    def write(self, request, ids, states):
        start = request.num_cached
        if start < 0 or start + len(ids) > len(request.blocks) * self.page:
            raise ops.SnowLLMError("verification tokens exceed the allocated KV pages")
        self.message.write([start, request.pos_delta, *ids, *states], fixed=True)

    def capture(self, dst, cached, delta):
        fn = scheduling.verify_inputs()
        width = dst['input_ids'].numel()
        table = dst['block_tables']
        _chk(table, 'block_tables', st.int32, 1, table.shape[1])
        _chk(cached, 'cached', st.int64, 1)
        _chk(delta, 'delta', st.int64, 1)
        _chk(dst['input_ids'], 'input_ids', st.int64, width)
        _chk(dst['positions'], 'positions', st.int64, 3, width)
        _chk(dst['slot_mapping'], 'slot_mapping', st.int32, width)
        _chk(dst['seq_lens'], 'seq_lens', st.int32, 1)
        _chk(dst['state_indices'], 'state_indices', st.int32, width)
        _chk(dst['num_accepted'], 'num_accepted', st.int32, 1)
        message = self.message.write([-1, 0, *([0] * width), *range(width)], fixed=True)
        args = [x.data_ptr() for x in (message, table, cached, delta, dst['input_ids'], dst['positions'],
                                       dst['slot_mapping'], dst['seq_lens'], dst['state_indices'],
                                       dst['num_accepted'])]
        return lambda: scheduling.check(fn(*args, width, self.page, _stream()))
