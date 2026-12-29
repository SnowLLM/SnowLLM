# SPDX-License-Identifier: Apache-2.0

from ... import ops, tensor as st
from ...ops._common import _chk, _stream
from ...tensor import scheduling


def write_prefix(spec, metadata, block):
    runner = spec.runner
    if (spec.windowed or runner.geo.engram_layer_ids or block != spec.block
            or block + 1 != runner.T or runner.taps is None):
        raise ops.SnowLLMError('device DSpark requires a fixed V4 draft without Engram')
    _chk(metadata, 'draft metadata', st.int64, 4, 1)
    fn = scheduling.dsv4_draft()
    x = spec.draft_inputs()
    slots = spec.context_slots[:runner.T]
    buffers = (metadata, x['block_tables'], spec.prefix_positions, slots, x['input_ids'],
               x['positions'], x['anchor'], x['seq_of_row'], x['cache_positions'], x['seq_lens'])
    scheduling.check(fn(*(t.data_ptr() for t in buffers), block, runner.block_size, spec.max_blocks_per_seq,
                        spec.mask, spec.geo.stack.vocab_size, _stream()))
    # Trace the same fixed decode shape as Workspace.cases. Rejected taps have no destination.
    with runner.arena.frame():
        features = spec.draft.context_feature(runner.taps[:runner.T])
        spec.draft.write_context(features, spec.prefix_positions, slots)


def propose(spec, metadata, block):
    write_prefix(spec, metadata, block)
    drafts, confidence = spec.draft_device()
    # The verification graph will reuse the Markov activation workspace.
    ops.copy_tensor(spec.d_draft, drafts)
    return spec.d_draft, confidence
