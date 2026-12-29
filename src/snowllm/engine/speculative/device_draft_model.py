# SPDX-License-Identifier: Apache-2.0
from ... import ops
from ..forward_context import DecodeShape


class DraftTarget:
    def __init__(self, runner):
        self.runner = runner

    def bind(self, spec):
        self.spec = spec
        runner = self.runner
        self.table = runner.d_bt[:1]
        self.snapshots = not runner.roll_forward
        self.prefix = spec.adaptive and not spec.uniform_verification
        self.ple = runner.device_ple
        return getattr(runner.cache, 'history', None) is None

    def reserve_chain(self, request, remaining, lookahead):
        return self.spec.grow(request, remaining)

    def restore(self, request):
        pass

    def prepare(self, request):
        if self.ple is not None:
            self.ple.prepare(request)

    def verification(self, width, tokens, cached):
        runner = self.runner
        shape = DecodeShape(1, width, True, (width,) if self.prefix else ())
        case = next(runner.runtime._graph_cases(runner, shape))
        dst = case.inputs.tensors
        before = self.ple.capture_mtp(runner, dst['input_ids'], tokens, cached) if self.ple else None
        nacc = dst.get('num_accepted', runner.d_nacc[:1])

        def forward():
            if before is not None:
                before()
            return case.run()

        def commit():
            states = dst['state_indices']
            if case.linear_table is not None:
                ops.linear_commit(case.linear_table, states, nacc, width, per_token=True)
            elif runner.roll_forward and (self.prefix or width > 1):
                runner.runtime.linear_advance(runner, states, nacc, 1, width,
                                              dst['cu_seqlens'] if self.prefix else None)

        return dst, nacc, forward, commit

    def propose(self, requests, block):
        spec = self.spec
        full = spec.draft_width
        ops.draft_metadata(requests, spec.d_i64[:3*full], spec.d_i32[:4*full], spec.d_len[:1],
                           full, spec.geo.mask_token_id)
        if block != spec.block:
            ids, slots, lens = spec.compact_metadata
            ops.draft_metadata(requests, ids[:3*block], slots[:4*block], lens[:1],
                               block, spec.geo.mask_token_id)
        # The taps belong to the preceding target graph. Read them before resetting the draft arena.
        spec._ctx_dev(1)
        spec._blocks_dev(1, False, block)
