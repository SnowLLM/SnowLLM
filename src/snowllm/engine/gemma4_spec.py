# SPDX-License-Identifier: Apache-2.0
import torch

from .. import ops
from ..errors import SnowLLMError
from .forward_context import Batch
from .mtp_adaptive import AdaptiveMtpDecoder


class Gemma4SpecDecoder(AdaptiveMtpDecoder):
    prefix_lookahead = 0

    def __init__(self, *args, window=0, **kwargs):
        if window:
            raise SnowLLMError("Gemma 4 MTP uses the target layer windows and requires --mtp-window 0")
        super().__init__(*args, window=window, **kwargs)
        self.messages.reserve("gemma4_slots", self.runner.max_num_seqs, torch.int32)
        self.messages.reserve("gemma4_seed", 1)
        self.messages.reserve("gemma4_position", 3)
        self.messages.reserve("gemma4_first", self.runner.max_num_seqs)

    def rows_needed(self, rows):
        return rows

    def after_decode(self, requests, target):
        pass

    def _propose(self, batch, hidden, ids, first, depth):
        n = batch.batch_size
        for step in range(first, depth):
            logits, hidden = self.runner.mtp_draft(hidden, ids, batch)
            self._store_draft_tokens(logits, self.d_drafts[:n, step])
            if step + 1 < depth:
                ids = ops.copy_rows(self.d_step_ids[:n], self.d_drafts[:n, step])

    def propose_first(self, requests, pos, cu, total, k, tokens, accepted, seq, states, depth):
        if not depth:
            return
        n = len(requests)
        self._bt = self.tables([r.blocks for r in requests])
        _, _, rows = self._first_metadata(tokens, accepted)
        ids = ops.gather_rows(tokens.reshape(-1), rows, out=self.d_step_ids[:n])
        hidden = ops.gather_rows(self.runner.last_hidden, rows, out=self.runner.mtp_h[:n])
        position, mapping, _, lengths = self._step_metadata(n, accepted, 1)
        # The seed sits one position past the last committed target KV entry.
        lengths.sub_(1)
        with self.messages.reading(reuse=True):
            slots = self.messages.tensor("gemma4_slots", [r.slot for r in requests], torch.int32)
            batch = Batch(ids, position, mapping, self._bt, lengths, False, n, slots)
            self.anchor = batch
            self._propose(batch, hidden, ids, 0, depth)

    def propose_after_prefill(self, r, b, lo, hi, M, sampled=None):
        if sampled is None:
            return
        with self.messages.reading(reuse=True):
            ids = self.messages.tensor("gemma4_seed", [sampled])
            position = self.messages.tensor("gemma4_position", [hi + r.pos_delta] * 3).view(3, 1)
            self.anchor = Batch(ids, position, b.slot_mapping[-1:], b.block_tables,
                                        b.seq_lens, False, 1, b.state_indices)
            h = ops.copy_rows(self.runner.mtp_h[:1], self.runner.last_hidden)
            return self.runner.mtp_draft(h, ids, self.anchor)

    def _native_rest(self, requests, hidden, k):
        with self.messages.reading(reuse=True):
            ids = self.messages.tensor("gemma4_first", [r.drafts[0] for r in requests])
            self._propose(self.anchor, hidden, ids, 1, k)
        for r, drafts in zip(requests, self.d_drafts[:len(requests), 1:k].tolist()):
            r.drafts.extend(drafts)
