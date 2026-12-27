# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace

import numpy as np

import _harness
from _tensor_reference import array, softmax
from snowllm import _capi, ops, tensor as st
from snowllm.engine.dflash_sampling import DFlashSampling
from snowllm.engine.sampler import Sampler
from snowllm.engine.request import Request, SamplingParams
from snowllm.models.geometry import DFlashGeometry

TEST_TAGS = ('gpu', 'unit', 'numerical')


class Checks(_harness.Checks):
    def close(self, name, got, want, tol):
        g, w = array(got), array(want)
        error = np.linalg.norm(g - w) / max(np.linalg.norm(w), 1e-9)
        return self(name, error < tol, f"rel L2 {error:.5f}  (tol {tol})")

    def exact(self, name, got, want):
        return self(name, np.array_equal(array(got), array(want)))


def geometry():
    for i in range(_capi.draft_count()):
        if "dflash2" not in _capi.draft_name(i):
            continue
        shape = _capi.draft_shape(i)
        return DFlashGeometry(
            **{n: getattr(shape, n) for n in _capi.DRAFT_SHAPE_FIELDS if n != "num_taps"},
            sliding_window=2048, num_sliding_layers=5, tap_layers=tuple(range(shape.num_taps)),
            mask_token_id=0, num_target_layers=64, block_size=4, rope_theta=10000., eps=1e-6,
            conv_taps=2, conv_group=16, selector_rank=256, selector_top_k=16, vocab_size=67)
    _harness.skip("no DFlash 2 geometry in this kernel build")


def selector(ck, geo):
    d = ops.dflash
    batch, length, vocab, rank = 3, 7, 67, geo.selector_rank
    rng = np.random.default_rng(73)
    def matrix(rows):
        data = rng.standard_normal((rows, rank), dtype=np.float32) * .2
        return st.from_numpy(data.astype(st.bfloat16)).cuda()
    hidden = matrix(batch * length)
    logits = st.from_numpy(rng.standard_normal((batch * length, vocab), dtype=np.float32)).cuda()
    pred, succ = matrix(vocab), matrix(vocab)
    anchor = st.tensor([5, 21, 51], device="cuda")
    temp = st.tensor([0., 1., .65], device="cuda")
    uniform = st.rand(batch, length, device="cuda", generator=st.Generator("cuda").manual_seed(73))
    slots = st.tensor([4, 0, 2], dtype=st.int32, device="cuda")
    path = st.empty(batch, length, dtype=st.int64, device="cuda")
    ids = st.full((5, length, geo.selector_top_k), -99, dtype=st.int64, device="cuda")
    q = st.full(ids.shape, -99, dtype=st.float32, device="cuda")
    scratch = st.empty(d.select_scratch_bytes(batch * length), dtype=st.uint8, device="cuda")

    def check():
        data = array(logits)
        candidates = np.argsort(-data, axis=1, kind='stable')[:, :geo.selector_top_k]
        values = np.take_along_axis(data, candidates, 1)
        h, prior, following = (array(t).astype(np.float32) for t in (hidden, pred, succ))
        draws, temperatures, anchors, rows = map(array, (uniform, temp, anchor, slots))
        expected = []
        probabilities = []
        for b in range(batch):
            previous, tokens, qs = anchors[b], [], []
            for j in range(length):
                row = b * length + j
                product = prior[previous] * h[row]
                next_weights = following[candidates[row]]
                if temperatures[b] == 0:
                    correction = (next_weights * product).sum(-1)
                    picked = (values[row] + correction).argmax()
                    probs = np.eye(geo.selector_top_k, dtype=np.float32)[picked]
                else:
                    product = product.astype(st.bfloat16).astype(np.float32)
                    correction = (next_weights * product).sum(-1).astype(st.bfloat16).astype(np.float32)
                    probs = softmax((values[row] + correction) / temperatures[b])
                    picked = min((draws[b, j] >= probs.cumsum(-1)).sum(), geo.selector_top_k - 1)
                previous = candidates[row, picked]
                tokens.append(previous)
                qs.append(probs)
            expected.append(tokens)
            probabilities.append(qs)
        ck.exact("selector: mixed greedy/sampling paths", path, expected)
        ck.exact("selector: candidates use stable request slots", array(ids)[rows],
                 candidates.reshape(batch, length, -1))
        ck.close("selector: conditional probabilities versus BF16 reference",
                 array(q)[rows], probabilities, .003)
        ck("selector: unused request slots remain untouched", np.all(array(q[1]) == -99))

    def run():
        d.select_path(hidden, logits, pred, succ, anchor, path, scratch, temperature=temp,
                      uniform=uniform, slots=slots, candidate_ids=ids, probabilities=q)
    run()
    check()
    graph = st.cuda.CUDAGraph()
    st.cuda.synchronize()
    with st.cuda.graph(graph):
        run()
    uniform.fill_(.97)
    graph.replay()
    check()
    uniform.fill_(.03)
    graph.replay()
    check()


def reference_reject(p, ids, drafts, q_ids, q, slots, valid, uniform):
    p, ids, drafts, q_ids, q, slots, valid, uniform = map(array, (p, ids, drafts, q_ids, q, slots, valid, uniform))
    output, lengths = [], []
    for b in range(drafts.shape[0]):
        length = drafts.shape[1]
        chosen = []
        for j in range(length):
            token = drafts[b, j]
            pt = p[b, j][ids[b, j] == token].sum()
            qt = q[slots[b], j][q_ids[slots[b], j] == token].sum() if valid[b] else 1.
            if uniform[b, j] * qt >= pt:
                break
            chosen.append(token.item())
        first = len(chosen)
        residual = p[b, first].copy()
        if first < length:
            for k, token in enumerate(ids[b, first]):
                qt = q[slots[b], first][q_ids[slots[b], first] == token].sum() if valid[b] else float(token == drafts[b, first])
                residual[k] = max(0., residual[k] - qt)
        if residual.sum() == 0:
            residual = p[b, first].copy()
        cdf = residual.cumsum(-1)
        pick = min((uniform[b, -1] * residual.sum() >= cdf).sum(), len(cdf) - 1)
        chosen.append(ids[b, first, pick].item())
        output.append(chosen + [-1] * (length + 1 - len(chosen)))
        lengths.append(len(chosen))
    return np.array(output), np.array(lengths)


def rejection(ck):
    rng = np.random.default_rng(73)
    for width, length in ((4, 3), (20, 3), (1024, 3), (20, 7)):
        batch, candidates = 37, 7
        vocab = max(width, candidates) + 5
        p_ids = np.stack([rng.permutation(vocab)[:width] for _ in range(batch * (length + 1))])
        p = softmax(rng.standard_normal((batch * (length + 1), width), dtype=np.float32))
        q_ids = np.stack([rng.permutation(vocab)[:candidates] for _ in range(batch * length)])
        q_ids = q_ids.reshape(batch, length, candidates)
        q = softmax(rng.standard_normal((batch, length, candidates), dtype=np.float32))
        slots = rng.permutation(batch).astype(np.int32)
        drafts = q_ids[slots, :, 0].copy()
        valid = (np.arange(batch) % 3 != 0).astype(np.int32)
        uniform = rng.random((batch, length + 1), dtype=np.float32)
        uniform[::4, :-1] = 0
        want, kept = reference_reject(p.reshape(batch, length + 1, width),
            p_ids.reshape(batch, length + 1, width), drafts, q_ids, q, slots, valid, uniform)
        actual = st.empty(batch, length + 1, dtype=st.int64, device="cuda")
        accepted = st.empty(batch, dtype=st.int64, device="cuda")
        args = [st.from_numpy(t).cuda() for t in (p, p_ids, drafts, q_ids, q, slots, valid, uniform)]
        ops.dflash.reject(*args, actual, accepted)
        ck.exact(f"rejection width={width} block={length+1}: accepted prefix", accepted.cpu(), kept)
        ck.exact(f"rejection width={width} block={length+1}: residual or bonus token", actual.cpu(), want)


def verify_prefix(ck, geo):
    block, width, vocab = 4, 3, geo.vocab_size
    sampler = Sampler((), 73)
    sampler.reserve(2 * block, vocab)
    sampling = DFlashSampling(sampler, geo, 3, block, vocab)
    requests = [Request([1], SamplingParams(temperature=.7, top_k=8), slot=slot)
                for slot in (2, 0)]
    sampling.candidates.fill_(8)
    sampling.candidates[:, :, 0] = 5
    sampling.q.zero_()
    sampling.q[:, :, 0] = 1
    sampling.q[2, :2, 0] = .25
    sampling.q[2, :2, 1] = .75
    for request in requests:
        request.drafts = [5] * (block - 1)
    sampling.remember(requests, [r.drafts for r in requests])
    sampling.release(requests[1])
    logits = st.full((2 * width, vocab), -100., device='cuda')
    logits[:, 5] = logits[:, 8] = 0.
    uniforms = st.tensor([[.9, .9, .41], [.9, .9, .76]], device='cuda')
    sampler._uniform = lambda n: uniforms.reshape(n)
    drafts = st.tensor([r.drafts[:width-1] for r in requests], device='cuda')
    rows = [r for r in requests for _ in range(width)]
    p, indices = sampler.probabilities(logits, rows, sampling.p, sampling.p_ids)
    expected, counts = reference_reject(p.cpu().view(2, width, -1), indices.cpu().view(2, width, -1),
        drafts.cpu(), sampling.candidates.cpu(), sampling.q.cpu(), [2, 0], [True, False], uniforms.cpu())
    assert counts.tolist() == [3, 1]
    tokens, kept = sampling.verify(logits, requests, drafts)
    ck.exact("short prefix: reordered native and lookup slots", tokens.cpu(), expected)
    ck.exact("short prefix: acceptance and bonus position", kept.cpu(), counts)

    sampling.reserve_width(width - 1)
    sampling.pools[width-1][0].copy_(sampling.candidates[:, :width-1])
    sampling.pools[width-1][1].copy_(sampling.q[:, :width-1])
    requests[0].drafts = requests[0].drafts[:width-1]
    sampling.remember(requests, [r.drafts for r in requests])
    sampling.q[2].fill_(float('nan'))
    expected, counts = reference_reject(p.cpu().view(2, width, -1), indices.cpu().view(2, width, -1),
        drafts.cpu(), sampling.pools[width-1][0].cpu(), sampling.pools[width-1][1].cpu(), [2, 0], [True, True], uniforms.cpu())
    tokens, kept = sampling.verify(logits, requests, drafts)
    ck.exact("mixed block widths use each slot's proposal distribution", tokens.cpu(), expected)
    ck.exact("mixed block widths accept the sampled prefix", kept.cpu(), counts)


def distribution(ck):
    batch, width = 40000, 4
    target = st.tensor([.1, .2, .3, .4])
    draft = st.tensor([.45, .35, .2, 0.])
    p = target.repeat(batch * 2, 1).cuda()
    ids = st.arange(width).repeat(batch * 2, 1).cuda()
    q = draft.repeat(batch, 1, 1).cuda()
    q_ids = st.arange(width).repeat(batch, 1, 1).cuda()
    sampled = np.random.default_rng(73).choice(width, size=(batch, 1), p=array(draft))
    tokens = st.from_numpy(sampled).cuda()
    slots = st.arange(batch, dtype=st.int32, device="cuda")
    valid = st.ones(batch, dtype=st.int32, device="cuda")
    uniform = st.rand(batch, 2, device="cuda", generator=st.Generator("cuda").manual_seed(73))
    out = st.empty(batch, 2, dtype=st.int64, device="cuda")
    accepted = st.empty(batch, dtype=st.int64, device="cuda")
    ops.dflash.reject(p, ids, tokens, q_ids, q, slots, valid, uniform, out, accepted)
    observed = np.bincount(array(out[:, 0]), minlength=4) / batch
    ck("rejection: first emitted token preserves the target distribution",
       bool(np.abs(observed - array(target)).max() < .01), str(observed.tolist()))
    acceptance = (accepted == 2).float().mean().item()
    expected = np.minimum(array(target), array(draft)).sum().item()
    ck("rejection: acceptance equals overlap sum(min(p,q))", abs(acceptance - expected) < .01,
       f"observed={acceptance:.4f}, expected={expected:.4f}")


def allocation(ck, geo):
    sampler = Sampler((), 73)
    sampler.reserve(12, geo.vocab_size)
    with ops.dry_load() as dry:
        planned = DFlashSampling(sampler, geo, 3, 4, geo.vocab_size)
        planned.reserve_width(2)
    before = st.cuda.memory_allocated()
    actual = DFlashSampling(sampler, geo, 3, 4, geo.vocab_size)
    actual.reserve_width(2)
    used = st.cuda.memory_allocated() - before
    ck("sampling static buffers match the dry allocation plan", used == dry.device,
       f"planned={dry.device}, actual={used}")
    requests = [SimpleNamespace(slot=2, drafts=[3, 4, 5]), SimpleNamespace(slot=0, drafts=[6, 7, 8])]
    actual.remember(requests, [r.drafts for r in requests])
    actual.release(requests[0])
    ck("proposal metadata survives reordering and clears on slot release",
       actual.proposals[0] == (6, 7, 8) and actual.proposals[2] is None)


def target_probabilities(ck):
    sampler = Sampler((), 73)
    sampler.reserve(4, 67)
    rows = [Request([1, 2], SamplingParams(temperature=t, top_k=k, top_p=p))
            for t, k, p in ((0., 1, 1.), (.65, 20, .95), (1.3, 0, .8), (1., 3, .5))]
    logits = st.from_numpy(np.random.default_rng(73).standard_normal((4, 67), dtype=np.float32)).cuda()
    logits[0].fill_(-20.)
    logits[0, 7] = logits[0, 65] = 3.
    p = st.empty(4 * 67, device="cuda")
    ids = st.empty(4 * 67, dtype=st.int64, device="cuda")
    values, indices = sampler.probabilities(logits, rows, p, ids)
    data = array(logits)
    actual = np.zeros_like(data)
    np.add.at(actual, (np.arange(len(rows))[:, None], np.maximum(array(indices), 0)), array(values))
    expected = np.zeros_like(data)
    for i, row in enumerate(rows):
        params = row.params
        if params.temperature <= 0:
            expected[i, data[i].argmax()] = 1.
            continue
        candidates = np.argsort(-data[i], kind='stable')[:min(params.kernel_top_k(), 67)]
        probabilities = softmax(data[i, candidates] / params.temperature)
        probabilities *= probabilities.cumsum(-1) - probabilities < params.top_p
        expected[i, candidates] = probabilities / probabilities.sum()
    ck.close("target probabilities: per-row temperature, top-k, top-p and greedy",
             actual, expected, 1e-5)
    uniform = st.tensor([.17, .37, .67, .87], device="cuda")
    picked = (array(uniform)[:, None] >= array(values).cumsum(-1)).sum(-1)
    expected_tokens = array(indices)[np.arange(len(rows)), np.minimum(picked, values.shape[1] - 1)]
    sampler._uniform = lambda n: uniform[:n]
    ck.exact("target probabilities and ordinary sampling use the same row parameters",
             sampler.sample(logits.clone(), rows), expected_tokens)
    # Softmax rounds these scores to a tie, but the logits have a unique maximum.
    logits[0].zero_()
    logits[0, 65] = 1e-9
    values, indices = sampler.probabilities(logits, rows, p, ids)
    ck("greedy verification uses the logit maximum before softmax",
       indices[0, 0].item() == 65 and values[0, 0].item() == 1 and not np.any(array(values[0, 1:])))
    ck("mixed-batch greedy sampling uses the same maximum",
       sampler.sample(logits, rows)[0].item() == 65)


def top_one_verification(ck, geo):
    sampler = Sampler((), 73)
    sampler.reserve(4, geo.vocab_size)
    sampling = DFlashSampling(sampler, geo, 2, 2, geo.vocab_size)
    request = Request([1], SamplingParams(temperature=1., top_k=1), slot=1, drafts=[65])
    other = Request([1], SamplingParams(temperature=.7, top_k=8), slot=0, drafts=[2])
    logits = st.zeros(4, geo.vocab_size, device="cuda")
    logits[0, 65] = logits[1, 42] = 1e-9
    ck("positive-temperature top-k=1 takes the unique logit maximum",
       sampler.sample_list(logits[:1], [request]) == [65])
    tokens, kept = sampling.verify(logits, [request, other],
                                   st.tensor([[65], [2]], device="cuda"))
    ck("mixed DFlash verification accepts top-k=1 and returns the correct bonus",
       kept[0].item() == 2 and tokens[0].tolist() == [65, 42])


def main():
    ck = Checks(65)
    geo = geometry()
    ops.dflash.select(geo)
    selector(ck, geo)
    rejection(ck)
    distribution(ck)
    allocation(ck, geo)
    verify_prefix(ck, geo)
    target_probabilities(ck)
    top_one_verification(ck, geo)
    return ck.done()


if __name__ == "__main__":
    sys.exit(main())
