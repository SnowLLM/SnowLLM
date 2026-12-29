# SPDX-License-Identifier: Apache-2.0
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

from snowllm import cli, ops, tensor as st
from snowllm._platform import gpu_mem_info
from snowllm.benchmark import context as bc
from snowllm.engine import SamplingParams
from snowllm.engine.mtp_tool import MtpToolFormat

TEST_TAGS = ('gpu', 'e2e', 'checkpoint', 'slow')


class _ModelFixture:
    draft = False

    @classmethod
    def setUpClass(cls):
        path = os.getenv('SNOWLLM_SNOWRT_DECODE_PLAN')
        if not path or not st.cuda.gpu_scheduler_enabled():
            raise unittest.SkipTest('set SNOWLLM_SNOWRT_DECODE_PLAN and SNOWLLM_GRAPH_BACKEND=0, 1 or 2')
        plan = json.loads(Path(path).read_text())
        if bool(plan.get('dflash')) != cls.draft or (not cls.draft and bool(plan['num_spec']) != cls.speculative):
            raise unittest.SkipTest("different decode mode")
        group = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split(':')[-1].lstrip('/')
        limit = (group / 'memory.max').read_text().strip()
        available = int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]) * 1024
        if (limit == 'max' or not plan['host_peak'] <= int(limit) <= available
                or int((group / 'memory.swap.max').read_text()) != 0):
            raise RuntimeError('run the model under a verified RAM limit with swap disabled for its cgroup')
        report = plan['report']
        peak = max(report['total'], report['load_peak'], report['runtime_peak'])
        if plan['deficit'] or peak + report['graph_reserve_bytes'] >= gpu_mem_info()[0] * .9:
            raise RuntimeError('insufficient GPU memory for the supplied model plan')
        with patch.dict(os.environ, SNOWLLM_MODELS=plan['root']):
            _, args, model, recipe = cli.prepare(plan['args'])
            cls.state = cli._build_prepared(args, model, recipe)
        cls.api = cls.state.engine
        cls.engine = cls.api.engine
        cls.loop = asyncio.new_event_loop()
        cls.addClassCleanup(cls.loop.close)
        cls.addClassCleanup(lambda: cls.loop.run_until_complete(cls.api.close()))
        if (not cls.draft and cls.engine.max_num_seqs < 2) or cls.engine.sampler.commit is None:
            raise RuntimeError('expected GPU token commit with at least two request slots')
        cls.text = bc.prompt_of(1024, 0, model, thinking=False)
        ids = cls.state.tokenizer.apply_chat_template(
            bc._messages(cls.text), tokenize=True, add_generation_prompt=True,
            thinking=False, enable_thinking=False, tools=None)
        cls.ids = list(ids['input_ids'] if hasattr(ids, 'keys') else ids)

    @classmethod
    def clear_cache(cls):
        while cls.engine.cache and cls.engine.cache.evict():
            pass

    def run_on_worker(self, fn):
        return self.loop.run_until_complete(self.api.call(fn))


class DraftCommitTests(_ModelFixture, unittest.TestCase):
    draft = True

    def test_batched_drafts_match_host_and_keep_rng_offset(self):
        engine = self.engine
        self.assertIsNotNone(engine.dflash)
        if engine.max_num_seqs < 2:
            self.skipTest('needs two request slots')

        def generate(temperature):
            self.clear_cache()
            engine.sampler.rng.manual_seed(123)
            requests = [engine.add(self.ids[:n], SamplingParams(temperature=temperature, top_k=20,
                                                              top_p=.9, max_new_tokens=limit))
                        for n, limit in ((80, 15), (112, 12))]
            engine.run()
            return [(r.out, r.finish_reason) for r in requests], engine.sampler.rng.get_offset()

        commit = engine.sampler.commit
        for temperature in (0, .8):
            with self.subTest(temperature=temperature):
                with patch.object(engine, 'device_decode', None), patch.object(engine.sampler, 'commit', None):
                    reference = self.run_on_worker(lambda: generate(temperature))
                with (patch.object(engine.sampler, 'append', side_effect=AssertionError),
                      patch.object(commit, 'submit', wraps=commit.submit) as submit):
                    self.assertEqual(self.run_on_worker(lambda: generate(temperature)), reference)
                self.assertTrue(any(max(call.args[3]) > 1 for call in submit.call_args_list))
                if temperature:
                    self.assertGreater(reference[1], 0)

    def test_device_draft_chain(self):
        engine, spec = self.engine, self.engine.dflash
        device = engine.device_decode
        self.assertIsNotNone(device)
        self.assertIsNotNone(device.plan)

        def generate(params, *, host=False, interrupt=False, handoff=False):
            self.clear_cache()
            engine.sampler.rng.manual_seed(123)
            spec.verify_hist[:] = [0] * len(spec.verify_hist)
            spec.accept_hist.clear()
            if getattr(spec, 'inkling_policy', None) is not None:
                spec.inkling_policy = type(spec.inkling_policy)(spec.width)
            progress = []

            def publish(request):
                progress.append(tuple(request.out))
                return interrupt and len(progress) == 1

            with (patch.object(engine, 'device_decode', None if host else device),
                  patch.object(device, 'on_output', publish if interrupt else None)):
                prompt = self.ids[:256] if spec.dspark or spec.geo.dflash2 else self.ids
                request = engine.add(prompt, params)
                if handoff:
                    while not progress and not request.done:
                        engine.step()
                    self.assertTrue(progress)
                    self.assertFalse(request.done)
                    with patch.object(engine, 'device_decode', None):
                        engine.run()
                else:
                    engine.run()
            self.assertTrue(all(tuple(request.out[:len(row)]) == row for row in progress))
            if getattr(spec, 'inkling_policy', None) is not None:
                # Online timings differ across runs. Check the deterministic exploration phase separately.
                self.assertTrue(all(spec.verify_hist[w-1] >= 2 for w in spec.inkling_policy.widths))
                self.assertTrue(any(sum(row) for row in spec.inkling_policy.by_confidence))
                hist = None
            else:
                hist = (tuple(spec.verify_hist), tuple(spec.accept_hist))
            return request.out, request.finish_reason, engine.sampler.rng.get_offset(), hist

        for temperature in ((0,) if engine.sampler.native_rng else (0, .8)):
            with self.subTest(temperature=temperature):
                params = SamplingParams(temperature=temperature, top_k=20, top_p=.9, max_new_tokens=40,
                                        presence_penalty=.2, repetition_penalty=1.05)
                expected = self.run_on_worker(lambda: generate(params, host=True))
                starts, steps, proposals = device.starts, device.steps, device.proposed
                launches = device.stats()['device_decode_host_launches']
                with patch.object(spec, 'verify_step', side_effect=AssertionError('host verification')):
                    actual = self.run_on_worker(lambda: generate(params))
                    self.assertEqual(actual, expected)
                    self.assertEqual(device.starts-starts, 1)
                    rounds = device.steps-steps
                    self.assertGreater(rounds, 1)
                    self.assertEqual(device.proposed-proposals, rounds-1)
                    launched = device.stats()['device_decode_host_launches']-launches
                    self.assertEqual(launched, 0 if st.cuda.graph_backend() == 'snowrt_device' else 2*rounds-1)
                    resumed = self.run_on_worker(lambda: generate(params, interrupt=True))
                    self.assertEqual(resumed, expected)
                    self.assertEqual(device.starts-starts, 3)
                handoff = self.run_on_worker(lambda: generate(params, interrupt=True, handoff=True))
                self.assertEqual(handoff, expected)
                self.assertEqual(device.starts-starts, 4)


class _EngineFixture(_ModelFixture):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.device = cls.engine.device_decode
        cls.addClassCleanup(delattr, cls, 'device')
        if ((cls.engine.spec is not None) != cls.speculative
                or cls.device is None or cls.device.plan is None):
            raise RuntimeError('expected device decode')
        cls.params = SamplingParams(temperature=0, max_new_tokens=40)
        cls.reference = cls.loop.run_until_complete(cls.api.call(
            lambda: cls.generate(cls.params, host=True)))

    @classmethod
    def generate(cls, params, *, host=False, on_output=None):
        engine, device = cls.engine, cls.device
        cls.clear_cache()
        with patch.object(engine.sampler, 'commit', None if host else engine.sampler.commit), patch.object(
                engine, 'device_decode', None if host else device), patch.object(
                device, 'on_output', on_output):
            request = engine.add(cls.ids, params)
            engine.run()
        return request.out, request.finish_reason

    def test_new_request_then_cancellation_and_reuse(self):
        self.loop.run_until_complete(asyncio.wait_for(self._stream_requests(), 120))

    def test_single_step_gpu_commit_matches_legacy_request(self):
        params = replace(self.params, max_new_tokens=8)
        expected = self.run_on_worker(lambda: self.generate(params, host=True))

        def single_step():
            with (patch.object(self.engine, 'device_decode', None),
                  patch.object(self.engine.sampler, 'append', side_effect=AssertionError)):
                return self.generate_stepwise(params)

        self.assertEqual(self.run_on_worker(single_step), expected)

    def generate_stepwise(self, params):
        self.clear_cache()
        request = self.engine.add(self.ids, params)
        self.engine.run()
        return request.out, request.finish_reason

    async def _stream_requests(self):
        api = self.api
        expected, _ = self.reference
        api.start()
        for cancel in (False, True):
            await api.call(self.clear_cache)
            starts = self.device.starts
            request = api.submit(self.ids, self.params)
            stream = api.stream(request)
            # The first token is emitted in prefill. The second crosses the first decode completion fence.
            tokens = [await anext(stream), await anext(stream)]
            self.assertEqual(request.cached_tokens, 0)
            self.assertGreater(self.device.starts, starts)
            self.assertFalse(request.done)
            if cancel:
                api.abort(request)
            else:
                other = api.submit(self.ids[:64], replace(self.params, max_new_tokens=1))
                result = [t async for t in api.stream(other)]
                self.assertEqual(len(result), 1)
                self.assertEqual(result, other.out)
                self.assertFalse(request.done)
            tokens.extend([t async for t in stream])
            self.assertEqual(tokens, request.out)
            self.assertEqual(tokens, expected[:len(tokens)])
            if cancel:
                self.assertEqual(request.finish_reason, 'abort')
                self.assertLess(len(tokens), len(expected))
            else:
                self.assertEqual((tokens, request.finish_reason), self.reference)
                self.assertGreaterEqual(self.device.starts - starts, 2)
        await api.call(self.clear_cache)
        followup = api.submit(self.ids, replace(self.params, max_new_tokens=8))
        self.assertEqual([t async for t in api.stream(followup)], expected[:8])
        self.assertEqual(followup.finish_reason, 'length')
        while api.busy:
            await asyncio.sleep(.001)
        self.assertIsNone(api.error)
        self.assertIsNone(self.device.on_output)
        self.assertEqual(len(self.engine.slots.free), self.engine.max_num_seqs)


class SnowRTDecodeTests(_EngineFixture, unittest.TestCase):
    speculative = False

    def test_cached_prefix_matches_host_with_same_prefill_split(self):
        if self.engine.cache is None:
            self.skipTest('prefix cache disabled')

        def compare():
            self.generate(replace(self.params, max_new_tokens=1), host=True)
            results = []
            for path in (None, self.device):
                with patch.object(self.engine, 'device_decode', path):
                    request = self.engine.add(self.ids, self.params)
                    self.engine.run()
                    results.append((request.cached_tokens, request.out, request.finish_reason))
            return results

        starts = self.device.starts
        host, device = self.run_on_worker(compare)
        self.assertGreater(host[0], 0)
        self.assertEqual(device, host)
        self.assertEqual(self.device.starts - starts, 1)

    def test_host_parity_with_slow_consumer_and_stop_tokens(self):
        expected, finish = self.reference
        self.assertEqual((len(expected), finish), (self.params.max_new_tokens, 'length'))
        prefixes = []

        def consume(request):
            prefixes.append(request.out.copy())
            if len(prefixes) == 1:
                time.sleep(.15)

        starts, steps = self.device.starts, self.device.steps
        launches = self.device.stats()['device_decode_host_launches']
        actual = self.run_on_worker(lambda: self.generate(self.params, on_output=consume))
        self.assertEqual(actual, self.reference)
        self.assertEqual(self.device.starts - starts, 1)
        self.assertEqual(self.device.steps - steps, len(expected) - 1)
        stats = self.device.stats()
        level = ('hip', 'snowrt_host', 'snowrt_device').index(st.cuda.graph_backend())
        self.assertEqual(stats['device_decode_level'], level)
        self.assertEqual(stats['device_decode_backend'], st.cuda.graph_backend())
        self.assertEqual(stats['device_decode_host_launches'] - launches, len(expected) - 1 if level < 2 else 0)
        self.assertEqual(prefixes[-1], expected)
        previous = 1
        for prefix in prefixes:
            self.assertGreater(len(prefix), previous)
            self.assertEqual(prefix, expected[:len(prefix)])
            previous = len(prefix)

        eos = next(token for token in expected[5:] if token not in expected[:5])
        stopped = expected[:expected.index(eos) + 1], 'stop'
        with patch.object(self.engine.sampler, 'stop_token_ids', set(self.engine.stop_token_ids) | {eos}):
            self.assertEqual(self.run_on_worker(lambda: self.generate(self.params)), stopped)
        custom = replace(self.params, stop_token_ids=(eos,))
        self.assertEqual(self.run_on_worker(lambda: self.generate(custom)), stopped)

    def test_interrupt_resume_preserves_penalties_and_kv(self):
        params = replace(self.params, presence_penalty=1.5)
        expected = self.run_on_worker(lambda: self.generate(params, host=True))
        starts, steps = self.device.starts, self.device.steps

        def decode():
            self.clear_cache()
            request = self.engine.add(self.ids, params)
            with patch.object(self.device, 'on_output', lambda r: True):
                while self.device.starts == starts and not request.done:
                    self.engine.step()
            self.assertFalse(request.done)
            self.assertEqual(request.out, expected[0][:len(request.out)])
            keep = ops.kv_blocks_for(request.num_cached, self.engine.runner.block_size)
            self.assertEqual(len(request.blocks), keep)
            self.engine.run()
            return request.out, request.finish_reason

        self.assertEqual(self.run_on_worker(decode), expected)
        self.assertEqual(self.device.starts - starts, 2)
        self.assertEqual(self.device.steps - steps, len(expected[0]) - 1)

    def test_seeded_sampling_matches_host_and_consumes_only_emitted_draws(self):
        greedy, _ = self.reference
        stop = next(token for token in greedy[5:] if token not in greedy[:5])
        cases = (replace(self.params, temperature=.8, top_k=20, top_p=.9,
                         frequency_penalty=.1, repetition_penalty=1.03),
                 replace(self.params, temperature=.8, top_k=1, stop_token_ids=(stop,)))

        def sample(params, host):
            rng = self.engine.sampler.rng
            rng.manual_seed(123)
            tokens, reason = self.generate(params, host=host)
            return tokens, reason, rng.get_offset()

        for params in cases:
            with self.subTest(top_k=params.top_k):
                reference = self.run_on_worker(lambda: sample(params, True))
                starts, steps = self.device.starts, self.device.steps
                actual = self.run_on_worker(lambda: sample(params, False))
                self.assertEqual(actual, reference)
                tokens, reason, offset = actual
                self.assertEqual(self.device.starts - starts, 1)
                self.assertEqual(self.device.steps - steps, len(tokens) - 1)
                self.assertEqual(offset, len(tokens))
                if params.top_k == 1:
                    self.assertEqual(reason, 'stop')
                    self.assertEqual(tokens, greedy[:greedy.index(stop) + 1])


class SnowRTAdaptiveTests(_EngineFixture, unittest.TestCase):
    speculative = True

    def _tool_sample(self, ids, fmt, *, host=False, stream=False, params=None):
        def generate():
            self.clear_cache()
            with (patch.object(self.engine, 'device_decode', None if host else self.device),
                  patch.object(self.device, 'on_output', (lambda r: False) if stream else None)):
                r = self.engine.add(ids, params or self.params, tool_draft=fmt)
                self.engine.run()
            return r.out, r.finish_reason, self.engine.spec.tool_stats(r)
        return self.run_on_worker(generate)

    def test_joint_replay_matches_separate_graphs_and_device_loop(self):
        spec = self.engine.spec
        params = replace(self.params, presence_penalty=spec.state.graph_presence)
        with patch.object(spec, 'greedy_io', None):
            reference = self.run_on_worker(lambda: self.generate(params, host=True))
        before = spec.joint_replays
        self.assertEqual(self.run_on_worker(lambda: self.generate(params, host=True)), reference)
        self.assertGreater(spec.joint_replays, before)
        starts = self.device.starts
        self.assertEqual(self.run_on_worker(lambda: self.generate(params)), reference)
        self.assertEqual(self.device.starts, starts + 1)

    def test_auto_tool_draft(self):
        if not self.engine.mtp_tool_draft:
            self.skipTest('requires tool drafting')
        tok = self.state.tokenizer
        tools = [dict(type='function', function=dict(name='get_weather',
                 description='Get current weather for a city', parameters=dict(
                     type='object', properties=dict(city=dict(type='string')), required=['city'])))]
        fmt = self.engine.tool_format(tok, tools, self.engine.stop_token_ids)
        self.assertIsInstance(fmt, MtpToolFormat)
        for prompt in ('First say "I will check the weather for you now." Then call get_weather for Paris.',
                       'Call get_weather for Tokyo.', 'Do not call any tool. Count from one to ten.'):
            inputs = tok.apply_chat_template([dict(role='user', content=prompt)], tools=tools, tokenize=True,
                                              add_generation_prompt=True, thinking=False, enable_thinking=False)
            ids = list(inputs['input_ids'] if hasattr(inputs, 'keys') else inputs)
            reference = self._tool_sample(ids, fmt, host=True)
            starts, yields = self.device.starts, self.device.tool_yields
            result = self._tool_sample(ids, fmt, stream=True)
            self.assertEqual(result, reference)
            tokens, _, stats = result
            if fmt.opening in tokens:
                self.assertGreater(stats['verified'], 0)
                self.assertEqual(self.device.tool_yields - yields, int(tokens[0] != fmt.opening))
            else:
                self.assertEqual(self.device.tool_yields, yields)
                self.assertEqual(self.device.starts - starts, 1)

    def test_tool_boundary_resume_and_stop_priority(self):
        if not self.engine.mtp_tool_draft:
            self.skipTest('requires tool drafting')
        # Use a known continuation as the header so the model also generates text after the closing token.
        tokens, _ = self.reference
        i = next(i for i in range(3, len(tokens)-21) if tokens.count(tokens[i]) == 1)
        j = next(j for j in range(i+10, len(tokens)-5) if tokens[j] not in tokens[i:j])
        fmt = MtpToolFormat(self.state.tokenizer, tokens[i], tokens[j], self.engine.stop_token_ids,
                            ((tuple(tokens[i+1:j]), 'test'),), {'test': {}}, {'test': frozenset()},
                            (tokens[j],), (), 0)
        expected = self._tool_sample(self.ids, fmt, host=True)
        starts, yields = self.device.starts, self.device.tool_yields
        actual = self._tool_sample(self.ids, fmt)
        self.assertEqual(actual, expected)
        self.assertGreater(actual[2]['accepted'], 0)
        self.assertEqual(self.device.tool_yields - yields, 1)
        self.assertEqual(self.device.starts - starts, 2)
        params = replace(self.params, stop_token_ids=(fmt.opening,))
        stopped = self._tool_sample(self.ids, fmt, params=params, stream=True)
        self.assertEqual(stopped[:2], (tokens[:i+1], 'stop'))
        self.assertEqual(self.device.tool_yields - yields, 1)

    def test_stopping_inside_accepted_prefix(self):
        expected, _ = self.reference
        token = next(t for t in expected[5:] if t not in expected[:5])
        params = replace(self.params, stop_token_ids=(token,))
        result = self.run_on_worker(lambda: self.generate(params))
        self.assertEqual(result, (expected[:expected.index(token)+1], 'stop'))

    def test_lookup_and_variable_draft_depth(self):
        prompts = (
            'Copy the entire following passage verbatim. Output only the passage, exactly as provided.\n\n'
            + self.text[:900],
            'List the numbers 1 to 100, separated by commas. Output only the list, starting with 1, 2, 3.',
        )
        params = replace(self.params, max_new_tokens=116)
        spec = self.engine.spec
        extensions, hits = self.device.extensions, self.device.hits

        def sample(ids, *, host=False, interrupt=False):
            self.clear_cache()
            before = spec.verify_hist.copy()
            accepted = spec.accept_hist.copy()
            with patch.object(self.engine.sampler, 'commit', None if host else self.engine.sampler.commit), patch.object(
                    self.engine, 'device_decode', None if host else self.device), patch.object(
                    self.device, 'on_output', (lambda r: interrupt and len(r.out) >= 8 and
                                              self.device.starts == starts+1)):
                request = self.engine.add(ids, params)
                self.engine.run()
            verified = [x-y for x, y in zip(spec.verify_hist, before)]
            kept = [x-(accepted[i] if i < len(accepted) else 0) for i, x in enumerate(spec.accept_hist)]
            return request.out, request.finish_reason, verified, kept

        for content in prompts:
            inputs = self.state.tokenizer.apply_chat_template(
                [dict(role='user', content=content)], tokenize=True, add_generation_prompt=True,
                thinking=False, enable_thinking=False, tools=None)
            ids = list(inputs['input_ids'] if hasattr(inputs, 'keys') else inputs)
            starts = self.device.starts
            expected = self.run_on_worker(lambda: sample(ids, host=True))
            self.assertEqual(self.run_on_worker(lambda: sample(ids)), expected)
            self.assertEqual(self.device.starts - starts, 1)
            starts = self.device.starts
            self.assertEqual(self.run_on_worker(lambda: sample(ids, interrupt=True)), expected)
            self.assertEqual(self.device.starts - starts, 2)
        self.assertGreater(self.device.hits, hits)
        self.assertGreater(self.device.extensions, extensions)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--plan']:
        os.environ['SNOWLLM_SNOWRT_DECODE_PLAN'] = sys.argv[2]
        del sys.argv[1:3]
    unittest.main()
