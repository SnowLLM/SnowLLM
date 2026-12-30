# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image

from snowllm import tensor as st

from snowllm.models.deepseek_v4.vision import DeepSeekV41ClipVision, DeepSeekV41Vision
from snowllm.models.gemma4.vision import Gemma4Vision
from snowllm.models.glm5_next.vision import Glm5NextVision

import _tensor_reference as reference
from _test_tags import tags


TEST_TAGS = ('gpu', 'unit', 'numerical')


class VisionBudgetTest(unittest.TestCase):
    def test_merged_grid_and_special_tokens(self):
        for cls, h, w, rows, cols, tokens in (
            (Glm5NextVision, 4, 6, 2, 3, 6),
            (DeepSeekV41Vision, 4, 7, 2, 3, 10),
            (Gemma4Vision, 6, 9, 2, 3, 6),
        ):
            tower = object.__new__(cls)
            grid = tower.grid(h, w)
            self.assertEqual((grid.rows, grid.cols, grid.tokens), (rows, cols, tokens))
            self.assertEqual((grid.patches, grid.cells), (h * w, rows * cols))
            tower.max_tokens = 32
            maximum = tower.maximum_grid(tokens + 1)
            self.assertEqual(maximum.tokens, tokens)
            self.assertGreaterEqual(maximum.patches, grid.patches)

    def test_clip_projection_layout_and_qk_norm(self):
        name = 'v.patch_embd.weight'
        a, b = st.arange(48, dtype=st.float32).reshape(2, 2, 3, 2, 2)
        rd = SimpleNamespace(tensor={name: a, name + '.1': b}.__getitem__)
        for cls, expected, norms in (
            (Glm5NextVision, st.stack((a, b), dim=2), ('attn_q_norm.weight', 'attn_k_norm.weight')),
            (DeepSeekV41ClipVision, a, ()),
        ):
            self.assertTrue(reference.equal(cls.read_projection(rd, 'v.patch_embd'), expected.flatten(1)))
            block = object.__new__(cls).load_block(SimpleNamespace(tensor=str), str, '')
            self.assertEqual(block.qk_norm, norms)
            self.assertEqual(block.proj, 'attn_out')

    def test_norm_gelu_plans_scratch_and_rounds_before_activation(self):
        from snowllm import ops
        normal = reference.normal_factory(26)
        x, gamma, beta = (normal(shape, dtype=st.bfloat16) for shape in ((5, 128), (128,), (128,)))
        centered = x.float() - x.float().mean(dim=1, keepdim=True)
        scale = (centered.square().mean(dim=1, keepdim=True) + 1e-5).rsqrt()
        expected = st.gelu((centered * scale * gamma + beta).bfloat16())
        x, gamma, beta = (t.cuda() for t in (x, gamma, beta))
        arena = ops.Arena()

        def forward():
            z = arena.copy(x)
            return ops.vision_norm_gelu(z, (gamma, beta), arena.like(z), arena=arena)

        out = arena.execute(('norm_gelu',), len(x), forward)
        reference.assert_close(out, expected)

    def test_request_batches_and_releases_host_storage(self):
        from snowllm import capacity
        tower = object.__new__(Glm5NextVision)
        tower.patch_size, tower.min_tokens, tower.max_tokens = 14, 1, 3
        images = [Image.new('RGB', (width, 20), (color, 0, 0))
                  for width, color in ((20, 10), (40, 20), (20, 30))]
        grids = [tower.grid(*tower.image_grid(im)) for im in images]
        expected = [tower.patches(im, grid.height, grid.width) for im, grid in zip(images, grids)]
        before = capacity._host_reserved
        pixels = st.empty(tower.maximum_grid(32).patches, tower.patch_width, dtype=tower.pixel_dtype)
        for workspace in (None, SimpleNamespace(pixels=pixels)):
            tower.workspace = workspace
            batches = []
            pending = iter(expected)

            def encode(batch):
                batches.append(len(batch))
                for patches, _, _, out in batch:
                    self.assertTrue(reference.equal(patches, next(pending)))
                    out.fill_(len(batches))

            tower.encode_images = encode
            output = st.empty(4, 1, dtype=st.float32)
            tower._encode_request(images, grids, output)
            self.assertEqual(batches, [2, 1])
            self.assertEqual(output.flatten().tolist(), [1, 1, 1, 2])
            self.assertEqual(before, capacity._host_reserved)
        tower.workspace = None
        tower.patches = Mock(side_effect=[expected[0], ValueError('interrupted')])
        with self.assertRaisesRegex(ValueError, 'interrupted'):
            tower._encode_request(images, grids, output)
        self.assertEqual(before, capacity._host_reserved)

    def workspace_tower(self, cls):
        tower = object.__new__(cls)
        tower.max_images, tower.min_tokens, tower.max_tokens = 2, 1, 12
        tower.patch_size, tower.out_hidden, tower.theta = 14, 64, 10000.
        tower._budgets, tower.streamed = {}, True
        tower.encode = lambda *args, **kwargs: 4096
        return tower

    @tags('hip_shim', 'planner')
    def test_workspace_host_buffers_do_not_enter_device_plan(self):
        from snowllm import ops
        for cls in (DeepSeekV41Vision, Glm5NextVision, Gemma4Vision):
            tower = self.workspace_tower(cls)
            with ops.dry_load() as dry:
                plan = tower.plan_workspace(32, 1)
                self.assertEqual(dry.device_sizes(), ())
            self.assertEqual(plan.host_bytes, tower.workspace_host_bytes(32, 1))
            self.assertEqual(sum(plan.device_sizes), tower.request_bytes(32, 1))

    def test_workspace_reserves_reader_and_keeps_output_views_live(self):
        import gc
        gc.collect()
        from snowllm import capacity, ops
        for cls in (DeepSeekV41Vision, Glm5NextVision, Gemma4Vision):
            tower = self.workspace_tower(cls)
            before = capacity._host_reserved
            amount = tower.workspace_host_bytes(32, 1)
            plan = tower.plan_workspace(32, 1)
            self.assertEqual(before, capacity._host_reserved)
            ws = tower.reserve_workspace(32, 1)
            self.assertEqual(plan.mapped_bytes, ws.reader._io_bytes)
            self.assertGreater(amount, plan.mapped_bytes)
            self.assertEqual(before+amount, capacity._host_reserved)
            h = w = tower.merge*2
            image = Image.frombytes("RGB", (32, 32), bytes(range(256))*12)
            expected = tower.patches(image, h, w)
            result = tower.patches(image, h, w, out=ws.pixels[:h*w])
            self.assertTrue(reference.equal(expected, result))
            del result
            xy = cls is Gemma4Vision
            coords, tables = ws.rope(tower, h, w, xy=xy)
            y, x = st.meshgrid(st.arange(h), st.arange(w), indexing='ij')
            pos = st.stack((x, y) if xy else (y, x), dim=-1)
            expected = pos if xy else tower.patch_coordinates(pos)
            ref = ops.vision_rope_table(expected.reshape(-1, 2), ws.inv)
            for actual, want in zip(tables, ref):
                reference.assert_close(actual, want)
            owner = ws.acquire(4)
            view = owner[1:]
            del owner
            with self.assertRaisesRegex(ValueError, 'in use'):
                ws.acquire(1)
            del view
            self.assertEqual(ws.acquire(1).shape, (1, 64))
            with self.assertRaisesRegex(ValueError, 'context'):
                ws.acquire(25)
            ws.close()
            del tables, actual, coords, ws, tower
            self.assertEqual(before, capacity._host_reserved)

    def test_encoding_peak_and_embeddings_across_slots(self):
        for tower_cls, merge, columns, channels, dtype in (
            (Glm5NextVision, 2, 12, 6, st.float32), (DeepSeekV41Vision, 3, 9, 3, st.bfloat16)
        ):
            with self.subTest(tower=tower_cls.__name__):
                tower = object.__new__(tower_cls)
                tower.max_images, tower.min_tokens, tower.max_tokens = 2, 4, 12
                tower.patch_size, tower.out_hidden = 14, 64
                tower._budgets = {}
                tower.encode = Mock(return_value=9000)
                expected = 9000 + 3 * 24 * 64 * 2
                self.assertEqual(tower.request_bytes(32, 3), expected)
                pixels, h, w, output = tower.encode.call_args.args
                self.assertEqual((h, w), (merge, columns * merge))
                self.assertEqual(pixels.shape, (h * w, 14**2 * channels))
                self.assertEqual(pixels.dtype, dtype)
                self.assertEqual(output.shape, (12, 64))
                self.assertTrue(tower.encode.call_args.kwargs['estimate'])
                self.assertEqual(tower.request_bytes(32, 3), expected)
                tower.encode.assert_called_once()
                self.assertEqual(tower.request_bytes(8, 1), 9000 + 7 * 64 * 2)
                self.assertEqual(tower.request_bytes(4, 1), 0)
                tower.max_images = 0
                self.assertEqual(tower.request_bytes(32, 3), 0)

    def test_image_layout_matches_token_count(self):
        image = st.arange(4, dtype=st.bfloat16, device="cuda").reshape(4, 1)
        for tower_cls, expected in (
            (Glm5NextVision, [0, 1, 2, 3]),
            (DeepSeekV41Vision, [-1, 0, 1, -2, 2, 3, -2, -3]),
        ):
            with self.subTest(tower=tower_cls.__name__):
                tower = object.__new__(tower_cls)
                tower.out_hidden = 1
                if tower_cls is DeepSeekV41Vision:
                    tower.start, tower.newline, tower.end = (st.tensor([n], dtype=image.dtype, device=image.device) for n in (-1, -2, -3))
                out = st.empty(tower.token_count(2, 2), 1, device=image.device, dtype=image.dtype)
                tower.write_image(out, image, 2, 2)
                self.assertEqual(out.flatten().tolist(), expected)


if __name__ == "__main__":
    unittest.main()
