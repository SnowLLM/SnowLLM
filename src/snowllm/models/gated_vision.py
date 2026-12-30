# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import threading
import weakref
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict, TypeVar, cast, overload

from snowllm import tensor as st

from .. import ops, snow
from ..capacity import release_host, reserve_host
from ..errors import SnowLLMError
from ..ops.allocation import add_into, copy_into, result_tensor
from ..ops.mlp import swiglu
from ..ops.norm import rmsnorm_rows
from .vision_layers import VisionLinear, check_vision_room, execute_vision

_R = TypeVar("_R")

if TYPE_CHECKING:
    from PIL import Image
    from transformers import PreTrainedTokenizerBase
    from typing_extensions import Unpack

    from ..checkpoint.gguf.source import GGUFReader
    from ..checkpoint.vision_cache import VisionWeightCache
    from .vision_layers import TowerLinear

    class _Template(Protocol):
        def __call__(self, messages: list[dict], **kwargs: object) -> dict[str, list[int]]: ...

    class VisionOptions(TypedDict, total=False):
        max_images: int
        budgets: dict[tuple[int, int, int], int] | None
        weights: VisionWeightCache | None

    class VisionTarget(Protocol):
        visual: GatedVisionTower
        multimodal_type: str


@dataclass(frozen=True)
class ImageGrid:
    height: int
    width: int
    rows: int
    cols: int
    tokens: int

    @property
    def patches(self) -> int:
        return self.height * self.width

    @property
    def cells(self) -> int:
        return self.rows * self.cols


@dataclass
class GatedVisionBlock:
    attn_norm: st.Tensor
    qkv: TowerLinear
    proj: TowerLinear
    qk_norm: tuple
    ffn_norm: st.Tensor
    gate: TowerLinear
    up: TowerLinear
    down: TowerLinear

    def forward(self, a: ops.Arena, x: st.Tensor, cos: st.Tensor, sin: st.Tensor, cu: st.Tensor, eps: float,
                limit: float, *, round_before_weight: bool) -> st.Tensor:
        rows, width = x.shape
        with a.frame():
            norm = rmsnorm_rows(x, self.attn_norm, eps=eps, round_before_weight=round_before_weight, arena=a)
            qkv = self.qkv.forward(norm, arena=a)
            for part, gamma in zip(qkv.split(width, dim=1), self.qk_norm):
                dense = a.dense(part).view(-1, 64)
                rmsnorm_rows(dense, gamma, out=dense, eps=eps, round_before_weight=True)
                copy_into(part, dense.view(rows, width))
            attn = ops.vision_attention(qkv, cos, sin, cu, num_heads=width // 64, head_dim=64, arena=a)
            projected = self.proj.forward(attn, out=norm, arena=a)
            add_into(x, x, projected)
        with a.frame():
            norm = rmsnorm_rows(x, self.ffn_norm, eps=eps, round_before_weight=round_before_weight, arena=a)
            projected = gated_projection(a, norm, self.gate, self.up, self.down, limit, out=norm)
            add_into(x, x, projected)
        return x


def gated_projection(a: ops.Arena, x: st.Tensor, gate: TowerLinear, up: TowerLinear, down: TowerLinear,
                     limit: float, out: st.Tensor | None = None) -> st.Tensor:
    out = result_tensor(out, x, x.shape[0], down.n, arena=a)
    with a.frame():
        g = gate.forward(x, arena=a)
        u = up.forward(x, arena=a)
        hidden = swiglu(g, u, out=g, limit=limit, round_silu=True)
        return down.forward(hidden, out=out, arena=a)


class VisionWorkspace:
    reader_shape = (1, 1 << 20, 2)

    def __init__(self, tower: GatedVisionTower, context: int, slots: int, *, measure: bool) -> None:
        from ..checkpoint.reader import FileReader, host_buffer
        self.host_bytes = 0
        self.mapped_bytes = 0
        self.reader = None
        self.context = context
        self.limit = 0
        self.device_sizes = ()
        total = tower.request_bytes(context, slots)
        if not total:
            return
        rows = tower.maximum_grid(context).patches
        self.limit = tower.output_limit(context)
        width = tower.patch_width
        def host(n: int, dtype: st.dtype) -> st.Tensor:
            size = n * dtype.itemsize
            self.host_bytes += size
            if measure:
                return st.empty(n, device='meta_cpu', dtype=dtype)
            return st.frombuffer(host_buffer(size), dtype=dtype)
        self.pixels = host(rows * width, tower.pixel_dtype)
        self.coords = host(rows * 2, st.int64)
        self.axis = host(rows, st.int64)
        self.inv = host(tower.rope_dim // 4, st.float32)
        self.angles = host(rows * tower.rope_dim, st.float32)
        self.cos = host(rows * tower.rope_dim, st.float32)
        self.sin = host(rows * tower.rope_dim, st.float32)
        self.boundaries = host(tower.max_images+1, st.int32)
        if tower.streamed:
            depth, chunk, count = self.reader_shape
            self.mapped_bytes = chunk * count
            self.host_bytes += self.mapped_bytes
            if not measure:
                self.reader = FileReader(depth, chunk, count)
        output_bytes = slots * self.limit * tower.out_hidden * st.bfloat16.itemsize
        self.device_sizes = (output_bytes, total - output_bytes)
        if measure:
            return
        self.pixels = self.pixels.view(rows, width)
        snow.arange(rows, out=self.axis)
        ops.direct_inv_freq(tower.theta, tower.rope_dim // 2, out=self.inv)
        self.outputs = snow.empty((slots, self.limit, tower.out_hidden), device='cuda', dtype=st.bfloat16)
        self.buffer = snow.empty(self.device_sizes[1], dtype=st.uint8, device='cuda')
        self.users: list[weakref.ReferenceType[st.core.Storage] | None] = [None] * slots
        self.lock = threading.Lock()
        self.ready = st.cuda.Event()

    def close(self) -> None:
        if self.reader is not None:
            self.reader.close()

    def acquire(self, tokens: int) -> st.Tensor:
        if tokens > self.limit:
            raise ValueError('image tokens exceed the configured context')
        for i, ref in enumerate(self.users):
            if ref is None or ref() is None:
                # A separate storage handle keeps the slot leased through every output view.
                view = snow.from_dlpack(snow.to_dlpack(self.outputs[i, :tokens]))
                self.users[i] = weakref.ref(view.untyped_storage())
                return view
        raise ValueError('all image request slots are in use')

    def normalize(self, pixels: st.Tensor, out: st.Tensor, *, channels_first: bool) -> st.Tensor:
        h, p, w, _, _ = pixels.shape
        dest = (out.view(h, w, 3, p, p).permute(0, 3, 1, 4, 2) if channels_first
                else out.view(h, w, p, p, 3).transpose(1, 2))
        # Position angles are unused until all images have been normalized.
        count = h*w*p*3
        work = self.angles[:count].view(h, w, p, 3)
        for i in range(p):
            work.copy_(pixels[:, i]).div_(255).sub_(0.5).mul_(2)
            dest[:, i].copy_(work)
        return out

    def rope(self, tower: GatedVisionTower, h: int, w: int, offset: int = 0, *,
             xy: bool = False) -> tuple[st.Tensor, tuple[st.Tensor, st.Tensor]]:
        rows, dim = h*w, tower.rope_dim
        coords = self.coords[:2*rows].view(h, w, 2)
        coords[:, :, int(xy)].copy_(self.axis[:h, None])
        coords[:, :, int(not xy)].copy_(self.axis[None, :w])
        positions = coords if xy else tower.patch_coordinates(coords)
        angles = self.angles[:rows*dim].view(rows, dim)
        half = angles[:, :dim//2]
        st.mul(positions.unsqueeze(-1), self.inv, out=half.view(*positions.shape, -1))
        angles[:, dim//2:].copy_(half)
        cos, sin = (t.view(-1, dim)[offset:offset+rows] for t in (self.cos, self.sin))
        st.cos(angles, out=cos)
        st.sin(angles, out=sin)
        return coords.view(rows, 2), (cos, sin)

    def execute(self, arena: ops.Arena, key: tuple, rows: int, walk: Callable[[], _R]) -> _R:
        def admit(size: int) -> None:
            if size > self.buffer.numel():
                raise ValueError('image encoding exceeds the planned workspace')
        arena.buf, arena.vision_reader = self.buffer, self.reader
        return arena.execute(key, rows, walk, admit=admit)


class GatedVisionTower:
    workspace: VisionWorkspace | None = None
    model_type: str
    merge_key: str
    merger: str
    merge: int
    temporal_planes: int
    pixel_dtype: st.dtype
    min_tokens: int
    max_tokens: int
    round_before_weight: bool
    rope_dim = 64
    qk_norm = False
    group_patches = False

    def plan_workspace(self, context: int, slots: int) -> VisionWorkspace:
        return VisionWorkspace(self, context, slots, measure=True)

    def workspace_host_bytes(self, context: int, slots: int) -> int:
        return self.plan_workspace(context, slots).host_bytes

    def reserve_workspace(self, context: int, slots: int) -> VisionWorkspace:
        self.workspace = VisionWorkspace(self, context, slots, measure=False)
        return self.workspace

    @classmethod
    def attach(cls, model: VisionTarget, rd: GGUFReader, **options: Unpack[VisionOptions]) -> None:
        model.visual = cls(rd, **options)
        model.multimodal_type = cls.model_type

    def __init__(self, rd: GGUFReader, *, max_images: int = 4,
                 budgets: dict[tuple[int, int, int], int] | None = None,
                 weights: VisionWeightCache | None = None) -> None:
        from ..ops.vision import SUPPORTED_HEAD_DIMS

        g = rd.gguf
        self.streamed = weights is not None
        self.max_images = max_images
        self._budgets = {} if budgets is None else budgets
        self.hidden = int(cast(int, g.need('{arch}.vision.embedding_length')))
        heads = int(cast(int, g.need('{arch}.vision.attention.head_count')))
        self.patch_size = int(cast(int, g.need('{arch}.vision.patch_size')))
        merge = int(cast(int, g.need('{arch}.vision.' + self.merge_key)))
        if (self.hidden, heads, self.patch_size, merge) != (1024, 16, 14, self.merge):
            raise SnowLLMError("unsupported vision geometry")
        if 64 not in SUPPORTED_HEAD_DIMS:
            raise SnowLLMError("the loaded native library lacks 64-wide vision attention")
        self.eps = float(cast(float, g.get('clip.vision.attention.layer_norm_epsilon', 1.0e-6)))
        self.limit = float(cast(float, g.get('clip.vision.swiglu_clamp', 0.0)))
        self.theta = float(cast(float, g.get('{arch}.vision.rope.freq_base', 10000.0)))

        def linear(stem: str) -> TowerLinear:
            if weights is not None:
                return weights.linear(rd, stem)
            bias = rd.tensor(stem + '.bias') if stem + '.bias' in g else None
            return VisionLinear.pack(self.read_projection(rd, stem), bias)

        self.patch = linear('v.patch_embd')
        self.blocks = [self.load_block(rd, linear, f'v.blk.{i}.')
                       for i in range(int(cast(int, g.need('{arch}.vision.block_count'))))]
        self.merge_proj = linear(self.merger)
        self.load_projector(rd, linear)

    @staticmethod
    def projection_names(stem: str) -> tuple[str, ...]:
        return (stem,)

    @classmethod
    def read_projection(cls, rd: GGUFReader, stem: str) -> st.Tensor:
        name = stem + '.weight'
        w = rd.tensor(name)
        if stem == 'v.patch_embd' and cls.temporal_planes > 1:
            planes = [w, *(rd.tensor(f'{name}.{i}') for i in range(1, cls.temporal_planes))]
            w = snow.stack(planes, dim=2)
        if stem == cls.merger:
            w = w.reshape(w.shape[0], -1, cls.merge, cls.merge).permute(0, 2, 3, 1)
        return w.reshape(w.shape[0], -1)

    def load_block(self, rd: GGUFReader, linear: Callable[[str], TowerLinear], p: str) -> GatedVisionBlock:
        return GatedVisionBlock(
            rd.tensor(p + 'ln1.weight'), linear(p + 'attn_qkv'), linear(p + 'attn_out'),
            tuple(rd.tensor(p + 'attn_' + v + '_norm.weight') for v in ('q', 'k')) if self.qk_norm else (),
            rd.tensor(p + 'ln2.weight'), linear(p + 'ffn_gate'), linear(p + 'ffn_up'), linear(p + 'ffn_down'),
        )

    def load_projector(self, rd: GGUFReader, linear: Callable[[str], TowerLinear]) -> None:
        self.out_hidden = int(cast(int, rd.gguf.need('clip.vision.projection_dim')))
        self.post = rd.tensor('v.post_ln.weight')

    def patch_coordinates(self, coords: st.Tensor) -> st.Tensor:
        if not self.group_patches:
            return coords
        h, w, _ = coords.shape
        r = self.merge
        return coords.reshape(h // r, r, w // r, r, 2).transpose(1, 2)

    @staticmethod
    def token_count(rows: int, columns: int) -> int:
        return rows * columns

    def write_image(self, out: st.Tensor, image: st.Tensor, gh: int, gw: int) -> None:
        ops.copy_tensor(out, image)

    @property
    def patch_width(self) -> int:
        return self.patch_size**2 * 3 * self.temporal_planes

    def merged_grid(self, h: int, w: int) -> tuple[int, int]:
        return -(-h // self.merge), -(-w // self.merge)

    def grid(self, h: int, w: int) -> ImageGrid:
        rows, cols = self.merged_grid(h, w)
        return ImageGrid(h, w, rows, cols, self.token_count(rows, cols))

    def maximum_grid(self, context: int) -> ImageGrid:
        # A single merged row leaves the most patches after any row separators.
        columns = min(context - 1, self.max_tokens) - self.token_count(1, 0)
        return self.grid(self.merge, columns * self.merge)

    def output_limit(self, context: int) -> int:
        return min(context - 1, self.max_images * self.max_tokens)

    def request_bytes(self, context: int, slots: int) -> int:
        tokens = min(context - 1, self.max_tokens)
        if not self.max_images or tokens < self.min_tokens:
            return 0
        key = (tokens, context, slots)
        if key not in self._budgets:
            grid = self.maximum_grid(context)
            inputs = snow.empty((grid.patches, self.patch_width), device='meta_cpu', dtype=self.pixel_dtype)
            out = snow.empty((grid.tokens, self.out_hidden), device='meta', dtype=st.bfloat16)
            arena_bytes = self.encode(inputs, grid.height, grid.width, out, estimate=True)
            output_bytes = self.output_limit(context) * self.out_hidden * st.bfloat16.itemsize
            self._budgets[key] = arena_bytes + slots * output_bytes
        return self._budgets[key]

    def project(self, a: ops.Arena, x: st.Tensor, offsets: list[int], grids: list[ImageGrid],
                cells: int) -> st.Tensor:
        raise NotImplementedError

    @overload
    def encode(self, patches: st.Tensor, h: int, w: int, out: st.Tensor, *, estimate: Literal[True]) -> int: ...

    @overload
    def encode(self, patches: st.Tensor, h: int, w: int, out: st.Tensor, *,
               estimate: Literal[False] = False) -> st.Tensor | None: ...

    def encode(self, patches: st.Tensor, h: int, w: int, out: st.Tensor, *,
               estimate: bool = False) -> int | st.Tensor | None:
        return self.encode_images([(patches, h, w, out)], estimate=estimate)

    def encode_images(self, images: list[tuple[st.Tensor, int, int, st.Tensor]], *,
                      estimate: bool = False) -> int | None:
        workspace = None if estimate else self.workspace
        device = 'meta_cpu' if estimate else 'cpu'
        inv = workspace.inv if workspace is not None else ops.direct_inv_freq(self.theta, self.rope_dim // 2, device=device)
        offsets = [0]
        tables = []
        grids = [self.grid(h, w) for _, h, w, _ in images]
        cells = sum(grid.cells for grid in grids)
        for grid in grids:
            h, w = grid.height, grid.width
            if workspace is None:
                row, col = st.meshgrid(snow.arange(h, device=device), snow.arange(w, device=device), indexing='ij')
                coords = snow.stack((row, col), dim=-1)
                pair = ops.vision_rope_table(self.patch_coordinates(coords).reshape(-1, 2), inv)
            else:
                _, pair = workspace.rope(self, h, w, offsets[-1])
            tables.append(pair)
            offsets.append(offsets[-1] + grid.patches)
        if workspace is None:
            boundaries = snow.tensor(offsets, dtype=st.int32, device=device)
        else:
            boundaries = workspace.boundaries[:len(offsets)]
            for i, value in enumerate(offsets):
                boundaries[i] = value
        rows = offsets[-1]
        a = ops.Arena()

        def walk() -> None:
            px = a.new(rows, self.patch.k)
            px.zero_()
            for i, (patches, _, _, _) in enumerate(images):
                with a.frame():
                    src = copy_into(a.like(patches), patches)
                    ops.copy_tensor(px[offsets[i]:offsets[i + 1], :src.shape[1]], src)
            x = self.patch.forward(px)
            c, s = (a.new(rows, 64, dtype=st.float32) for _ in range(2))
            for i, (cos, sin) in enumerate(tables):
                copy_into(c[offsets[i]:offsets[i + 1]], cos)
                copy_into(s[offsets[i]:offsets[i + 1]], sin)
            cu = a.new(self.max_images + 1, dtype=st.int32)[:len(offsets)]
            copy_into(cu, boundaries)
            for block in self.blocks:
                x = block.forward(a, x, c, s, cu, self.eps, self.limit, round_before_weight=self.round_before_weight)
            x = rmsnorm_rows(x, self.post, out=x, eps=self.eps, round_before_weight=self.round_before_weight)
            features = self.project(a, x, offsets, grids, cells)
            at = 0
            for (_, _, _, out), grid in zip(images, grids):
                self.write_image(out, features[at:at + grid.cells], grid.rows, grid.cols)
                at += grid.cells

        if estimate:
            a.plan(('vision',), rows, walk, lifetimes='uses')
            return a.planner.high
        if workspace is not None:
            return workspace.execute(a, ('vision',), rows, walk)
        if self.streamed:
            return execute_vision(a, ('vision',), rows, walk, self.streamed)
        from .._platform import release_device_cache
        try:
            a.execute(('vision',), rows, walk, admit=check_vision_room)
        finally:
            a.release()
            release_device_cache()

    def image_grid(self, image: Image.Image, /) -> tuple[int, int]:
        raise NotImplementedError

    def preprocessing_bytes(self, image: Image.Image, w: int, rgb_bytes: int, /) -> int:
        raise NotImplementedError

    def patches(self, image: Image.Image, h: int, w: int, /, *, out: st.Tensor | None = None) -> st.Tensor:
        raise NotImplementedError

    def image_delimiters(self, tokenizer: PreTrainedTokenizerBase) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return (), ()

    def prepare_images(self, tokenizer: PreTrainedTokenizerBase, messages: list[dict], images: list[Image.Image],
                       marker: int | None, **kwargs: object) -> dict:
        if len(images) > self.max_images:
            raise ValueError(f"this model allows up to {self.max_images} images per request")
        grids = [self.grid(*self.image_grid(im)) for im in images]
        apply_template = cast("_Template", tokenizer.apply_chat_template)
        ids = apply_template(
            messages, tokenize=True, return_dict=True, add_generation_prompt=True, **kwargs
        )['input_ids']
        if marker is None or ids.count(marker) != len(images):
            raise ValueError("expected one image placeholder per supplied image")
        total = sum(grid.tokens for grid in grids)
        before, after = self.image_delimiters(tokenizer)
        context = tokenizer.model_max_length
        if self.workspace is not None:
            context = min(context, self.workspace.context)
        if len(ids) + (len(before) + len(after) - 1) * len(images) + total >= context:
            raise ValueError("the text and image tokens fill the model context")
        prompt, indices = [], []
        counts = (grid.tokens for grid in grids)
        for token in ids:
            if token == marker:
                count = next(counts)
                prompt.extend(before)
                indices.extend(range(len(prompt), len(prompt) + count))
                prompt.extend([token] * count)
                prompt.extend(after)
            else:
                prompt.append(token)
        if self.workspace is not None:
            workspace = self.workspace
            if total > workspace.limit:
                raise ValueError('image tokens exceed the configured context')
            with workspace.lock:
                workspace.ready.wait()
                embeds = workspace.acquire(total)
                try:
                    self._encode_request(images, grids, embeds)
                finally:
                    workspace.ready.record()
        else:
            check_vision_room(total * self.out_hidden * st.bfloat16.itemsize)
            norm = self.blocks[0].attn_norm
            embeds = snow.empty(total, self.out_hidden, dtype=norm.dtype, device=norm.device)
            self._encode_request(images, grids, embeds)
        return dict(prompt=prompt, embeds=embeds, embed_rows=indices)

    def _temporary_patches(self, image: Image.Image, grid: ImageGrid, preprocessing: int,
                           storage: ExitStack) -> st.Tensor:
        patch_bytes = grid.patches * self.patch_width * self.pixel_dtype.itemsize
        # The two-axis int64 coordinates coexist with FP32 angles, cosine and sine.
        rope_bytes = ((grid.height + grid.width) * 8 + grid.patches * (2 * 8 + 3 * self.rope_dim * 4)
                      + (self.rope_dim // 4) * 4 + 2 * 4)
        retained = patch_bytes + rope_bytes
        peak = max(preprocessing, retained)
        try:
            reserve_host(peak)
        except SnowLLMError as exc:
            raise ValueError(str(exc)) from exc
        storage.callback(release_host, retained)
        try:
            return self.patches(image, grid.height, grid.width)
        finally:
            release_host(peak - retained)

    def _encode_request(self, images: list[Image.Image], grids: list[ImageGrid], embeds: st.Tensor) -> None:
        from ..capacity import check_host
        workspace = self.workspace
        preprocessing = [self.preprocessing_bytes(im, grid.width, grid.patches * self.patch_size**2 * 3)
                         for im, grid in zip(images, grids)]
        if workspace is not None:
            try:
                check_host(max(preprocessing, default=0), ops.host_pinned_bytes(), mapped=False)
            except SnowLLMError as exc:
                raise ValueError(str(exc)) from exc
        batch = []
        used = offset = tokens = 0
        with ExitStack() as storage:
            for im, grid, peak in zip(images, grids, preprocessing):
                if batch and tokens + grid.tokens > self.max_tokens:
                    self.encode_images(batch)
                    batch.clear()
                    storage.close()
                    used = tokens = 0
                if workspace is None:
                    pixels = self._temporary_patches(im, grid, peak, storage)
                else:
                    if used + grid.patches > workspace.pixels.shape[0]:
                        raise ValueError('image grid exceeds the planned workspace')
                    pixels = workspace.pixels[used:used + grid.patches]
                    self.patches(im, grid.height, grid.width, out=pixels)
                batch.append((pixels, grid.height, grid.width, embeds[offset:offset + grid.tokens]))
                del pixels
                offset += grid.tokens
                used += grid.patches
                tokens += grid.tokens
            if batch:
                self.encode_images(batch)
