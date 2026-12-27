# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, TypedDict, cast

import numpy as np
from PIL import Image

from snowllm import tensor as st

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from transformers import PreTrainedTokenizerBase

    from ..gated_vision import _Template
    from .model import InklingTextModel

    AxisWeights = tuple[NDArray[np.int32], NDArray[np.float32] | NDArray[np.float64]]

    class ImagePrompt(TypedDict):
        prompt: list[int]
        embeds: st.Tensor
        embed_rows: list[int]


def vision_metadata(images: Sequence[tuple[st.Tensor, int, int]], side: int,
                    merge: int) -> tuple[st.Tensor, st.Tensor, st.Tensor]:
    count = sum(h * w for _, h, w in images) * merge**2
    positions = np.empty((count, 2), dtype=np.int64)
    corners = np.empty((4, count), dtype=np.int32)
    weights = np.empty((4, count), dtype=np.float32)

    def axis(ids: NDArray[np.int32], length: int) -> tuple[AxisWeights, AxisWeights]:
        coord = (ids.astype(np.float32) + .5) * side / length - .5
        base = np.floor(coord)
        frac = coord - base
        return (base.clip(0, side - 1).astype(np.int32), 1 - frac), (
            (base + 1).clip(0, side - 1).astype(np.int32), frac)

    start = 0
    for _, h, w in images:
        row, col, dy, dx = np.indices((h, w, merge, merge), dtype=np.int32).reshape(4, -1)
        y, x = row * merge + dy, col * merge + dx
        region = slice(start, start + len(y))
        positions[region, 0], positions[region, 1] = x + 1, y + 1
        rows, cols = axis(y, h * merge), axis(x, w * merge)
        for i, (r, rw) in enumerate(rows):
            for j, (c, cw) in enumerate(cols):
                corners[i * 2 + j, region] = r * side + c
                weights[i * 2 + j, region] = rw * cw
        start = region.stop
    return st.from_numpy(positions), st.from_numpy(corners), st.from_numpy(weights)


def patches(image: Image.Image, rows: int, cols: int, patch: int, merge: int) -> st.Tensor:
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        y = np.arange(image.height)[:, None] // 8
        x = np.arange(image.width)[None, :] // 8
        board = ((x + y) % 2 * -51 + 204).astype(np.uint8)
        rgb = Image.composite(rgba.convert("RGB"), Image.fromarray(board).convert("RGB"), rgba.getchannel("A"))
    else:
        rgb = image.convert("RGB")
    canvas = np.full((rows * merge * patch, cols * merge * patch, 3), -1., dtype=np.float32)
    canvas[:image.height, :image.width] = np.asarray(rgb)
    canvas *= 2 / 255
    canvas -= 1
    blocks = canvas.astype(st.bfloat16).reshape(rows, merge, patch, cols, merge, patch, 3)
    return st.from_numpy(blocks.transpose(0, 3, 1, 4, 6, 2, 5).reshape(-1, 3 * patch * patch))


def prepare(model: InklingTextModel, tokenizer: PreTrainedTokenizerBase, messages: list[dict[str, object]],
            images: Sequence[Image.Image], **kwargs: object) -> ImagePrompt:
    tower = model.visual
    unit = tower.patch_size * tower.merge
    grids = [((im.height + unit - 1) // unit, (im.width + unit - 1) // unit) for im in images]
    apply_template = cast("_Template", tokenizer.apply_chat_template)
    ids = apply_template(
        messages, tokenize=True, return_dict=True, add_generation_prompt=True, **kwargs)["input_ids"]
    marker = model.image_token_id
    if marker is None or ids.count(marker) != len(images):
        raise ValueError("Inkling requires one image placeholder per supplied image")
    count = sum(h * w for h, w in grids)
    if len(ids) + count - len(images) >= tokenizer.model_max_length:
        raise ValueError("the text and image tokens fill the model context")

    prompt, embed_rows = [], []
    sizes = iter(h * w for h, w in grids)
    for token in ids:
        if token == marker:
            n = next(sizes)
            embed_rows.extend(range(len(prompt), len(prompt) + n))
            prompt.extend([marker] * n)
        else:
            prompt.append(token)
    if getattr(tower, 'streamed', False):
        embeds = tower.forward_images([(patches(im, h, w, tower.patch_size, tower.merge), h, w)
                                       for im, (h, w) in zip(images, grids)])
        return {"prompt": prompt, "embeds": embeds, "embed_rows": embed_rows}
    embeds = tower.allocate_output(count)
    offset = 0
    for image, (h, w) in zip(images, grids):
        features = patches(image, h, w, tower.patch_size, tower.merge)
        tower.forward(features, h, w, embeds[offset:offset + h * w])
        offset += h * w
    return {"prompt": prompt, "embeds": embeds, "embed_rows": embed_rows}
