# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the HuggingFace transformers project

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np

from snowllm import tensor as st

from ...checkpoint.gguf.minicpmv import SPECIAL_TOKENS
from ...errors import SnowLLMError
from ..multimodal import image_rows, upload_positions

if TYPE_CHECKING:
    from PIL import Image
    from transformers import BatchEncoding, PreTrainedTokenizerBase
    from transformers.models.minicpmv4_6.image_processing_pil_minicpmv4_6 import (
        MiniCPMV4_6ImageProcessorPil,
    )

    from .vision import MiniCPMVision

    TemplateOutput = str | list[int] | list[str] | list[list[int]] | BatchEncoding

    class _MiniCPMModel(Protocol):
        visual: MiniCPMVision
        vision_config: dict
        multimodal_config: dict
        image_token_id: int


@dataclass
class MiniCPMImageProcessor:
    tokenizer: PreTrainedTokenizerBase
    image_processor: MiniCPMV4_6ImageProcessorPil

    def apply_chat_template(self, *args: object, **kwargs: object) -> TemplateOutput:
        template: Callable[..., TemplateOutput] = self.tokenizer.apply_chat_template
        return template(*args, **kwargs)

    def __call__(self, *, text: list[str], images: Sequence[Image.Image] | None, return_tensors: str,
                 downsample_mode: str | None = None, **kwargs: object) -> Mapping[str, np.ndarray]:
        if not images:
            return self.tokenizer(text, return_tensors=return_tensors)
        tokens = {k: getattr(self.tokenizer, k, None) or v for k, v in SPECIAL_TOKENS.items()}
        pad = tokens['image_token']
        parts = text[0].split(pad)
        if len(parts) != len(images) + 1:
            raise ValueError("MiniCPM requires one image placeholder per image")
        encode = cast("Callable[..., Mapping[str, np.ndarray]]", self.image_processor)
        enc = encode(images, return_tensors="np", **kwargs)
        divisor = 4 if downsample_mode == "4x" else 16
        counts = iter((enc["target_sizes"].prod(-1) // divisor).tolist())

        def crop(kind: str) -> str:
            return tokens[kind + '_start_token'] + pad * next(counts) + tokens[kind + '_end_token']

        prompt = [parts[0]]
        for i, (h, w) in enumerate(enc["grids"]):
            if self.image_processor.use_image_id:
                prompt.extend((tokens['image_id_start_token'], str(i), tokens['image_id_end_token']))
            prompt.append(crop('image'))
            prompt.append("\n".join("".join(crop('slice') for _ in range(w)) for _ in range(h)))
            prompt.append(parts[i+1])
        ids = self.tokenizer(["".join(prompt)], return_tensors="np")["input_ids"]
        return dict(input_ids=ids, pixel_values=enc["pixel_values"], target_sizes=enc["target_sizes"],
                    mm_token_type_ids=ids == self.tokenizer.convert_tokens_to_ids(pad))


def processor(tok: PreTrainedTokenizerBase, cfg: dict, *, root: str | Path | None = None) -> MiniCPMImageProcessor:
    try:
        from transformers.models.minicpmv4_6.image_processing_pil_minicpmv4_6 import (
            MiniCPMV4_6ImageProcessorPil,
        )
    except ImportError as exc:
        raise SnowLLMError("MiniCPM-V 4.7 image inputs need transformers>=5.18") from exc
    if root is not None:
        image = MiniCPMV4_6ImageProcessorPil.from_pretrained(str(root))
    else:
        keys = ("patch_size", "scale_resolution", "max_slice_nums", "downsample_mode")
        image = MiniCPMV4_6ImageProcessorPil(**{k: cfg[k] for k in keys})
    return MiniCPMImageProcessor(tok, image)


def nearest_position_ids(grids: Sequence[tuple[int, int]], side: int) -> st.Tensor:
    boundaries = np.arange(1, side, dtype=np.float32) / side

    def buckets(n: int) -> np.ndarray:
        return np.searchsorted(boundaries, np.arange(n, dtype=np.float32) / n, side="right")

    ids = [(buckets(h)[:, None] * side + buckets(w)).ravel() for h, w in grids]
    return st.from_numpy(np.concatenate(ids, dtype=np.int32, casting="unsafe"))


def canvas_positions(raw: Mapping[str, int], enc: Mapping[str, np.ndarray], mode: str) -> tuple[st.Tensor, int]:
    ids = enc["input_ids"][0].tolist()
    visual = np.asarray(enc["mm_token_type_ids"][0], dtype=bool)
    merge = 2 if mode == "4x" else 4
    grids = np.asarray(enc["target_sizes"]) // merge
    spans = np.flatnonzero(np.diff(visual, prepend=False, append=False)).reshape(-1, 2)
    if len(spans) != len(grids) or not np.array_equal(spans[:, 1] - spans[:, 0], grids.prod(-1)):
        raise SnowLLMError("MiniCPM crop sizes and image token counts disagree")
    markers = {raw[k] for k in ("image_start_id", "image_end_id", "slice_start_id", "slice_end_id", "newline_id")}
    frames = []
    for (start, end), (h, w) in zip(spans.tolist(), grids.tolist()):
        if not frames or ids[start - 1] != raw["slice_start_id"]:
            frames.append([])
        frames[-1].append((start, end, h, w))

    positions = np.empty((3, len(ids)), np.int64)
    cursor = origin = 0
    for frame in frames:
        a, b, height, width = frame[0]
        start, end = a - 1, frame[-1][1]
        while end < len(ids) and ids[end] in markers:
            end += 1
        if start > cursor:
            positions[:, cursor:start] = np.arange(start - cursor) + origin
            origin += start - cursor

        # The thumbnail spans the full detail canvas. Newlines separate rows of crops.
        slices = frame[1:]
        cols, tile_h, tile_w = 1, height, width
        if slices:
            cols = next((i for i in range(1, len(slices)) if slices[i][0] - slices[i-1][1] > 2),
                        len(slices))
            if len(slices) % cols:
                cols = len(slices)
            tile_h, tile_w = slices[0][2:]
            height, width = len(slices) // cols * tile_h, cols * tile_w
        positions[:, start:end] = origin
        positions[1:, start] = max(origin - 1, 0)
        if b < end:
            positions[1:, b] = origin + height, origin + width
        ys = np.rint(np.linspace(0, height - 1, frame[0][2], dtype=np.float32))
        xs = np.rint(np.linspace(0, width - 1, frame[0][3], dtype=np.float32))
        positions[1, a:b] = np.repeat(ys, len(xs)) + origin
        positions[2, a:b] = np.tile(xs, len(ys)) + origin
        for i, (left, right, h, w) in enumerate(slices):
            y, x = origin + i // cols * tile_h, origin + i % cols * tile_w
            positions[1:, left - 1] = y, x
            positions[1, left:right] = np.repeat(np.arange(h), w) + y
            positions[2, left:right] = np.tile(np.arange(w), h) + x
            if right < end:
                positions[1:, right] = y + h - 1, x + w - 1
            if i+1 < len(slices):
                positions[1, right+1:slices[i+1][0]-1] = y + tile_h - 1
                positions[2, right+1:slices[i+1][0]-1] = origin + width
        origin += max(height, width) + 1
        cursor = end
    positions[:, cursor:] = np.arange(len(ids) - cursor) + origin
    return st.from_numpy(positions), int(positions.max()) + 1 - len(ids)


def prepare(model: _MiniCPMModel, processor: MiniCPMImageProcessor, messages: list[dict[str, object]],
            images: Sequence[Image.Image], **kwargs: object) -> dict[str, list[int] | st.Tensor | int]:
    mode = kwargs.pop("downsample_mode", model.visual.downsample_mode)
    max_slices = kwargs.pop("max_slice_nums", model.vision_config["max_slice_nums"])
    if mode not in ("4x", "16x"):
        raise ValueError(f"unknown MiniCPM downsample_mode {mode!r}; use '4x' or '16x'")
    if isinstance(max_slices, bool) or not isinstance(max_slices, int) or max_slices < 1:
        raise ValueError("MiniCPM max_slice_nums must be a positive integer")
    template: Callable[..., TemplateOutput] = processor.tokenizer.apply_chat_template
    text = template(messages, add_generation_prompt=True, tokenize=False, **kwargs)
    enc = processor(text=[cast(str, text)], images=images, return_tensors="np",
                    downsample_mode=mode, max_slice_nums=max_slices)
    ids = enc["input_ids"][0].tolist()
    positions, delta = canvas_positions(model.multimodal_config, enc, mode)
    rows = image_rows(ids, model.image_token_id)
    embeds = model.visual.forward(st.from_numpy(enc["pixel_values"]), st.from_numpy(enc["target_sizes"]), mode)
    if embeds.shape[0] != len(rows):
        raise SnowLLMError("MiniCPM processor and projector disagree about image token count")
    return dict(prompt=ids, mrope=upload_positions(positions), pos_delta=delta, embeds=embeds, embed_rows=rows)
