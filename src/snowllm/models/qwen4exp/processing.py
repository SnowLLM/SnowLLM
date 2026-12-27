# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Protocol, cast

if TYPE_CHECKING:
    from collections.abc import Callable

    from PIL import Image
    from transformers import BatchFeature, PreTrainedTokenizerBase

    from ..multimodal import ImageFeatures

    class _ImageProcessor(Protocol):
        merge_size: int

        def __call__(self, *, images: list[Image.Image], return_tensors: str) -> BatchFeature: ...


class QwenImageProcessor:
    def __init__(self, tokenizer: PreTrainedTokenizerBase, image_processor: _ImageProcessor) -> None:
        self.tokenizer = tokenizer
        self.image_processor = image_processor

    def encode_images(self, messages: list[dict], images: list[Image.Image], **kwargs: object) -> ImageFeatures:
        template = cast("Callable[..., list[int]]", self.tokenizer.apply_chat_template)
        ids = template(
            messages, tokenize=True, return_dict=False, add_generation_prompt=True, **kwargs)
        image_id = cast(int, self.tokenizer.convert_tokens_to_ids("<|image_pad|>"))
        if ids.count(image_id) != len(images):
            raise ValueError("Qwen requires one image placeholder per image")
        if not images:
            return {"input_ids": [ids]}
        features = self.image_processor(images=images, return_tensors="np")
        counts = (math.prod(grid) // self.image_processor.merge_size**2
                  for grid in features["image_grid_thw"].tolist())
        expanded = []
        for token in ids:
            if token == image_id:
                expanded.extend([image_id] * next(counts))
            else:
                expanded.append(token)
        features["input_ids"] = [expanded]
        return features


Qwen4ImageProcessor = QwenImageProcessor
