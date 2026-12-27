# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project
# SPDX-FileCopyrightText: Copyright contributors to the HuggingFace transformers project

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np

from snowllm import tensor as st

from .. import snow

if TYPE_CHECKING:
    from collections.abc import Mapping

    from PIL import Image
    from transformers import PreTrainedTokenizerBase, ProcessorMixin

    from .gated_vision import GatedVisionTower
    from .inkling2.model import InklingTextModel
    from .inkling2.processing import ImagePrompt
    from .inkling2.vision import InklingVision
    from .minicpmv.processing import MiniCPMImageProcessor, _MiniCPMModel
    from .minicpmv.vision import MiniCPMVision
    from .qwen4exp.processing import QwenImageProcessor
    from .vision import VisionModel

    Processor = ProcessorMixin | PreTrainedTokenizerBase | MiniCPMImageProcessor | QwenImageProcessor
    ImageFeatures = Mapping[str, st.Tensor | np.ndarray | list[list[int]]]

    class MultimodalModel(Protocol):
        @property
        def visual(self) -> VisionModel | GatedVisionTower | InklingVision | MiniCPMVision | None: ...

        @property
        def image_token_id(self) -> int | None: ...

    class _GridModel(Protocol):
        visual: VisionModel
        image_token_id: int
        vision_config: dict

    class _GridProcessor(Protocol):
        def apply_chat_template(self, messages: list[dict], **kwargs: object) -> str: ...

        def __call__(self, *, text: list[str], images: list[Image.Image] | None,
                     return_tensors: str) -> ImageFeatures: ...


def mrope_positions(input_ids: list[int], grid_thw: st.Tensor, image_token_id: int,
                    spatial_merge_size: int) -> tuple[st.Tensor, int]:
    grids = iter(grid_thw.tolist())
    out = np.empty((3, len(input_ids)), dtype=np.int64)
    start = pos = 0
    for is_image, group in itertools.groupby(input_ids, lambda t: t == image_token_id):
        n = len(list(group))
        region = out[:, start:start+n]
        start += n
        if not is_image:
            region[:] = np.arange(n) + pos
            pos += n
            continue
        t, h, w = next(grids)
        gh, gw = h // spatial_merge_size, w // spatial_merge_size
        region[:] = np.indices((t, gh, gw)).reshape(3, -1) + pos
        pos += max(h, w) // spatial_merge_size
    return st.from_numpy(out), int(out.max()) + 1 - len(input_ids)


def image_rows(input_ids: list[int], image_token_id: int) -> list[int]:
    return [i for i, t in enumerate(input_ids) if t == image_token_id]


def upload_positions(positions: st.Tensor) -> st.Tensor:
    return snow.to_device(positions)


def prepare(model: MultimodalModel, processor: Processor, messages: list[dict], images: list[Image.Image],
            **template_kwargs: object) -> dict[str, list[int] | int | st.Tensor] | ImagePrompt:
    if images and model.visual is None:
        raise ValueError("this checkpoint carries no vision tower, so it cannot answer about an image")
    if images and getattr(model, "multimodal_config", {}).get("model_type") == "inkling2_loop":
        from .inkling2.processing import prepare as inkling_prepare
        return inkling_prepare(cast("InklingTextModel", model), cast("PreTrainedTokenizerBase", processor),
                               messages, images, **template_kwargs)
    if images and hasattr(model.visual, "prepare_images"):
        tower = cast("GatedVisionTower", model.visual)
        return tower.prepare_images(cast("PreTrainedTokenizerBase", processor), messages, images,
                                    model.image_token_id, **template_kwargs)
    if images and getattr(model, "multimodal_type", None) == "minicpmv4_7":
        from .minicpmv.processing import prepare as mini_prepare
        return mini_prepare(cast("_MiniCPMModel", model), cast("MiniCPMImageProcessor", processor),
                            messages, images, **template_kwargs)
    if hasattr(processor, "encode_images"):
        enc = cast("QwenImageProcessor", processor).encode_images(messages, images, **template_kwargs)
    else:
        grid_processor = cast("_GridProcessor", processor)
        text = grid_processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                                  **template_kwargs)
        enc = grid_processor(text=[text], images=images or None, return_tensors="np")
    ids = [int(t) for t in enc["input_ids"][0]]
    if not images:
        return {"prompt": ids}

    def input_tensor(key: str) -> st.Tensor:
        value = enc[key]
        return value if isinstance(value, st.Tensor) else st.from_numpy(np.asarray(value))

    grid_model = cast("_GridModel", model)
    grid = input_tensor("image_grid_thw")
    embeds = grid_model.visual.forward(input_tensor("pixel_values"), grid)
    embeds = snow.to_device(embeds, embeds.device, dtype=st.bfloat16)
    rows = image_rows(ids, grid_model.image_token_id)
    if len(rows) != embeds.shape[0]:
        raise ValueError(f"{len(rows)} image placeholders but {embeds.shape[0]} vision rows -- the "
                         f"processor and the tower disagree about this image")
    merge = grid_model.vision_config["spatial_merge_size"]
    pos, delta = mrope_positions(ids, grid, grid_model.image_token_id, merge)
    return {"prompt": ids, "mrope": upload_positions(pos), "pos_delta": delta,
            "embeds": embeds, "embed_rows": rows}
