# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the HuggingFace transformers project
import math

import numpy as np
from PIL import Image, ImageFile

from .. import snow, tensor as st

_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)[:, None]
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)[:, None]


def pooled_grid(image: Image.Image, patch: int, merge: int, maximum: int) -> tuple[int, int]:
    width, height = image.size
    if min(width, height, maximum) < 1:
        raise ValueError("An image needs positive dimensions and at least one merged patch")
    unit = patch * merge
    scale = math.sqrt(maximum * unit**2 / (height * width))
    rows, cols = math.floor(height * scale / unit), math.floor(width * scale / unit)
    # At extreme aspect ratios one full merge group must fit on the short side.
    if not rows:
        rows, cols = 1, min(width // height, maximum)
    elif not cols:
        rows, cols = min(height // width, maximum), 1
    return rows * merge, cols * merge


def aligned_grid(image: Image.Image, patch: int, merge: int, minimum: int, maximum: int) -> tuple[int, int]:
    width, height = image.size
    if min(width, height, maximum) < 1:
        raise ValueError("An image needs positive dimensions and at least one merged patch")
    unit = patch * merge
    rows, cols = math.ceil(height / unit), math.ceil(width / unit)
    if rows * cols < minimum:
        scale = math.sqrt(minimum * unit**2 / (height * width))
        rows, cols = math.ceil(height * scale / unit), math.ceil(width * scale / unit)
    if rows * cols > maximum:
        # Search content heights before rounding the canvas to whole merge groups.
        rows = cols = 1
        lo, hi = 1, height
        while lo <= hi:
            h = (lo + hi) // 2
            w = max(1, width * h // height)
            r, c = math.ceil(h / unit), math.ceil(w / unit)
            if r * c <= maximum:
                rows, cols = r, c
                lo = h + 1
            else:
                hi = h - 1
    return rows * merge, cols * merge


def _content_size(image: Image.Image, width: int, height: int, min_pixels: int) -> tuple[int, int]:
    scale = min(height / image.height, width / image.width)
    if image.height * image.width >= min_pixels:
        scale = min(scale, 1.)
    return (max(1, min(width, int(image.width * scale))),
            max(1, min(height, int(image.height * scale))))


def _has_alpha(image: Image.Image) -> bool:
    return "A" in image.getbands() or image.info.get("transparency") is not None


def _rgb_on_white(image: Image.Image) -> Image.Image:
    if not _has_alpha(image):
        return image if image.mode == "RGB" else image.convert("RGB")
    rgba = image if image.mode == "RGBA" else image.convert("RGBA")
    rgb = Image.new("RGB", image.size, "white")
    rgb.paste(rgba, mask=rgba)
    return rgb


def padded_rgb_bytes(image: Image.Image, width: int, height: int, min_pixels: int, output_bytes: int) -> int:
    w, h = _content_size(image, width, height, min_pixels)
    # Pillow uses four bytes per RGB pixel, including its horizontal resize pass.
    alpha = _has_alpha(image)
    converted = image.width * image.height * 4 if alpha or image.mode != "RGB" else 0
    conversion = converted * (2 if alpha and image.mode != "RGBA" else 1)
    horizontal = w * image.height * 4 if w != image.width and h != image.height else 0
    resized = w * h * 4 if (w, h) != image.size else 0
    canvas = width * height * 4 if (w, h) != (width, height) else 0
    packed = width * height * 3
    # Image.tobytes joins encoded chunks before the FP32 output is allocated.
    export = (canvas or resized or converted) + packed + max(packed, ImageFile.MAXBLOCK, width * 4)
    return max(conversion, converted + horizontal + resized, canvas + (resized or converted),
               export, packed + output_bytes)


def padded_clip_patches(image: Image.Image, h: int, w: int, patch: int, merge: int, planes: int,
                        min_pixels: int, *, out: st.Tensor | None = None) -> st.Tensor:
    width, height = w * patch, h * patch
    content = _content_size(image, width, height, min_pixels)
    rgb = _rgb_on_white(image)
    if content != image.size:
        rgb = rgb.resize(content, Image.Resampling.BICUBIC)
    if content != (width, height):
        canvas = Image.new("RGB", (width, height))
        canvas.paste(rgb)
        rgb = canvas
        del canvas
    packed = np.frombuffer(rgb.tobytes(), dtype=np.uint8)
    del rgb

    shape = (h * w, 3 * planes * patch**2)
    if out is None:
        out = snow.empty(shape, dtype=st.float32)
    elif out.shape != shape or out.dtype != st.float32 or not out.is_contiguous():
        raise ValueError("Expected a contiguous FP32 patch buffer matching the planned image grid")
    # Broadcast the still image to all temporal planes as we write the final patch order.
    features = out.numpy().reshape(h * w, 3, planes * patch**2)
    target = features.reshape(h // merge, w // merge, merge, merge, 3, planes, patch, patch)
    source = packed.reshape(h // merge, merge, patch, w // merge, merge, patch, 3)
    target[...] = source.transpose(0, 3, 1, 4, 6, 2, 5)[..., None, :, :]
    features /= 255.
    features -= _CLIP_MEAN
    features /= _CLIP_STD
    return out
