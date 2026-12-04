# SPDX-License-Identifier: Apache-2.0

class Qwen4ImageProcessor:
    def __init__(self, tokenizer, image_processor):
        self.tokenizer = tokenizer
        self.image_processor = image_processor

    def encode_images(self, messages, images, **kwargs):
        ids = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, **kwargs)
        image_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        if ids.count(image_id) != len(images):
            raise ValueError("Qwen4 requires one image placeholder per image")
        if not images:
            return {"input_ids": [ids]}
        features = self.image_processor(images=images, return_tensors="pt")
        counts = iter((features["image_grid_thw"].prod(dim=1)
                       // self.image_processor.merge_size**2).tolist())
        expanded = []
        for token in ids:
            if token == image_id:
                expanded.extend([image_id] * next(counts))
            else:
                expanded.append(token)
        features["input_ids"] = [expanded]
        return features
