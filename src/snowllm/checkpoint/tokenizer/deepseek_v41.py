# SPDX-License-Identifier: Apache-2.0

import copy
import re

from transformers import PreTrainedTokenizerFast

from .encoding_v41 import (IMAGE_PLACEHOLDER, _Prompt, _encode_messages_text, merge_tool_messages,
                           sort_tool_results_by_call_order, tokenize_prompt)


class DeepSeekV41Tokenizer(PreTrainedTokenizerFast):
    literal_inputs = False
    thinking_controls = {"switch": True, "levels": ["low", "high", "max"], "source": "model_encoding"}

    def apply_chat_template(self, conversation, tools=None, chat_template=None,
                            add_generation_prompt=False, tokenize=True, padding=False,
                            truncation=False, max_length=None, return_tensors=None,
                            return_dict=False, **kwargs):
        batched = bool(conversation and isinstance(conversation[0], (list, tuple)))
        conversations = conversation if batched else [conversation]
        enabled = kwargs.get("enable_thinking", kwargs.get("thinking", True))
        effort = kwargs.get("reasoning_effort")
        if effort == "none":
            enabled, effort = False, None
        if effort is not None and not (type(effort) is int and 1 <= effort <= 100
                                       or type(effort) is str and effort in ("low", "high", "max")):
            raise ValueError("DeepSeek V4.1 reasoning_effort must be 1–100, low, high, max or none")
        vision = kwargs.get("vision_inputs", False)
        prompts = []
        for messages in conversations:
            messages = copy.deepcopy(messages)
            images = 0
            for message in messages:
                content = message.get("content")
                if isinstance(content, str) and IMAGE_PLACEHOLDER in content:
                    raise ValueError("provide images as image content blocks")
                if isinstance(content, list):
                    allowed = ("text", "image") if vision else ("text",)
                    if any(block.get("type") not in allowed for block in content):
                        raise ValueError(f"DeepSeek V4.1 accepts content blocks of type {allowed}")
                    if any(IMAGE_PLACEHOLDER in (block.get("text") or "") for block in content):
                        raise ValueError("provide images as image content blocks")
                    images += sum(block.get("type") == "image" for block in content)
                    message["content"] = "\n\n".join(
                        IMAGE_PLACEHOLDER if block.get("type") == "image" else block.get("text", "")
                        for block in content)
            if tools:
                if not messages or messages[0]["role"] != "system":
                    messages.insert(0, {"role": "system", "content": ""})
                messages[0]["tools"] = tools
            messages = sort_tool_results_by_call_order(merge_tool_messages(messages))
            prompt = _encode_messages_text(messages, "thinking" if enabled else "chat",
                drop_thinking=not kwargs.get("preserve_thinking", False), reasoning_effort=effort)
            if not add_generation_prompt:
                for suffix in ("<｜Assistant｜><think>", "<｜Assistant｜></think>"):
                    if prompt.endswith(suffix):
                        end = len(prompt) - len(suffix)
                        prompt = _Prompt(prompt[:end], tuple(span for span in prompt.special_spans if span[1] <= end))
                        break
            if self.literal_inputs and images:
                markers = [m.span() for m in re.finditer(re.escape(IMAGE_PLACEHOLDER), prompt)]
                if len(markers) != images:
                    raise ValueError("ambiguous image markers in V4.1 prompt")
                prompt = _Prompt(prompt, tuple(sorted((*prompt.special_spans, *markers))))
            prompts.append(prompt)
        if not tokenize:
            return list(map(str, prompts)) if batched else str(prompts[0])
        if self.literal_inputs:
            ids = [tokenize_prompt(prompt, self) for prompt in prompts]
            if truncation:
                limit = max_length if max_length is not None else self.model_max_length
                ids = [row[:limit] if self.truncation_side == "right" else row[-limit:] for row in ids]
            encoded = self.pad({"input_ids": ids if batched else ids[0]}, padding=padding,
                               max_length=max_length if padding == "max_length" else None,
                               return_tensors=return_tensors)
            return encoded if return_dict else encoded["input_ids"]
        encoded = self(prompts if batched else prompts[0], add_special_tokens=False,
            padding=padding, truncation=truncation, max_length=max_length, return_tensors=return_tensors)
        return encoded if return_dict else encoded["input_ids"]
