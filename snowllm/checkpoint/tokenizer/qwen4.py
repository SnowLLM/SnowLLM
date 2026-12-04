# SPDX-License-Identifier: Apache-2.0
# Adapted from Qwen/Qwen4-35B-A3B encoding_qwen4.py at c06f0c19d9411aba77f8d5948f69ae825c7161cb.
import json
from itertools import groupby

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast


TOOLS_INTRO = (
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
)
TOOLS_EXAMPLE = (
    "<function={function-name}>\n<parameter={parameter-name}>\n"
    "{parameter-value}\n</parameter>\n</function>\n"
)
MEDIA = {
    "image": "<|vision_start|><|image_pad|><|vision_end|>",
    "video": "<|vision_start|><|video_pad|><|vision_end|>",
    "audio": "<|audio_start|><|audio_pad|><|audio_end|>",
}


def _text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _content(value):
    if not isinstance(value, list):
        return [(_text(value), False)] if value is not None else []
    segments = []
    for part in value:
        if isinstance(part, str):
            segments.append((part, False))
        elif part.get("type") == "text":
            segments.append((part.get("text", ""), False))
        elif (kind := part.get("type", "").removesuffix("_url")) in MEDIA:
            segments.append((MEDIA[kind], True))
        else:
            raise ValueError(f"unsupported Qwen4 content part: {part.get('type')!r}")
    return segments


def _trim_content(segments):
    for indices, trim in ((range(len(segments)), str.lstrip),
                          (reversed(range(len(segments))), str.rstrip)):
        for i in indices:
            text, special = segments[i]
            if special:
                break
            segments[i] = (trim(text), False)
            if segments[i][0]:
                break


def _reasoning(value):
    if isinstance(value, list):
        return "".join(part.get("text", "") if isinstance(part, dict)
                       and part.get("type") in (None, "text") else _text(part) for part in value)
    return "" if value is None else _text(value)


def _tool_call(call):
    fn = call.get("function", call)
    args = fn.get("arguments")
    if isinstance(args, str):
        args = json.loads(args) if args.strip() else {}
    items = args if isinstance(args, list) else [args] if args is not None else []
    if any(not isinstance(item, dict) for item in items):
        raise ValueError("Qwen4 tool arguments must be a JSON object or list of objects")
    body = [f"<function={fn.get('name', '')}>\n"]
    for item in items:
        for key, value in item.items():
            body.append(f"<parameter={_text(key)}>\n{_text(value)}\n</parameter>\n")
    body.append("</function>\n")
    return [("<tool_call>\n", True), ("".join(body), False), ("</tool_call>", True)]


def _tool_specs(tools):
    yield TOOLS_INTRO, True
    for tool in tools:
        if not isinstance(tool, dict):
            raise ValueError("Qwen4 tools must be objects")
        if tool.get("type") != "function" or "function" not in tool:
            tool = {"type": "function", "function": tool.get("function", tool)}
        yield _text(tool), False
        yield "\n", True
    yield "</tools>\n\nIf you choose to call a function, use exactly this format:\n", True
    yield "<tool_call>\n", True
    yield TOOLS_EXAMPLE, False
    yield "</tool_call>", True


def _segments(messages, tools, effort, preserve, generate):
    yield "<|im_start|>system\n", True
    yield f"Reasoning effort is set to {effort}.", False
    if tools:
        yield "\n\n", True
        yield from _tool_specs(tools)
    yield "<|im_end|>\n", True
    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    for i, m in enumerate(messages):
        role = m["role"]
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError(f"unsupported Qwen4 message role: {role!r}")
        yield f"<|im_start|>{role}\n", True
        content = _content(m.get("content"))
        if role == "assistant":
            yield "<think>", True
            if preserve or i > last_user:
                yield _reasoning(m.get("reasoning_content", m.get("reasoning"))).strip(), False
            yield "</think>", True
            _trim_content(content)
        yield from content
        if role == "assistant":
            for call in m.get("tool_calls") or []:
                yield from _tool_call(call)
            yield "<|im_end|>", True
            yield "\n", True
        else:
            yield ("\n" if role == "tool" else "") + "<|im_end|>\n", True
    if generate:
        yield "<|im_start|>assistant\n", True
        yield "<think>", True
        if effort == "off":
            yield "</think>", True


class Qwen4Tokenizer(PreTrainedTokenizerFast):
    thinking_controls = {"switch": True, "levels": ["low", "high", "xhigh"], "source": "model_encoding"}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Data segments use the same BPE without the tokenizer's added control tokens.
        self._ordinary = Tokenizer(self.backend_tokenizer.model)
        self._ordinary.pre_tokenizer = self.backend_tokenizer.pre_tokenizer
        self.tool_frame_ids = tuple(self.convert_tokens_to_ids(marker) for marker in
                                    ("<tool_call>", "</tool_call>"))

    @staticmethod
    def normalize_messages(messages):
        ordered, call_index = [], {}
        for role, group in groupby(messages, key=lambda m: m["role"]):
            run = list(group)
            if role == "assistant":
                call_index = {}
                for i, call in enumerate(run[-1].get("tool_calls") or []):
                    if call.get("id") is not None:
                        call_index.setdefault(str(call["id"]), i)
            elif role == "tool":
                ids = [m.get("tool_call_id", m.get("id")) for m in run]
                if all(k is not None and str(k) in call_index for k in ids):
                    run = [m for _, m in sorted(zip((call_index[str(k)] for k in ids), run),
                                                key=lambda pair: pair[0])]
            ordered.extend(run)
        return ordered

    def apply_chat_template(self, conversation, tools=None, add_generation_prompt=False,
                            tokenize=True, padding=False, truncation=False, max_length=None,
                            return_tensors=None, return_dict=False, **kwargs):
        enabled = kwargs.get("enable_thinking", kwargs.get("thinking"))
        effort = kwargs.get("reasoning_effort")
        if effort == "none":
            effort = "off"
        if enabled is not None and not isinstance(enabled, bool):
            raise ValueError("Qwen4 enable_thinking must be a boolean")
        if effort is None:
            effort = "off" if enabled is False else "high"
        if effort not in ("low", "high", "xhigh", "off"):
            raise ValueError("Qwen4 reasoning_effort must be low, high, xhigh or off")
        if enabled is not None and enabled != (effort != "off"):
            raise ValueError("Qwen4 enable_thinking and reasoning_effort disagree")
        preserve = kwargs.get("preserve_thinking")
        if preserve is not None and not isinstance(preserve, bool):
            raise ValueError("Qwen4 preserve_thinking must be a boolean")
        batched = bool(conversation and isinstance(conversation[0], (list, tuple)))
        output = []
        for messages in conversation if batched else [conversation]:
            segments = _segments(self.normalize_messages(messages), tools, effort,
                                 preserve is not False, add_generation_prompt)
            if not tokenize:
                output.append("".join(text for text, special in segments))
                continue
            ids = []
            for text, special in segments:
                backend = self.backend_tokenizer if special else self._ordinary
                ids.extend(backend.encode(text, add_special_tokens=False).ids)
            output.append(ids[:max_length] if truncation else ids)
        if tokenize and (return_dict or return_tensors or padding):
            result = self.pad({"input_ids": output if batched or return_tensors else output[0]},
                              padding=padding, max_length=max_length, return_tensors=return_tensors)
            return result if return_dict else result["input_ids"]
        return output if batched else output[0]
