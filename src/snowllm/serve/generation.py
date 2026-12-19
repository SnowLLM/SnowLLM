# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Awaitable, Iterable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, TypeVar

from fastapi import HTTPException
from fastapi import Request as HTTPRequest
from jinja2 import TemplateError

from ..engine import Request, SamplingParams
from ..loading import match_model_name
from ..engine.mtp_lookup import tool_lookup_passages
from ..models import multimodal
from . import tool_parser
from .protocol import ChatRequest, Common, CompletionRequest, ResponsesRequest, ToolRequest
from .routing import track_usage
from .state import Alias, serving
from .tool_constraints import select_tools
from .tool_stream import ToolFragment

if TYPE_CHECKING:
    from PIL import Image


async def prepare_prompt(req: ToolRequest, messages, kwargs, tools):
    state = serving()
    tools, policy = select_tools(req, tools)
    req._tool_constraint = policy
    if policy:
        await asyncio.to_thread(policy.compile, state.tokenizer, state.engine.engine.stop_token_ids)
        messages = policy.prompt(messages)
    function = partial(prompt_with_images, messages, kwargs, tools)
    contents = [message.get('content') if isinstance(message, dict) else message.content for message in messages]
    images = any(part.get('type') in ('image', 'image_url')
                 for content in contents if isinstance(content, list) for part in content if isinstance(part, dict))
    if images and getattr(state, 'processor', None) is not None:
        if (runtime := getattr(state.engine, 'mineru', None)) is not None:
            function = partial(runtime.gpu_call, function)
        prompt, mm = await state.engine.call(function)
    else:
        prompt, mm = function()
    if getattr(state, "non_thinking_sampling", None):
        req._non_thinking = not thinking_open(prompt)
    check_seed(req)
    if policy and thinking_open(prompt):
        close = state.tokenizer.encode(reasoning_tags(state)[1], add_special_tokens=False)
        if len(close) != 1:
            raise HTTPException(400, "This tokenizer needs thinking disabled for constrained tools.")
        policy.tokens.reasoning_end = close[0]
    return prompt, mm, tool_parser.tool_types(tools)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def resolve_alias(model: str | None) -> tuple[str, Alias]:
    st = serving()
    if model == "":
        raise HTTPException(400, "model must be a nonempty string")
    name = st.model_name if model is None else match_model_name(model, st.aliases)
    if name is None:
        raise HTTPException(404, f"unknown model: {model}")
    return name, st.aliases[name]


def max_new(req: Common, prompt_len: int) -> int:
    st = serving()
    ctx = resolve_alias(req.model)[1].ctx
    room = ctx - prompt_len
    if room <= 0:
        raise HTTPException(400, f"prompt ({prompt_len} tokens) fills context {ctx}")
    if req.max_tokens:
        if req.max_tokens > room:
            raise HTTPException(400, f"prompt ({prompt_len}) + max_tokens ({req.max_tokens}) exceeds "
                                     f"context {ctx}")
        return req.max_tokens
    return min(st.default_max_tokens, room) if st.default_max_tokens else room


def sampling_value(req: Common, name: str) -> float | int:
    if name in req.model_fields_set:
        return getattr(req, name)
    try:
        state = serving()
    except RuntimeError:
        return getattr(req, name)
    if req._non_thinking and name in state.non_thinking_sampling:
        return state.non_thinking_sampling[name]
    return state.sampling.get(name, getattr(req, name))


def params(req: Common, want: int) -> SamplingParams:
    top_p = sampling_value(req, "top_p")
    return SamplingParams(
        temperature=sampling_value(req, "temperature") if top_p else 0.0,
        top_p=top_p if 0.0 < top_p <= 1.0 else 1.0,
        top_k=sampling_value(req, "top_k"),
        max_new_tokens=want,
        stop_token_ids=(),
        constraint=req._tool_constraint.tokens if req._tool_constraint else None,
        presence_penalty=sampling_value(req, "presence_penalty"),
        frequency_penalty=sampling_value(req, "frequency_penalty"),
        repetition_penalty=sampling_value(req, "repetition_penalty"),
        no_repeat_ngram_size=req.vllm_xargs.no_repeat_ngram_size if req.vllm_xargs else 0,
    )


def stops(req: Common) -> list[str]:
    if req.stop is None:
        return []
    return [req.stop] if isinstance(req.stop, str) else list(req.stop)


def _cut(text: str, at: list[str]) -> tuple[str, bool]:
    best = min((text.find(s) for s in at if s and s in text), default=-1)
    return (text[:best], True) if best >= 0 else (text, False)


def usage(prompt: list[int], r: Request | None) -> dict:
    n = len(r.out) if r is not None else 0
    cached = r.cached_tokens if r is not None else 0
    return {"prompt_tokens": len(prompt), "completion_tokens": n,
            "total_tokens": len(prompt) + n,
            "prompt_tokens_details": {"cached_tokens": cached},
            "timings": r.timing.snapshot() if r is not None else {}}


THINK_TAGS = ("<think>", "</think>")


def reasoning_tags(st) -> tuple[str, str] | None:
    return getattr(st.tokenizer, "reasoning_tags", THINK_TAGS if st.think_open_id is not None else None)


def thinking_open(ids: list[int]) -> bool:
    st = serving()
    if tags := getattr(st.tokenizer, "reasoning_tags", None):
        opening = st.tokenizer.encode(tags[0], add_special_tokens=False)
        return ids[-len(opening):] == opening
    o, c = st.think_open_id, st.think_close_id
    if o is None or c is None:
        return False
    for token in reversed(ids):
        if token == o:
            return True
        if token == c or not st.tokenizer.decode([token]).isspace():
            break
    return False


class ReasoningSplitter:
    def __init__(self, in_reasoning: bool, *, detect_open: bool = False, tags=THINK_TAGS) -> None:
        self.open, self.close = tags
        self.in_reasoning = in_reasoning
        self.detect_open = detect_open and not in_reasoning
        self.pending = ""
        self.strip = False

    def push(self, delta: str) -> tuple[str, str]:
        if self.detect_open:
            self.pending += delta
            head = self.pending.lstrip()
            if head.startswith(self.open):
                delta = head[len(self.open):]
                self.pending, self.in_reasoning = "", True
            elif self.open.startswith(head):
                return "", ""
            else:
                delta, self.pending = self.pending, ""
            self.detect_open = False
        if not self.in_reasoning:
            if self.strip:
                delta = delta.lstrip("\n")
                self.strip = delta == ""
            return "", delta
        self.pending += delta
        i = self.pending.find(self.close)
        if i >= 0:
            reasoning, rest = self.pending[:i], self.pending[i + len(self.close):]
            self.pending, self.in_reasoning, self.strip = "", False, True
            content = rest.lstrip("\n")
            self.strip = content == ""
            return reasoning, content
        emit, self.pending = tool_parser.holdback(self.pending, self.close)
        return emit, ""

    def finish(self) -> tuple[str, str]:
        tail, self.pending = self.pending, ""
        return (tail, "") if self.in_reasoning else ("", tail)


@dataclass
class ReasoningDelta:
    text: str


@dataclass
class ContentDelta:
    text: str


@dataclass
class ToolCallStart:
    index: int
    call_id: str
    name: str


@dataclass
class ToolArgumentDelta:
    index: int
    text: str


@dataclass
class ToolCallDone:
    index: int
    call_id: str
    name: str
    arguments: str


@dataclass
class Finish:
    request: Request
    finish_reason: str


def failure_message(reason: str) -> str:
    if reason == "abort":
        return "Generation was cancelled by the server."
    return "The request failed. See the server log."


def check_finished(request: Request | None, reason: str) -> None:
    if request is None or reason in ("error", "abort"):
        raise HTTPException(503 if reason == "abort" else 500, failure_message(reason))


async def _run(
    prompt: list[int], req: Common, mm: dict | None = None, *, native_tools: dict | None = None,
    minicpm5_tools: bool = False,
) -> AsyncIterator[tuple[str | ContentDelta | ReasoningDelta, Request, tool_parser.ToolCall | ToolFragment | None]]:
    eng = serving().engine
    tok = serving().tokenizer
    at = stops(req)
    channels = (getattr(getattr(serving(), "model", None), "chat_channels", None)
                if not isinstance(req, CompletionRequest) else None)
    decode = partial(tok.decode, skip_special_tokens=True) if req.skip_special_tokens and not req._tool_constraint else tok.decode
    if req.skip_special_tokens and minicpm5_tools:
        tags = ("<function", "</function>", "<param", "</param>")
        hidden = {i for i, token in tok.added_tokens_decoder.items() if token.special and token.content not in tags}
        def decode(ids):
            return tok.decode([t for t in ids if t not in hidden], skip_special_tokens=False)
    qwen_frames = getattr(tok, "tool_frame_ids", None) if not isinstance(req, CompletionRequest) else None
    in_thinking = bool(qwen_frames and thinking_open(prompt))
    if qwen_frames and not req._tool_constraint:
        channels = {serving().think_close_id: "end"}

    r = eng.submit(prompt, params(req, max_new(req, len(prompt))),
                   rope_factor=resolve_alias(req.model)[1].factor, **(mm or {}))
    track_usage(len(prompt), r)
    stop_ids = eng.engine.stop_token_ids
    out: list[int] = []
    prefix = text = ""
    sent = 0

    def pending(final: bool):
        nonlocal sent
        if not final and text.endswith("\uFFFD"):
            return "", False
        cut, hit = _cut(text, at)
        visible = cut if final or hit else tool_parser.holdback(cut, *at)[0]
        delta = visible[sent:]
        sent += len(delta)
        if hit:
            r.stop_sequence = next(s for s in at if s and text.find(s) == len(cut))
            r.finish_reason = "stop"
            eng.abort(r)
        if channels and delta:
            return (ReasoningDelta(delta) if in_thinking else ContentDelta(delta)), hit
        return delta, hit

    stream = eng.stream(r)
    if native_tools is not None and qwen_frames:
        stream = tool_parser.qwen4_tool_frames(stream, qwen_frames, in_thinking,
                                               serving().think_close_id, decode, native_tools, at, stream=req.stream)
    elif native_tools is not None:
        stream = tool_parser.inkling_tool_frames(stream, channels, serving().model.tool_invoke_id, decode, at, stream=req.stream)
    async for t in stream:
        call = isinstance(t, (tool_parser.ToolCall, ToolFragment))
        if not call and t in stop_ids:
            continue
        channel = channels.get(t) if channels and not call and (not qwen_frames or in_thinking) else None
        boundary = call or channel is not None
        if not boundary:
            out.append(t)
            text = prefix + decode(out)
        switch_channel = channel is not None and in_thinking != (channel == "thinking")
        delta, hit = pending(final=call or switch_channel)
        if delta or hit:
            yield delta, r, None
        if hit:
            return
        if boundary:
            if call:
                yield "", r, t
            in_thinking = channel == "thinking"
            out.clear()
            # A stop string can straddle consecutive frames in the same channel.
            prefix = text[sent:]
            text, sent = prefix, 0
    delta, _ = pending(final=True)
    yield delta, r, None


async def generate(prompt: list[int], req: Common, *, reasoning: bool,
                   types: dict | None, mm: dict | None = None) -> AsyncIterator[object]:
    model = getattr(serving(), "model", None)
    tags = reasoning_tags(serving()) if not isinstance(req, CompletionRequest) else None
    split = ReasoningSplitter(reasoning, detect_open=bool(tags), tags=tags or THINK_TAGS)
    policy = req._tool_constraint
    framed = (getattr(model, "tool_invoke_id", None) is not None
              or getattr(serving().tokenizer, "tool_frame_ids", None))
    native_tools = types if framed and not isinstance(req, CompletionRequest) else None
    gemma_tools = types is not None and is_gemma4()
    minicpm5_tools = types is not None and getattr(model, "config", {}).get("model_type") == "minicpm5_moe"
    tp = (tool_parser.StreamingToolParser(types, gemma=gemma_tools, minicpm5=minicpm5_tools, stream=req.stream)
          if types is not None and native_tools is None else None)
    idx = 0
    parallel_tool_calls = getattr(req, "parallel_tool_calls", True)
    r: Request | None = None

    active = None
    fragments = []

    def emit(events: Iterable[str | tool_parser.ToolCall | ToolFragment]):
        nonlocal idx, active
        for event in events:
            if isinstance(event, str):
                if event:
                    yield ContentDelta(event)
                continue
            if idx and not parallel_tool_calls:
                continue
            if isinstance(event, tool_parser.ToolCall):
                try:
                    arguments = event.serialize()
                    arguments.encode("utf-8")
                except (TypeError, ValueError, OverflowError, RecursionError):
                    if active:
                        raise
                    continue
            if active is None:
                active = ToolCallStart(idx, new_id("call"), event.name)
                yield active
            if event.name != active.name:
                raise ValueError("Tool name changed during generation")
            if isinstance(event, ToolFragment):
                fragments.append(event.text)
                yield ToolArgumentDelta(idx, event.text)
                continue
            prefix = "".join(fragments)
            if not arguments.startswith(prefix):
                raise ValueError("Streamed arguments do not match the parsed call")
            if len(prefix) < len(arguments):
                yield ToolArgumentDelta(idx, arguments[len(prefix):])
            yield ToolCallDone(idx, active.call_id, event.name, arguments)
            active = None
            fragments.clear()
            idx += 1

    def emit_content(text: str):
        if policy:
            return emit(policy.feed(text))
        return emit(tp.events(text) if tp else (text,))

    async for text, r, call in _run(prompt, req, mm, native_tools=native_tools, minicpm5_tools=minicpm5_tools):
        if call is not None:
            for event in emit((call,)):
                yield event
            continue
        if isinstance(text, ReasoningDelta):
            yield text
            continue
        rc, ct = ("", text.text) if isinstance(text, ContentDelta) else split.push(text)
        if rc:
            yield ReasoningDelta(rc)
        for ev in emit_content(ct):
            yield ev
    rc, ct = split.finish()
    if rc:
        yield ReasoningDelta(rc)
    for ev in emit_content(ct):
        yield ev
    if tp is not None:
        tail, calls = tp.finish()
        for ev in emit(("" if active else tail, *calls)):
            yield ev

    fr = (r.finish_reason if r else "stop") or "stop"
    if policy and fr == "stop" and r is not None and r.stop_sequence is None:
        for ev in emit(policy.finish()):
            yield ev
    if active and fr == "stop":
        raise HTTPException(502, "Incomplete streamed tool call.")
    if idx and fr == "stop":
        fr = "tool_calls"
    yield Finish(r, fr)


async def collect(prompt: list[int], req: Common, *, reasoning: bool, types: dict | None,
                  mm: dict | None = None) -> tuple[str, str, list[ToolCallDone], Request, str]:
    rc_text, ct_text, calls, r, fr = "", "", [], None, "stop"
    async for ev in generate(prompt, req, reasoning=reasoning, types=types, mm=mm):
        if isinstance(ev, ReasoningDelta):
            rc_text += ev.text
        elif isinstance(ev, ContentDelta):
            ct_text += ev.text
        elif isinstance(ev, ToolCallDone):
            calls.append(ev)
        elif isinstance(ev, Finish):
            r, fr = ev.request, ev.finish_reason
    check_finished(r, fr)
    return rc_text, ct_text, calls, r, fr


T = TypeVar("T")


async def _disconnect(raw: HTTPRequest) -> None:
    while (await raw.receive())["type"] != "http.disconnect":
        pass


async def unless_disconnected(raw: HTTPRequest, work: Awaitable[T]) -> T:
    task, watch = asyncio.ensure_future(work), asyncio.ensure_future(_disconnect(raw))
    try:
        done, _ = await asyncio.wait((task, watch), return_when=asyncio.FIRST_COMPLETED)
    finally:
        watch.cancel()
        task.cancel()
    if task not in done:
        raise HTTPException(499, "client disconnected")
    return task.result()


def loads_args(arguments: str | dict | None, call_id: str | None) -> dict:
    if not arguments:
        return {}
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError as e:
            raise HTTPException(400, f"tool call {call_id!r}: arguments is not valid JSON "
                                     f"({e})") from None
    if not isinstance(arguments, dict):
        raise HTTPException(400, f"tool call {call_id!r}: arguments must be a JSON object, "
                                 f"got {type(arguments).__name__}")
    return arguments


def chat_prompt(messages: list[dict], kwargs: dict, tools: list[dict] | None = None) -> list[int]:
    if not messages:
        raise HTTPException(400, "the conversation is empty")
    try:
        enc = serving().tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, tools=tools, **kwargs)
    except (ValueError, TypeError, TemplateError) as exc:
        raise HTTPException(400, str(exc)) from exc
    ids = enc["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(i) for i in ids]


def _system_prefix_length(messages: list[dict], kwargs: dict, tools: list[dict] | None,
                          prompt: list[int]) -> int:
    end = 0
    while end < len(messages) and messages[end].get('role') == 'system':
        end += 1
    if not end:
        return 0
    try:
        enc = serving().tokenizer.apply_chat_template(
            messages[:end], add_generation_prompt=False, tokenize=True, return_dict=True,
            tools=tools, **kwargs)
    except (TemplateError, ValueError, TypeError):
        return 0
    ids = enc['input_ids']
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return next((i for i, (a, b) in enumerate(zip(prompt, ids)) if a != b),
                min(len(prompt), len(ids)))


def _load_image(url: str, preserve_mode: bool = False) -> "Image.Image":
    import base64
    import io

    from PIL import Image

    def decode(data):
        with Image.open(io.BytesIO(data)) as image:
            return image.copy() if preserve_mode else image.convert("RGB")

    if url.startswith("data:"):
        import binascii
        _, _, payload = url.partition(",")
        try:
            return decode(base64.b64decode(payload))
        except (binascii.Error, ValueError, OSError) as exc:
            raise HTTPException(400, "could not decode image data") from exc
    if not serving().allow_image_urls:
        raise HTTPException(400, "fetching image URLs is disabled; send a data: URI, or start the "
                                 "server with --allow-image-urls")
    import urllib.request
    with urllib.request.urlopen(url, timeout=10) as f:
        return decode(f.read())


def _split_images(messages: list[dict], preserve_mode: bool = False) -> tuple[list[dict], list]:
    out, images = [], []
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            out.append(m)
            continue
        parts = []
        for part in content:
            if part.get("type") == "image_url":
                image = part.get("image_url")
                url = image.get("url") if isinstance(image, dict) else None
                if not isinstance(url, str) or not url:
                    raise HTTPException(400, "image_url.url must be a nonempty string")
                images.append(_load_image(url, preserve_mode))
                parts.append({"type": "image"})
            else:
                parts.append(part)
        out.append({**m, "content": parts})
    return out, images


def _developer_as_system(messages: list[dict], model_type: str | None) -> list[dict]:
    if model_type not in ("inkling2_loop", "minicpmv4_7", "glm5_next", "deepseek_v4", "deepseek_v41"):
        return messages
    if any(m["role"] == "developer" for m in messages):
        normalized = [{**m, "role": "system"} if m["role"] == "developer" else m for m in messages]
        if model_type != "minicpmv4_7":
            return normalized
        systems = [m for m in normalized if m["role"] == "system"]
        rest = [m for m in normalized if m["role"] != "system"]
    elif model_type == "minicpmv4_7":
        end = next((i for i, m in enumerate(messages) if m["role"] != "system"), len(messages))
        if end < 2:
            return messages
        systems, rest = messages[:end], messages[end:]
    else:
        return messages
    # MiniCPM's template accepts a single leading system message.
    instructions = [m.get("content") or "" for m in systems]
    if all(isinstance(content, str) for content in instructions):
        content = "\n\n".join(instructions)
    else:
        content = [part for item in instructions
                   for part in (item if isinstance(item, list) else [{"type": "text", "text": item}])]
    return [{"role": "system", "content": content}, *rest]


def prompt_with_images(messages: list[dict], kwargs: dict,
                       tools: list[dict] | None = None) -> tuple[list[int], dict | None]:
    """Build the prompt and, when the messages carry an image, its vision tensors."""
    n = sum(1 for m in messages if isinstance(m.get("content"), list)
            for part in m["content"]
            if isinstance(part, dict) and part.get("type") == "image_url")
    st = serving()
    if n > st.limit_mm_per_prompt:
        raise HTTPException(400, f"{n} images in one request exceeds "
                                 f"--limit-mm-per-prompt ({st.limit_mm_per_prompt})")
    model_type = getattr(getattr(st, "model", None), "multimodal_config", {}).get("model_type")
    messages = _developer_as_system(messages, model_type)
    if n and (normalize := getattr(getattr(st, "tokenizer", None), "normalize_messages", None)):
        messages = normalize(messages)
    msgs, images = _split_images(messages, preserve_mode=model_type in ("inkling2_loop", "glm5_next"))
    if not images:
        prompt = chat_prompt(msgs, kwargs, tools)
        system_len = _system_prefix_length(msgs, kwargs, tools, prompt)
        mm = {'system_prefix_len': system_len} if system_len else {}
    else:
        if st.processor is None:
            raise HTTPException(400, "this checkpoint carries no vision tower, so it cannot take "
                                     "images")
        try:
            mm = multimodal.prepare(st.model, st.processor, msgs, images, tools=tools, **kwargs)
        except (ValueError, TemplateError) as exc:
            raise HTTPException(400, str(exc)) from exc
        prompt = mm.pop("prompt")
    engine = getattr(st.engine, 'engine', None)
    if getattr(engine, 'mtp_prompt_lookup', False):
        passages = tool_lookup_passages(msgs, st.tokenizer)
        if passages:
            mm['lookup_passages'] = passages
    if tools and getattr(engine, 'mtp_tool_draft', False) and engine.tool_format is not None:
        fmt = engine.tool_format(st.tokenizer, tools, engine.stop_token_ids)
        if fmt is not None:
            mm['tool_draft'] = fmt
    return prompt, mm or None


def is_gemma4() -> bool:
    cfg = getattr(getattr(serving(), "model", None), "config", None)
    return isinstance(cfg, dict) and cfg.get("model_type") == "gemma4"


def template_options(req: ChatRequest | ResponsesRequest) -> dict:
    if is_gemma4():
        from .thinking import gemma4_thinking_switch
        options = req.template_kwargs(gemma4=True)
        gemma4_thinking_switch(options)
        return options
    return req.template_kwargs()


def check_seed(req: Common) -> None:
    if req.seed is not None and params(req, 0).temperature > 0.0:
        raise HTTPException(400, "seed is unsupported when sampling: every request draws from "
                                 "one shared random stream, so a seed cannot make one "
                                 "reproducible. Use temperature=0 for a repeatable answer.")


def check_unsupported(req: Common) -> None:
    st = serving()
    if getattr(getattr(st, "model", None), "thinking_required", False):
        from .thinking import thinking_disabled
        controls = {k: getattr(req, k, None) for k in ("enable_thinking", "thinking", "reasoning_effort")}
        if thinking_disabled(controls) or thinking_disabled(getattr(req, "chat_template_kwargs", {})):
            raise HTTPException(400, f"{st.model_name} requires thinking and cannot disable it; "
                                     "remove the thinking-off option")
    if isinstance(req, CompletionRequest):
        check_seed(req)
    if req.n not in (None, 1):
        raise HTTPException(400, f"n={req.n} is unsupported: send one request per choice")
    if req.logprobs is not None and req.logprobs is not False:
        raise HTTPException(400, "logprobs are unsupported")
