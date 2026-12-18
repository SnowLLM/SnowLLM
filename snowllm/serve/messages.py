# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

"""Anthropic Messages wire protocol over the shared generation pipeline."""

import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import NoReturn

from fastapi import APIRouter, HTTPException, Response
from fastapi import Request as HTTPRequest
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.routing import APIRoute
from jinja2 import TemplateError

from ..engine.request import Request
from . import generation as gen
from .generation import ContentDelta, Finish, ReasoningDelta, ToolCallDone, new_id
from .protocol import Common, CountTokensRequest, MessagesRequest, ToolRequest

log = logging.getLogger(__name__)


class MessagesRoute(APIRoute):
    def get_route_handler(self) -> Callable[[HTTPRequest], Awaitable[Response]]:
        handler = super().get_route_handler()

        async def handle(raw: HTTPRequest) -> Response:
            try:
                return await handler(raw)
            except (HTTPException, RequestValidationError, TemplateError) as exc:
                status = exc.status_code if isinstance(exc, HTTPException) else 400
                message = str(exc.detail) if isinstance(exc, HTTPException) else str(exc)
                kind = "api_error" if status >= 500 else "not_found_error" if status == 404 else "invalid_request_error"
                return JSONResponse({"type": "error", "error": {
                    "type": kind, "message": message}}, status_code=status)
            except Exception:
                log.exception("Messages request failed")
                return JSONResponse({"type": "error", "error": {
                    "type": "api_error", "message": "The request failed; see the server log."}},
                    status_code=500)

        return handle


router = APIRouter(route_class=MessagesRoute)


def _invalid(message: str) -> NoReturn:
    raise HTTPException(400, message)


def _content(content: str | list[dict]) -> str | list[dict]:
    if isinstance(content, str):
        return content
    if not isinstance(content, list) or any(not isinstance(b, dict) for b in content):
        _invalid("Content must be a string or an array of content blocks")
    parts = []
    for block in content:
        kind = block.get("type")
        if kind == "text" and isinstance(block.get("text"), str):
            parts.append({"type": "text", "text": block["text"]})
        elif kind == "image":
            source = block.get("source")
            if not isinstance(source, dict):
                _invalid("An image needs a source object")
            if source.get("type") == "base64":
                mime, data = source.get("media_type"), source.get("data")
                if mime not in ("image/jpeg", "image/png", "image/gif", "image/webp") \
                        or not isinstance(data, str) or not data:
                    _invalid("A base64 image needs a supported media_type and data")
                url = f"data:{mime};base64,{data}"
            elif source.get("type") == "url" and isinstance(source.get("url"), str):
                url = source["url"]
                if not url.startswith(("http://", "https://")):
                    _invalid("An image URL must use http or https")
            else:
                _invalid("Only base64 and URL image sources are supported")
            parts.append({"type": "image_url", "image_url": {"url": url}})
        else:
            _invalid(f"Unsupported content block: {kind!r}")
    if all(p["type"] == "text" for p in parts):
        return "".join(p["text"] for p in parts)
    return parts


def _messages(req: MessagesRequest) -> list[dict]:
    messages = []
    if req.system is not None:
        system = _content(req.system)
        if not isinstance(system, str):
            _invalid("system accepts only text blocks")
        messages.append({"role": "system", "content": system})
    for message in req.messages:
        if isinstance(message.content, str):
            messages.append({"role": message.role, "content": message.content})
            continue
        parts, calls, thinking, results = [], [], [], []
        for block in message.content:
            kind = block.get("type")
            if kind == "tool_use":
                if message.role != "assistant" or not isinstance(block.get("input"), dict) \
                        or not isinstance(block.get("id"), str) \
                        or not isinstance(block.get("name"), str):
                    _invalid("tool_use needs an assistant role, id, name and input object")
                calls.append({"id": block["id"], "type": "function", "function": {
                    "name": block["name"], "arguments": block["input"]}})
            elif kind == "tool_result":
                if message.role != "user" or not isinstance(block.get("tool_use_id"), str):
                    _invalid("tool_result needs a user role and tool_use_id")
                result = _content(block.get("content", ""))
                if block.get("is_error"):
                    result = ("Tool error: " + result if isinstance(result, str) else
                              [{"type": "text", "text": "Tool error: "}] + result)
                results.append({"role": "tool", "tool_call_id": block["tool_use_id"],
                                "content": result})
            elif kind == "thinking":
                if message.role != "assistant" or not isinstance(block.get("thinking"), str):
                    _invalid("thinking blocks need an assistant role and thinking text")
                thinking.append(block["thinking"])
            else:
                parts.append(block)
        # Tool results precede the user's additional text in the model's chat template.
        messages.extend(results)
        if parts or calls or thinking or not results:
            item = {"role": message.role, "content": _content(parts)}
            if calls:
                item["tool_calls"] = calls
            if thinking:
                item["reasoning_content"] = "".join(thinking)
            messages.append(item)
    return messages


async def _prepare(req: MessagesRequest) -> tuple[list[int], dict | None, Common, dict | None]:
    gen.check_unsupported(req)
    if req.stop is not None:
        _invalid("Use stop_sequences rather than stop")
    if any(not s for s in req.stop_sequences):
        _invalid("stop_sequences must not contain empty strings")
    kwargs = {}
    if req.output_config:
        if set(req.output_config) != {"effort"} or not gen.is_gemma4():
            _invalid("Unsupported output_config for this model")
        from .thinking import gemma4_thinking_switch
        enabled = gemma4_thinking_switch({"reasoning_effort": req.output_config["effort"]})
        if enabled is not None:
            kwargs["enable_thinking"] = kwargs["thinking"] = enabled
    choice = req.tool_choice or {"type": "auto"}
    policy = choice.get("type")
    if policy == "any":
        policy = "required"
    elif policy == "tool":
        policy = {"type": "function", "name": choice.get("name")}
    elif policy not in ("auto", "none"):
        _invalid("Unknown tool_choice type")
    if not isinstance(choice.get("disable_parallel_tool_use", False), bool):
        _invalid("disable_parallel_tool_use must be a boolean")
    tools = []
    for tool in req.tools or []:
        if tool.get("type") not in (None, "custom"):
            _invalid("Only client-executed custom tools are supported")
        if not isinstance(tool.get("name"), str) \
                or not isinstance(tool.get("input_schema"), dict):
            _invalid("Tools need a name and input_schema object")
        tools.append({"type": "function", "function": {
            "name": tool["name"], "description": tool.get("description", ""),
            "parameters": tool["input_schema"], **({"strict": tool["strict"]} if "strict" in tool else {})}})
    if req.thinking is not None:
        kind = req.thinking.get("type")
        if kind not in ("enabled", "disabled", "adaptive"):
            _invalid("thinking.type must be enabled, disabled or adaptive")
        if req.thinking.get("display") not in (None, "summarized"):
            _invalid("Custom thinking display modes are unsupported")
        kwargs["enable_thinking"] = kwargs["thinking"] = kind != "disabled"
    messages = _messages(req)
    gen.resolve_alias(req.model)
    common = ToolRequest(**{k: getattr(req, k) for k in Common.model_fields
                            if k in req.model_fields_set and k != "stop"},
                         stop=req.stop_sequences, tool_choice=policy,
                         parallel_tool_calls=not choice.get("disable_parallel_tool_use", False))
    prompt, mm, types = await gen.prepare_prompt(common, messages, kwargs, tools or None)
    return prompt, mm, common, types


def _usage(prompt: list[int], request: Request | None) -> dict:
    cached = request.cached_tokens if request else 0
    return {"input_tokens": max(0, len(prompt) - cached),
            "cache_creation_input_tokens": 0, "cache_read_input_tokens": cached,
            "output_tokens": len(request.out) if request else 0}


def _stop(request: Request | None, reason: str) -> dict:
    sequence = request.stop_sequence if request else None
    stop = "stop_sequence" if sequence else {
        "length": "max_tokens", "tool_calls": "tool_use"}.get(reason, "end_turn")
    return {"stop_reason": stop, "stop_sequence": sequence}


def _message(rid: str, model: str, content: list[dict], usage: dict, **stop: object) -> dict:
    return {"id": rid, "type": "message", "role": "assistant", "model": model,
            "content": content, "usage": usage, **stop}


@router.post("/v1/messages/count_tokens")
async def count_tokens(req: CountTokensRequest) -> dict:
    prompt, _, _, _ = await _prepare(req)
    return {"input_tokens": len(prompt)}


@router.post("/v1/messages", response_model=None)
async def messages(req: MessagesRequest, raw: HTTPRequest) -> StreamingResponse | dict:
    prompt, mm, common, types = await _prepare(req)
    gen.max_new(common, len(prompt))
    rid, model = new_id("msg"), gen.resolve_alias(req.model)[0]
    reasoning = gen.thinking_open(prompt)
    events = gen.generate(prompt, common, reasoning=reasoning, types=types, mm=mm)
    if req.stream:
        return StreamingResponse(_sse(events, prompt, rid, model),
                                 media_type="text/event-stream")
    return await gen.unless_disconnected(raw, _collect_message(events, prompt, rid, model))


def _text_block(kind: str, text: str | list[str] = "") -> dict:
    block = {"type": kind, kind: text}
    if kind == "thinking":
        block["signature"] = ""
    return block


async def _collect_message(events: AsyncIterator[object], prompt: list[int], rid: str, model: str) -> dict:
    content = []
    request, reason = None, "stop"
    async for event in events:
        if isinstance(event, (ReasoningDelta, ContentDelta)):
            kind = "thinking" if isinstance(event, ReasoningDelta) else "text"
            if not content or content[-1]["type"] != kind:
                content.append(_text_block(kind, []))
            content[-1][kind].append(event.text)
        elif isinstance(event, ToolCallDone):
            content.append({"type": "tool_use", "id": event.call_id, "name": event.name,
                            "input": gen.loads_args(event.arguments, event.call_id)})
        elif isinstance(event, Finish):
            request, reason = event.request, event.finish_reason
    gen.check_finished(request, reason)
    for block in content:
        kind = block["type"]
        if kind in ("thinking", "text"):
            block[kind] = "".join(block[kind])
    return _message(rid, model, content or [_text_block("text")], _usage(prompt, request),
                    **_stop(request, reason))


async def _sse(events: AsyncIterator[object], prompt: list[int], rid: str, model: str) -> AsyncIterator[str]:
    def emit(kind: str, **body: object) -> str:
        return f"event: {kind}\ndata: {json.dumps({'type': kind, **body}, ensure_ascii=False)}\n\n"

    index, current = 0, None

    def close() -> list[str]:
        nonlocal index, current
        if current is None:
            return []
        events = []
        if current == "thinking":
            events.append(emit("content_block_delta", index=index,
                               delta={"type": "signature_delta", "signature": ""}))
        events.append(emit("content_block_stop", index=index))
        index, current = index + 1, None
        return events

    yield emit("message_start", message=_message(
        rid, model, [], _usage(prompt, None), stop_reason=None, stop_sequence=None))
    request, reason = None, "stop"
    try:
        async for event in events:
            if isinstance(event, (ReasoningDelta, ContentDelta)):
                kind = "thinking" if isinstance(event, ReasoningDelta) else "text"
                if current != kind:
                    for line in close():
                        yield line
                    current = kind
                    yield emit("content_block_start", index=index, content_block=_text_block(kind))
                yield emit("content_block_delta", index=index,
                           delta={"type": f"{kind}_delta", kind: event.text})
            elif isinstance(event, gen.ToolCallStart):
                for line in close():
                    yield line
                current = "tool_use"
                yield emit("content_block_start", index=index, content_block={
                    "type": "tool_use", "id": event.call_id, "name": event.name, "input": {}})
            elif isinstance(event, gen.ToolArgumentDelta):
                yield emit("content_block_delta", index=index,
                           delta={"type": "input_json_delta", "partial_json": event.text})
            elif isinstance(event, ToolCallDone):
                for line in close():
                    yield line
            elif isinstance(event, Finish):
                request, reason = event.request, event.finish_reason
        gen.check_finished(request, reason)
    except Exception:
        log.exception("Messages stream failed")
        yield emit("error", error={"type": "api_error", "message": gen.failure_message(reason)})
        return
    for line in close():
        yield line
    if index == 0:
        yield emit("content_block_start", index=0, content_block={"type": "text", "text": ""})
        yield emit("content_block_stop", index=0)
    yield emit("message_delta", delta=_stop(request, reason), usage=_usage(prompt, request))
    yield emit("message_stop")
