# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import json
import logging
import time
from bisect import bisect_left, bisect_right
from collections.abc import AsyncIterator

from fastapi import APIRouter, HTTPException
from fastapi import Request as HTTPRequest
from fastapi.responses import StreamingResponse

from . import generation as gen
from . import tool_parser
from .generation import ContentDelta, Finish, ReasoningDelta, ToolCallDone, new_id
from .protocol import ResponsesRequest
from ..engine.request import Request
from .state import serving

router = APIRouter()
log = logging.getLogger(__name__)


def _validate(req: ResponsesRequest) -> None:
    gen.check_unsupported(req)
    if req.previous_response_id is not None:
        raise HTTPException(400, "previous_response_id is unsupported: this server is stateless. "
                                 "Resend the full conversation in `input`.")
    if req.background:
        raise HTTPException(400, "background responses are unsupported")
    fmt = ((req.text or {}).get("format") or {}).get("type")
    if fmt in ("json_schema", "json_object"):
        raise HTTPException(400, f"text.format={fmt!r} is unsupported: no grammar-constrained "
                                 "decoding. Ask for JSON in the prompt instead.")


def _to_chat_tools(tools: list[dict] | None, *, gemma: bool = False) -> list[dict]:
    fields = ("name", "description", "parameters") + (("strict",) if gemma else ())
    out = []
    for t in tools or []:
        if t.get("type") != "function":
            raise HTTPException(400, f"built-in tool {t.get('type')!r} is unsupported: execute it "
                                     "in your client or gateway and pass its result as a function "
                                     "tool call")
        if "function" in t:
            out.append(t)
        else:
            out.append({"type": "function",
                        "function": {k: t[k] for k in fields if k in t}})
    return out


def _content_of(content: str | list | None) -> str | list:
    """Responses content to a string when all text, else chat parts so images survive."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for p in content:
        if isinstance(p, str):
            parts.append({"type": "text", "text": p})
        elif p.get("type") == "input_image":
            url = p.get("image_url")
            if not url:
                raise HTTPException(400, "input_image needs an image_url: file_id is unsupported")
            parts.append({"type": "image_url", "image_url": {"url": url}})
        elif p.get("type") == "input_file":
            raise HTTPException(400, "input_file is unsupported: send the file's text or an image")
        else:
            parts.append({"type": "text", "text": p.get("text", "")})
    if all(part.get("type") == "text" for part in parts):
        return "".join(part["text"] for part in parts)
    return parts


def _reasoning_text(item: dict) -> str:
    for key in ("content", "summary"):
        seq = item.get(key)
        if seq:
            return "".join(p.get("text", "") for p in seq if isinstance(p, dict))
    return ""


def _input_to_messages(inp: str | list[dict], instructions: str | None) -> list[dict]:
    msgs: list[dict] = []
    if instructions:
        msgs.append({"role": "system", "content": instructions})
    if isinstance(inp, str):
        msgs.append({"role": "user", "content": inp})
        return msgs

    pending: dict | None = None

    def flush() -> None:
        nonlocal pending
        if pending is not None:
            pending.setdefault("content", "")
            msgs.append(pending)
            pending = None

    def assistant() -> dict:
        nonlocal pending
        if pending is None:
            pending = {"role": "assistant"}
        return pending

    for item in inp:
        typ = item.get("type", "message")
        if typ == "item_reference" or (item.get("type") is None and "id" in item
                                       and item.keys() <= {"id", "type"}):
            raise HTTPException(400, "item_reference is unsupported because this server is stateless. "
                                     "Resend the full referenced item in `input`.")
        if typ == "message":
            role = item.get("role", "user")
            content = _content_of(item.get("content"))
            if role == "assistant":
                if pending is not None and "content" in pending:
                    flush()
                assistant()["content"] = content
            else:
                flush()
                msgs.append({"role": role, "content": content})
        elif typ == "function_call":
            a = assistant()
            a.setdefault("tool_calls", []).append(
                {"id": item.get("call_id"), "type": "function",
                 "function": {"name": item.get("name"),
                              "arguments": gen.loads_args(item.get("arguments"),
                                                           item.get("call_id"))}})
        elif typ == "function_call_output":
            flush()
            msgs.append({"role": "tool", "content": _content_of(item.get("output")),
                         "tool_call_id": item.get("call_id")})
        elif typ == "reasoning":
            flush()
            assistant()["reasoning_content"] = _reasoning_text(item)
    flush()
    return msgs


def _reasoning_tokens(tokens: list[int], reasoning: bool) -> int:
    st = serving()
    stop_ids = st.engine.engine.stop_token_ids
    channels = getattr(st.model, "chat_channels", None)
    if getattr(st.tokenizer, "tool_frame_ids", None):
        if not reasoning:
            return 0
        end = next((i for i, token in enumerate(tokens) if token == st.think_close_id), len(tokens))
        return sum(t not in stop_ids for t in tokens[:end])
    if channels:
        count = 0
        in_thinking = False
        for token in tokens:
            if token in stop_ids:
                continue
            if token in channels:
                in_thinking = channels[token] == "thinking"
            elif in_thinking:
                count += 1
        return count

    tags = gen.reasoning_tags(st)
    if not reasoning and tags is None:
        return 0
    opening, closing = tags or gen.THINK_TAGS
    ids = [t for t in tokens if t not in stop_ids]
    decode = st.tokenizer.decode
    text = decode(ids)
    start = 0
    if not reasoning:
        head = text.lstrip()
        if not head.startswith(opening):
            return 0
        start = len(text) - len(head) + len(opening)
    close = text.find(closing, start)
    end = len(text) if close < 0 else close
    if end == start:
        return 0

    # A token can straddle a delimiter. Count IDs overlapping the reasoning span.
    prefixes = range(1, len(ids) + 1)
    first = bisect_right(prefixes, start, key=lambda n: len(decode(ids[:n]))) if start else 0
    suffix_length = len(text) - end
    last = len(ids) if close < 0 else 1 + bisect_left(
        prefixes, True, key=lambda n: len(decode(ids[n:])) <= suffix_length)
    return last - first


def _usage(prompt_len: int, r: Request, reasoning: bool) -> dict:
    tokens = r.out.copy()
    out = len(tokens)
    return {"input_tokens": prompt_len,
            "input_tokens_details": {"cached_tokens": r.cached_tokens},
            "output_tokens": out,
            "output_tokens_details": {"reasoning_tokens": _reasoning_tokens(tokens, reasoning)},
            "total_tokens": prompt_len + out}


def _status(fr: str) -> tuple[str, dict | None]:
    if fr == "length":
        return "incomplete", {"reason": "max_output_tokens"}
    return "completed", None


def _response_obj(rid: str, created: int, model: str, req: ResponsesRequest,
                  output: list[dict], usage: dict, status: str,
                  incomplete: dict | None) -> dict:
    return {"id": rid, "object": "response", "created_at": created, "model": model,
            "status": status, "output": output, "usage": usage,
            "incomplete_details": incomplete, "error": None,
            "instructions": req.instructions, "max_output_tokens": req.max_output_tokens,
            "parallel_tool_calls": req.parallel_tool_calls,
            "temperature": gen.sampling_value(req, "temperature"), "top_p": gen.sampling_value(req, "top_p"),
            "tool_choice": req.tool_choice,
            "tools": req.tools or [], "metadata": req.metadata or {}}


def _reasoning_item(text: str, iid: str | None = None, status: str = "completed") -> dict:
    content = [] if status == "in_progress" else [{"type": "reasoning_text", "text": text}]
    return {"id": iid or new_id("rs"), "type": "reasoning", "summary": [],
            "content": content, "status": status}


def _message_item(text: str, iid: str | None = None, status: str = "completed") -> dict:
    content = [] if status == "in_progress" else \
        [{"type": "output_text", "text": text, "annotations": []}]
    return {"id": iid or new_id("msg"), "type": "message", "role": "assistant", "status": status,
            "content": content}


def _function_item(call_id: str, name: str, arguments: str,
                   iid: str | None = None, status: str = "completed") -> dict:
    return {"id": iid or new_id("fc"), "type": "function_call", "call_id": call_id, "name": name,
            "arguments": arguments, "status": status}


@router.post("/v1/responses", response_model=None)
async def responses(req: ResponsesRequest, raw: HTTPRequest) -> StreamingResponse | dict:
    _validate(req)
    chat_tools = None if req.tool_choice == "none" else _to_chat_tools(req.tools, gemma=gen.is_gemma4())
    chat_tools = gen.select_tools(req, req.tool_choice, chat_tools)
    messages = _input_to_messages(req.input, req.instructions)
    model = gen.resolve_alias(req.model)[0]
    prompt, mm = await gen.prepare_prompt(req, messages, gen.template_options(req), chat_tools)
    reasoning = gen.thinking_open(prompt)
    types = tool_parser.tool_types(chat_tools)

    req = req.model_copy(update={"max_tokens": req.max_output_tokens})
    rid, created = new_id("resp"), int(time.time())

    gen.max_new(req, len(prompt))
    events = _response_events(prompt, req, reasoning, types, rid, created, model, mm)
    if req.stream:
        return StreamingResponse(_sse(events), media_type="text/event-stream")
    return await gen.unless_disconnected(raw, _final_response(events))


async def _sse(events: AsyncIterator[dict]) -> AsyncIterator[str]:
    async for event in events:
        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


async def _final_response(events: AsyncIterator[dict]) -> dict:
    async for event in events:
        if event["type"] in ("response.completed", "response.incomplete"):
            return event["response"]
    raise HTTPException(500, "the engine did not finish this response")


async def _response_events(prompt: list[int], req: ResponsesRequest, reasoning: bool,
                           types: dict | None, rid: str, created: int,
                           model: str, mm: dict | None) -> AsyncIterator[dict]:
    seq = 0

    def emit(type_: str, **kw: object) -> dict:
        nonlocal seq
        body = {"type": type_, "sequence_number": seq, **kw}
        seq += 1
        return body

    def item_ev(type_: str, **kw: object) -> dict:
        return emit(type_, output_index=out_index, item_id=cur_id, content_index=0, **kw)

    output: list[dict] = []
    out_index = 0
    cur = None
    cur_id = None
    cur_text = ""

    def open_item(kind: str) -> list[dict]:
        nonlocal cur, cur_id, cur_text
        cur, cur_text = kind, ""
        if kind == "reasoning":
            cur_id = new_id("rs")
            return [emit("response.output_item.added", output_index=out_index,
                         item=_reasoning_item("", cur_id, "in_progress"))]
        cur_id = new_id("msg")
        return [emit("response.output_item.added", output_index=out_index,
                     item=_message_item("", cur_id, "in_progress")),
                item_ev("response.content_part.added",
                        part={"type": "output_text", "text": "", "annotations": []})]

    def close_item(status: str = "completed") -> list[dict]:
        nonlocal cur, out_index
        if cur is None:
            return []
        if cur == "reasoning":
            events = [item_ev("response.reasoning_text.done", text=cur_text)]
            item = _reasoning_item(cur_text, cur_id, status)
        else:
            events = [item_ev("response.output_text.done", logprobs=[], text=cur_text),
                     item_ev("response.content_part.done",
                             part={"type": "output_text", "text": cur_text, "annotations": []})]
            item = _message_item(cur_text, cur_id, status)
        events.append(emit("response.output_item.done", output_index=out_index, item=item))
        output.append(item)
        out_index += 1
        cur = None
        return events

    base = _response_obj(rid, created, model, req, [], None, "in_progress", None)
    yield emit("response.created", response=base)
    yield emit("response.in_progress", response=base)

    r, fr = None, "stop"
    try:
        async for e in gen.generate(prompt, req, reasoning=reasoning, types=types, mm=mm):
            if isinstance(e, ReasoningDelta):
                if cur != "reasoning":
                    for event in close_item() + open_item("reasoning"):
                        yield event
                cur_text += e.text
                yield item_ev("response.reasoning_text.delta", delta=e.text)
            elif isinstance(e, ContentDelta):
                if cur != "message":
                    for event in close_item() + open_item("message"):
                        yield event
                cur_text += e.text
                yield item_ev("response.output_text.delta", logprobs=[], delta=e.text)
            elif isinstance(e, ToolCallDone):
                for event in close_item():
                    yield event
                fid = new_id("fc")
                yield emit("response.output_item.added", output_index=out_index,
                           item=_function_item(e.call_id, e.name, "", fid, "in_progress"))
                yield emit("response.function_call_arguments.delta",
                           output_index=out_index, item_id=fid, delta=e.arguments)
                yield emit("response.function_call_arguments.done",
                           output_index=out_index, item_id=fid, name=e.name,
                           arguments=e.arguments)
                done = _function_item(e.call_id, e.name, e.arguments, fid)
                yield emit("response.output_item.done", output_index=out_index, item=done)
                output.append(done)
                out_index += 1
            elif isinstance(e, Finish):
                r, fr = e.request, e.finish_reason
        gen.check_finished(r, fr)
    except Exception:
        if not req.stream:
            raise
        log.exception("Response stream failed")
        for event in close_item("incomplete"):
            yield event
        error = {"code": "server_error", "message": gen.failure_message(fr)}
        yield emit("response.failed", response={**base, "status": "failed", "error": error, "output": output})
        return

    for event in close_item():
        yield event
    if not any(it["type"] in ("message", "function_call") for it in output):
        for event in open_item("message") + close_item():
            yield event
    status, incomplete = _status(fr)
    usage = _usage(len(prompt), r, reasoning)
    final = _response_obj(rid, created, model, req, output, usage, status, incomplete)
    yield emit(f"response.{status}", response=final)
