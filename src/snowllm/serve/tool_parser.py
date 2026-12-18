# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

import ast
import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass, field

from .tool_stream import JSONArguments, ToolFragment

MINICPM5_OPEN = '<function name="'
TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"
DSML_OPEN = "<｜DSML｜tool_calls>"
LFM_OPEN = "<|tool_call_start|>"
GEMMA_OPEN = "<|tool_call>"
GEMMA_CLOSE = "<tool_call|>"
_GEMMA_QUOTE = '<|"|>'
_GEMMA_MARKER = re.compile(re.escape(_GEMMA_QUOTE) + "|" + re.escape(GEMMA_CLOSE))
_GEMMA_CALL = re.compile(r"call:\s*([\w.:-]+)\s*(\{.*\})", re.DOTALL)
_GEMMA_KEY = re.compile(r'"(?:\\.|[^"\\])*"|(?<=[{,])(?P<key>[^{}\[\],:"]+)(?=:)')

_FUNC = re.compile(r"<function=(.*?)>", re.DOTALL)
_DSML_BLOCK = re.compile(r"(<(?:｜DSML｜ ?)?invoke name=.*?)</(?:｜DSML｜ ?)?invoke>", re.DOTALL)
_TAGGED_FUNC = re.compile(r"^\s*([A-Za-z_][\w.:-]*)\s*(?=<arg_key>|$)", re.DOTALL)
_DSML_FUNC = re.compile(r'<(?:｜DSML｜ ?)?invoke name="(.*?)">', re.DOTALL)
_PARAM_HEADERS = {
    _FUNC: re.compile(r"<parameter=(?P<name>.*?)>\n", re.DOTALL),
    _DSML_FUNC: re.compile(r'<(?:｜DSML｜ ?)?parameter name="(?P<name>.*?)" string="(?P<string>true|false)">', re.DOTALL),
    _TAGGED_FUNC: re.compile(r"<arg_key>(?P<name>.*?)</arg_key>\s*<arg_value>", re.DOTALL),
}
_CLOSERS = {TOOL_OPEN: TOOL_CLOSE, DSML_OPEN: "</｜DSML｜tool_calls>",
            "<｜DSML｜ calls>": "</｜DSML｜ calls>", LFM_OPEN: "<|tool_call_end|>", GEMMA_OPEN: GEMMA_CLOSE}
_NON_GEMMA_OPENINGS = tuple(marker for marker in _CLOSERS if marker != GEMMA_OPEN)
_ENDS = {
    _FUNC: ("\n</parameter>",),
    _DSML_FUNC: ("</｜DSML｜parameter>", "</｜DSML｜ parameter>", "</parameter>"),
    _TAGGED_FUNC: ("</arg_value>",),
}
_PARAMS = {
    fmt: re.compile(header.pattern + r"(?P<value>.*?)(?:" + "|".join(map(re.escape, _ENDS[fmt])) + ")", re.DOTALL)
    for fmt, header in _PARAM_HEADERS.items()
}


@dataclass
class ToolCall:
    name: str
    arguments: dict
    raw: str | None = field(default=None, compare=False)

    def serialize(self):
        if self.raw is not None:
            if _load_finite_json(self.raw) != self.arguments:
                raise ValueError("Streamed arguments do not match the parsed call")
            return self.raw
        return json.dumps(self.arguments, ensure_ascii=False, allow_nan=False)


def _load_finite_json(raw: str) -> object:
    nonfinite = False

    def number(text: str) -> float:
        nonlocal nonfinite
        value = float(text)
        if not math.isfinite(value):
            nonfinite = True
        return value

    # Validate after parsing so unquoted tool text like "1e400 entries" still falls back to a string.
    value = json.loads(raw, parse_float=number, parse_constant=number)
    if nonfinite:
        raise OverflowError("tool argument must be a finite JSON number")
    return value


def _inkling_call(frame, invoke_id, decode, stops):
    if invoke_id not in frame:
        return None
    divider = frame.index(invoke_id)
    name = decode(frame[1:divider])
    if not name.strip():
        return None
    if stops:
        text = decode(frame[1:])
        if any(stop and stop in text for stop in stops):
            return None
    try:
        value = _load_finite_json(decode(frame[divider + 1:]))
    except (ValueError, OverflowError, RecursionError):
        return None
    if isinstance(value, dict) and value.get("name") == name and isinstance(value.get("args"), dict):
        return ToolCall(name, value["args"])
    return None


async def inkling_tool_frames(tokens, channels, invoke_id, decode, stops, *, stream=False):
    preview = None
    frame = []
    async for token in tokens:
        channel = channels.get(token)
        if frame and channel is None:
            frame.append(token)
            if stream and not stops:
                if token == invoke_id and preview is None:
                    preview = JSONArguments("args", {decode(frame[1:-1])})
                    start, sent = len(frame), 0
                elif preview:
                    text = decode(frame[start:])
                    if not text.endswith("\ufffd"):
                        for fragment in preview.feed(text[sent:]):
                            yield fragment
                        sent = len(text)
            continue
        if frame:
            call = _inkling_call(frame, invoke_id, decode, stops) if channel == "end" else None
            if preview and preview.name is not None:
                if call is None:
                    raise ValueError("Invalid streamed invoke frame")
                call.raw = preview.arguments()
            preview = None
            if call is None:
                for buffered in frame:
                    yield buffered
            else:
                yield call
            frame.clear()
        if channel == "role":
            frame.append(token)
        else:
            yield token
    if not preview or preview.name is None:
        for buffered in frame:
            yield buffered


async def qwen4_tool_frames(tokens, frame_ids, reasoning, think_close, decode, tools, stops, *, stream=False):
    preview = NativePreview(tools) if stream and not stops else None
    opening, closing = frame_ids
    frame = []
    async for token in tokens:
        if reasoning:
            reasoning = token != think_close
            yield token
        elif not frame and token != opening:
            yield token
        elif frame and token == closing:
            text = decode(frame[1:])
            valid = (text.startswith("\n<function=") and text.endswith("</function>\n")
                     and not any(s and s in text for s in stops))
            calls = _parse_calls(text, tools, TOOL_OPEN) if valid else []
            if preview:
                if len(calls) != 1 and preview.name is not None:
                    raise ValueError("Invalid streamed function frame")
                preview = NativePreview(tools)
            if len(calls) == 1:
                yield calls[0]
            else:
                for buffered in frame:
                    yield buffered
                yield closing
            frame.clear()
        else:
            frame.append(token)
            if preview:
                text = decode(frame[1:])
                if text.startswith("\n<function=") and not text.endswith("\ufffd"):
                    for fragment in preview.feed(TOOL_OPEN, text):
                        yield fragment
    if not preview or preview.name is None:
        for buffered in frame:
            yield buffered


def holdback(buf: str, *markers: str) -> tuple[str, str]:
    keep = max((k for m in markers for k in range(1, len(m)) if buf.endswith(m[:k])), default=0)
    return (buf[:-keep], buf[-keep:]) if keep else (buf, "")


def _json_type(p: dict) -> str:
    alts = p.get("anyOf") or p.get("oneOf")
    t = [a.get("type", "") for a in alts if isinstance(a, dict)] if alts else p.get("type", "")
    t = [x for x in t if x != "null"] if isinstance(t, list) else [t]
    return t[0] if len(t) == 1 else ""


def tool_types(tools: list[dict] | None) -> dict[str, dict[str, str]] | None:
    if not tools:
        return None
    out: dict[str, dict[str, str]] = {}
    for t in tools:
        fn = t.get("function", t)
        name = fn.get("name")
        if not name:
            continue
        props = (fn.get("parameters") or {}).get("properties") or {}
        out[name] = {k: _json_type(v) for k, v in props.items() if isinstance(v, dict)}
    return out


def _convert(raw: str, typ: str) -> object:
    if typ == "string":
        return raw
    try:
        return _load_finite_json(raw)
    except ValueError:
        return raw


def _parameter_type(match, types):
    key = match["name"].strip()
    hint = "string" if match.groupdict().get("string") == "true" else ""
    return key, types.get(key) or hint


def _parse_block(body: str, types: dict[str, dict[str, str]] | None) -> ToolCall | None:
    body = body.strip()
    for func, param in _PARAMS.items():
        if m := func.match(body):
            break
    else:
        return None
    name = m.group(1).strip()
    ptypes = (types or {}).get(name, {})
    rest = body[m.end():].rstrip()
    if func is _FUNC:
        rest = rest.removesuffix("</function>")
    end = 0
    args = {}
    for p in param.finditer(rest):
        if rest[end:p.start()].strip():
            return None
        end = p.end()
        k, typ = _parameter_type(p, ptypes)
        args[k] = _convert(p["value"], typ)
    return None if rest[end:].strip() else ToolCall(name, args)


def _literal(node: ast.AST) -> object:
    if isinstance(node, ast.Name) and node.id in ("true", "false", "null"):
        return {"true": True, "false": False, "null": None}[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_literal(v) for v in node.elts]
    if isinstance(node, ast.Dict):
        keys = [_literal(k) for k in node.keys]
        if not all(isinstance(k, str) for k in keys):
            raise ValueError("tool argument object keys must be strings")
        return dict(zip(keys, (_literal(v) for v in node.values)))
    value = ast.literal_eval(node)
    json.dumps(value, allow_nan=False)
    return value


def _parse_calls(body: str, types: dict[str, dict[str, str]] | None,
                 opening: str) -> list[ToolCall]:
    try:
        if opening == MINICPM5_OPEN:
            element = ET.fromstring(opening + body + "</function>")
            name = element.attrib["name"]
            if not name.strip() or (element.text or "").strip():
                return []
            args = {}
            for param in element:
                if param.tag != "param" or set(param.attrib) != {"name"} or len(param) or (param.tail or "").strip():
                    return []
                key = param.attrib["name"]
                args[key] = _convert(param.text or "", (types or {}).get(name, {}).get(key, ""))
            return [ToolCall(name, args)]
        if opening == GEMMA_OPEN:
            match = _GEMMA_CALL.fullmatch(body.strip())
            if not match:
                return []
            parts = match[2].split(_GEMMA_QUOTE)
            if len(parts) % 2 == 0:
                return []
            # Literal strings can contain newlines, quotes and arbitrary JSON punctuation.
            for i, part in enumerate(parts):
                parts[i] = json.dumps(part) if i % 2 else _GEMMA_KEY.sub(
                    lambda m: json.dumps(m["key"].strip()) if m["key"] else m[0], part)
            return [ToolCall(match[1], _load_finite_json("".join(parts)))]
        if opening != LFM_OPEN:
            call = _parse_block(body, types)
            return [call] if call else []
        body = body.strip()
        expr = ast.parse(body, mode="eval").body
        if not isinstance(expr, ast.List):
            return []
        calls = []
        for node in expr.elts:
            if not isinstance(node, ast.Call) or node.args:
                return []
            func, parts = node.func, []
            while isinstance(func, ast.Attribute):
                parts.append(func.attr)
                func = func.value
            if not isinstance(func, ast.Name):
                return []
            name = ".".join([func.id, *reversed(parts)])
            args = {}
            for kw in node.keywords:
                if kw.arg is None or kw.arg in args:
                    return []
                args[kw.arg] = _literal(kw.value)
            calls.append(ToolCall(name, args))
        return calls
    except (ET.ParseError, SyntaxError, ValueError, TypeError, OverflowError, RecursionError):
        return []


def parse_tool_calls(text: str, types: dict[str, dict[str, str]] | None) -> tuple[str, list[ToolCall]]:
    parser = StreamingToolParser(types)
    visible, calls = parser.push(text)
    tail, last = parser.finish()
    return visible + tail, calls + last


class StreamingToolParser:
    def __init__(self, types: dict[str, dict[str, str]] | None, *, gemma: bool | None = None,
                 minicpm5: bool = False, stream: bool = False) -> None:
        self.preview = NativePreview(types) if stream else None
        self.types = types
        self.openings = _CLOSERS.keys()
        if gemma is not None:
            self.openings = (GEMMA_OPEN,) if gemma else _NON_GEMMA_OPENINGS
        if minicpm5:
            self.openings = (MINICPM5_OPEN,)
        self.buf = ""
        self.opening = ""
        self.gemma_scanned = 0
        self.gemma_quoted = False

    def _gemma_frame(self) -> tuple[str, str, str]:
        # Find a closing marker outside quoted arguments across arbitrary stream boundaries.
        for marker in _GEMMA_MARKER.finditer(self.buf, self.gemma_scanned):
            self.gemma_scanned = marker.end()
            if marker[0] == _GEMMA_QUOTE:
                self.gemma_quoted = not self.gemma_quoted
            elif not self.gemma_quoted:
                self.gemma_scanned = 0
                return self.buf[:marker.start()], GEMMA_CLOSE, self.buf[marker.end():]
        self.gemma_scanned = max(self.gemma_scanned, len(self.buf) - len(GEMMA_CLOSE) + 1)
        return self.buf, "", ""

    def events(self, delta: str) -> Iterator[str | ToolCall | ToolFragment]:
        yield from self._events(delta)
        if self.preview and self.opening:
            yield from self.preview.feed(self.opening, self.buf)

    def _calls(self, body):
        calls = _parse_calls(body, self.types, self.opening)
        if self.preview:
            if not calls and self.preview.name is not None:
                raise ValueError("Invalid streamed tool call")
            self.preview = NativePreview(self.types)
        return calls

    def _events(self, delta):
        self.buf += delta
        while self.buf:
            if not self.opening:
                i, opening = min(((i, o) for o in self.openings if (i := self.buf.find(o)) >= 0),
                                 default=(-1, ""))
                if i < 0:
                    visible, self.buf = holdback(self.buf, *self.openings)
                    if visible:
                        yield visible
                    return
                if i:
                    yield self.buf[:i]
                self.buf = self.buf[i + len(opening):]
                self.opening = opening
            if self.opening == MINICPM5_OPEN:
                pos = 0
                while True:
                    close_at = self.buf.find("</function>", pos)
                    if close_at < 0:
                        return
                    cdata = self.buf.find("<![CDATA[", pos, close_at)
                    if cdata < 0:
                        break
                    end = self.buf.find("]]>", cdata + 9)
                    if end < 0:
                        return
                    pos = end + 3
                body, rest = self.buf[:close_at], self.buf[close_at + len("</function>"):]
                calls = self._calls(body)
                yield from calls or [self.opening + body + "</function>"]
                self.buf, self.opening = rest, ""
                continue
            if self.opening == GEMMA_OPEN:
                body, close, rest = self._gemma_frame()
            else:
                body, close, rest = self.buf.partition(_CLOSERS[self.opening])
            if self.opening in (TOOL_OPEN, LFM_OPEN, GEMMA_OPEN):
                if not close:
                    return
                yield from self._calls(body)
            else:
                end = 0
                for match in _DSML_BLOCK.finditer(body):
                    yield from self._calls(match.group(1))
                    end = match.end()
                if not close:
                    self.buf = body[end:]
                    return
            if self.preview and self.preview.name is not None:
                raise ValueError("Incomplete streamed tool call")
            self.buf, self.opening = rest, ""

    def push(self, delta: str) -> tuple[str, list[ToolCall]]:
        text, calls = [], []
        for event in self.events(delta):
            if isinstance(event, str):
                text.append(event)
            elif isinstance(event, ToolCall):
                calls.append(event)
        return "".join(text), calls

    def finish(self) -> tuple[str, list[ToolCall]]:
        tail, opening = self.buf, self.opening
        self.buf = self.opening = ""
        self.gemma_scanned = 0
        self.gemma_quoted = False
        if self.preview:
            self.preview = NativePreview(self.types)
        if opening == MINICPM5_OPEN:
            return opening + tail, []
        if opening == LFM_OPEN:
            return "", _parse_calls(tail, self.types, opening)
        return ("" if opening else tail), []


_HEADERS = {
    GEMMA_OPEN: re.compile(r'call:\s*([\w.:-]+)\s*\{'),
    MINICPM5_OPEN: re.compile(r'([^"&\r\n]+)">'),
    LFM_OPEN: re.compile(r'\[\s*([\w.]+)\s*\('),
}
_STRING_KEYS = {
    GEMMA_OPEN: re.compile(r'([^{}\[\],:"<]+):\s*<\|"\|>'),
    LFM_OPEN: re.compile(r"""(\w+)\s*=\s*(['"])"""),
    MINICPM5_OPEN: re.compile(r'<param name="([^"&\r\n]+)">'),
}


class NativePreview:
    def __init__(self, types):
        self.types = types or {}
        self.name = None
        self.pos = 0
        self.first = True
        self.ends = ()
        self.paused = False

    def feed(self, opening, body):
        if self.paused:
            return
        if self.name is None:
            text = body.lstrip()
            if opening == TOOL_OPEN:
                fmt = _FUNC if text.startswith("<") else _TAGGED_FUNC
            else:
                fmt = _HEADERS.get(opening, _DSML_FUNC)
            match = fmt.match(text)
            if not match or (fmt is _TAGGED_FUNC and match.end() == len(text)):
                return
            self.name = match[1] if opening == MINICPM5_OPEN else match[1].strip()
            self.fmt = fmt
            self.pos = len(body) - len(text) + match.end()
            yield ToolFragment(self.name, "{")
        while self.pos < len(body):
            if self.ends:
                yield from self._string(opening, body[self.pos:])
                if self.ends:
                    return
            else:
                part = self._parameter(opening, body)
                if part is None:
                    return
                yield ToolFragment(self.name, ("" if self.first else ", ") + part)
                self.first = False

    def _string(self, opening, tail):
        close = min(((i, m) for m in self.ends if (i := tail.find(m)) >= 0), default=None)
        stable = tail[:close[0]] if close else holdback(tail, *self.ends)[0]
        # Defer Python escapes, XML entities and line-ending normalization to the full parser.
        if opening == LFM_OPEN and "\\" in stable:
            self.paused = True
            stable = stable.split("\\", 1)[0]
        elif opening == MINICPM5_OPEN:
            unsafe = r'[\r<&]' if self.ends == ("</param>",) else r'\r|\]\]>'
            if match := re.search(unsafe, stable):
                self.paused = True
                stable = stable[:match.start()]
        if stable:
            yield ToolFragment(self.name, json.dumps(stable, ensure_ascii=False)[1:-1])
        self.pos += len(stable)
        if close and not self.paused:
            self.pos += len(close[1])
            self.ends = ()
            yield ToolFragment(self.name, '"')

    def _parameter(self, opening, body):
        tail = body[self.pos:].lstrip()
        if not self.first and opening in (LFM_OPEN, GEMMA_OPEN):
            if not tail.startswith(","):
                return None
            tail = tail[1:].lstrip()
        pos = len(body) - len(tail)
        types = self.types.get(self.name, {})
        if opening in _STRING_KEYS:
            match = _STRING_KEYS[opening].match(tail)
            if not match:
                return None
            key = match[1] if opening == MINICPM5_OPEN else match[1].strip()
            if opening == MINICPM5_OPEN:
                if types.get(key) != "string":
                    self.paused = True
                    return None
                if tail.startswith("<![CDATA[", match.end()):
                    pos += len("<![CDATA[")
                    self.ends = ("]]></param>",)
                elif "<![CDATA[".startswith(tail[match.end():]):
                    return None
                else:
                    self.ends = ("</param>",)
            else:
                self.ends = (_GEMMA_QUOTE if opening == GEMMA_OPEN else match[2],)
        else:
            match = _PARAM_HEADERS[self.fmt].match(tail)
            if not match:
                return None
            key, typ = _parameter_type(match, types)
            if typ != "string":
                full = _PARAMS[self.fmt].match(tail)
                if not full:
                    return None
                try:
                    value = json.dumps(_convert(full["value"], typ), ensure_ascii=False, allow_nan=False)
                    value.encode("utf-8")
                except (ValueError, OverflowError, RecursionError):
                    self.paused = True
                    return None
                self.pos = pos + full.end()
                return json.dumps(key, ensure_ascii=False) + ": " + value
            self.ends = _ENDS[self.fmt]
        self.pos = pos + match.end()
        return json.dumps(key, ensure_ascii=False) + ': "'
