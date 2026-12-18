# SPDX-License-Identifier: Apache-2.0
import json
import re
from threading import Lock
from weakref import WeakKeyDictionary

from fastapi import HTTPException

from ..engine.constraints import TokenConstraint
from .tool_parser import ToolCall, _load_finite_json
from .tool_stream import JSONArguments


_tokenizers = WeakKeyDictionary()
_lock = Lock()


def _tokenizer(tokenizer, eos):
    from llguidance.hf import from_tokenizer
    with _lock:
        cache = _tokenizers.setdefault(tokenizer, {})
        if eos not in cache:
            cache[eos] = from_tokenizer(tokenizer, eos_token=list(eos))
        return cache[eos]


def _object(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def _schema(schema, *, root=False):
    # Only pass supported validation keywords to the compiler. No external references.
    if not isinstance(schema, dict):
        raise ValueError("expected a JSON Schema object")
    result = {}
    for key, value in schema.items():
        if key in ("description", "title", "examples", "default", "$schema"):
            continue
        if key == "properties":
            if not isinstance(value, dict):
                raise ValueError("properties must be an object")
            result[key] = {k: _schema(v) for k, v in value.items()}
        elif key == "items":
            result[key] = _schema(value)
        elif key == "anyOf":
            if not isinstance(value, list):
                raise ValueError("anyOf must be an array")
            result[key] = [_schema(v) for v in value]
        elif key in ("type", "required", "enum", "const", "minLength", "maxLength",
                     "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
                     "minItems", "maxItems", "additionalProperties"):
            result[key] = value
        else:
            raise ValueError(f"unsupported schema keyword {key!r}")
    if root and result.setdefault("type", "object") != "object":
        raise ValueError("function parameters must have type object")
    kind = result.get("type")
    if (kind == "object" or (isinstance(kind, list) and "object" in kind)
            or result.keys() & {"properties", "required", "additionalProperties"}):
        if result.setdefault("additionalProperties", False) is not False:
            raise ValueError("strict objects require additionalProperties=false")
        if not set(result.get("required", ())) <= result.get("properties", {}).keys():
            raise ValueError("required fields must be declared in properties")
    return result


class ToolConstraint:
    def __init__(self, tools, required, parallel, *, stream=False):
        self.functions = [tool["function"] for tool in tools]
        self.required = required
        self.parallel = parallel
        self._parts = []
        self._pending = None if required else ""
        self._sent = 0
        self._prefix = "" if stream else None
        self._preview = None
        self._complete = 0

    def compile(self, tokenizer, stops):
        from jsonschema import Draft202012Validator, SchemaError
        from llguidance import LLMatcher
        try:
            self.definitions = json.dumps(self.functions, ensure_ascii=False, allow_nan=False)
            alternatives = []
            for fn in self.functions:
                args = {"type": "object"}
                if fn.get("strict"):
                    args = _schema(fn.get("parameters", {}), root=True)
                alternatives.append(_object(name={"const": fn["name"]}, arguments=args))
            calls = dict(type="array", items={"anyOf": alternatives}, minItems=1)
            if not self.parallel:
                calls["maxItems"] = 1
            schema = _object(tool_calls=calls)
            if not self.required:
                schema = {"anyOf": [schema, _object(content={"type": "string"})]}
            Draft202012Validator.check_schema(schema)
            self.validator = Draft202012Validator(schema)
        except SchemaError as exc:
            raise HTTPException(400, f"Invalid strict tool schema: {exc.message}") from None
        except ValueError as exc:
            raise HTTPException(400, f"Invalid tool definition: {exc}") from None
        except (TypeError, OverflowError, RecursionError):
            raise HTTPException(400, "Invalid tool definition.") from None
        try:
            eos = tuple(sorted(stops))
            ll = _tokenizer(tokenizer, eos)
            grammar = LLMatcher.grammar_from_json_schema(schema, overrides={"whitespace_flexible": False})
            matcher = LLMatcher(ll, grammar, log_level=0)
            if matcher.is_error() or matcher.get_grammar_warnings():
                raise ValueError
            self.tokens = TokenConstraint(matcher, eos)
        except (TypeError, ValueError, OverflowError, RecursionError):
            raise HTTPException(400, "Cannot constrain tool calls with this schema and tokenizer.") from None

    def prompt(self, messages):
        if not messages:
            raise HTTPException(400, "the conversation is empty")
        instruction = ('Respond in JSON. To use a function return '
                       '{"tool_calls":[{"name":"function_name","arguments":{...}}]}. ')
        if self.parallel:
            instruction += 'You can include several calls in the array. '
        if not self.required:
            instruction += 'To reply without a tool return {"content":"your answer"}. '
        instruction += 'Available functions:\n' + self.definitions
        first = messages[0]
        if first["role"] == "system":
            content = first.get("content") or ""
            if isinstance(content, str):
                content = content + "\n\n" + instruction
            else:
                content = [*content, {"type": "text", "text": instruction}]
            return [{**first, "content": content}, *messages[1:]]
        return [{"role": "system", "content": instruction}, *messages]

    def feed(self, text):
        if not text:
            return ()
        self._parts.append(text)
        if self._prefix is not None:
            prefix = '{"tool_calls":['
            self._prefix += text
            if self._prefix.startswith(prefix):
                text = self._prefix[len(prefix):]
                self._prefix = self._pending = None
                self._preview = JSONArguments("arguments", {fn["name"] for fn in self.functions})
            elif not prefix.startswith(self._prefix):
                self._prefix = None
        if self._preview:
            return self._stream_calls(text)
        if self._pending is None:
            return ()
        self._pending += text
        if not self._sent:
            prefix = '{"content":"'
            if prefix.startswith(self._pending):
                return ()
            if not self._pending.startswith(prefix):
                self._pending = None
                return ()
            fragment = self._pending[len(prefix):]
        else:
            fragment = self._pending
        # A token can split a JSON escape or a UTF-16 surrogate pair.
        try:
            delta, end = json.JSONDecoder().raw_decode('"' + fragment + '"')
            delta.encode("utf-8")
        except ValueError:
            return ()
        self._pending = None if end < len(fragment) + 2 else ""
        self._sent += len(delta)
        return (delta,)

    def _stream_calls(self, text):
        while text:
            preview = self._preview
            if preview.closed:
                preview.pending += text
            else:
                yield from preview.feed(text)
            if not preview.closed or not self.parallel:
                return
            # Only publish a completed call early when the next array element starts.
            match = re.match(r"\s*}\s*,\s*(?=\{)", preview.pending)
            if not match:
                return
            raw = preview.arguments()
            try:
                call = {"name": preview.name, "arguments": _load_finite_json(raw)}
                self._validate({"tool_calls": [call]})
            except (ValueError, OverflowError, RecursionError):
                raise HTTPException(502, "Generation did not satisfy the tool constraints.") from None
            yield ToolCall(preview.name, call["arguments"], raw)
            self._complete += 1
            text = preview.pending[match.end():]
            self._preview = JSONArguments("arguments", preview.names)

    def finish(self):
        events = self.parse("".join(self._parts))
        if self._sent:
            return [events[0][self._sent:]]
        events = events[self._complete:]
        if self._preview and self._preview.name is not None:
            events[0].raw = self._preview.arguments()
        return events

    def _validate(self, value):
        if not self.validator.is_valid(value):
            raise ValueError
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")

    def parse(self, text):
        try:
            value = _load_finite_json(text)
            self._validate(value)
            if "content" in value:
                return [value["content"]]
            return [ToolCall(c["name"], c["arguments"]) for c in value["tool_calls"]]
        except (ValueError, OverflowError, RecursionError):
            pass
        raise HTTPException(502, "Generation did not satisfy the tool constraints.")


def select_tools(req, tools):
    choice = req.tool_choice
    if choice == "none":
        return None, None
    forced = choice not in ("auto", None)
    named = None
    if isinstance(choice, dict) and choice.get("type") == "function":
        fn = choice.get("function", choice)
        named = fn.get("name") if isinstance(fn, dict) else None
        if not isinstance(named, str) or not named:
            raise HTTPException(400, "Named tool_choice needs a function name.")
    elif forced and choice != "required":
        raise HTTPException(400, "Expected 'auto', 'none', 'required' or a named function tool_choice.")
    strict = False
    names = set()
    for tool in tools or ():
        fn = tool.get("function")
        if tool.get("type", "function") != "function" or not isinstance(fn, dict):
            raise HTTPException(400, "Expected a function tool.")
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise HTTPException(400, "Function tools must have unique, nonempty names.")
        names.add(name)
        params = fn.get("parameters", {})
        if not isinstance(params, dict) or not isinstance(params.get("properties", {}), dict):
            raise HTTPException(400, "Function parameters and properties must be objects.")
        if "strict" in tool:
            raise HTTPException(400, "Set strict inside the function definition.")
        if not isinstance(fn.get("strict", False), bool):
            raise HTTPException(400, "Function strict must be a boolean.")
        strict |= fn.get("strict", False)
    if not forced and not strict:
        return tools, None
    if named is not None:
        tools = [t for t in tools or () if t["function"]["name"] == named]
    if not tools:
        raise HTTPException(400, "tool_choice requires a matching declared function.")
    if req.vllm_xargs and req.vllm_xargs.no_repeat_ngram_size:
        raise HTTPException(400, "no_repeat_ngram_size conflicts with constrained tool calls.")
    # Both the template and the response parser must skip the native tool format.
    return None, ToolConstraint(tools, forced, req.parallel_tool_calls and named is None, stream=req.stream)
