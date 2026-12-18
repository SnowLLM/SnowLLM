# SPDX-License-Identifier: Apache-2.0
import json
import re
from dataclasses import dataclass


@dataclass
class ToolFragment:
    name: str
    text: str


_NAME = r'\s*\{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")\s*,\s*'
_HEADERS = {key: re.compile(_NAME + f'"{key}"' + r'\s*:\s*(?=\{)') for key in ("arguments", "args")}


class JSONArguments:
    def __init__(self, key, names):
        self.header = _HEADERS[key]
        self.names = names
        self.name = None
        self.pending = ""
        self.parts = []
        self.depth = 0
        self.quoted = self.escaped = False
        self.closed = False

    def feed(self, text):
        if self.closed or not text:
            return
        if self.name is None:
            self.pending += text
            match = self.header.match(self.pending)
            if not match:
                return
            try:
                name = json.loads(match[1])
            except ValueError:
                return
            if name not in self.names:
                return
            self.name = name
            text, self.pending = self.pending[match.end():], ""
        for i, char in enumerate(text):
            if self.escaped:
                self.escaped = False
            elif self.quoted and char == "\\":
                self.escaped = True
            elif char == '"':
                self.quoted = not self.quoted
            elif not self.quoted:
                if char == "{":
                    self.depth += 1
                elif char == "}":
                    self.depth -= 1
                    if not self.depth:
                        # Keep the actual closing brace until the enclosing call passes validation.
                        self.closed = True
                        self.pending = text[i+1:]
                        self.parts.append(text[:i+1])
                        text = text[:i]
                        break
        if not self.closed:
            self.parts.append(text)
        if text:
            yield ToolFragment(self.name, text)

    def arguments(self):
        if not self.closed:
            raise ValueError("Incomplete tool arguments")
        return "".join(self.parts)
