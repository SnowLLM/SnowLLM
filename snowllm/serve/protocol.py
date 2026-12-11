# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SnowLLM project

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StreamOptions(BaseModel):
    include_usage: bool = False


class VllmOptions(BaseModel):
    no_repeat_ngram_size: int = Field(0, ge=0, le=1024)
    debug: bool = False


class Common(BaseModel):
    _non_thinking: bool = False
    _tool_call_prefix: str = ""
    model: str | None = None
    max_tokens: int | None = Field(None, ge=1)
    temperature: float = 1.0
    top_p: float = Field(1.0, ge=0.0, le=1.0)
    top_k: int = 0
    presence_penalty: float = Field(0.0, ge=-2.0, le=2.0)
    frequency_penalty: float = Field(0.0, ge=-2.0, le=2.0)
    repetition_penalty: float = Field(1.0, gt=0.0)
    stop: str | list[str] | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    seed: int | None = None
    n: int | None = None
    logprobs: bool | int | None = None
    skip_special_tokens: bool = False
    vllm_xargs: VllmOptions | None = None

    @model_validator(mode="before")
    @classmethod
    def _null_is_unset(cls, data: object) -> object:
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if v is not None}
        return data


class ChatMessage(BaseModel):
    role: str
    content: str | list[dict] | None = ""
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None
    reasoning_content: str | None = None


THINK_FIELDS = ("enable_thinking", "thinking", "reasoning_effort", "preserve_thinking")


def thinking_switch(value):
    if isinstance(value, dict):
        value = value.get("type")
    if isinstance(value, (bool, int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        name = value.strip().lower()
        if name in ("false", "off", "disabled"):
            return False
        if name in ("true", "on", "enabled", "adaptive"):
            return True
    return value


class ChatRequest(Common):
    messages: list[ChatMessage]
    max_completion_tokens: int | None = Field(None, ge=1)
    chat_template_kwargs: dict = Field(default_factory=dict)
    enable_thinking: bool | None = None
    thinking: object = None
    reasoning_effort: object = None
    thinking_level: str | None = None
    preserve_thinking: object = None
    tools: list[dict] | None = None
    tool_choice: str | dict = "auto"
    parallel_tool_calls: bool = True
    response_format: dict | None = None

    def template_kwargs(self, *, gemma4: bool = False) -> dict:
        kw = dict(self.chat_template_kwargs)
        for f in THINK_FIELDS:
            v = getattr(self, f, None)
            if v is not None:
                kw.setdefault(f, v)
        if gemma4 and (level := kw.get("thinking_level", self.thinking_level)) is not None:
            kw["thinking_level"] = level
            kw.setdefault("reasoning_effort", level.strip().lower() if isinstance(level, str) else level)
        # enable_thinking and thinking name one switch; an effort sets it too ("none" off).
        switch = thinking_switch(kw.get("enable_thinking", kw.get("thinking")))
        if isinstance(effort := kw.get("reasoning_effort"), str) and effort.strip().lower() == "none":
            kw["reasoning_effort"] = "none"
        if switch is None and "reasoning_effort" in kw:
            switch = str(kw["reasoning_effort"]).lower() not in ("none", "off")
        if switch is not None:
            kw["enable_thinking"] = kw["thinking"] = switch
        return kw


class CompletionRequest(Common):
    prompt: str | list[str]


class ResponsesRequest(Common):
    input: str | list[dict]
    instructions: str | None = None
    max_output_tokens: int | None = Field(None, ge=1)
    tools: list[dict] | None = None
    tool_choice: str | dict = "auto"
    parallel_tool_calls: bool = True
    chat_template_kwargs: dict = Field(default_factory=dict)
    store: bool | None = None
    reasoning: dict | None = None
    thinking_level: str | None = None
    text: dict | None = None
    previous_response_id: str | None = None
    background: bool | None = None
    metadata: dict | None = Field(default=None)

    @property
    def reasoning_effort(self) -> object:
        return (self.reasoning or {}).get("effort")

    template_kwargs = ChatRequest.template_kwargs


class AnthropicMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str | list[dict]


class MessagesRequest(Common):
    model_config = ConfigDict(extra="forbid")

    model: str
    max_tokens: int = Field(ge=1)
    temperature: float = Field(default=1.0, ge=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    messages: list[AnthropicMessage] = Field(min_length=1)
    system: str | list[dict] | None = None
    stop_sequences: list[str] = Field(default_factory=list)
    tools: list[dict] | None = None
    tool_choice: dict | None = None
    thinking: dict | None = None
    metadata: dict | None = None
    cache_control: dict | None = None
    output_config: dict | None = None


class CountTokensRequest(MessagesRequest):
    max_tokens: int = Field(default=1, ge=1)
