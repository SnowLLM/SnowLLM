# SPDX-License-Identifier: MIT
# Copyright (c) 2023 DeepSeek
# Adapted from DeepSeek-V4.1-Flash-1214 encoding/encoding.py; see LICENSE-DeepSeek.txt.

from functools import lru_cache
from string import Formatter
from typing import Iterable, Any, Dict, List, Union, Optional, Tuple
import copy
import json
import re
bos_token: str = '<｜begin▁of▁sentence｜>'
eos_token: str = '<｜end▁of▁sentence｜>'
thinking_start_token: str = '<think>'
thinking_end_token: str = '</think>'
dsml_token: str = '｜DSML｜'
USER_SP_TOKEN = '<｜User｜>'
ASSISTANT_SP_TOKEN = '<｜Assistant｜>'
LATEST_REMINDER_SP_TOKEN = '<｜latest_reminder｜>'
IMAGE_PLACEHOLDER = '<｜deepseek_image｜>'
IMAGE_TAG_PATTERN = re.compile('<image>(.*?)</image>', re.DOTALL)
DS_TASK_SP_TOKENS = {'action': '<｜action｜>', 'query': '<｜query｜>', 'authority': '<｜authority｜>', 'domain': '<｜domain｜>', 'title': '<｜title｜>', 'read_url': '<｜read_url｜>'}
VALID_TASKS = set(DS_TASK_SP_TOKENS.keys())
system_msg_template: str = '{content}'
user_msg_template: str = '{content}'
latest_reminder_msg_template: str = '{content}'
assistant_msg_template: str = '{reasoning}{content}{tool_calls}' + eos_token
assistant_msg_wo_eos_template: str = '{reasoning}{content}{tool_calls}'
thinking_template: str = '{reasoning_content}'
response_format_template: str = '## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}'
tool_output_template: str = '<tool_result>{content}</tool_result>'

class _Prompt(str):
    special_spans: Tuple[Tuple[int, int], ...]

    def __new__(cls, text: str, special_spans: Tuple[Tuple[int, int], ...]=()) -> '_Prompt':
        result = super().__new__(cls, text)
        result.special_spans = special_spans
        return result

    def __add__(self, other: str) -> '_Prompt':
        if not isinstance(other, str):
            return NotImplemented
        return _join_prompts([self, other])

    def __radd__(self, other: str) -> '_Prompt':
        if not isinstance(other, str):
            return NotImplemented
        return _join_prompts([other, self])

def _join_prompts(parts: Iterable[str], separator: str='') -> _Prompt:
    texts: List[str] = []
    spans: List[Tuple[int, int]] = []
    offset = 0
    for part in parts:
        if texts:
            offset += len(separator)
        if isinstance(part, _Prompt):
            spans.extend(((start + offset, end + offset) for start, end in part.special_spans))
        texts.append(part)
        offset += len(part)
    return _Prompt(separator.join(texts), tuple(spans))

def _special(text: str) -> _Prompt:
    return _Prompt(text, ((0, len(text)),) if text else ())

def _format_prompt(template: str, **values: object) -> _Prompt:
    parts: List[str] = []
    for literal, field, format_spec, conversion in Formatter().parse(template):
        parts.append(literal)
        if field is not None:
            assert not format_spec and conversion is None
            value = values[field]
            parts.append(value if isinstance(value, _Prompt) else format(value, ''))
    return _join_prompts(parts)

_GROUNDING_TOKENS = ('<｜/polygon｜>', '<｜polygon｜>', '<｜/point｜>', '<｜point｜>', '<｜/box｜>', '<｜box｜>', '<｜/ref｜>', '<｜ref｜>')

_GROUNDING_PATTERN = re.compile('|'.join((re.escape(token) for token in _GROUNDING_TOKENS)))

def _assistant_content(text: str) -> _Prompt:
    spans = list(text.special_spans) if isinstance(text, _Prompt) else []
    spans.extend((match.span() for match in _GROUNDING_PATTERN.finditer(text)))
    return _Prompt(text, tuple(sorted(spans)))

@lru_cache(maxsize=2)
def _literal_tokenizer(backend: Any, _model_vocab_size: int, _added_token_count: int) -> Tuple[Any, Dict[str, int]]:
    from tokenizers import Tokenizer
    # Share the model, but keep added-token matching, padding and truncation off for literal spans.
    plain = Tokenizer(backend.model)
    if backend.normalizer is not None:
        plain.normalizer = backend.normalizer
    if backend.pre_tokenizer is not None:
        plain.pre_tokenizer = backend.pre_tokenizer
    if backend.post_processor is not None:
        plain.post_processor = backend.post_processor
    special_ids = {token.content: i for i, token in backend.get_added_tokens_decoder().items()}
    return plain, special_ids

def tokenize_prompt(prompt: str, tokenizer: Any) -> List[int]:
    if not isinstance(prompt, _Prompt):
        raise TypeError('Use the intact prompt returned by encode_messages() or encode_case()')
    backend = getattr(tokenizer, 'backend_tokenizer', None)
    if backend is None:
        raise TypeError('tokenize_prompt requires a Hugging Face fast tokenizer')
    plain, special_ids = _literal_tokenizer(backend, backend.get_vocab_size(with_added_tokens=False), len(backend.get_added_tokens_decoder()))
    token_ids: List[int] = []
    cursor = 0
    for start, end in prompt.special_spans:
        if start > cursor:
            token_ids.extend(plain.encode(prompt[cursor:start], add_special_tokens=False).ids)
        token = prompt[start:end]
        if token not in special_ids:
            raise ValueError(f'Tokenizer does not define control token {token!r}')
        token_ids.append(special_ids[token])
        cursor = end
    if cursor < len(prompt):
        token_ids.extend(plain.encode(prompt[cursor:], add_special_tokens=False).ids)
    return token_ids

def to_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except:
        return json.dumps(value, ensure_ascii=True)

def tools_from_openai_format(tools):
    functions = []
    for tool in tools:
        function = dict(tool['function'])
        if tool.get('namespace') is not None:
            function['namespace'] = tool['namespace']
        function['name'] = _tool_name_for_encoding(function)
        namespace = function.pop('namespace', None)
        if isinstance(namespace, dict) and namespace.get('description'):
            function['description'] = namespace['description'] + '\n' + (function.get('description') or '')
        functions.append(function)
    return functions

def _split_tool_name(name: str, namespace: Optional[str]=None) -> Tuple[Optional[str], str]:
    prefix, separator, bare_name = name.partition('::')
    if separator:
        assert namespace in (None, prefix), f'Conflicting tool namespaces: {namespace} != {prefix}'
        namespace, name = (prefix, bare_name)
    assert '::' not in name, f"Tool name must not contain '::': {name}"
    assert namespace is None or '::' not in namespace, f"Tool namespace must not contain '::': {namespace}"
    return (namespace, name)

def _tool_name_for_encoding(tool: Dict[str, Any]) -> str:
    namespace = tool.get('namespace')
    if isinstance(namespace, dict):
        namespace = namespace['name']
    namespace, name = _split_tool_name(tool['name'], namespace)
    return name if namespace is None else f'{namespace}::{name}'

def tool_calls_from_openai_format(tool_calls):
    calls = []
    for tool_call in tool_calls:
        function = tool_call['function']
        namespace, name = _split_tool_name(function['name'], tool_call.get('namespace') or function.get('namespace'))
        call = {'name': name, 'arguments': function['arguments']}
        if namespace is not None:
            call['namespace'] = namespace
        calls.append(call)
    return calls

def _strip_input_spans(value: Any) -> Any:
    if isinstance(value, _Prompt):
        return str(value)
    if isinstance(value, dict):
        for key, item in value.items():
            value[key] = _strip_input_spans(item)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            value[index] = _strip_input_spans(item)
    return value


def merge_tool_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    for msg in messages:
        msg = _strip_input_spans(copy.deepcopy(msg))
        role = msg.get('role')
        if role == 'tool':
            content = msg.get('content', '')
            if msg.get('content_blocks') and (not isinstance(msg.get('content'), str)):
                content = msg['content_blocks']
            tool_block = {'type': 'tool_result', 'tool_use_id': msg.get('tool_call_id', ''), 'content': content}
            if merged and merged[-1].get('role') == 'user' and ('content_blocks' in merged[-1]):
                merged[-1]['content_blocks'].append(tool_block)
            else:
                merged.append({'role': 'user', 'content_blocks': [tool_block]})
        elif role == 'user':
            content_blocks = msg.get('content_blocks')
            if content_blocks is None:
                content = msg.get('content', '')
                content_blocks = content if isinstance(content, list) else [{'type': 'text', 'text': content}]
            if merged and merged[-1].get('role') == 'user' and ('content_blocks' in merged[-1]) and (merged[-1].get('task') is None):
                merged[-1]['content_blocks'].extend(content_blocks)
            else:
                new_msg = msg
                new_msg['content_blocks'] = content_blocks
                merged.append(new_msg)
        else:
            merged.append(msg)
    return merged

def sort_tool_results_by_call_order(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    last_tool_call_order: Dict[str, int] = {}
    for msg in messages:
        role = msg.get('role')
        if role == 'assistant' and msg.get('tool_calls'):
            last_tool_call_order = {}
            for idx, tc in enumerate(msg['tool_calls']):
                tc_id = tc.get('id') or tc.get('function', {}).get('id', '')
                if tc_id:
                    last_tool_call_order[tc_id] = idx
        elif role == 'user' and msg.get('content_blocks'):
            tool_blocks = [b for b in msg['content_blocks'] if b.get('type') == 'tool_result']
            if len(tool_blocks) > 1 and last_tool_call_order:
                sorted_blocks = sorted(tool_blocks, key=lambda b: last_tool_call_order.get(b.get('tool_use_id', ''), 0))
                sorted_idx = 0
                new_blocks = []
                for block in msg['content_blocks']:
                    if block.get('type') == 'tool_result':
                        new_blocks.append(sorted_blocks[sorted_idx])
                        sorted_idx += 1
                    else:
                        new_blocks.append(block)
                msg['content_blocks'] = new_blocks
    return messages
SYSTEM_SP_TOKEN = '<｜System｜>'
tool_calls_block_name: str = ' calls'
tool_call_tag_name: str = ' invoke'
tool_parameter_tag_name: str = ' parameter'
tool_call_template: str = '<{dsml_token}{tool_call_tag_name} name="{name}">\n{arguments}\n</{dsml_token}{tool_call_tag_name}>'
tool_calls_template = '<{dsml_token}{tc_block_name}>\n{tool_calls}\n</{dsml_token}{tc_block_name}>'
REASONING_EFFORT_TEMPLATE = 'Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n'
REASONING_EFFORT_MAPPINGS: Dict[str, int] = {'low': 50, 'high': 75, 'max': 100}
DEFAULT_REASONING_EFFORT = 'high'

def render_reasoning_effort(index: int, thinking_mode: str, effort: Union[str, int, None]) -> str:
    if effort is None:
        effort = DEFAULT_REASONING_EFFORT
    assert type(effort) is int and 1 <= effort <= 100 or effort in REASONING_EFFORT_MAPPINGS, f'Invalid reasoning effort for deepseek_v41: {effort}, should be int within [1,100] or {list(REASONING_EFFORT_MAPPINGS)}'
    if type(effort) is str:
        effort = REASONING_EFFORT_MAPPINGS[effort]
    if index == 0 and thinking_mode == 'thinking':
        return REASONING_EFFORT_TEMPLATE.format(budget=effort)
    return ''
TOOLS_TEMPLATE = '## Tools\n\nYou have access to a set of tools to help answer the user\'s question. You can invoke tools by writing a "<{dsml_token}{tc_block_name}>" block like the following:\n\n<{dsml_token}{tc_block_name}>\n<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME">\n<{dsml_token}{tool_parameter_tag_name} name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{dsml_token}{tool_parameter_tag_name}>\n...\n</{dsml_token}{tool_call_tag_name}>\n<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME2">\n...\n</{dsml_token}{tool_call_tag_name}>\n</{dsml_token}{tc_block_name}>\n\nString parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.\n\nIf thinking_mode is enabled (triggered by {thinking_start_token}), you MUST output your complete reasoning inside {thinking_start_token}...{thinking_end_token} BEFORE any tool calls or final response.\n\nOtherwise, output directly after {thinking_end_token} with tool calls or final response.\n\n### Available Tool Schemas\n\n{tool_schemas}\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n'

def render_tools(tools: List[Dict[str, Union[str, Dict[str, Any]]]]) -> str:
    tools_json = [to_json(t) for t in tools]
    return _format_prompt(TOOLS_TEMPLATE, tool_schemas='\n'.join(tools_json), dsml_token=_special(dsml_token), tc_block_name=tool_calls_block_name, tool_call_tag_name=tool_call_tag_name, tool_parameter_tag_name=tool_parameter_tag_name, thinking_start_token=_special(thinking_start_token), thinking_end_token=_special(thinking_end_token))

def encode_arguments_to_dsml(tool_call: Dict[str, Any]) -> str:
    p_dsml_template = '<{dsml_token}{tool_parameter_tag_name} name="{key}" string="{is_str}">{value}</{dsml_token}{tool_parameter_tag_name}>'
    P_dsml_strs = []
    arguments = tool_call['arguments']
    if not isinstance(arguments, dict):
        for _ in range(2):
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except Exception:
                    break
            else:
                break
        if not isinstance(arguments, dict):
            arguments = {'arguments': tool_call['arguments']}
    for k, v in arguments.items():
        P_dsml_strs.append(_format_prompt(p_dsml_template, dsml_token=_special(dsml_token), tool_parameter_tag_name=tool_parameter_tag_name, key=_assistant_content(str(k)), is_str='true' if isinstance(v, str) else 'false', value=_assistant_content(v if isinstance(v, str) else to_json(v))))
    return _join_prompts(P_dsml_strs, '\n')

def find_last_user_index(messages: List[Dict[str, Any]]) -> int:
    last_user_index = -1
    for idx in range(len(messages) - 1, -1, -1):
        role = messages[idx].get('role')
        if role == 'user' or (role == 'system' and idx > 0):
            content_blocks = messages[idx].get('content_blocks')
            if content_blocks and (not any((block.get('type') in ('text', 'image', 'image_url') for block in content_blocks))):
                continue
            last_user_index = idx
            break
    return last_user_index

def render_message(index: int, messages: List[Dict[str, Any]], thinking_mode: str, drop_thinking: bool=True, reasoning_effort: Union[str, int, None]=None) -> str:
    assert 0 <= index < len(messages)
    assert thinking_mode in ['chat', 'thinking'], f'Invalid thinking_mode `{thinking_mode}`'
    msg = messages[index]
    last_user_idx = find_last_user_index(messages)
    role = msg.get('role')
    content = msg.get('content')
    tools = msg.get('tools')
    response_format = msg.get('response_format')
    tool_calls = msg.get('tool_calls')
    reasoning_content = msg.get('reasoning_content')
    wo_eos = msg.get('wo_eos', False)
    if tools:
        tools = tools_from_openai_format(tools)
    if tool_calls:
        tool_calls = tool_calls_from_openai_format(tool_calls)
    reasoning_effort_prompt = render_reasoning_effort(index, thinking_mode, reasoning_effort)
    prompt = _special(SYSTEM_SP_TOKEN if index == 0 and (reasoning_effort_prompt or role == 'system') else '')
    prompt += reasoning_effort_prompt
    if role == 'system':
        if index > 0:
            prompt += _special(SYSTEM_SP_TOKEN)
        prompt += _format_prompt(system_msg_template, content=content or '')
        if tools:
            prompt += '\n\n' + render_tools(tools)
        if response_format:
            prompt += '\n\n' + response_format_template.format(schema=to_json(response_format))
    elif role == 'user':
        prompt += _special(USER_SP_TOKEN)
        content_blocks = msg.get('content_blocks')
        if content_blocks:
            parts = []
            for block in content_blocks:
                block_type = block.get('type')
                if block_type == 'text':
                    parts.append(block.get('text', ''))
                elif block_type == 'tool_result':
                    tool_content = block.get('content', '')
                    if isinstance(tool_content, list):
                        text_parts = []
                        for b in tool_content:
                            if b.get('type') == 'text':
                                text_parts.append(b.get('text', ''))
                            else:
                                text_parts.append(f"[Unsupported {b.get('type')}]")
                        tool_content = _join_prompts(text_parts, '\n\n')
                    parts.append(_format_prompt(tool_output_template, content=tool_content))
                else:
                    parts.append(f'[Unsupported {block_type}]')
            prompt += _join_prompts(parts, '\n\n')
        else:
            prompt += content or ''
    elif role == 'latest_reminder':
        prompt += _special(LATEST_REMINDER_SP_TOKEN) + _format_prompt(latest_reminder_msg_template, content=content)
    elif role == 'tool':
        raise NotImplementedError('deepseek_v41 merges tool messages into user; please preprocess with merge_tool_messages()')
    elif role == 'assistant':
        thinking_part = ''
        tc_content = ''
        if tool_calls:
            tc_list = [_format_prompt(tool_call_template, dsml_token=_special(dsml_token), tool_call_tag_name=tool_call_tag_name, name=_tool_name_for_encoding(tc), arguments=encode_arguments_to_dsml(tc)) for tc in tool_calls]
            tc_content += '\n\n' + _format_prompt(tool_calls_template, dsml_token=_special(dsml_token), tool_calls=_join_prompts(tc_list, '\n'), tc_block_name=tool_calls_block_name)
        summary_content = _assistant_content(content or '')
        rc = _assistant_content(reasoning_content or '')
        prev_has_task = index - 1 >= 0 and messages[index - 1].get('task') is not None
        if thinking_mode == 'thinking' and (not prev_has_task):
            if not drop_thinking or index > last_user_idx:
                thinking_part = _format_prompt(thinking_template, reasoning_content=rc) + _special(thinking_end_token)
            else:
                thinking_part = ''
        if wo_eos:
            prompt += _format_prompt(assistant_msg_wo_eos_template, reasoning=thinking_part, content=summary_content, tool_calls=tc_content)
        else:
            prompt += _format_prompt(assistant_msg_template.replace(eos_token, '{eos}'), eos=_special(eos_token), reasoning=thinking_part, content=summary_content, tool_calls=tc_content)
    else:
        raise NotImplementedError(f'Unknown role: {role}')
    if index + 1 < len(messages) and messages[index + 1].get('role') not in ['assistant', 'latest_reminder']:
        return prompt
    task = messages[index].get('task')
    if task is not None:
        assert task in VALID_TASKS, f"Invalid task: '{task}'. Valid tasks are: {list(VALID_TASKS)}"
        task_sp_token = DS_TASK_SP_TOKENS[task]
        if task != 'action':
            prompt += _special(task_sp_token)
        else:
            prompt += _special(ASSISTANT_SP_TOKEN)
            prompt += _special(thinking_end_token if thinking_mode != 'thinking' else thinking_start_token)
            prompt += _special(task_sp_token)
    elif role == 'user' or (role == 'system' and index > 0):
        prompt += _special(ASSISTANT_SP_TOKEN)
        if not drop_thinking and thinking_mode == 'thinking':
            prompt += _special(thinking_start_token)
        elif drop_thinking and thinking_mode == 'thinking' and (index >= last_user_idx):
            prompt += _special(thinking_start_token)
        else:
            prompt += _special(thinking_end_token)
    return prompt

def _drop_thinking_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    last_user_idx = find_last_user_index(messages)
    result = []
    keep_roles = {'user', 'system', 'tool', 'latest_reminder', 'direct_search_results'}
    for idx, msg in enumerate(messages):
        role = msg.get('role')
        if role in keep_roles or idx >= last_user_idx:
            result.append(msg)
        elif role == 'assistant':
            msg = copy.copy(msg)
            msg.pop('reasoning_content', None)
            result.append(msg)
    return result

def _encode_messages_text(messages: List[Dict[str, Any]], thinking_mode: str, context: Optional[List[Dict[str, Any]]]=None, drop_thinking: bool=True, add_default_bos_token: bool=True, reasoning_effort: Union[str, int, None]=None) -> str:
    context = context if context else []
    full_messages = context + messages
    prompt = _special(bos_token if add_default_bos_token and len(context) == 0 else '')
    effective_drop_thinking = drop_thinking
    if any((m.get('tools') for m in full_messages)):
        effective_drop_thinking = False
    if thinking_mode == 'thinking' and effective_drop_thinking:
        full_messages = _drop_thinking_messages(full_messages)
        num_to_render = len(full_messages) - len(_drop_thinking_messages(context))
        context_len = len(full_messages) - num_to_render
    else:
        num_to_render = len(messages)
        context_len = len(context)
    for idx in range(num_to_render):
        prompt += render_message(idx + context_len, full_messages, thinking_mode=thinking_mode, drop_thinking=effective_drop_thinking, reasoning_effort=reasoning_effort)
    return prompt
