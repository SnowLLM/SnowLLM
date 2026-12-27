// SPDX-License-Identifier: Apache-2.0
import { readEvents } from './stream.js?v=2';
import { t } from './i18n.js';

const maxCalls = 2;
const unary = new Map([
  ...['abs', 'sign', 'round', 'trunc', 'floor', 'ceil', 'sqrt', 'cbrt', 'exp', 'log2', 'log10',
    'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'sinh', 'cosh', 'tanh', 'asinh', 'acosh', 'atanh']
    .map(name => [name, Math[name]]),
  ['ln', Math.log],
  ['to_radians', a => a * (Math.PI / 180)],
  ['to_degrees', a => a * (180 / Math.PI)],
]);
const binary = new Map([
  ['add', (a, b) => a + b],
  ['subtract', (a, b) => a - b],
  ['multiply', (a, b) => a * b],
  ['divide', (a, b) => a / b],
  ['remainder', (a, b) => a % b],
  ['power', Math.pow],
  ['min', Math.min],
  ['max', Math.max],
  ['hypot', Math.hypot],
  ['atan2', Math.atan2],
  ['log_base', (a, b) => b > 0 && b !== 1 ? Math.log(a) / Math.log(b) : NaN],
  ['percent_of', (a, b) => a * b / 100],
  ['percent_change', (a, b) => (b - a) / a * 100],
]);
const functions = [
  {
    name: 'get_current_time',
    description: "Get the current date, time, UTC offset and time zone on the user's device.",
    parameters: {type: 'object', properties: {}, additionalProperties: false},
  },
  {
    name: 'calculate',
    description: `Calculate with a and b for ${[...binary.keys()].join(', ')}. Otherwise use only a. ` +
      'Angles in radians. log_base uses base b. percent_of returns a% of b. percent_change is from a to b.',
    parameters: {
      type: 'object',
      properties: {
        operation: {type: 'string', enum: [...binary.keys(), ...unary.keys()]},
        a: {type: 'number'},
        b: {type: 'number'},
      },
      required: ['operation', 'a'],
      additionalProperties: false,
    },
  },
];

function currentTime() {
  const now = new Date();
  const minutes = -now.getTimezoneOffset();
  const pad = value => String(value).padStart(2, '0');
  const offset = (minutes < 0 ? '-' : '+') + pad(Math.floor(Math.abs(minutes) / 60)) + ':' + pad(Math.abs(minutes) % 60);
  const local = new Date(now.getTime() + minutes * 60000).toISOString().slice(0, 19);
  return {datetime: local + offset, timezone: Intl.DateTimeFormat().resolvedOptions().timeZone};
}

function execute(run) {
  if (run.name === 'get_current_time') {
    run.result = currentTime();
    return;
  }
  const {operation, a, b} = run.args;
  if (((operation === 'divide' || operation === 'remainder') && b === 0) ||
      (operation === 'percent_change' && a === 0)) {
    run.error = 'Cannot divide by zero.';
    return;
  }
  const result = binary.has(operation) ? binary.get(operation)(a, b) : unary.get(operation)(a);
  if (Number.isNaN(result)) run.error = 'This operation has no real result.';
  else if (!Number.isFinite(result) || [a, b ?? 0, result].some(n => Math.abs(n) > Number.MAX_SAFE_INTEGER)) {
    run.error = 'Number outside the supported range.';
  } else run.result = {result};
}

function appendCall(call, fragments) {
  for (const fragment of fragments) {
    const fn = fragment.function;
    if (fragment.index !== 0 || !fn || (fragment.id && call.id) || (fn.name && call.name) ||
        (fragment.type && fragment.type !== 'function') || typeof (fn.arguments ?? '') !== 'string') {
      throw new Error(t('Invalid tool call.'));
    }
    call.id ||= fragment.id;
    call.name ||= fn.name;
    call.args += fn.arguments ?? '';
    if (call.args.length > 8192) throw new Error(t('Invalid tool call.'));
  }
}

function parseCall(call, tools) {
  if (typeof call.id !== 'string' || !call.id || !tools.some(tool => tool.function.name === call.name)) {
    throw new Error(t('Unexpected tool call.'));
  }
  let args;
  try { args = JSON.parse(call.args); } catch {}
  if (!args || typeof args !== 'object' || Array.isArray(args)) throw new Error(t('Invalid tool call.'));
  const count = Object.keys(args).length;
  if (call.name === 'get_current_time' && count === 0) return args;
  if (call.name === 'calculate' && Number.isFinite(args.a)) {
    if (count === 2 && unary.has(args.operation)) return args;
    if (count === 3 && binary.has(args.operation) && Number.isFinite(args.b)) return args;
  }
  throw new Error(t('Invalid tool call.'));
}

async function generate(payload, assistant, signal, update) {
  const started = performance.now();
  const response = await fetch('/daemon/inference/chat/completions', {method: 'POST',
    headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload), signal});
  if (response.status === 499) { assistant.outcome = 'stopped'; return; }
  if (!response.ok) {
    let detail = t('Generation failed ({0})', response.status);
    try { const data = await response.json(); detail = data.detail || data.error?.message || detail; } catch {}
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
  }
  const call = {args: ''};
  let firstToken = null, usage, finish;
  const completed = await readEvents(response.body, chunk => {
    if (chunk.error) throw new Error(chunk.error.message || t('Generation failed.'));
    if (chunk.usage) usage = chunk.usage;
    const choice = chunk.choices?.[0], delta = choice?.delta || {};
    if (choice?.finish_reason) finish = choice.finish_reason;
    if (!delta.content && !delta.reasoning_content && !delta.tool_calls?.length) return;
    firstToken ??= performance.now();
    if (delta.tool_calls) appendCall(call, delta.tool_calls);
    assistant.content += delta.content || '';
    assistant.reasoning += delta.reasoning_content || '';
    update();
  });
  if (!completed) assistant.outcome = 'interrupted';
  else if (finish === 'length') assistant.outcome = 'length';
  else if (finish === 'tool_calls') return call;
  else if (call.id || call.name || call.args) throw new Error(t('Invalid tool call.'));
  else if (!assistant.content.trim()) {
    assistant.outcome = 'failed';
    assistant.error = 'The model returned no answer.';
  }
  assistant.metrics = {ttft_seconds: firstToken === null ? null : (firstToken - started) / 1000};
  if (usage) {
    const timing = usage.timings || {};
    Object.assign(assistant.metrics, {prompt_tokens: usage.prompt_tokens, completion_tokens: usage.completion_tokens,
      total_seconds: (performance.now() - started) / 1000,
      prefill_tok_s: timing.prefill_tok_s, decode_tok_s: timing.decode_tok_s});
  }
}

export async function chatTurn(payload, assistant, {enabled, signal, update, approve}) {
  if (enabled.length) {
    payload.tools = functions.filter(fn => enabled.includes(fn.name)).map(fn => ({type: 'function', function: fn}));
    if (payload.tools.length !== enabled.length) throw new Error(t('Tool unavailable.'));
    payload.parallel_tool_calls = false;
  }
  for (let i = 0; i <= maxCalls; i++) {
    const reasoningStart = assistant.reasoning.length;
    const call = await generate(payload, assistant, signal, update);
    if (!call || signal.aborted) return;
    const args = parseCall(call, payload.tool_choice === 'none' ? [] : payload.tools || []);
    const {id, name} = call;
    const run = {name, args, preamble: assistant.content};
    (assistant.runs ??= []).push(run);
    const message = {role: 'assistant', content: assistant.content,
      tool_calls: [{id, type: 'function', function: {name, arguments: JSON.stringify(args)}}]};
    const reasoning = assistant.reasoning.slice(reasoningStart);
    if (reasoning) message.reasoning_content = reasoning;
    assistant.content = '';
    const allowed = await approve(run, signal);
    signal.throwIfAborted();
    if (allowed) execute(run);
    else run.error = 'Tool request declined.';
    update();
    payload.messages.push(message, {role: 'tool', tool_call_id: id,
      content: JSON.stringify(run.error ? {error: run.error} : run.result)});
    if (run.error || i + 1 === maxCalls) payload.tool_choice = 'none';
  }
}
