// SPDX-License-Identifier: Apache-2.0
// CPU-only: node --test tests/test_webui.mjs
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import vm from 'node:vm';
import { spawnSync } from 'node:child_process';
const assets = new URL('../src/snowllm/daemon/static/', import.meta.url);
const source = await readFile(new URL('stream.js', assets), 'utf8');
const { parseOptions, readEvents } = await import('data:text/javascript;base64,' + Buffer.from(source).toString('base64'));
const commands = await readFile(new URL('commands.js', assets), 'utf8');
const { modelLoadCommand } = await import('data:text/javascript;base64,' + Buffer.from(commands).toString('base64'));
const thinking = await readFile(new URL('thinking.js', assets), 'utf8');
const { thinkingProfile, thinkingParameters } = await import('data:text/javascript;base64,' + Buffer.from(thinking).toString('base64'));

test('Pi template uses the loaded model and references the API key by name', async () => {
  const source = (await readFile(new URL('client-config.js', assets), 'utf8')).replace(/^import .*;\n/gm, '');
  const { clientConfig } = await import('data:text/javascript;base64,' + Buffer.from(thinking + '\n' + source).toString('base64'));
  const baseURL = 'http://127.0.0.1:9000/v1';
  const models = [{ id: 'local-model', context_length: 8192, input_modalities: ['text', 'image'] }];
  const { snowllm } = clientConfig('pi', { baseURL, models, authenticated: true }).providers;
  assert.equal(snowllm.baseUrl, baseURL);
  assert.equal(snowllm.api, 'openai-responses');
  assert.equal(snowllm.apiKey, '$SNOWLLM_API_KEY');
  assert.equal(snowllm.authHeader, true);
  assert.equal(snowllm.models[0].id, 'local-model');
  assert.equal(snowllm.models[0].contextWindow, 8192);
  assert.deepEqual(snowllm.models[0].input, ['text', 'image']);
});

test('copied load command preserves the recipe, target, ID, service address and option boundary', () => {
  assert.equal(modelLoadCommand({model: 'b/example', target: 'gpu', id: 'main', options: ['--max-model-len', '32k']}, 'http://127.0.0.1:9001/#workspace'),
    'snowllm load --admin-host 127.0.0.1 --admin-port 9001 --id=main gpu:b/example -- --max-model-len 32k');
  assert.equal(modelLoadCommand({model: '/models/example', target: 'npu', id: null, options: []}, 'http://[::1]:8001/'),
    'snowllm load --admin-host ::1 --admin-port 8001 npu:/models/example');
  assert.equal(modelLoadCommand({model: 'b/example', target: 'gpu', options: []}, 'https://models.example/#workspace'),
    'snowllm load --admin-url https://models.example gpu:b/example');
  assert.equal(modelLoadCommand({model: 'tiny', target: 'gpu', options: ['--flag']}, 'http://localhost:8301/'),
    'snowllm load --admin-host localhost --admin-port 8301 gpu:tiny -- --flag');
});

test('copied load commands preserve shell metacharacters as literal arguments', () => {
  if (process.platform === 'win32') return;
  const request = {model: "/models/John's model; $(printf injected >&2)", target: 'gpu', id: '-main model',
    options: ['--dflash', 'C:\\Models\\Draft Model', '--served-model-name', '雪 `printf injected >&2` $HOME\nnext', '--stop', '']};
  const command = modelLoadCommand(request, 'http://localhost:8001/');
  const shell = spawnSync('/bin/sh', ['-c', 'snowllm() { printf "%s\\0" "$@"; }\n' + command], {encoding: 'utf8'});
  assert.equal(shell.status, 0, shell.stderr);
  assert.equal(shell.stderr, '');
  assert.deepEqual(shell.stdout.split('\0').slice(0, -1), ['load', '--admin-host', 'localhost', '--admin-port', '8001',
    '--id=-main model', 'gpu:' + request.model, '--', ...request.options]);
});

test('required thinking cannot be switched off, including stale saved levels', () => {
  const required = { required: true, switch: true, levels: ['none', 'low'] };
  assert.deepEqual(thinkingProfile(required).options, [['', 'Always on'], ['effort:low', 'low']]);
  assert.deepEqual(thinkingParameters('', required), {});
  assert.throws(() => thinkingParameters('off', required), /not supported/);
  assert.throws(() => thinkingParameters('effort:none', required), /not supported/);
  assert.deepEqual(thinkingParameters('off', { switch: true }), { enable_thinking: false });
  assert.deepEqual(thinkingProfile({ switch: false }).options, [['', 'Default']]);
});

test('thinking options offer On only when there is no enabling effort level', () => {
  const capabilities = { switch: true, levels: ['xhigh', 'medium', 'low'] };
  assert.deepEqual(thinkingProfile(capabilities).options.map(([value]) => value),
    ['', 'off', 'effort:xhigh', 'effort:medium', 'effort:low']);
  assert.deepEqual(thinkingParameters('effort:medium', capabilities), { reasoning_effort: 'medium' });
  for (const levels of [[], ['none']]) {
    assert.deepEqual(thinkingParameters('on', { switch: true, levels }), { enable_thinking: true });
  }
});

test('saved chat IDs and aliases take precedence over legacy model sources', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const context = vm.createContext({});
  vm.runInContext(app.slice(app.indexOf('function hasChatModelName('), app.indexOf('function chatModelReady(')), context);
  const resolve = context.resolveSavedChatModel;
  const helper = {source: 'Small', id: 'helper', aliases: ['helper', 'Small'], state: 'ready'};
  assert.equal(resolve('Small', [helper]), 'Small');
  const legacy = {...helper, aliases: ['helper']};
  assert.equal(resolve('Small', [legacy]), 'helper');
  assert.equal(resolve('Small', [{...legacy, state: 'loading'}]), 'Small');
  assert.equal(resolve('Small', [legacy, {...legacy, id: 'second'}]), 'Small');
  assert.equal(resolve('Small', [legacy, {id: 'Small', source: 'other', state: 'draining'}]), 'Small');
});

test('new chats remember tool choices while approval belongs to the saved conversation', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const storage = new Map();
  function load() {
    const nodes = {}, options = [{value: 'calculate'}, {value: 'get_current_time'}];
    const context = vm.createContext({
      $: id => nodes[id] ??= {}, document: {querySelectorAll: () => options},
      sessions: [], sessionId: 'chat', conversation: [], activeChats: new Map(), chatDrafts: new Map(),
      currentChatModel: 'first', preferredThinkingLevel: '', samplingFields: [], renderSessions() {},
      localStorage: {getItem: key => storage.get(key) ?? null, setItem: (key, value) => storage.set(key, value)},
    });
    vm.runInContext(app.slice(app.indexOf('const toolOptions ='), app.indexOf('function selectSession(')), context);
    vm.runInContext(app.slice(app.indexOf('function saveConversation('), app.indexOf('const chatOutcomeLabels')), context);
    context.restoreTools();
    return {context, options, auto: nodes['tool-auto-approve']};
  }
  const first = load();
  assert.equal(first.auto.disabled, true);
  first.options[0].checked = true;
  first.context.saveToolSelection();
  first.auto.checked = true;
  first.context.saveConversation();
  const saved = JSON.parse(storage.get('snowllm.conversation'));
  assert.deepEqual(saved.tools, ['calculate']);
  const next = load();
  assert.equal(next.options[0].checked, true);
  assert.equal(next.auto.checked, false);
  next.options[0].checked = false;
  next.context.saveToolSelection();
  next.context.restoreTools(saved);
  assert.equal(next.options[0].checked, true);
  assert.equal(next.auto.checked, true);
  next.context.restoreTools();
  assert.equal(next.options[0].checked, false);
  assert.equal(next.auto.checked, false);
});

test('switching chat models saves the existing conversation and keeps its draft', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const messages = [{role: 'user', content: 'question'}, {role: 'assistant', content: 'answer'}];
  const draft = new Map([['existing', 'follow-up']]);
  const select = new EventTarget();
  const nodes = {'chat-model': select, 'system-prompt': {value: 'brief'}, 'max-tokens': {value: '512'}};
  const storage = new Map();
  const context = vm.createContext({
    $: id => nodes[id] ??= {}, sessionId: 'existing', currentChatModel: 'first', conversation: messages,
    sessions: [{id: 'existing', model: 'first', messages}], chatDrafts: draft, activeChats: new Map(),
    samplingFields: [], preferredThinkingLevel: '', selectedTools: () => ['calculate'],
    localStorage: {setItem: (key, value) => storage.set(key, value)},
    renderChatModels() {}, updateThinkingLevels() {}, renderSessions() {}, controls() {},
  });
  vm.runInContext(app.slice(app.indexOf('function saveConversation('), app.indexOf('const chatOutcomeLabels')), context);
  vm.runInContext(app.slice(app.indexOf("$('chat-model').addEventListener"), app.indexOf("$('open-tools').addEventListener")), context);
  select.value = 'second';
  select.dispatchEvent(new Event('change'));
  const saved = JSON.parse(storage.get('snowllm.sessions'));
  assert.equal(saved.current, 'existing');
  assert.equal(saved.sessions.length, 1);
  assert.equal(saved.sessions[0].model, 'second');
  assert.deepEqual(saved.sessions[0].messages, messages);
  assert.deepEqual(saved.sessions[0].tools, ['calculate']);
  assert.equal(saved.sessions[0].maxTokens, '512');
  assert.equal(draft.get('existing'), 'follow-up');
});

test('the model download card follows the exit status even with a stale or missing progress snapshot', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const tasks = await readFile(new URL('tasks.js', assets), 'utf8');
  const pack = JSON.parse(await readFile(new URL('locales/zh_CN.json', assets), 'utf8'));
  const nodes = {};
  const context = vm.createContext({$: id => nodes[id] ??= {}, finishedDownloadPid: null, refreshCatalog() {},
    t: (key, ...values) => pack[key].replace(/\{(\d+)\}/g, (_, i) => values[i])});
  vm.runInContext(tasks.replace(/^import .*;$/gm, '').replace(/^export /gm, ''), context);
  const start = app.indexOf('const download = next.download;');
  const card = app.slice(start, app.indexOf('loadCards.forEach(renderLoadAvailability);', start));
  const render = vm.runInContext(`next => {${card}}`, context);
  const download = {recipe: 'lfm2.5-8b-a1b:q8-0-dspark', pid: 1, exit_code: null,
    progress: {phase: 'downloading', done_bytes: 3976 * 2 ** 20, total_bytes: Math.round(8932.8 * 2 ** 20),
      bytes_per_second: 53.4 * 2 ** 20, eta_seconds: 93}};
  render({download});
  const meter = nodes['download-progress'], detail = nodes['download-progress-detail'];
  assert.equal(meter.value.toFixed(1), '44.5');
  assert.match(detail.textContent, /下载文件 · 44\.5% .*剩余 93 s/);
  for (const progress of [download.progress, {...download.progress, phase: 'checking'}, null]) {
    render({download: {...download, exit_code: 0, progress}});
    assert.equal(nodes['download-state'].textContent, '下载完成 · 已验证，可使用');
    assert.equal(meter.hidden, false);
    assert.equal(meter.value, 100);
    assert.equal(detail.hidden, false);
    assert.equal(detail.textContent, '100.0%');
  }
  for (const exit_code of [1, -15]) {
    render({download: {...download, exit_code}});
    assert.equal(meter.hidden, true);
    assert.equal(detail.hidden, true);
  }
});

test('a download appears in task activity even when the engine queue is empty', async () => {
  const source = await readFile(new URL('tasks.js', assets), 'utf8');
  const nodes = new Map();
  const createElement = () => ({
    children: [], setAttribute() {},
    append(...children) { this.children.push(...children); },
  });
  const getElementById = id => {
    if (!nodes.has(id)) nodes.set(id, createElement());
    return nodes.get(id);
  };
  const context = vm.createContext({document: {getElementById, createElement},
    t: (key, ...values) => key.replace(/\{(\d+)\}/g, (_, index) => values[index])});
  vm.runInContext(source.replace(/^import .*;$/gm, '').replace(/^export /gm, ''), context);
  const ui = context.createTaskUI({});
  const download = {recipe: 'local/example:q4', exit_code: null};
  const update = () => ui.update({download, tasks: []}, true, 'tasks');
  update();
  assert.equal(nodes.get('nav-task-count').textContent, '1');
  assert.equal(nodes.get('overview-task-count').textContent, '1 active · 0 queued');
  assert.equal(nodes.get('overview-tasks-empty').hidden, true);
  assert.equal(nodes.get('tasks-empty').hidden, true);
  assert.equal(nodes.get('overview-current-task').hidden, true);
  assert.equal(nodes.get('overview-download').children[2].hidden, true);
  download.progress = {done_bytes: 2 ** 20, total_bytes: 4 * 2 ** 20, bytes_per_second: 2 ** 20, eta_seconds: 3};
  update();
  for (const id of ['overview-download', 'tasks-download']) {
    const card = nodes.get(id);
    assert.equal(card.hidden, false);
    const [title, detail, meter] = card.children;
    assert.equal(title.children[0].href, '#models');
    assert.equal(title.children[0].textContent, 'Download · local/example:q4');
    assert.equal(meter.value, 25);
    assert.equal(detail.textContent, 'Downloading files · 25.0% · 1.0 MiB / 4.0 MiB · 1.0 MiB/s · ETA 3 s');
  }
  for (const code of [0, 1, -15]) {
    download.exit_code = code;
    update();
    assert.equal(nodes.get('nav-task-count').hidden, true);
    assert.equal(nodes.get('overview-download').hidden, true);
    assert.equal(nodes.get('tasks-download').hidden, true);
    assert.equal(nodes.get('overview-tasks-empty').hidden, false);
    assert.equal(nodes.get('tasks-empty').hidden, false);
  }
});

test('inference task rows show time, token counts and measured rates, including zero and missing values', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const tasks = await readFile(new URL('tasks.js', assets), 'utf8');
  const task = {started_at: '2026-12-18T19:30:00Z', finished_at: '2026-12-18T19:30:02.350Z',
    metrics: {prompt_tokens: 512, completion_tokens: 0, prefill_tok_s: 256.25, decode_tok_s: null}};
  for (const [locale, expected] of [
    ['zh_CN', ['已用时：2.4 秒', '输入 512 token', '输出 0 token', '预填充 256.3 tok/s', '解码 —']],
    ['en', ['Elapsed: 2.4 s', '512 input tokens', '0 output tokens', 'Prefill 256.3 tok/s', 'Decode —']],
  ]) {
    const pack = JSON.parse(await readFile(new URL(`locales/${locale}.json`, assets), 'utf8'));
    const context = vm.createContext({t: (key, value) => pack[key].replace('{0}', value)});
    vm.runInContext(app.slice(app.indexOf('function tokenRate('), app.indexOf('function renderChatStats(')), context);
    vm.runInContext(tasks.slice(tasks.indexOf('const localTime'), tasks.indexOf('export function createTaskUI')), context);
    const [started, ...stats] = context.inferenceStats(task, context.tokenRate);
    assert.match(started, /\d+:\d+:\d+/);
    assert.deepEqual(stats, expected);
    const partial = context.inferenceStats({...task, metrics: {decode_tok_s: 24.12}}, context.tokenRate);
    assert.match(partial[2], /—/);
    assert.match(partial[5], /24\.1 tok\/s/);
  }
});

test('chat summaries label total elapsed time for new and saved replies', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const metrics = {completion_tokens: 22164, prefill_tok_s: 345.4, decode_tok_s: 72.8};
  for (const [locale, expected] of [
    ['zh_CN', '22164 输出 token · 总耗时 316.9 s · 预填充 345.4 tok/s · 解码 72.8 tok/s'],
    ['en', '22164 output tokens · Total time 316.9 s · Prefill 345.4 tok/s · Decode 72.8 tok/s'],
  ]) {
    const pack = JSON.parse(await readFile(new URL(`locales/${locale}.json`, assets), 'utf8'));
    const context = vm.createContext({t: (key, ...values) => pack[key].replace(/\{(\d+)\}/g, (_, i) => values[i])});
    vm.runInContext(app.slice(app.indexOf('function tokenRate('), app.indexOf('function renderChatStats(')), context);
    vm.runInContext(app.slice(app.indexOf('function chatTokenSummary('), app.indexOf('function messageNode(')), context);
    assert.equal(context.chatTokenSummary({metrics: {...metrics, total_seconds: 316.87}}), expected);
    const legacy = expected.replace(/总耗时 |Total time /, '');
    assert.equal(context.chatTokenSummary({metrics, stats: legacy}), expected);
    assert.equal(context.chatTokenSummary({}), undefined);
  }
});

test('extra inference options preserve Windows paths and quoted spaces', () => {
  assert.deepEqual(parseOptions('--device-map auto --dflash "C:\\Models\\Draft Model"'), ['--device-map', 'auto', '--dflash', 'C:\\Models\\Draft Model']);
  assert.deepEqual(parseOptions("--served-model-name 'model name' --num-spec 2"), ['--served-model-name', 'model name', '--num-spec', '2']);
  assert.deepEqual(parseOptions('--dflash C:\\Models\\Draft'), ['--dflash', 'C:\\Models\\Draft']);
  assert.throws(() => parseOptions('--dflash "unclosed'), /quotation/);
});

test('SSE survives one-byte UTF-8 chunks and CRLF boundaries', async () => {
  const text = ': keepalive\r\ndata: {"choices":[{"delta":{"content":"雪 ❄"}}]}\r\n\r\ndata: {"usage":{"completion_tokens":3}}\n\ndata: [DONE]\n\n';
  const encoded = new TextEncoder().encode(text), events = [];
  let canceled = false;
  const stream = new ReadableStream({ start(controller) { for (const byte of encoded) controller.enqueue(new Uint8Array([byte])); }, cancel() { canceled = true; } });
  assert.equal(await readEvents(stream, value => events.push(value)), true);
  assert.equal(events[0].choices[0].delta.content, '雪 ❄');
  assert.equal(events[1].usage.completion_tokens, 3);
  assert.equal(events.length, 2);
  assert.equal(canceled, true);
});

test('malformed events fail visibly and close the stream', async () => {
  let canceled = false;
  const stream = new ReadableStream({ start(controller) { controller.enqueue(new TextEncoder().encode('data: invalid\n\n')); }, cancel() { canceled = true; } });
  await assert.rejects(readEvents(stream, () => {}), SyntaxError);
  assert.equal(canceled, true);
});

test('a stream closed without the completion marker preserves partial events', async () => {
  const partial = { choices: [{ delta: { content: 'Partial reply' } }] };
  const stream = new ReadableStream({ start(controller) {
    controller.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(partial)}\n\n`));
    controller.close();
  } });
  const events = [];
  assert.equal(await readEvents(stream, value => events.push(value)), false);
  assert.deepEqual(events, [partial]);
});

test('update banner renders both channels, their notes and exact commands without HTML interpretation', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const render = app.slice(app.indexOf('function renderUpdate('), app.indexOf('function renderStatus('));
  function element(tag, className = '', textContent = '') {
    return { tag, className, textContent, dataset: {}, children: [],
      append(...nodes) { this.children.push(...nodes); },
      replaceChildren(...nodes) { this.children = nodes; } };
  }
  const nodes = new Map(['update-notice', 'update-title', 'update-releases'].map(id => [id, element('div')]));
  let chinese = false;
  const context = vm.createContext({ $: id => nodes.get(id), element,
    t: (key, ...values) => {
      const label = chinese ? { Stable: '稳定版', Dev: '开发版' }[key] || key : key;
      return label.replace(/\{(\d+)\}/g, (_, index) => values[Number(index)]);
    } });
  vm.runInContext(render, context);
  const update = { current: '0.3.19.dev2', checking: true, releases: [
    { channel: 'stable', version: '0.3.19', changelog: '<script>untrusted notes</script>', command: 'python -m pip install --upgrade "snowllm==0.3.19"' },
    { channel: 'dev', version: '0.3.20.dev1', changelog: null, command: 'python -m pip install --upgrade "snowllm==0.3.20.dev1"' },
  ] };
  context.renderUpdate(update);
  assert.equal(nodes.get('update-notice').hidden, false);
  assert.match(nodes.get('update-title').textContent, /0\.3\.19\.dev2/);
  const rows = nodes.get('update-releases').children;
  assert.equal(rows.length, 2);
  assert.equal(rows[0].children[0].textContent, 'Stable (0.3.19)');
  assert.equal(rows[1].children[0].textContent, 'Dev (0.3.20.dev1)');
  assert.equal(rows[0].children[1].tag, 'pre');
  assert.equal(rows[0].children[1].textContent, '<script>untrusted notes</script>');
  assert.equal(rows[1].children[1].textContent, 'Loading release notes…');
  assert.equal(rows[1].children[2].textContent, update.releases[1].command);
  context.renderUpdate(update);
  assert.equal(nodes.get('update-releases').children[0], rows[0]);
  update.checking = false;
  context.renderUpdate(update);
  assert.equal(nodes.get('update-releases').children[1].children[1].textContent, 'Release notes are not available for this version.');
  chinese = true;
  context.renderUpdate(update);
  assert.equal(nodes.get('update-releases').children[0].children[0].textContent, '稳定版 (0.3.19)');
  assert.equal(nodes.get('update-releases').children[1].children[0].textContent, '开发版 (0.3.20.dev1)');
  context.renderUpdate({ current: '0.3.19', latest: '0.3.20', changelog: 'Legacy notes' });
  assert.equal(nodes.get('update-releases').children.length, 1);
  assert.match(nodes.get('update-title').textContent, /SnowLLM 0\.3\.20 is available/);
  assert.equal(nodes.get('update-releases').children[0].children[1].textContent, 'Legacy notes');
  context.renderUpdate({ releases: [
    { component: 'Sandbox', current: '0.1.0', version: '0.1.1', command: 'python -m pip install --upgrade snowllm-sandbox' },
  ] });
  const sandbox = nodes.get('update-releases').children;
  assert.equal(sandbox[0].children[0].textContent, 'SnowLLM Sandbox 0.1.0 → 0.1.1');
  assert.equal(sandbox[0].children.length, 2);
  context.renderUpdate({ current: '0.3.20', releases: [] });
  assert.equal(nodes.get('update-notice').hidden, true);
  context.renderUpdate(undefined);
  assert.equal(nodes.get('update-notice').hidden, true);
});

test('switching to bundled recipes completes while the server is pending and ignores its late response', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const refresh = app.slice(app.indexOf('async function refreshCatalog('), app.indexOf('function renderRecipeOptions('));
  const elements = new Map(['refresh-recipes', 'load-recipe', 'catalog-error', 'local-list'].map(id => [id, { value: '', disabled: false }]));
  const requests = [];
  let finishServer;
  const server = new Promise(resolve => { finishServer = resolve; });
  const context = vm.createContext({
    $: id => elements.get(id),
    api: async path => {
      requests.push(path);
      if (path === '/daemon/local-models') return { models: [] };
      if (path.includes('bundle=true')) return { recipes: [{ id: 'b/bundled', type: 'lfm' }], recipe_types: { lfm: 'LFM' } };
      return server;
    },
    renderRecipeOptions() {}, renderRecipes() {}, renderLoadHints() {}, renderLocal() {},
  });
  vm.runInContext(`let catalogLoading = false, catalogRequest = 0, bundleCatalog = false;
    const loadCards = [];
    let status = {models_dir: '/models'}, recipes = [], recipeTypes = {}, localModels = [];
    ${refresh}`, context);
  const pending = vm.runInContext('refreshCatalog(false)', context);
  await vm.runInContext('bundleCatalog = true; refreshCatalog(false, true)', context);
  assert.equal(vm.runInContext('recipes[0].id', context), 'b/bundled');
  assert.equal(vm.runInContext('recipeTypes.lfm', context), 'LFM');
  assert.equal(elements.get('refresh-recipes').disabled, false);
  finishServer({ recipes: [{ id: 'server' }], recipe_types: { glm: 'GLM' } });
  await pending;
  assert.equal(vm.runInContext('recipes[0].id', context), 'b/bundled');
  assert.equal(vm.runInContext('recipeTypes.lfm', context), 'LFM');
  assert.ok(requests.includes('/daemon/recipes?refresh=false&bundle=false'));
  assert.ok(requests.includes('/daemon/recipes?refresh=false&bundle=true'));
});

test('benchmark commands preserve the selected model, settings and shell quoting', async () => {
  const { benchmarkCommand } = await import('data:text/javascript;base64,' + Buffer.from(commands).toString('base64'));
  const config = { model_id: "main model'; $(printf injected >&2)", isl: [1024, 8192], osl: 256, conc: [1, 2], reps: 4, warm: 1, thinking: 'auto' };
  const command = benchmarkCommand({...config, workload: 'file-edit'}, 'http://localhost:9001/#benchmark');
  if (process.platform === 'win32') return;
  const result = spawnSync('/bin/sh', ['-c', 'snowllm() { printf "%s\\0" "$@"; }\n' + command], {encoding: 'utf8'});
  assert.equal(result.status, 0);
  assert.equal(result.stderr, '');
  assert.deepEqual(result.stdout.split('\0').slice(0, -1), ['bench', 'run', '--admin-host', 'localhost', '--admin-port', '9001',
    '--model-id=' + config.model_id, '--workload', 'file-edit', '--isl', '1024,8192', '--osl', '256', '--conc', '1,2', '--reps', '4', '--warm', '1', '--thinking', 'auto']);
});

test('benchmark step metrics use measured step time and only derive it when AL is known', async () => {
  const source = (await readFile(new URL('benchmark-results.js', assets), 'utf8')).replace(/^import .*;\n/gm, '');
  const { resultMetrics } = await import('data:text/javascript;base64,' + Buffer.from(source).toString('base64'));
  const row = {decode_tok_s: 100, accept_unit: 'AL', accept_mean: 2.5, prefill_tok_s: 2000, ttft_s: 0.5};
  assert.deepEqual(resultMetrics({...row, step_s: 0.02}), {
    decode_tok_s: 100, step_hz: 50, step_ms: 20, al: 2.5, prefill_tok_s: 2000, ttft_s: 0.5,
  });
  assert.equal(resultMetrics(row).step_ms, 25);
  const concurrent = {...row, conc: 2, measurement: 'http_stream_usage_tokens'};
  assert.equal(resultMetrics(concurrent).step_ms, null);
  assert.equal(resultMetrics({...row, conc: 2, step_s: 0.05, step_s_reps: [0.05]}).step_ms, null);
  assert.equal(resultMetrics({...concurrent, step_s: 0.05}).step_ms, null);
  assert.equal(resultMetrics({...concurrent, step_s: 0.1, step_time_source: 'engine_decode_counters'}).step_ms, 100);
  assert.equal(resultMetrics({...row, accept_length_mean: 2, accept_unit: 'accept%'}).step_hz, 50);
  const missing = resultMetrics({...row, accept_unit: 'accept%', accept_mean: 0.5});
  assert.equal(missing.al, null);
  assert.equal(missing.step_hz, null);
  assert.equal(missing.step_ms, null);
});

test('benchmark comparisons expose outdated, incomplete and mismatched measurements', async () => {
  const source = (await readFile(new URL('benchmark.js', assets), 'utf8')).replace(/^import .*;\n/gm, '');
  const { comparisonDifferences, parseLengths } = await import('data:text/javascript;base64,' + Buffer.from('const t = key => key;\n' + source).toString('base64'));
  assert.deepEqual(parseLengths('1k, 8K,1m'), [1024,8192,1048576]);
  assert.throws(() => parseLengths('1k,0'), /positive/);
  assert.throws(() => parseLengths('1k,,8k'), /comma/);
  const left = {state: 'completed', outdated: false, config: {isl:[1024], conc:[1], osl:256, reps:4, warm:1, thinking:'auto'},
    model: {runtime_config: {native: {sha256:'native'}, prefill_chunk:8192, stats_exact:false}}, model_identity: {files:[{path:'weights.gguf', size:1024}]},
    events:[{type:'validated', corpus_sha256:'corpus'}], provenance:{client_sha256:'client'}};
  const right = structuredClone(left);
  right.config.workload = 'pg19';
  assert.deepEqual(comparisonDifferences(left, right), []);
  right.model.runtime_config.stats_exact = true;
  assert.deepEqual(comparisonDifferences(left, right), ['GPU timing synchronization']);
  delete right.model.runtime_config.stats_exact;
  assert.deepEqual(comparisonDifferences(left, right), ['Unknown timing mode']);
  assert.deepEqual(comparisonDifferences(right, right), ['Unknown timing mode']);
  right.model.runtime_config.stats_exact = false;
  right.config.workload = 'file-edit';
  assert.deepEqual(comparisonDifferences(left, right), ['Workload']);
  right.config.workload = 'pg19';
  right.outdated = true; right.state = 'cancelled'; right.model.runtime_config.prefill_chunk = 512;
  right.events[0].corpus_sha256 = 'different'; right.config.reps = 1;
  assert.deepEqual(comparisonDifferences(left, right), ['Incomplete run', 'Outdated result', 'reps', 'Inference settings', 'Corpus']);
});

test('model load sends explicit spec overrides and inherits recipe defaults', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const fields = Object.fromEntries(['context-length', 'gpu-budget', 'vision-placement', 'host-budget', 'disk-budget', 'weight-map', 'disk-expert-slots', 'kv-type', 'max-num-seqs',
    'max-num-batched-tokens', 'load-target', 'load-id', 'served-model-name', 'extra-options'].map(id => [id, {value: ''}]));
  const specInputs = {mtp_prompt_lookup: {value: ''}, mtp_tool_draft: {value: ''}, dflash_block: {value: ''}};
  const context = vm.createContext({loadKey: () => 'model', parseOptions: () => []});
  vm.runInContext(app.slice(app.indexOf('const inferenceOptions'), app.indexOf('const loadFieldIds')) +
    app.slice(app.indexOf('function modelLoadRequest('), app.indexOf('function renderLoadCards(')), context);
  const options = () => Array.from(context.modelLoadRequest({fields, specInputs}).options);
  assert.deepEqual(options(), []);
  fields['served-model-name'].value = '  local/Qwen model  ';
  assert.deepEqual(options(), ['--served-model-name=local/Qwen model']);
  fields['served-model-name'].value = ' ';
  assert.deepEqual(options(), []);
  specInputs.mtp_prompt_lookup.value = 'off';
  specInputs.mtp_tool_draft.value = 'on';
  specInputs.dflash_block.value = '4';
  assert.deepEqual(options(), ['--no-mtp-prompt-lookup', '--mtp-tool-draft', '--dflash-block', '4']);
  for (const input of Object.values(specInputs)) input.disabled = true;
  assert.deepEqual(options(), []);
  for (const value of ['16GiB', '16G', '16 GB', '0']) {
    fields['disk-budget'].value = value;
    assert.deepEqual(options(), ['--max-disk-offload', value]);
  }
  fields['disk-budget'].disabled = true;
  assert.deepEqual(options(), []);
  for (const value of ['disk', 'gpu']) {
    fields['vision-placement'].value = value;
    assert.deepEqual(options(), ['--vision-placement', value]);
  }
  fields['vision-placement'].disabled = true;
  fields['gpu-budget'].value = '10G';
  assert.deepEqual(options(), ['--max-gpu-mem', '10G']);
  fields['gpu-budget'].value = '';
  fields['host-budget'].value = '4GiB';
  fields['weight-map'].value = '*=gpu,experts[2]=host,experts[3-5]=disk';
  fields['disk-expert-slots'].value = '316';
  assert.deepEqual(options(), ['--max-host-mem', '4GiB', '--device-map', '*=gpu,experts[2]=host,experts[3-5]=disk',
    '--disk-offload-gpu-cache-experts', '316']);
});

test('adjusting a failed batch edits the failed and skipped requests in submission order', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const batch = [
    {model: '/large', id: null, target: 'gpu', options: []},
    {model: '/small', id: 'helper', target: 'gpu', options: ['--max-model-len', '32768']},
    {model: '/small', id: 'second', target: 'gpu', options: []},
  ];
  const residents = [
    {source: '/small', id: 'second', target: 'gpu', state: 'skipped'},
    {source: '/large', id: 'Large', implicit_id: true, target: 'gpu', state: 'ready'},
    {source: '/small', id: 'helper', target: 'gpu', state: 'failed'},
  ];
  const cards = batch.map(request => ({request, node: {}}));
  const loadCards = [...cards];
  const context = vm.createContext({loadCards, modelLoadRequest: card => card.request,
    $: () => ({replaceChildren() {}}), renderLoadCards() {}});
  vm.runInContext(app.slice(app.indexOf('function pendingBatchLoads('), app.indexOf('async function submitLoad(')), context);
  const pending = context.pendingBatchLoads(batch, residents);
  assert.equal(context.adjustLoadSettings(pending), cards[1]);
  assert.deepEqual(loadCards, cards.slice(1));
  cards[1].request.options = ['--max-model-len', '8192'];
  assert.deepEqual(loadCards.map(card => card.request.options), [['--max-model-len', '8192'], []]);
  const single = {...cards[1].request, options: ['--max-model-len', '8192', '--target', 'gpu']};
  assert.equal(context.adjustLoadSettings([{item: single}]), cards[1]);
  assert.deepEqual(loadCards, [cards[1]]);
});

test('restoring a load puts the primary API name in the form and preserves additional aliases', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const fields = {};
  const card = {source: 'path', fields, specInputs: {}};
  const context = vm.createContext({addLoadCard: () => card, updateTargetSettings() {}, loadKey: () => '/models/qwen', parseOptions});
  vm.runInContext(app.slice(app.indexOf('const inferenceOptions'), app.indexOf('const specLabels')) +
    app.slice(app.indexOf('function modelLoadRequest('), app.indexOf('function renderLoadCards(')) +
    app.slice(app.indexOf('function restoreBatchCard('), app.indexOf('function adjustLoadSettings(')), context);
  for (const id of vm.runInContext('loadFieldIds', context)) fields[id] = {value: ''};
  context.restoreBatchCard({model: '/models/qwen', target: 'gpu', options: [
    '--served-model-name', 'first alias', '--served-model-name=second=2',
  ]});
  assert.equal(fields['served-model-name'].value, 'first alias');
  fields['served-model-name'].value = 'new alias';
  assert.deepEqual(Array.from(context.modelLoadRequest(card).options),
    ['--served-model-name=new alias', '--served-model-name=second=2']);
});

test('batch retry preserves Q2 in either argument order and explicit screening opt-out', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const fields = {};
  const input = {
    options: [{value: ''}, {value: 'q4'}, {value: 'q2'}],
    set value(v) { this.selected = this.options.some(o => o.value === v) ? v : ''; },
    get value() { return this.selected; },
  };
  const card = {source: 'path', fields, specInputs: {mtp_head_shortlist: input}};
  const context = vm.createContext({addLoadCard: () => card, updateTargetSettings() {}, loadKey: () => '/model', parseOptions});
  vm.runInContext(app.slice(app.indexOf('const inferenceOptions'), app.indexOf('const specLabels')) +
    app.slice(app.indexOf('function modelLoadRequest('), app.indexOf('function renderLoadCards(')) +
    app.slice(app.indexOf('function restoreBatchCard('), app.indexOf('function adjustLoadSettings(')), context);
  for (const id of vm.runInContext('loadFieldIds', context)) fields[id] = {value: ''};
  const retry = options => {
    context.restoreBatchCard({model: '/model', target: 'gpu', options});
    return Array.from(context.modelLoadRequest(card).options);
  };
  const q2 = ['--mtp-head-shortlist', '--mtp-head-shortlist-quant', 'q2'];
  assert.deepEqual(retry(q2), q2);
  assert.deepEqual(retry(['--mtp-head-shortlist-quant=q2', '--mtp-head-shortlist']), q2);
  assert.deepEqual(retry(['--no-mtp-head-shortlist']), ['--no-mtp-head-shortlist']);
});

test('batch retry distinguishes implicit service names sharing the same checkpoint', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const context = vm.createContext({});
  vm.runInContext(app.slice(app.indexOf('function pendingBatchLoads('), app.indexOf('function restoreBatchCard(')), context);
  const item = {model: '/small', target: 'gpu', options: ['--served-model-name=helper=2', '--served-model-name', 'second-alias']};
  const row = {source: '/small', target: 'gpu', implicit_id: true};
  const main = {...row, id: 'main', state: 'ready', options: ['--served-model-name', 'main']};
  const helper = {...row, id: 'helper', state: 'failed', options: ['--served-model-name', 'helper=2']};
  const batch = [{...item, options: ['--served-model-name=main']}, item];
  for (const residents of [[main, helper], [helper, main]]) {
    const pending = context.pendingBatchLoads(batch, residents);
    assert.deepEqual(Array.from(pending, entry => [entry.item, entry.state]), [[item, 'failed']]);
  }
  const unnamed = {...item, options: []};
  assert.equal(context.pendingBatchLoads([unnamed], [main])[0].item, unnamed);
  assert.equal(context.pendingBatchLoads([item], [{...helper, id: '/small'}])[0].state, 'failed');
});

test('reset clears the selected override and restores the saved settings of the default recipe', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const fields = {'load-recipe': {value: 'ink:dspark'}, 'load-model': {value: 'Inkling'},
    'spec-method': {selectedOptions: [{dataset: {recipe: 'ink:none'}}]}, 'vision-head': {selectedOptions: []},
    'load-precision': {}, 'load-target': {value: 'gpu'}, 'context-length': {value: '4096'}};
  const card = {fields, source: 'recipe', specInputs: {}};
  const storage = new Map();
  const loadSettings = {'ink:dspark': {'context-length': '8192'}};
  const context = vm.createContext({loadSettings, loadFieldIds: ['context-length', 'load-target'], bundleCatalog: false,
    localStorage: {setItem: (key, value) => storage.set(key, value)}, t: key => key, toast() {},
    updateTargetSettings() {}, renderLoadHints() {}, renderPrecisionOptions() {
      fields['spec-method'].selectedOptions = [{dataset: {recipe: 'ink:dspark'}}];
    }});
  vm.runInContext(app.slice(app.indexOf('function loadKey('), app.indexOf('function updateTargetSettings(')), context);
  const override = context.loadSettingsKey(card);
  context.saveLoadSettings(card);
  context.resetLoadSettings(card);
  const stored = JSON.parse(storage.get('snowllm.load-settings'));
  assert.equal(stored[override]['context-length'], '');
  assert.equal(stored['ink:dspark']['context-length'], '8192');
  assert.equal(fields['context-length'].value, '8192');
});

test('model library lists recommended presets first and includes explicit KV cache alternatives', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const context = vm.createContext({});
  vm.runInContext(app.slice(app.indexOf('function modelChoices('), app.indexOf('function presetSelect(')), context);
  const groups = context.modelChoices([
    {model: 'Flash', id: 'old'},
    {model: 'Flash', model_id: 'flash', preset: 'q3', id: 'flash:q3', recommend_order: 1},
    {model: 'Flash', model_id: 'flash', id: 'flash:q3:dflash'},
    {model: 'Flash', model_id: 'flash', preset: 'other', id: 'flash:other'},
    {model: 'Flash', model_id: 'flash', preset: 'nvfp4', id: 'flash:nvfp4', inference: {kv_cache_dtype: 'nvfp4'}},
    {model: 'Flash', model_id: 'flash', preset: 'iq4', id: 'flash:iq4', recommend_order: 0, recommended: true},
    {model: 'Custom', id: 'custom-q4'},
    {model: 'Custom', id: 'custom-q8'},
    {model: 'Offline', model_id: 'offline', id: 'offline:q4-none', preset: 'q4-none', from_receipt: true},
    {model: 'Offline', model_id: 'offline', id: 'offline:q4:draft', variant: 'q4', from_receipt: true},
  ]);
  assert.deepEqual(JSON.parse(JSON.stringify(groups.map(m => m.choices.map(r => r.id)))),
    [['flash:iq4', 'flash:q3', 'flash:nvfp4'], ['custom-q4', 'custom-q8'], ['offline:q4-none', 'offline:q4:draft']]);
});

test('local library lists installed draft and vision choices even without a matching recommended preset', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const context = vm.createContext({});
  vm.runInContext(app.slice(app.indexOf('function modelChoices('), app.indexOf('function presetSelect(')), context);
  const q4 = {model: 'Inkling', model_id: 'ink', variant: 'q4', id: 'ink:q4-none', loadable: true};
  const q8 = {...q4, variant: 'q8', id: 'ink:q8', preset: 'q8', recommend_order: 0, recommended: true, loadable: false};
  const head = {...q8, vision_base: q8.id, id: 'ink:q8:vision=bf16', recommended: false, loadable: true};
  const rows = [q4, q8, head];
  assert.deepEqual(Array.from(context.modelChoices(rows)[0].choices, r => r.id), [q8.id]);
  assert.deepEqual(Array.from(context.modelChoices(rows, true)[0].choices, r => r.id), [head.id, q4.id]);
});

test('v3 preset selection recommends by memory and allows an explicit manual choice', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const context = vm.createContext({manualPreset: '@manual', t: key => key,
    Option: class { constructor(label, value) { this.value = value; } }});
  vm.runInContext(app.slice(app.indexOf('function presetSelect('), app.indexOf('function precisionRows(')), context);
  const select = {replaceChildren() { this.options = []; }, append(option) { this.options.push(option); }};
  const row = {id: 'flash:q3', model_id: 'flash', preset: 'q3', variant: 'q3', base_defaults: {}, servable: true};
  context.presetSelect(select, [row]);
  assert.deepEqual(select.options.map(o => o.value), [row.id, '@manual']);
  assert.equal(select.value, '@manual');
  const installed = {...row, id: 'flash:q4-none', preset: 'q4-none', from_receipt: true, loadable: true};
  context.presetSelect(select, [installed], '', true);
  assert.equal(select.value, installed.id);
  row.recommended = true;
  context.presetSelect(select, [row]);
  assert.equal(select.value, row.id);
  context.presetSelect(select, [row], '@manual');
  assert.equal(select.value, '@manual');
  context.presetSelect(select, [{id: 'legacy'}]);
  assert.deepEqual(select.options.map(o => o.value), ['legacy']);
});

test('library and loader group models by family across architectures', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const context = vm.createContext({recipeTypes: {glm: 'GLM'}, t: text => text});
  vm.runInContext(app.slice(app.indexOf('function groupRecipes('), app.indexOf('function presetSelect(')), context);
  const rows = [{id: 'flash', family: 'Qwen', type: 'qwen38fn'}, {id: 'glm', type: 'glm'},
    {id: 'dense', type: 'qwen35dense'}, {id: 'moe', family: 'Qwen', type: 'qwen35moe'}];
  const groups = context.groupRecipes(context.modelChoices(rows));
  assert.deepEqual(JSON.parse(JSON.stringify(groups.map(g => [g.label, g.rows.map(row => row.name)]))),
    [['Qwen', ['flash', 'dense', 'moe']], ['GLM', ['glm']]]);
});

test('inheriting a preset and explicitly choosing its draft method remain distinct', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const rows = ['none', 'dflash2', 'mtp-adaptive'].map(spec => ({id: 'test:' + spec, model_id: 'test', variant: 'q3', precision: 'Q3', spec}));
  rows[2].preset = 'fast';
  rows.push({id: 'test:q4-dflash', model_id: 'test', variant: 'q4', precision: 'Q4', spec: 'dflash2', preset: 'q4-dflash'},
    {id: 'test:q4-mtp', model_id: 'test', variant: 'q4-head', precision: 'Q4', spec: 'mtp', preset: 'q4-mtp'},
    {id: 'test:old', model_id: 'test', variant: 'old-q4', precision: 'Q4', spec: 'none'});
  class Option {
    constructor(label, value) { Object.assign(this, {label, value, dataset: {}}); }
  }
  const context = vm.createContext({recipes: rows, Option, t: (key, name) => key.replace('{0}', name)});
  vm.runInContext(app.slice(app.indexOf('function precisionRows('), app.indexOf('function renderMethodOptions(')), context);
  const select = {
    replaceChildren() { this.options = []; this.value = ''; },
    append(option) { this.options.push(option); },
  };
  context.methodOptions(select, rows[2], '');
  assert.deepEqual(select.options.map(o => [o.label, o.value, o.dataset.recipe]), [
    ['Default (MTP)', '', rows[2].id], ['MTP', 'mtp', rows[2].id],
    ['DFlash', 'dflash', rows[1].id], ['Off', 'none', rows[0].id],
  ]);
  context.precisionOptions(select, rows[2], 'Q4');
  assert.deepEqual(select.options.map(o => o.label), ['Default (Q3)', 'Q3', 'Q4']);
  assert.equal(select.value, 'Q4');
  context.methodOptions(select, rows[2], 'dflash', 'Q4');
  assert.deepEqual(select.options.map(o => o.dataset.recipe), ['test:q4-mtp', 'test:q4-mtp', 'test:q4-dflash']);
  assert.equal(select.value, 'dflash');
  context.precisionOptions(select, rows[2], 'Q4', true);
  assert.deepEqual(select.options.map(o => o.label), ['Choose a weight precision…', 'Q3', 'Q4']);
  context.methodOptions(select, rows[2], 'dflash', 'Q4', true);
  assert.deepEqual(select.options.map(o => o.label), ['MTP', 'DFlash']);
  assert.equal(select.value, 'dflash');
  context.methodOptions(select, rows[2], '', 'Q3', true);
  assert.equal(select.value, 'none');
  context.methodOptions(select, rows[0], 'mtp');
  assert.equal(select.value, 'mtp');
  assert.equal(select.options[0].dataset.recipe, rows[0].id);
  assert.equal(select.options.find(o => o.value === select.value).dataset.recipe, rows[2].id);
  const mtpWeights = rows.find(row => row.variant === 'q4-head');
  rows.push({...mtpWeights, id: 'test:q4-head:dflash', preset: null, spec: 'dflash2'});
  context.methodOptions(select, mtpWeights, 'dflash');
  assert.equal(select.options.find(o => o.value === 'dflash').dataset.recipe, 'test:q4-head:dflash');

  const current = {model_id: 'flash', id: 'flash:iq4', preset: 'iq4', variant: 'iq4-ud3.1', precision: 'IQ4', spec: 'mtp-adaptive'};
  const old = {...current, id: 'flash:iq4-pre-ud3.1:dflash2', variant: 'iq4-pre-ud3.1', spec: 'dflash2', preset: null};
  rows.push(current, old);
  context.precisionOptions(select, current, 'IQ4');
  assert.deepEqual(select.options.map(o => o.label), ['Default (UD3.1 · IQ4)', 'UD3.1 · IQ4', 'IQ4']);
  assert.equal(select.value, 'UD3.1 · IQ4');
  context.precisionOptions(select, current, 'pre-UD3.1 · IQ4', true);
  assert.equal(select.options.find(o => o.value === select.value).label, 'IQ4');
  context.methodOptions(select, current, 'dflash');
  assert.deepEqual(select.options.map(o => o.dataset.recipe), [current.id, current.id]);
  context.methodOptions(select, current, 'dflash', 'pre-UD3.1 · IQ4');
  assert.deepEqual(select.options.map(o => o.dataset.recipe), [old.id, old.id]);
  assert.equal(select.value, 'dflash');

  rows[1].spec_label = 'DFlash2@original';
  const continued = {...rows[1], id: 'test:continued', spec: 'another-head', spec_label: 'DFlash2@continued'};
  rows.push(continued);
  for (const manual of [false, true]) {
    context.methodOptions(select, rows[2], continued.spec_label, 'Q3', manual);
    assert.deepEqual(select.options.filter(o => o.label.startsWith('DFlash2@')).map(o => [o.label, o.dataset.recipe]),
      [['DFlash2@original', rows[1].id], ['DFlash2@continued', continued.id]]);
    assert.equal(select.value, continued.spec_label);
    context.methodOptions(select, rows[2], 'dflash', 'Q3', manual);
    assert.equal(select.value, 'DFlash2@original');
  }
});

test('vision selection follows the draft and the resolved recipe is the load key', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const base = {id: 'b/ink:dspark', vision_head: 'none', vision_heads: {BF16: {}}};
  const plain = {...base, id: 'b/ink:plain'};
  const rows = [base, plain, ...[base, plain].map(row =>
    ({id: row.id + ':vision=bf16', vision_head: 'BF16', vision_base: row.id}))];
  class Option {
    constructor(label, value) { Object.assign(this, {label, value, dataset: {}}); }
  }
  const context = vm.createContext({recipes: rows, Option, t: (key, value) => key.replace('{0}', value)});
  vm.runInContext(app.slice(app.indexOf('function visionOptions('), app.indexOf('function renderMethodOptions(')), context);
  vm.runInContext(app.slice(app.indexOf('function loadKey('), app.indexOf('function selectLoadModel(')), context);
  const vision = {
    replaceChildren() { this.options = []; this.value = ''; },
    append(option) { this.options.push(option); },
    get selectedOptions() { return this.options.filter(option => option.value === this.value); },
  };
  const method = {selectedOptions: [{dataset: {recipe: base.id}}]};
  const card = {source: 'recipe', fields: {'vision-head': vision, 'spec-method': method}};
  context.visionOptions(vision, method);
  assert.equal(context.loadKey(card), base.id);
  vision.value = 'BF16';
  assert.equal(context.loadKey(card), base.id + ':vision=bf16');
  method.selectedOptions[0].dataset.recipe = plain.id;
  context.visionOptions(vision, method, vision.value);
  assert.equal(context.loadKey(card), plain.id + ':vision=bf16');
  method.selectedOptions[0].dataset.recipe = 'text-only';
  context.visionOptions(vision, method, vision.value);
  assert.equal(vision.options.length, 0);
  assert.equal(context.loadKey(card), 'text-only');
});

test('missing recipe files prompt before a batch load and download the selected configuration', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const row = {id: 'b/example:mtp:vision=bf16', loadable: false, servable: true};
  const batch = {models: [{model: '/local/checkpoint'}, {model: row.id, options: ['--num-spec', '3']}]};
  const requests = [];
  const context = vm.createContext({recipes: [row], status: {}, window: {confirm: () => false},
    post: async (path, body) => { requests.push([path, body]); return {}; },
    renderStatus() {}, toast() {}, t: key => key, $: () => ({})});
  vm.runInContext(app.slice(app.indexOf('async function submitLoad('), app.indexOf('function renderLoadAdvice(')), context);
  assert.equal(await context.submitLoad(batch), false);
  assert.equal(requests.length, 0);
  context.window.confirm = () => true;
  assert.equal(await context.submitLoad(batch), false);
  assert.equal(requests[0][0], '/daemon/pull');
  assert.equal(requests[0][1].recipe, row.id);
  context.status.download = {recipe: row.id, exit_code: null};
  await assert.rejects(context.submitLoad(batch), /Downloading/);
  assert.equal(requests.length, 1);
  row.loadable = true;
  context.status.download.exit_code = 0;
  assert.equal(await context.submitLoad(batch), true);
  assert.deepEqual(requests[1], ['/daemon/models/load', batch]);
  row.loadable = false;
  row.repo = 'TBD';
  await assert.rejects(context.submitLoad(batch), /Local weights only/);
  assert.equal(requests.length, 2);
});

test('disk presets warn before selection and show the cache size for the selected precision', async () => {
  const app = await readFile(new URL('../src/snowllm/daemon/static/app.js', import.meta.url), 'utf8');
  const recipe = JSON.parse(await readFile(new URL('../recipes-v3/deepseek-v4.1-flash-1214.json', import.meta.url)));
  const rows = Object.entries(recipe.presets).map(([id, preset]) => ({
    model_id: recipe.id, model: recipe.model, preset: id, id, spec: preset.draft,
    ...recipe.variants[preset.variant], defaults: preset.inference,
  }));
  for (const lang of ['en', 'zh_CN']) {
    const pack = JSON.parse(await readFile(new URL('../src/snowllm/daemon/static/locales/' + lang + '.json', import.meta.url)));
    const context = vm.createContext({weightRevision: () => '',
      t: (key, ...args) => (pack[key] ?? key).replace(/\{(\d+)\}/g, (_, i) => args[i])});
    vm.runInContext(app.slice(app.indexOf('function modelChoices('), app.indexOf('function precisionRows(')), context);
    vm.runInContext(app.slice(app.indexOf('function diskOffloadHelp('), app.indexOf('function specCaption(')), context);
    assert.equal(context.modelChoices(rows)[0].choices.length, 2);
    for (const row of rows) {
      assert.match(context.presetName(row), /\(disk offload\)/);
      assert.doesNotMatch(context.presetName({...row, defaults: {max_disk_mem_gib: 0}}), /disk offload/);
      const help = context.diskOffloadHelp(row);
      assert.match(help, row.precision === 'UD-IQ1_M' ? /126 GiB/ : /108 GiB/);
      assert.match(help, /NVMe/);
      assert.match(help, /GPU/);
    }
    assert.doesNotMatch(context.diskOffloadHelp(null), /NaN|undefined|128 GiB/);
  }
});

test('local presets stay selectable with distinct names on the same weight variant', async () => {
  const app = await readFile(new URL('../src/snowllm/daemon/static/app.js', import.meta.url), 'utf8');
  const context = vm.createContext({});
  vm.runInContext(app.slice(app.indexOf('function modelChoices('), app.indexOf('function precisionRows(')), context);
  const row = {model: 'Custom', model_id: 'local/mine', variant: 'q4', spec: 'none'};
  const choices = context.modelChoices([
    {...row, id: 'local/mine:long', preset: 'long', label: '长上下文'},
    {...row, id: 'local/mine:fast', preset: 'fast', recommend_order: 0},
    {...row, id: 'local/mine:q4:mtp', spec: 'mtp'},
  ])[0].choices;
  assert.deepEqual(Array.from(choices, context.presetName), ['fast', '长上下文']);
});

test('saving a preset preserves explicit options but omits the instance and catalogue selection', async () => {
  const app = await readFile(new URL('../src/snowllm/daemon/static/app.js', import.meta.url), 'utf8');
  const context = vm.createContext({
    loadKey: () => 'b/test:other', recipes: [{id: 'b/test:base', preset: 'base', inference: {}}],
    manualPreset: '@manual', inferenceOptions: {'context-length': 'max-model-len'}, parseOptions: () => []
  });
  vm.runInContext(app.slice(app.indexOf('function modelLoadRequest('), app.indexOf('function renderLoadCards(')), context);
  const fields = {'load-id': {value: 'instance'}, 'served-model-name': {value: 'alias'}, 'load-recipe': {value: 'b/test:base'},
    'context-length': {value: '32k'}, 'load-target': {value: 'gpu'}, 'extra-options': {value: ''}};
  const card = {source: 'recipe', fields, specInputs: {mtp_adaptive: {value: 'off'}}};
  assert.deepEqual(Array.from(context.modelLoadRequest(card, true).options), ['--max-model-len', '32k', '--no-mtp-adaptive']);
});

const resourceURL = 'data:text/javascript;base64,' + (await readFile(new URL('creator-resources.js', assets))).toString('base64');
const {addHubWeights, hubResources, resourcePool} = await import(resourceURL);
const weightEditor = (await readFile(new URL('creator-weights.js', assets), 'utf8'))
  .replace('./creator-resources.js', resourceURL)
  .replace("import { t } from './i18n.js';", 'const t = key => key;');
const {suggestRecipeId, weightLabel, weightEditor: createWeights} = await import('data:text/javascript;base64,' + Buffer.from(weightEditor).toString('base64'));

test('creator disambiguates weights with their paths or revisions instead of generated IDs', () => {
  const model = {sources: {hub: {repo: 'org/demo'}}, variants: {
    local: {precision: 'Q4', local_path: '/a/model.gguf'},
    'local-1': {precision: 'Q4', local_path: '/b/model.gguf'},
    'hf-1': {precision: 'Q4', source: 'hub', revision: 'a'.repeat(40), include: ['model.gguf']},
    'hf-2': {precision: 'Q4', source: 'hub', revision: 'b'.repeat(40), include: ['model.gguf']},
  }};
  assert.equal(weightLabel(model, 'local-1'), 'Q4 · Local weights · /b/model.gguf');
  assert.equal(weightLabel(model, 'hf-1'), 'Q4 · org/demo · aaaaaaaa · model.gguf');
  delete model.variants['hf-2'];
  assert.equal(weightLabel(model, 'hf-1'), 'Q4 · org/demo');
});

test('HF lookup fills only a blank, editable recipe ID and updates its path preview', () => {
  const input = new EventTarget();
  const edits = [];
  input.addEventListener('input', () => edits.push(input.value));
  input.value = '  ';
  suggestRecipeId(input, 'unsloth/gemma-4-E4B-it-GGUF');
  assert.equal(input.value, 'gemma-4-e4b-it');
  input.value = 'my-choice';
  suggestRecipeId(input, 'org/other');
  assert.equal(input.value, 'my-choice');
  input.readOnly = true;
  input.value = '';
  suggestRecipeId(input, 'org/other');
  assert.deepEqual(edits, ['gemma-4-e4b-it']);
  input.readOnly = false;
  suggestRecipeId(input, 'org/_DeepSeek-V4.1-Flash-1214');
  assert.equal(input.value, 'deepseek-v4.1-flash-1214');
});

test('only selected resources become preset options and survive a v3 round trip', () => {
  const model = {sources: {}, variants: {}, presets: {}}, methods = {};
  const main = {format: 'GGUF', key: 'hf-1', precision: 'Q4', files: ['model.gguf'], bytes: 10};
  const lookup = {repo: 'org/model', revision: 'a'.repeat(40), vision: {bf16: {file: 'mmproj-BF16.gguf', bytes: 2}},
    drafts: [{key: 'hf-222222222222', name: 'dspark/dspark-Q8.gguf', files: ['dspark/dspark-Q8.gguf'], bytes: 3, kind: 'dspark'},
      {key: 'hf-333333333333', name: 'mtp-Q8.gguf', files: ['mtp-Q8.gguf'], bytes: 1, kind: 'mtp'}]};
  const {drafts, vision} = hubResources(lookup);
  const pool = resourcePool(model, methods);
  const row = addHubWeights(model, lookup, main);
  methods[main.key] = row.drafts;
  assert.deepEqual(row.download_bytes, {auto: 10});
  assert.equal(model.vision_heads, undefined);
  pool.add(drafts[0]);
  pool.add(vision[0]);
  assert.equal(row.revision, lookup.revision);
  assert.deepEqual(row.include, main.files);
  assert.deepEqual(row.download_bytes, {auto: 10, [drafts[0].key]: 13});
  assert.equal(row.drafts[drafts[0].key].defaults.dflash, '@model/dspark/dspark-Q8.gguf');
  assert.equal(row.default_vision_head, 'none');
  assert.throws(() => addHubWeights(model, lookup, main), /already/);
  pool.setLocal(drafts[0], '/draft.gguf');
  pool.setLocal(vision[0], '/vision.gguf');
  const copy = structuredClone(model);
  const saved = resourcePool(copy, {[main.key]: copy.variants[main.key].drafts});
  assert.equal(saved.selected.size, 2);
  assert(saved.has(vision[0]) && saved.has(drafts[0]) && !saved.has(drafts[1]));
  assert.deepEqual([...saved.selected.values()].map(f => f.local_path), ['/draft.gguf', '/vision.gguf']);
  saved.setLocal(vision[0], '');
  assert(!('local_path' in copy.vision_heads[main.key].bf16));
  assert.equal(copy.variants[main.key].drafts[drafts[0].key].local_path, '/draft.gguf');
  saved.remove(vision[0]);
  saved.add(drafts[1]);
  assert.equal(copy.vision_heads[main.key], undefined);
  assert.equal(copy.variants[main.key].drafts[drafts[1].key].defaults.mtp_head, '@model/drafts/hf-333333333333/mtp-Q8.gguf');
  copy.presets.test = {variant: main.key, draft: drafts[1].key};
  assert.deepEqual(saved.usedBy(drafts[1]), ['test']);
});

test('Safetensors drafts can be shared between local and Hugging Face main weights', () => {
  const local = {local_files: ['*'], drafts: {auto: {}}};
  const model = {sources: {}, variants: {local}}, methods = {local: local.drafts};
  const pool = resourcePool(model, methods);
  const draft = {key: 'hf-444444444444', repo: 'org/draft', revision: 'b'.repeat(40), kind: 'dflash',
    format: 'Safetensors', files: ['config.json', 'model.safetensors'], bytes: 4};
  pool.add(draft);
  assert.equal(pool.unmatched(), undefined);
  const row = addHubWeights(model, {repo: 'org/main', revision: 'a'.repeat(40)},
    {key: 'main', files: ['main.gguf'], bytes: 20, precision: 'Q4'});
  methods.main = row.drafts;
  pool.sync();
  assert.equal(pool.unmatched(), undefined);
  assert.equal(local.download_bytes[draft.key], 4);
  assert.equal(local.drafts[draft.key].defaults.dflash, '@model/drafts/' + draft.key);
  pool.setLocal(draft, '/local/draft');
  assert.equal(row.drafts[draft.key].local_path, '/local/draft');
  assert.equal(local.drafts[draft.key].local_path, '/local/draft');
  pool.setLocal(draft, '');
  assert(!('local_path' in row.drafts[draft.key]));
  assert.equal(row.download_bytes[draft.key], 24);
  assert.equal(row.drafts[draft.key].defaults.dflash, '@model/drafts/' + draft.key);
  assert.equal(model.sources['draft-' + draft.key].revision, draft.revision);
  pool.remove(draft);
  assert.deepEqual(Object.keys(model.sources), ['main']);
  assert.deepEqual(row.download_bytes, {auto: 20});
});

test('manual selection distinguishes local and remote variants with the same precision', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const local = {id: 'local/x:a', model_id: 'local/x', precision: 'FP8', variant: 'local', local_path: '/a', spec: 'auto'};
  const remote = {...local, variant: 'hf-1', id: 'local/x:b', repo: 'org/x', local_path: null};
  const context = vm.createContext({recipes: [local, remote], t: text => text,
    Option: class { constructor(text, value) { Object.assign(this, {text, value, dataset: {}}); } }});
  const end = app.indexOf('\n}', app.indexOf('function methodOptions(')) + 2;
  vm.runInContext(app.slice(app.indexOf('function precisionRows('), end), context);
  const select = {replaceChildren() { this.options = []; }, append(option) { this.options.push(option); }};
  context.precisionOptions(select, local, remote.variant, true);
  assert.deepEqual(select.options.map(o => o.value), ['', 'local', 'hf-1']);
  context.methodOptions(select, local, '', select.value, true);
  assert.deepEqual(select.options.map(o => o.dataset.recipe), [remote.id]);
});

const presetModule = (await readFile(new URL('creator-presets.js', assets), 'utf8'))
  .replace("import { t } from './i18n.js';", 'const t = key => key;')
  .replace("import { weightLabel } from './creator-weights.js';", 'const weightLabel = (_, key) => key;');
const {presetEditor, presetId} = await import('data:text/javascript;base64,' + Buffer.from(presetModule).toString('base64'));

test('user names identify new presets while updates preserve the original ID', () => {
  const presets = {'preset-1': {label: '日常使用'}, fast: {label: 'Fast'}};
  assert.equal(presetId('长上下文', presets), 'preset-2');
  assert.equal(presetId('Long context', presets), 'long-context');
  assert.equal(presetId('New title', presets, 'fast'), 'fast');
  assert.throws(() => presetId('', presets), /unique/);
  assert.throws(() => presetId('日常使用', presets, 'fast'), /unique/);
});

test('composing a preset leaves resources unbound until the user confirms the combination', async () => {
  const model = {presets: {}, variants: {q4: {source: 'main'}},
    vision_heads: {main: {bf16: {file: 'mmproj-BF16.gguf', bytes: 5}}}};
  const methods = {q4: {auto: {}, dspark: {defaults: {dflash: '@model/dspark.gguf'},
    spec_label: 'dspark.gguf', parameters: {dspark_adaptive: {}}}}};
  const fields = {}, buttons = {};
  function element() { return {append() {}, replaceChildren() {}, querySelector: () => ({focus() {}})}; }
  function field(parent, name, value, options = []) {
    return fields[name] = {value, dataset: {}, options: options.map(value => ({value}))};
  }
  const editor = presetEditor({area: element(), model, methods, wizard: true, field, element, bytes: String,
    settings: {render() {}, resetDraft() {}, remove() {}}, updatePrecisions() {}, showStep: () => editor.render(),
    button: (text, run) => buttons[text] = {text, run}, read: async () => {
      const result = structuredClone(model);
      return {key: editor.collect(result), model: result};
    }});
  editor.render();
  assert.deepEqual(fields, {});
  assert.deepEqual(editor.actions(), []);
  buttons['Add preset'].run();
  assert(!fields.Preset && !fields.Description);
  assert.deepEqual(editor.actions().map(item => item.text), ['Cancel', 'Add to recipe']);
  await assert.rejects(buttons['Add to recipe'].run(), /unique/);
  const change = (name, value) => {
    fields[name].value = value;
    (fields[name].onchange || fields[name].oninput)();
  };
  change('Preset name', 'Vision');
  change('Vision head', 'bf16');
  change('Speculative decoding method', 'dspark');
  assert.deepEqual(model.presets, {});
  assert.equal(model.recommended, undefined);
  await buttons['Add to recipe'].run();
  assert.deepEqual(model.presets, {vision: {label: 'Vision', variant: 'q4', vision_head: 'bf16',
    draft: 'dspark', inference: {}, draft_params: {}}});
  assert.deepEqual(model.recommended, {mode: 'fixed', preset: 'vision'});
  assert.equal(editor.actions(), null);
  buttons['Add preset'].run();
  assert.equal(fields['Speculative decoding method'].value, 'auto');
  change('Preset name', 'Text');
  await editor.actions()[1].run();
  assert.deepEqual(Object.keys(model.presets), ['vision', 'text']);
  assert.equal(model.presets.text.vision_head, undefined);
  assert.equal(model.presets.vision.vision_head, 'bf16');
  assert.equal(model.recommended.preset, 'vision');
});

test('an invalid local input stays in its tab and does not become a Hugging Face preset option', async () => {
  const model = {variants: {}, sources: {}, presets: {}}, methods = {};
  const controls = {};
  function element() {
    return {dataset: {}, children: [], classList: {add() {}}, append(...children) {
      this.children.push(...children);
      for (const child of children) child.parent = this;
    }, setAttribute() {}, replaceChildren() {}, focus() {}};
  }
  function field(parent, name, value = '') {
    const input = {...element(), value};
    parent.append(input);
    return controls[name] = input;
  }
  function visible(node) {
    return !node.hidden && (!node.parent || visible(node.parent));
  }
  const editor = createWeights({model, methods, starter: true, parent: element(), element, field,
    button: (name, click) => controls[name] = {...element(), click}, allowEmpty: () => true,
    post: async () => { throw new Error('Invalid path'); }, refresh() {}, updatePrecisions() {}});
  const input = controls['Local path'];
  assert.equal(controls['Hugging Face'].parent.children[0], controls['Hugging Face']);
  assert(visible(controls['Repository ID or URL']));
  assert(!visible(input));
  controls['Local weights'].click();
  input.value = 'org/model';
  await input.onchange();
  await assert.rejects(editor.validate(), /Invalid path/);
  controls['Hugging Face'].click();
  assert(!visible(input));
  assert(!visible(controls['Precision label']));
  assert.deepEqual(model.variants, {});
  await assert.rejects(editor.validate(), /Add a set of weights/);
  const main = addHubWeights(model, {repo: 'org/model', revision: 'main'},
    {key: 'hf-1', files: ['main.gguf'], bytes: 10, precision: 'Q4'});
  methods['hf-1'] = main.drafts;
  await editor.validate();
  const result = structuredClone(model);
  editor.collect(result);
  assert.deepEqual(Object.keys(result.variants), ['hf-1']);
  controls['Local weights'].click();
  assert(visible(input));
  assert.equal(input.value, 'org/model');
});

test('MTP screening offers three modes on Qwen4 GGUF and preserves the legacy Q4 default', async () => {
  const app = await readFile(new URL('app.js', assets), 'utf8');
  const context = vm.createContext({cliDefaults: {mtp_head_shortlist_quant: null}, t: key => key,
    specLabels: {}, inferenceOptions: {}, element: () => ({append() {}}), specCaption: () => '',
    document: {createElement: () => ({options: [], append(o) { this.options.push(o); }})},
    Option: class { constructor(text, value) { Object.assign(this, {text, value}); } }});
  vm.runInContext(app.slice(app.indexOf('function shortlistLabel('), app.indexOf('function renderLoadAvailability(')) +
    app.slice(app.indexOf('function inferenceArguments('), app.indexOf('function renderLoadCards(')), context);
  const card = {source: 'recipe', specInputs: {}, fields: {'spec-fields': {replaceChildren() {}, append() {}}, 'spec-method': {id: 'a'}}};
  const recipe = {model_id: 'qwen4-35b-a3b', variant: 'ud-q4-k-m', spec: 'mtp-adaptive'};
  const render = (overrides = {}, defaults = {}, saved = {}) => {
    context.renderSpecFields(card, {...recipe, ...overrides}, defaults, saved);
    return card.specInputs.mtp_head_shortlist;
  };
  const flags = () => Array.from(context.inferenceArguments({}, card.specInputs));
  const field = render();
  assert.deepEqual(field.options.map(o => o.text), ['Off', 'Q4', 'Q2 acceleration']);
  assert.deepEqual(flags(), []);
  field.value = 'q4';
  assert.deepEqual(flags(), ['--mtp-head-shortlist']);
  render({}, {}, {mtp_head_shortlist: 'q2'});
  assert.deepEqual(flags(), ['--mtp-head-shortlist', '--mtp-head-shortlist-quant', 'q2']);
  card.specInputs.num_spec = {value: '0'};
  assert.deepEqual(flags(), ['--num-spec', '0']);
  const legacy = render({spec: 'mtp-adaptive-shortlist'}, {mtp_head_shortlist: true});
  assert.equal(legacy.options.find(o => o.value === '').text, 'Q4');
  legacy.value = 'off';
  assert.deepEqual(flags(), ['--no-mtp-head-shortlist']);
  assert.equal(render({spec: 'dflash2'}), undefined);
  assert.equal(render({spec: 'none'}), undefined);
  assert.equal(render({variant: 'fp8'}), undefined);
  for (const model_id of ['qwen3.6-35b-a3b', 'qwen3.6-27b', 'qwen3.8-27b', 'qwen3.8-flash-next', 'gemma-4-26b-a4b-it']) {
    assert.deepEqual(render({model_id}).options.map(o => o.value), ['', 'q4', 'q2']);
  }
  const glm = render({model_id: 'glm-5.3-flash', spec: 'mtp'});
  assert.deepEqual(glm.options.map(o => o.value), ['', 'q2']);
  glm.value = 'q2';
  assert.deepEqual(flags(), ['--mtp-head-shortlist', '--mtp-head-shortlist-quant', 'q2']);
  assert.equal(render({model_id: 'other'}), undefined);
  context.cliDefaults = {};
  assert.equal(render().options.length, 2);
  assert.equal(render({model_id: 'glm-5.3-flash'}), undefined);
});

const syntax = await readFile(new URL('syntax.js', assets), 'utf8');
const profiles = JSON.parse(await readFile(new URL('syntax.json', assets), 'utf8'));
const markdown = await readFile(new URL('markdown.js', assets), 'utf8');

function chatRenderer(data = profiles) {
  class Element {
    children = [];
    constructor(tag) { this.tag = tag; }
    append(...nodes) {
      for (const node of nodes) {
        if (node.tag === 'fragment') this.children.push(...node.children);
        else this.children.push(node);
      }
    }
    replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
    set textContent(text) { this.children = [text]; }
    get textContent() { return this.children.map(node => node.textContent ?? node).join(''); }
  }
  const requests = [];
  const context = vm.createContext({
    document: {createElement: tag => new Element(tag), createDocumentFragment: () => new Element('fragment')},
    fetch: async url => { requests.push(url); return {ok: Boolean(data), json: async () => data}; },
  });
  vm.runInContext(syntax.replace('export async', 'async'), context);
  vm.runInContext(markdown.replace(/^import .*;$/m, '').replace('export function', 'function'), context);
  const container = new Element('div');
  return {
    requests,
    async render(text) {
      context.renderMarkdown(container, text, source => ({tag: 'button', source}));
      await new Promise(resolve => setImmediate(resolve));
      const block = container.children[0];
      const [bar, pre] = block.children;
      const code = pre.children[0];
      const tokens = code.children.filter(node => node.tag).map(node => [node.className, node.textContent]);
      return {block, code, tokens, label: bar.children[0].textContent, copy: bar.children[1].source};
    },
  };
}

test('closed fences retain source and copy text across streamed Markdown updates', async () => {
  const {render, requests} = chatRenderer();
  const code = 'def hello():\n    return "<img src=x>" # 你好\n';
  const start = '````Py title\n' + code;
  assert.deepEqual((await render(start + '```')).tokens, []);
  assert.deepEqual(requests, []);
  const result = await render(start + '````');
  assert.equal(result.label, 'Python');
  assert.equal(result.copy, code);
  assert.equal(result.code.textContent, code);
  assert.deepEqual(result.tokens, [
    ['syntax-keyword', 'def'], ['syntax-entity', 'hello'], ['syntax-keyword', 'return'],
    ['syntax-string', '"<img src=x>"'], ['syntax-comment', '# 你好'],
  ]);
  assert.equal((await render(start + '````\nMore text')).block, result.block);
  const changed = await render('~~~HIP\n__global__ void k() { /* x */ return 0xff; }\n~~~');
  assert.notEqual(changed.block, result.block);
  assert.equal(changed.tokens[0][1], '__global__');
  assert.deepEqual(changed.tokens.slice(-3), [
    ['syntax-comment', '/* x */'], ['syntax-keyword', 'return'], ['syntax-constant', '0xff'],
  ]);
  assert.deepEqual(requests, ['/ui/syntax.json']);
});

test('syntax profiles use distinct aliases and highlight without rewriting source', async () => {
  const {render} = chatRenderer();
  const seen = new Set();
  for (const profile of profiles) {
    for (const alias of profile.aliases) {
      assert.ok(!seen.has(alias));
      seen.add(alias);
      const word = profile.keywords.split(' ')[0];
      const result = await render('~~~' + alias + '\n' + word + '\n~~~');
      assert.equal(result.label, profile.name);
      assert.equal(result.tokens[0][1], word);
    }
  }
  const sql = await render('~~~sql\nSELECT 1.25e-3 -- From\n~~~');
  assert.deepEqual(sql.tokens, [
    ['syntax-keyword', 'SELECT'], ['syntax-constant', '1.25e-3'], ['syntax-comment', '-- From'],
  ]);
  const literal = '"""a\n# b\n"""';
  assert.deepEqual((await render('~~~py\n' + literal + '\n~~~')).tokens, [['syntax-string', literal]]);
});

test('syntax falls back to text for missing, unknown, oversized or dense input', async () => {
  const {render, requests} = chatRenderer();
  for (const [alias, code] of [['', 'return'], ['../../x', 'return'], ['__proto__', 'return'],
      ['none', '<script>'], ['js', '1 '.repeat(2049)], ['py', 'if ' + 'x'.repeat(65536)]]) {
    const result = await render('~~~' + alias + '\n' + code + '\n~~~');
    assert.deepEqual(result.tokens, []);
    assert.equal(result.code.textContent, code + '\n');
    assert.equal(result.copy, result.code.textContent);
  }
  assert.deepEqual(requests, ['/ui/syntax.json']);
  for (const data of [null, [{...profiles[0], line: '.*'}]]) {
    const plain = await chatRenderer(data).render('~~~py\nreturn\n~~~');
    assert.deepEqual(plain.tokens, []);
    assert.equal(plain.code.textContent, 'return\n');
  }
});

const toolSource = (await readFile(new URL('chat-tools.js', assets), 'utf8'))
  .replace(/^import .*;$/gm, '').replace('export async function', 'async function');

function toolEvents(name, args, finish = 'tool_calls', done = true) {
  const delta = fn => ({delta: {tool_calls: [{index: 0, function: fn}]}});
  const choices = [{delta: {tool_calls: [{index: 0, id: 'call_a', type: 'function', function: {name, arguments: ''}}]}},
    delta({arguments: args.slice(0, 4)}), delta({arguments: args.slice(4)}), {delta: {}, finish_reason: finish}];
  return choices.map(choice => 'data: ' + JSON.stringify({choices: [choice]}) + '\n\n').join('') +
    (done ? 'data: [DONE]\n\n' : '');
}

function chatFixture(events, approve = async () => true, clock = Date) {
  const requests = [], assistant = {content: '', reasoning: ''};
  const controller = new AbortController();
  const fetch = async (url, {body}) => {
    assert.equal(url, '/daemon/inference/chat/completions');
    requests.push(JSON.parse(body));
    assert.ok(events.length, 'unexpected extra turn');
    return new Response(events.shift());
  };
  const context = vm.createContext({fetch, performance, readEvents, Date: clock, t: key => key});
  vm.runInContext(toolSource, context);
  const run = enabled => context.chatTurn({messages: [{role: 'user', content: 'test'}]}, assistant,
    {enabled, update() {}, approve, signal: controller.signal});
  return {requests, run, controller, assistant};
}

const finalText = 'data: {"choices":[{"delta":{"content":"Answer"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n';

test('disabled tools preserve plain chat and enabled calls require complete stream arguments', async () => {
  const plain = chatFixture([finalText]);
  await plain.run([]);
  assert.deepEqual(Object.keys(plain.requests[0]), ['messages']);
  const args = {operation: 'multiply', a: 123, b: 456};
  const chat = chatFixture([toolEvents('calculate', JSON.stringify(args)), finalText]);
  await chat.run(['calculate']);
  assert.equal(chat.requests[0].parallel_tool_calls, false);
  assert.deepEqual(chat.requests[0].tools.map(t => t.function.name), ['calculate']);
  const schema = chat.requests[0].tools[0].function.parameters;
  assert.deepEqual(schema.required, ['operation', 'a']);
  assert.equal(schema.additionalProperties, false);
  const [, call, result] = chat.requests[1].messages;
  assert.equal(call.tool_calls[0].id, result.tool_call_id);
  assert.equal(call.role, 'assistant');
  assert.equal(result.role, 'tool');
  assert.deepEqual(JSON.parse(call.tool_calls[0].function.arguments), args);
  assert.deepEqual(JSON.parse(result.content), {result: 56088});
  assert.equal(chat.assistant.content, 'Answer');
});

test('truncated, interrupted, invalid and disabled calls never execute', async () => {
  for (const [finish, done, outcome] of [['length', true, 'length'], ['tool_calls', false, 'interrupted']]) {
    const chat = chatFixture([toolEvents('get_current_time', '{}', finish, done)]);
    await chat.run(['get_current_time']);
    assert.equal(chat.assistant.runs, undefined);
    assert.equal(chat.assistant.outcome, outcome);
  }
  for (const stream of [toolEvents('get_current_time', '{'), toolEvents('calculate', '{}'),
    toolEvents('get_current_time', '{"extra":1}'), toolEvents('get_current_time', '{}', 'stop')]) {
    const chat = chatFixture([stream]);
    await assert.rejects(chat.run(['get_current_time']), /tool call/);
    assert.equal(chat.assistant.runs, undefined);
  }
});

test('tool approval, cancellation and round limits are enforced per reply', async () => {
  const call = toolEvents('get_current_time', '{}');
  const refused = chatFixture([call, finalText], async () => false);
  await refused.run(['get_current_time']);
  assert.equal(refused.assistant.runs[0].result, undefined);
  assert.equal(refused.requests[1].tool_choice, 'none');
  assert.match(refused.requests[1].messages.at(-1).content, /declined/);
  const stopped = chatFixture([call], async () => { stopped.controller.abort(); return true; });
  await assert.rejects(stopped.run(['get_current_time']), {name: 'AbortError'});
  assert.equal(stopped.assistant.runs[0].result, undefined);
  const twice = chatFixture([call, call.replace('call_a', 'call_b'), finalText]);
  await twice.run(['get_current_time']);
  assert.equal(twice.assistant.runs.length, 2);
  assert.equal(twice.requests[2].tool_choice, 'none');
  assert.equal(twice.assistant.content, 'Answer');
});

test('current time reflects the browser clock at approval with a signed local offset', async () => {
  let approved = false;
  class Clock extends Date {
    constructor(value) {
      assert.ok(approved);
      super(value ?? '2026-12-31T22:01:02Z');
    }
    getTimezoneOffset() { return -345; }
  }
  const chat = chatFixture([toolEvents('get_current_time', '{}'), finalText], async () => approved = true, Clock);
  await chat.run(['get_current_time']);
  const result = JSON.parse(chat.requests[1].messages.at(-1).content);
  assert.equal(result.datetime, '2027-01-01T03:46:02+05:45');
  assert.equal(result.timezone, Intl.DateTimeFormat().resolvedOptions().timeZone);
});

test('every advertised operation accepts the documented operands and returns a numeric result', async () => {
  const cases = [
    ['add', [-2, 2], 0], ['subtract', [5, 9], -4], ['multiply', [-4, 2.5], -10], ['divide', [2, 8], 0.25],
    ['remainder', [-7, 3], -1], ['power', [2, 10], 1024], ['min', [-5, 1], -5], ['max', [-5, 1], 1],
    ['hypot', [3, 4], 5], ['atan2', [1, 0], Math.PI / 2], ['log_base', [27, 3], 3],
    ['percent_of', [15, 80], 12], ['percent_change', [80, 60], -25],
    ['abs', [-3], 3], ['sign', [-7], -1], ['round', [-2.5], -2], ['trunc', [-1.9], -1],
    ['floor', [-1.2], -2], ['ceil', [1.2], 2], ['sqrt', [9], 3], ['cbrt', [-8], -2],
    ['exp', [1], Math.E], ['ln', [Math.E], 1], ['log2', [16], 4], ['log10', [1000], 3],
    ['sin', [Math.PI / 2], 1], ['cos', [Math.PI], -1], ['tan', [Math.PI / 4], 1],
    ['asin', [1], Math.PI / 2], ['acos', [0], Math.PI / 2], ['atan', [1], Math.PI / 4],
    ['sinh', [Math.LN2], 0.75], ['cosh', [Math.LN2], 1.25], ['tanh', [Math.LN2], 0.6],
    ['asinh', [0.75], Math.LN2], ['acosh', [1.25], Math.LN2], ['atanh', [0.6], Math.LN2],
    ['to_radians', [90], Math.PI / 2], ['to_degrees', [Math.PI], 180],
  ];
  const schema = chatFixture([finalText]);
  await schema.run(['calculate']);
  const operations = schema.requests[0].tools[0].function.parameters.properties.operation.enum;
  assert.deepEqual([...operations].sort(), cases.map(([name]) => name).sort());
  for (const [operation, [a, b], expected] of cases) {
    const chat = chatFixture([toolEvents('calculate', JSON.stringify({operation, a, b})), finalText]);
    await chat.run(['calculate']);
    const {result} = JSON.parse(chat.requests[1].messages.at(-1).content);
    assert.equal(typeof result, 'number', operation);
    assert.ok(Math.abs(result - expected) < 1e-12, operation);
  }
});

test('calculator reports invalid domains, zero divisors and unsafe numbers without retrying', async () => {
  const zero = 'Cannot divide by zero.', domain = 'This operation has no real result.';
  const range = 'Number outside the supported range.';
  for (const [operation, a, b, error] of [
    ['divide', 1, 0, zero], ['remainder', 1, 0, zero], ['percent_change', 0, 1, zero],
    ['sqrt', -1, undefined, domain], ['log_base', 1, 1, domain], ['log_base', 1, 0, domain],
    ['asin', 2, undefined, domain], ['power', -1, 0.5, domain], ['power', 2, 1024, range],
    ['multiply', Number.MAX_SAFE_INTEGER, 2, range], ['multiply', 2 ** 53, 0, range],
  ]) {
    const chat = chatFixture([toolEvents('calculate', JSON.stringify({operation, a, b})), finalText]);
    await chat.run(['calculate']);
    assert.deepEqual(JSON.parse(chat.requests[1].messages.at(-1).content), {error});
    assert.equal(chat.requests[1].tool_choice, 'none');
  }
});

test('calculator rejects unsupported operations, extra fields, code and non-numeric operands before approval', async () => {
  for (const args of ['{"operation":"constructor","a":1,"b":2}', '{"operation":"add","a":1,"b":2,"x":0}',
    '{"operation":"sqrt","a":2,"b":1}', '{"operation":"divide","a":2}', '{"operation":"sqrt","a":null}',
    '{"operation":"random","a":1}', '{"operation":"add","a":1,"b":false}',
    '{"operation":"divide","a":"1 + 2","b":3}', '{"operation":"add","a":1e500,"b":3}', '{}']) {
    const chat = chatFixture([toolEvents('calculate', args)], () => assert.fail('unexpected approval'));
    await assert.rejects(chat.run(['calculate']), /Invalid tool call/);
    assert.equal(chat.assistant.runs, undefined);
  }
});
