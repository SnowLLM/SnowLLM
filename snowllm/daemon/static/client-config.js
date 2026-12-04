// SPDX-License-Identifier: Apache-2.0
import { thinkingParameters, thinkingProfile } from './thinking.js?v=3';

const apiKeyName = 'SNOWLLM_API_KEY';
const piEffortNames = ['minimal', 'low', 'medium', 'high', 'xhigh', 'max'];

function contextWindow(model) {
  const size = model?.context_length;
  return Number.isInteger(size) && size > 0 ? size : undefined;
}

function usesThinking(thinking) {
  return Boolean(thinking?.required || thinking?.switch || thinking?.levels?.length);
}

function effortSupport(thinking) {
  const efforts = new Map((thinking?.levels || []).map(level => [level.trim().toLowerCase(), level]));
  const canDisable = !thinking?.required && (thinking?.switch || efforts.has('none'));
  efforts.delete('none');
  return {efforts, canDisable};
}

function piEffortMap(efforts, canDisable) {
  const custom = [...efforts].filter(([name]) => !piEffortNames.includes(name)).map(([, level]) => level);
  return {
    off: canDisable ? 'none' : null,
    ...Object.fromEntries(piEffortNames.map(name => [name, efforts.get(name) ?? custom.shift() ?? null])),
  };
}

function piModel(model) {
  const {id, thinking} = model;
  const entry = {id, contextWindow: contextWindow(model)};
  if (model.input_modalities?.includes('image')) entry.input = ['text', 'image'];
  if (thinking) entry.reasoning = usesThinking(thinking);
  if (entry.reasoning) {
    const {efforts, canDisable} = effortSupport(thinking);
    entry.thinkingLevelMap = piEffortMap(efforts, canDisable);
    if (!efforts.size) {
      entry.thinkingLevelMap.low = 'low';
      entry.samplingParamsByThinkingLevel = {
        low: thinking.switch ? {reasoning: null, chat_template_kwargs: {enable_thinking: true}} : {reasoning: null},
      };
    }
  }
  entry.compat = {supportsDeveloperRole: false};
  return entry;
}

function openCodeModel(kind, {id, thinking}) {
  const entry = {name: id};
  if (!usesThinking(thinking)) return entry;
  const levels = thinkingProfile(thinking).options.slice(1)
    .filter(([value]) => !thinking.switch || value.toLowerCase() !== 'effort:none');
  const variants = levels.map(([value, label]) => [value.startsWith('effort:') ? label : value, thinkingParameters(value, thinking)]);
  if (kind === 'opencode-v1') {
    entry.reasoning = true;
    if (variants.length) {
      entry.variants = Object.fromEntries(variants.map(([name, {reasoning_effort, ...options}]) => [
        name, reasoning_effort === undefined ? options : {reasoningEffort: reasoning_effort},
      ]));
    }
  } else {
    entry.capabilities = {reasoning: {supported: true}};
    if (variants.length) entry.variants = variants.map(([id, body]) => ({id, body}));
  }
  return entry;
}

function deepSeekHarnessConfig({baseURL, models, authenticated}) {
  const modelLines = models.flatMap(model => {
    const lines = ['          - id: ' + JSON.stringify(model.id)];
    const context = contextWindow(model);
    if (context) lines.push('            contextWindow: ' + context);
    const {efforts, canDisable} = effortSupport(model.thinking);
    if (efforts.size) {
      const map = Object.fromEntries(Object.entries(piEffortMap(efforts, canDisable)).filter(([, value]) => value !== null));
      lines.push('            reasoningEfforts: ' + JSON.stringify(map));
    } else if (model.thinking?.switch && canDisable) {
      lines.push('            reasoningEfforts: {off: null, low: low}', '            compat: {thinkingFormat: qwen-chat-template}');
    }
    return lines;
  });
  return [
    '- insert:',
    '    - id: llm-pi-ai-snowllm',
    '      name: "@deepseek-ai/dsh-llm-pi-ai/provider"',
    '      config:',
    '        provider: snowllm',
    '        displayName: SnowLLM',
    '        api: openai-completions',
    '        baseURL: ' + JSON.stringify(baseURL),
    authenticated ? '        apiKeyEnv: ' + apiKeyName : '        headers: {Authorization: "Bearer snowllm"}',
    '        compat: {supportsDeveloperRole: false, maxTokensField: max_tokens}',
    models.length ? '        models:' : '        models: []',
    ...modelLines,
  ].join('\n');
}

function codewhaleConfig({baseURL, models, defaultId, authenticated}) {
  const model = models.find(model => model.id === defaultId);
  const context = contextWindow(model);
  return [
    'provider = "snowllm"',
    ...(model ? ['default_text_model = ' + JSON.stringify(model.id)] : []),
    '',
    '[providers.snowllm]',
    'base_url = ' + JSON.stringify(baseURL),
    authenticated ? 'api_key_env = ' + JSON.stringify(apiKeyName) : 'auth_mode = "none"',
    ...(context ? ['context_window = ' + context] : []),
  ].join('\n');
}

function qwenCodeConfig({baseURL, models, defaultId, authenticated}) {
  const envKey = authenticated ? apiKeyName : 'SNOWLLM_LOCAL_KEY';
  const entries = models.map(model => {
    const entry = {id: model.id, name: model.id, baseUrl: baseURL, envKey};
    const context = contextWindow(model);
    if (context) entry.generationConfig = {contextWindowSize: context};
    const {efforts, canDisable} = effortSupport(model.thinking);
    const levels = piEffortNames.slice(1).filter(name => efforts.get(name) === name);
    if (levels.length) {
      entry.capabilities = {reasoning: {profile: 'openai-effort', efforts: levels, defaultEffort: levels.includes('medium') ? 'medium' : levels[0]}};
    } else if (canDisable && model.thinking?.switch) {
      entry.capabilities = {reasoning: {profile: 'qwen-chat-template'}};
    }
    return entry;
  });
  return {
    ...(!authenticated && {env: {[envKey]: 'snowllm'}}),
    security: {auth: {selectedType: 'openai'}},
    ...(defaultId && {model: {name: defaultId}}),
    modelProviders: {openai: entries},
  };
}

function openClawConfig({baseURL, models, defaultId, authenticated}) {
  const entries = models.map(model => {
    const {efforts, canDisable} = effortSupport(model.thinking);
    const compat = {supportsDeveloperRole: false};
    if (efforts.size) {
      compat.supportedReasoningEfforts = [...(canDisable ? ['none'] : []), ...efforts.values()];
      if (canDisable) compat.reasoningEffortMap = {off: 'none'};
    } else if (model.thinking?.switch && canDisable) {
      compat.thinkingFormat = 'qwen-chat-template';
    } else {
      compat.supportsReasoningEffort = false;
    }
    return {id: model.id, name: model.id, contextWindow: contextWindow(model), reasoning: usesThinking(model.thinking), compat};
  });
  const snowllm = {
    baseUrl: baseURL,
    api: 'openai-completions',
    ...(authenticated ? {apiKey: '${' + apiKeyName + '}'} : {auth: 'none'}),
    models: entries,
  };
  return {
    ...(defaultId && {agents: {defaults: {model: {primary: `snowllm/${defaultId}`}}}}),
    models: {providers: {snowllm}},
  };
}

function workBuddyConfig({baseURL, models, authenticated}, translate) {
  return [
    translate('API URL') + ': ' + baseURL,
    ...(models.length ? [translate('Model names') + ':', ...models.map(model => '  ' + model.id)] : []),
    ...(authenticated ? ['API Key: ' + translate('Use the value of {0}', apiKeyName)] : []),
  ].join('\n');
}

export function clientConfig(kind, options, translate) {
  if (kind === 'deepseek-harness') return deepSeekHarnessConfig(options);
  if (kind === 'codewhale') return codewhaleConfig(options);
  if (kind === 'qwen-code') return qwenCodeConfig(options);
  if (kind === 'openclaw') return openClawConfig(options);
  if (kind === 'workbuddy') return workBuddyConfig(options, translate);

  const {baseURL, models, defaultId, authenticated} = options;
  if (kind === 'pi') {
    const provider = {
      baseUrl: baseURL,
      api: 'openai-responses',
      apiKey: authenticated ? '$' + apiKeyName : 'snowllm',
      models: models.map(piModel),
    };
    if (authenticated) provider.authHeader = true;
    return {providers: {snowllm: provider}};
  }

  const settings = {baseURL};
  if (authenticated) settings.apiKey = `{env:${apiKeyName}}`;
  const entries = Object.fromEntries(models.map(model => [model.id, openCodeModel(kind, model)]));
  const config = {$schema: 'https://opencode.ai/config.json'};
  if (defaultId) config.model = `snowllm/${defaultId}`;
  if (kind === 'opencode-v1') {
    config.provider = {snowllm: {name: 'SnowLLM', npm: '@ai-sdk/openai-compatible', options: settings, models: entries}};
  } else {
    config.providers = {snowllm: {name: 'SnowLLM', package: '@opencode/ai/providers/openai-compatible', settings, models: entries}};
  }
  return config;
}
