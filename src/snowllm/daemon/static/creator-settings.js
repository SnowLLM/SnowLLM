// SPDX-License-Identifier: Apache-2.0
import { t } from './i18n.js';

const optionKeys = {
  'context-length': ['max_model_len'], 'kv-type': ['kv_cache_dtype'],
  'gpu-budget': ['max_gpu_mem_util', 'max_gpu_mem_gib'], 'host-budget': ['max_host_mem_util', 'max_host_mem_gib'],
  'disk-budget': ['max_disk_mem_gib'], 'vision-placement': ['vision_placement'],
  'max-num-seqs': ['max_num_seqs'], 'max-num-batched-tokens': ['max_num_batched_tokens'],
  'weight-map': ['device_map'], 'disk-expert-slots': ['moe_cache_experts'],
};

export function presetSettings({element, post, settings}) {
  const {inferenceArguments, renderSpecFields, specCaption, diskOffloadHelp} = settings;
  const edits = new Map();
  let showAdvanced = false, showSpec = false;
  function render(parent, key, preset, weight, method) {
    const changes = edits.get(key) || {};
    edits.set(key, changes);
    const values = {...preset.inference, ...preset.draft_params};
    const template = document.getElementById('load-model-template').content;
    const advanced = element('details', 'advanced');
    advanced.open = showAdvanced;
    advanced.ontoggle = () => { showAdvanced = advanced.open; };
    advanced.append(element('summary', '', t('Advanced settings')));
    const grid = element('div', 'creator-grid');
    const extras = element('div', 'creator-grid');
    advanced.append(extras);
    parent.append(grid, advanced);
    function bind(input, id, value) {
      input.value = changes[id] ?? value ?? '';
      input.addEventListener('input', () => {
        if (!input.value && value == null) delete changes[id];
        else changes[id] = input.value;
      });
    }
    for (const id of [...Object.keys(optionKeys), 'extra-options']) {
      const input = template.querySelector(`[data-field="${id}"]`).cloneNode(true);
      const keys = optionKeys[id] || [];
      const prop = keys.find(k => values[k] != null);
      const value = prop?.endsWith('_gib') ? values[prop] + ' GiB' : values[prop];
      input.id = 'creator-' + id;
      const box = element('div');
      if (id === 'disk-budget') box.append(specCaption('Disk offload limit', input.id, diskOffloadHelp(weight)));
      else {
        const title = template.querySelector(`[data-for="${id}"]`).dataset.i18n;
        const label = element('label', '', t(title));
        label.htmlFor = input.id;
        box.append(label);
      }
      if (input.tagName === 'SELECT') {
        for (const option of input.options) if (option.dataset.i18n) option.text = t(option.dataset.i18n);
        input.options[0].text = t('Model default');
      } else if (!input.placeholder) input.placeholder = id.endsWith('-budget') ? t('e.g. 16GiB') : t('Model default');
      bind(input, id, value);
      box.append(input);
      const extra = ['max-num-seqs', 'max-num-batched-tokens', 'disk-expert-slots', 'weight-map', 'extra-options'].includes(id);
      if (id === 'extra-options') {
        box.className = 'creator-wide';
        input.placeholder = '--device-map auto';
      }
      (extra ? extras : grid).append(box);
    }
    if (preset.draft === 'none' || (preset.draft === 'auto' && values.num_spec === 0)) return;
    const spec = element('details', 'advanced');
    spec.open = showSpec;
    spec.ontoggle = () => { showSpec = spec.open; };
    const container = element('div', 'creator-grid');
    spec.append(element('summary', '', t('Speculative decoding')), container);
    const card = {fields: {'spec-fields': container, 'spec-method': {id: 'creator-spec'}}, specInputs: {}};
    const parameters = preset.draft === 'auto' ? null : {...method.parameters};
    if (/^(hf|local)-[0-9a-f]{12}$/.test(preset.draft)) {
      if (method.defaults?.mtp_head) parameters.num_spec ??= {};
      if (method.defaults?.dflash) parameters.dflash_block ??= {};
      if (parameters.dspark_adaptive) parameters.dflash_p_min ??= {};
    }
    renderSpecFields(card, {spec: preset.draft, parameters}, method.defaults || {}, {});
    for (const [name, input] of Object.entries(card.specInputs)) {
      const value = values[name];
      if (preset.draft === 'auto' && /^(dflash|dspark)/.test(name) && !values.dflash && value == null) {
        input.parentElement.remove();
        continue;
      }
      bind(input, name, typeof value === 'boolean' ? value ? 'on' : 'off' : value);
    }
    if (container.childElementCount) parent.insertBefore(spec, advanced);
  }

  async function apply(model, newKey) {
    const changes = Object.create(null);
    for (const [presetKey, edited] of edits) {
      const key = presetKey || newKey;
      if (!Object.hasOwn(model.presets, key) || !Object.keys(edited).length) continue;
      const fields = {}, spec = {}, reset = [];
      for (const [id, value] of Object.entries(edited)) {
        if (!value.trim()) {
          if (id !== 'extra-options') reset.push(...(optionKeys[id] || [id]));
        } else if (optionKeys[id] || id === 'extra-options') fields[id] = {value};
        else spec[id] = {value};
      }
      changes[key] = {options: inferenceArguments(fields, spec), reset};
    }
    return Object.keys(changes).length ? post('/daemon/local-recipes/settings', {model, changes}) : model;
  }
  function resetDraft(key, preset) {
    const draftOption = /^(num_spec$|mtp_|dflash($|_)|dspark_)/;
    for (const name of Object.keys(preset.inference || {})) {
      if (draftOption.test(name)) delete preset.inference[name];
    }
    if (preset.engine_defaults) {
      preset.engine_defaults = preset.engine_defaults.filter(name => !draftOption.test(name));
      if (!preset.engine_defaults.length) delete preset.engine_defaults;
    }
    const values = edits.get(key);
    if (values) for (const id of Object.keys(values)) {
      if (!optionKeys[id] && id !== 'extra-options') delete values[id];
    }
  }
  return {render, apply, resetDraft, copy: (from, to) => edits.set(to, {...edits.get(from)}), remove: key => edits.delete(key)};
}
