// SPDX-License-Identifier: Apache-2.0
import { t } from './i18n.js';
import { weightLabel } from './creator-weights.js';

export function presetId(name, presets, original) {
  if (!name || Object.entries(presets).some(([key, item]) => key !== original && (item.label || key) === name)) {
    throw new Error(t('Enter a unique preset name.'));
  }
  if (original) return original;
  const base = name.toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 118).replace(/^-|-$/g, '');
  if (base && !Object.hasOwn(presets, base)) return base;
  let n = base ? 2 : 1;
  while (Object.hasOwn(presets, (base || 'preset') + '-' + n)) n++;
  return (base || 'preset') + '-' + n;
}

function filename(path) {
  return path.split(/[/\\]/).filter(Boolean).pop() || path;
}

function methodName(key, method, compact = false) {
  if (key === 'none' || key === '@off') return t('Off');
  if (key === 'auto') return t('Auto (use built-in MTP when available)');
  let file = method.local_path || method.spec_label;
  if (!file) return key;
  if (compact && (method.local_path || key.startsWith('local-'))) file = filename(file);
  if (method.defaults?.mtp_head) return 'MTP · ' + file;
  if (method.defaults?.dflash) return (method.parameters?.dspark_adaptive ? 'DSpark' : 'DFlash') + ' · ' + file;
  return file;
}

function selectedMethod(preset) {
  return preset.draft === 'auto' && preset.inference.num_spec === 0 ? '@off' : preset.draft;
}

export function presetEditor({area, model, methods, wizard, selected, settings, field, button, element, bytes,
                              read, showStep, updatePrecisions}) {
  const presets = model.presets;
  const currentDefault = () => model.recommended?.preset || model.recommended?.candidates?.[0];
  const title = key => presets[key].label || key;
  let current = Object.hasOwn(presets, selected) ? selected : currentDefault();
  let pending, original;
  const picker = element('section', 'creator-picker');
  const editor = element('div');
  area.append(picker, editor);

  function begin(from, duplicate = false) {
    original = duplicate ? null : from;
    pending = from ? structuredClone(presets[from]) : {draft_params: {}, inference: {}};
    if (from) settings.copy(from, '');
    if (duplicate) delete pending.label;
    showStep();
  }
  function finish(key) {
    settings.remove('');
    pending = original = null;
    current = key;
    showStep();
  }
  function setDefault(key) {
    model.recommended = {mode: 'fixed', preset: key};
    render();
  }
  function remove(key) {
    if (!confirm(t('Delete preset {0}?', title(key)))) return;
    settings.remove(key);
    delete presets[key];
    if (!Object.keys(presets).length) {
      delete model.recommended;
      return finish(null);
    }
    if (model.recommended.preset === key) model.recommended.preset = Object.keys(presets)[0];
    current = currentDefault();
    render();
  }
  function summary(key) {
    const preset = presets[key], weight = model.variants[preset.variant];
    const head = model.vision_heads?.[weight.source || preset.variant]?.[preset.vision_head];
    const method = methods[preset.variant][preset.draft];
    const parts = [weightLabel(model, preset.variant)];
    const vision = head?.file || preset.vision_file;
    if (vision && vision !== 'none') parts.push(t('Vision head') + ' ' + filename(vision));
    const selected = selectedMethod(preset);
    if (selected === 'auto') parts.push(t('Speculative decoding') + ' · ' + t('Auto'));
    else if (selected === 'none' || selected === '@off') parts.push(t('Standard decoding'));
    else parts.push(methodName(selected, method, true));
    const context = preset.inference.max_model_len;
    if (context) parts.push(t('{0} context', context % 1024 === 0 ? context / 1024 + 'K' : context));
    return parts.join(' · ');
  }
  function list() {
    const keys = Object.keys(presets);
    const header = element('div', 'creator-preset-header');
    header.append(element('h3', '', t('Presets ({0})', keys.length)),
      button('Add preset', () => begin(), keys.length ? 'secondary' : 'primary'));
    editor.append(header);
    if (!keys.length) {
      editor.append(element('p', 'creator-hint', t('You can add multiple presets to one recipe. Each preset combines resources from the previous step with its own inference settings.')));
    }
    for (const key of keys) {
      const row = element('div', 'creator-weight');
      const top = element('div', 'creator-weight-title');
      top.append(element('strong', '', title(key)));
      if (key === currentDefault()) top.append(element('span', 'pill', t('Default')));
      const controls = element('div', 'creator-actions');
      controls.append(button('Edit preset', () => begin(key)), button('Duplicate preset', () => begin(key, true)));
      if (key !== currentDefault()) controls.append(button('Set as default', () => setDefault(key)));
      controls.append(button('Delete preset', () => remove(key), 'secondary danger'));
      row.append(top, element('small', '', summary(key)), controls);
      editor.append(row);
    }
  }
  function existing() {
    const select = field(picker, 'Preset', current, Object.keys(presets));
    function labels() {
      for (const opt of select.options) {
        const key = opt.value;
        opt.text = title(key) + (key === model.recommended.preset && select.options.length > 1 ? ' · ' + t('Default') : '');
      }
    }
    labels();
    select.onchange = () => { current = select.value; render(); };
    picker.append(button('Add preset', () => begin()), button('Duplicate preset', () => begin(current, true)));
    if (current !== model.recommended.preset) {
      picker.append(button('Set as default', () => setDefault(current)));
      if (!model.recommended.candidates?.includes(current)) {
        picker.append(button('Delete preset', () => remove(current), 'secondary danger'));
      }
    }
    return labels;
  }
  function render() {
    picker.replaceChildren();
    editor.replaceChildren();
    picker.hidden = wizard || Boolean(pending);
    if (wizard && !pending) return list();
    if (pending) editor.append(element('h3', '', t(original ? 'Edit preset' : 'Add preset')));
    const labels = pending ? null : existing();
    const preset = pending || presets[current];
    const key = pending ? '' : current;
    const grid = element('div', 'creator-grid');
    editor.append(grid);
    const name = field(grid, 'Preset name', preset.label);
    name.placeholder = pending ? t('e.g. Long context') : current;
    name.required = Boolean(pending);
    name.oninput = () => { preset.label = name.value; labels?.(); };
    if (!pending && preset.summary) {
      const description = field(grid, 'Description', preset.summary);
      description.oninput = () => preset.summary = description.value;
    }
    const variants = Object.keys(model.variants);
    function resetDraft() {
      settings.resetDraft(key, preset);
      preset.draft_params = {};
    }
    if (!Object.hasOwn(model.variants, preset.variant)) {
      resetDraft();
      preset.variant = variants.length === 1 ? variants[0] : '';
      delete preset.draft;
      delete preset.vision_head;
      delete preset.vision_file;
    }
    const variant = field(grid, 'Model weights', preset.variant, variants);
    variant.dataset.variant = '';
    updatePrecisions();
    if (!preset.variant) {
      variant.prepend(new Option(t('Choose model weights'), ''));
      variant.value = '';
      variant.options[0].disabled = true;
    }
    variant.onchange = () => {
      if (!Object.hasOwn(methods[variant.value], preset.draft)) resetDraft();
      preset.variant = variant.value;
      const next = model.variants[preset.variant];
      const nextHeads = model.vision_heads?.[next.source || preset.variant];
      if (!nextHeads || (preset.vision_head !== 'none' && !nextHeads[preset.vision_head])) delete preset.vision_head;
      if (preset.vision_file !== 'none' && !next.local_vision_files?.includes(preset.vision_file)) delete preset.vision_file;
      render();
    };
    if (!preset.variant) return;
    const weight = model.variants[preset.variant];
    const heads = model.vision_heads?.[weight.source || preset.variant] || {};
    const paths = new Set(weight.local_vision_files || []);
    if (pending && (!Object.keys(heads).length || (preset.vision_head !== 'none' && !heads[preset.vision_head]))) {
      delete preset.vision_head;
    }
    if (pending && !original && preset.vision_file !== 'none' && !paths.has(preset.vision_file)) delete preset.vision_file;
    if (preset.vision_file && preset.vision_file !== 'none') paths.add(preset.vision_file);
    if (Object.keys(heads).length || paths.size || preset.vision_file) {
      const options = weight.default_vision_head === 'none' && Object.keys(heads).length ? ['none'] : ['', 'none'];
      const vision = field(grid, 'Vision head', preset.vision_file ?? preset.vision_head ?? options[0],
        [...options, ...Object.keys(heads), ...paths]);
      vision.dataset.vision = '';
      vision.options[0].text = t('Model default');
      vision.options[options.indexOf('none')].text = t('Off');
      for (const option of vision.options) {
        const head = heads[option.value];
        if (head) option.text = head.file + ' · ' + (head.local_path || bytes(head.bytes));
      }
      vision.onchange = () => {
        delete preset.vision_head;
        delete preset.vision_file;
        if (vision.value) {
          const local = paths.has(vision.value) || !Object.keys(heads).length;
          preset[local ? 'vision_file' : 'vision_head'] = vision.value;
        }
      };
    }
    const choices = methods[preset.variant];
    if (!Object.hasOwn(choices, preset.draft)) {
      if (preset.draft) resetDraft();
      preset.draft = Object.keys(choices)[0];
    }
    const keys = Object.keys(choices);
    if (choices.auto && !choices.none) keys.splice(keys.indexOf('auto') + 1, 0, '@off');
    const draft = field(grid, 'Speculative decoding method', selectedMethod(preset), keys);
    draft.dataset.draft = '';
    for (const opt of draft.options) opt.text = methodName(opt.value, choices[opt.value]);
    draft.onchange = () => {
      resetDraft();
      preset.draft = draft.value === '@off' ? 'auto' : draft.value;
      if (draft.value === '@off') preset.inference.num_spec = 0;
      render();
    };
    settings.render(editor, key, preset, weight, choices[preset.draft]);
    if (model.recommended?.mode === 'by_memory') editor.append(element('p', 'field-hint', t('Default preset depends on system memory.')));
  }
  function collect(result) {
    if (!pending) {
      if (!wizard && presets[current].label) presetId(presets[current].label.trim(), presets, current);
      return wizard ? currentDefault() : current;
    }
    const name = pending.label?.trim();
    let key;
    try { key = presetId(name, presets, original); }
    catch (error) { editor.querySelector('input').focus(); throw error; }
    if (!pending.variant) {
      editor.querySelector('[data-variant]').focus();
      throw new Error(t('Choose model weights'));
    }
    result.presets[key] = {...pending, label: name};
    result.recommended ??= {mode: 'fixed', preset: key};
    return key;
  }
  function actions() {
    if (!pending) return wizard && !Object.keys(presets).length ? [] : null;
    const buttons = [button('Cancel', () => finish(current))];
    buttons.push(button(original ? 'Save changes' : 'Add to recipe', async () => {
      const {model: result, key} = await read();
      presets[key] = result.presets[key];
      model.recommended = result.recommended;
      settings.remove(key);
      finish(key);
    }, 'primary'));
    return buttons;
  }
  return {render, collect, actions};
}
