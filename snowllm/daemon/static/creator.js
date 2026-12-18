// SPDX-License-Identifier: Apache-2.0
import { t } from './i18n.js';

const pretty = value => JSON.stringify(value, null, 2);

export function recipeCreator({post, element, openDirectory, saved}) {
  const dialog = document.getElementById('recipe-creator');
  function button(text, run, style = 'secondary') {
    const node = element('button', 'button ' + style, t(text));
    node.type = 'button';
    node.onclick = async () => {
      node.disabled = true;
      try { await run(); }
      catch (error) { report(error.message); }
      finally { node.disabled = false; }
    };
    return node;
  }
  function report(message) {
    const output = dialog.querySelector('[role=status]');
    output.hidden = false;
    output.textContent = message;
    output.scrollIntoView({block: 'nearest'});
  }
  function field(parent, caption, value, choices, ...args) {
    const label = element('label', '', t(caption, ...args));
    const input = element(choices ? 'select' : 'input');
    for (const key of choices || []) input.append(new Option(key, key));
    input.value = value || '';
    label.append(input);
    parent.append(label);
    return input;
  }
  function download(model) {
    const link = element('a');
    link.href = URL.createObjectURL(new Blob([pretty(model) + '\n'], {type: 'application/json'}));
    link.download = model.id + '.json';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  async function open({source, copy, path, load, card, imported, selected} = {}) {
    if (imported && (imported.schema !== 3 || !imported.variants || !imported.presets || !imported.recommended)) {
      throw new Error(t('Recipe JSON must describe one v3 model.'));
    }
    const data = await post('/daemon/local-recipes/draft', {source, path, imported, ...load});
    const revision = copy ? null : data.revision;
    const {model, methods} = data;
    const originalId = model.id;
    const editing = Boolean(revision);
    const saving = Boolean(data.preset);
    const title = saving ? (source && !editing ? 'Copy and save' : 'Save as preset') : editing ? 'Edit recipe' : source ? 'Copy recipe' : 'Create recipe';
    const header = element('div', 'dialog-heading');
    const heading = element('h2', '', t(title));
    heading.id = 'creator-title';
    header.append(heading, button('Cancel', () => dialog.close()));
    const form = element('div', 'creator-form');
    const note = element('p', 'field-hint', t(editing ? 'Changes apply on the next load.' :
      'This creates an independent recipe. Model files stay in place.'));
    const message = element('p', 'banner');
    message.setAttribute('role', 'status');
    message.hidden = true;
    const footer = element('div', 'creator-actions');
    dialog.replaceChildren(header, note, form, message, footer);
    const info = element('div', 'creator-grid');
    form.append(info);
    const starter = !source && !imported;
    const id = field(info, 'Recipe ID', starter ? '' : copy && data.revision ? model.id + '-copy' : model.id);
    id.placeholder = 'my-model';
    id.readOnly = editing;
    const name = field(info, 'Display name', starter ? '' : model.model);
    name.placeholder = t('Use recipe ID');
    const serve = field(info, 'API model name', model.serve_as);
    const family = field(info, 'Family', model.family);
    const paths = new Map();
    const weights = element('div', 'creator-weights');
    form.append(weights);
    if (!saving || starter) {
      weights.append(element('p', 'field-hint', t(starter ? 'Use an absolute directory or the first GGUF shard.' :
        'Local path overrides the download source. Leave blank to use the original source.')));
      for (const key of Object.keys(model.variants)) addPath(key);
    }
    function addPath(key) {
      const variant = model.variants[key];
      const group = element('div', 'creator-path');
      weights.append(group);
      if (Object.keys(model.variants).length > 1 && !saving) {
        group.append(button('Remove variant', () => {
          if (Object.values(model.presets).some(p => p.variant === key)) throw new Error(t('Choose another variant for its presets first.'));
          delete model.variants[key];
          paths.delete(key);
          group.remove();
          for (const option of area.querySelectorAll('select[data-variant] option')) if (option.value === key) option.remove();
        }, 'secondary danger'));
      }
      const input = field(group, 'Checkpoint path · {0}', variant.local_path, null, key);
      input.placeholder = starter ? '/models/MyModel' : variant.dir;
      input.id = 'creator-path-' + encodeURIComponent(key);
      group.prepend(input.parentElement);
      group.append(button('Browse', () => openDirectory(input.id)));
      paths.set(key, input);
    }
    const area = element('section', 'creator-presets');
    form.append(area);
    let collect;
    if (saving) {
      const base = load.base;
      const existing = editing && base && Object.hasOwn(model.presets, base);
      const grid = element('div', 'creator-grid');
      area.append(grid);
      const key = field(grid, 'Preset ID', starter ? 'default' : '');
      key.placeholder = 'long-context';
      const label = field(grid, 'Preset name', '');
      const summary = field(area, 'Description', '');
      function check(text, checked) {
        const line = element('label', 'check-label');
        const box = element('input');
        box.type = 'checkbox';
        box.checked = checked;
        line.append(box, t(text));
        area.append(line);
        return box;
      }
      const overwrite = existing && check('Update selected preset', false);
      if (overwrite) overwrite.onchange = () => {
        key.readOnly = overwrite.checked;
        key.value = overwrite.checked ? base : '';
        label.value = overwrite.checked ? data.preset.label || '' : '';
        summary.value = overwrite.checked ? data.preset.summary || '' : '';
      };
      const keep = !editing && !starter && check('Keep existing presets', true);
      const choose = check('Set as default', !editing);
      if (starter) choose.disabled = true;
      if (keep) keep.onchange = () => {
        choose.disabled = !keep.checked;
        if (choose.disabled) choose.checked = true;
      };
      area.append(element('pre', 'client-config-preview', pretty(data.preset)));
      collect = result => {
        const value = key.value.trim();
        if ((!overwrite?.checked && !starter && (!keep || keep.checked) && Object.hasOwn(result.presets, value)) || !/^[A-Za-z0-9][\w.-]*(?::[A-Za-z0-9][\w.-]*)?$/.test(value)) {
          throw new Error(t('Enter a unique preset ID.'));
        }
        if (starter || (keep && !keep.checked)) result.presets = {};
        result.presets[value] = {...data.preset, label: label.value.trim(), summary: summary.value.trim()};
        if (choose.checked || starter || (keep && !keep.checked)) result.recommended = {mode: 'fixed', preset: value};
        return value;
      };
    } else {
      const rule = model.recommended;
      const initial = rule.preset || rule.candidates[0];
      const select = field(area, 'Preset', Object.hasOwn(model.presets, selected) ? selected : initial, Object.keys(model.presets));
      weights.append(button('Add local weights', () => {
        const key = prompt(t('New variant ID'))?.trim();
        if (!key) return;
        if (Object.hasOwn(model.variants, key) || !/^[A-Za-z0-9][\w.-]*$/.test(key)) {
          throw new Error(t('Use letters, digits, dots, hyphens or underscores.'));
        }
        model.variants[key] = {dir: key, precision: key, modalities: ['text'], local_path: '',
          local_files: ['*'], drafts: {auto: {}}};
        methods[key] = ['auto'];
        addPath(key);
        render();
      }));
      const editor = element('div');
      area.append(editor);
      const controls = element('div', 'creator-actions');
      area.append(controls);
      function render() {
        editor.replaceChildren();
        const key = select.value, preset = model.presets[key];
        const grid = element('div', 'creator-grid');
        editor.append(grid);
        const label = field(grid, 'Preset name', preset.label);
        label.oninput = () => preset.label = label.value;
        const summary = field(grid, 'Description', preset.summary);
        summary.oninput = () => preset.summary = summary.value;
        const variant = field(grid, 'Weight variant', preset.variant, Object.keys(model.variants));
        const weight = model.variants[preset.variant];
        variant.dataset.variant = '';
        const choices = methods[preset.variant];
        if (!choices.includes(preset.draft)) {
          preset.draft = choices[0];
          preset.draft_params = {};
        }
        const draft = field(grid, 'Draft method', preset.draft, choices);
        variant.onchange = () => {
          preset.variant = variant.value;
          delete preset.vision_head;
          delete preset.vision_file;
          render();
        };
        draft.onchange = () => { preset.draft = draft.value; preset.draft_params = {}; render(); };
        const heads = model.vision_heads?.[model.variants[preset.variant].source];
        if (heads) {
          const vision = field(grid, 'Vision head', preset.vision_head, ['', 'none', ...Object.keys(heads)]);
          vision.options[0].text = t('Model default');
          vision.onchange = () => {
            if (vision.value) preset.vision_head = vision.value;
            else delete preset.vision_head;
          };
        }
        if (weight.local_path != null) {
          const precision = field(grid, 'Precision', weight.precision);
          precision.oninput = () => weight.precision = precision.value;

          for (const [target, prop, caption] of [[preset, 'vision_file', 'Vision head file'], [preset.inference, 'dflash', 'Draft checkpoint']]) {
            const file = field(grid, caption, target[prop]);
            file.oninput = () => { if (file.value.trim()) target[prop] = file.value.trim(); else delete target[prop]; };
          }
        }
        for (const [prop, caption] of [['max_model_len', 'Context length'], ['max_num_seqs', 'Max concurrent requests'],
          ['max_num_batched_tokens', 'Prefill chunk size'], ['kv_cache_dtype', 'KV cache precision']]) {
          const kv = prop === 'kv_cache_dtype';
          const input = field(grid, caption, preset.inference[prop], kv ? ['', 'auto', 'bf16', 'int8', 'nvfp4'] : null);
          if (kv) input.options[0].text = t('Model default');
          else { input.type = 'number'; input.min = '1'; input.placeholder = t('Model default'); }
          input.oninput = () => {
            if (input.value) {
              preset.inference[prop] = kv ? input.value : input.valueAsNumber;
              if (preset.engine_defaults) preset.engine_defaults = preset.engine_defaults.filter(k => k !== prop);
            }
            else delete preset.inference[prop];
          };
        }
        const current = model.recommended;
        editor.append(element('p', 'field-hint', current.mode === 'fixed' ?
          t('Default preset · {0}', current.preset) : t('Default preset depends on system memory.')));
      }
      select.onchange = render;
      controls.append(button('Duplicate preset', () => {
        const key = prompt(t('New preset ID'))?.trim();
        if (!key) return;
        if (Object.hasOwn(model.presets, key) || !/^[A-Za-z0-9][\w.-]*$/.test(key)) throw new Error(t('Enter a unique preset ID.'));
        model.presets[key] = structuredClone(model.presets[select.value]);
        delete model.presets[key].label;
        select.append(new Option(key, key));
        select.value = key;
        render();
      }), button('Set as default', () => {
        model.recommended = {mode: 'fixed', preset: select.value};
        render();
      }), button('Delete preset', () => {
        const {preset, candidates = []} = model.recommended;
        if ([preset, ...candidates].includes(select.value)) throw new Error(t('Choose another default preset first.'));
        if (!confirm(t('Delete preset {0}?', select.value))) return;
        delete model.presets[select.value];
        select.remove(select.selectedIndex);
        render();
      }, 'secondary danger'));
      render();
      collect = () => select.value;
    }
    const json = element('textarea', 'creator-json');
    json.hidden = true;
    json.rows = 18;
    json.spellcheck = false;
    json.setAttribute('aria-label', 'JSON');
    form.after(json);
    function read(formOnly = false) {
      const result = structuredClone(model);
      result.id = id.value.trim();
      result.model = name.value.trim() || result.id;
      if (serve.value.trim()) result.serve_as = serve.value.trim();
      else delete result.serve_as;
      if (family.value.trim()) result.family = family.value.trim();
      else delete result.family;
      for (const [key, field] of paths) {
        const v = result.variants[key];
        if (field.value.trim() || (v.local_files && v.local_path != null)) v.local_path = field.value.trim();
        else delete v.local_path;
        if (starter && key === 'local') v.dir = result.id;
      }
      const key = collect(result);
      const output = json.hidden || formOnly ? result : JSON.parse(json.value);
      if (editing && output.id !== originalId) throw new Error(t('Copy the recipe to use another ID.'));
      return {model: output, key};
    }
    if (!saving) {
      const toggle = button('JSON', () => {
        if (json.hidden) json.value = pretty(read().model);
        else if (json.value !== pretty(read(true).model) && !confirm(t('Discard JSON edits?'))) return;
        json.hidden = !json.hidden;
        form.hidden = !json.hidden;
        toggle.textContent = json.hidden ? 'JSON' : t('Show form');
      });
      footer.append(toggle);
    }
    if (editing && !saving) footer.append(button('Delete recipe', async () => {
      if (!confirm(t('Delete local/{0}? Model files will stay in place.', originalId))) return;
      await post('/daemon/local-recipes', {action: 'delete', model: {id: originalId}, revision});
      dialog.close();
      await saved();
    }, 'secondary danger'));
    footer.append(button('Export JSON', () => download(read().model)), button('Validate', async () => {
      const {warnings} = await post('/daemon/local-recipes', {action: 'check', model: read().model});
      report(warnings.join('\n') || t('Recipe is valid.'));
    }), button(editing ? 'Save changes' : 'Create recipe', async () => {
      const {model, key} = read();
      const result = await post('/daemon/local-recipes', {action: 'save', model, revision});
      dialog.close();
      await saved(result.id, key, card);
    }, 'primary'));
    dialog.showModal();
    dialog.scrollTop = 0;
    (saving ? area.querySelector('input') : editing ? name : id).focus();
  }
  return {open};
}
