// SPDX-License-Identifier: Apache-2.0
import { t } from './i18n.js';
import { weightEditor, weightLabel } from './creator-weights.js?v=2';
import { presetEditor, presetId } from './creator-presets.js';
import { presetSettings } from './creator-settings.js';

const pretty = value => JSON.stringify(value, null, 2);

export function recipeCreator({post, element, openDirectory, saved, bytes, settings, startDownload, loadRecipe}) {
  const dialog = document.getElementById('recipe-creator');
  const drafts = new Map();
  function button(text, run, style = 'secondary') {
    const node = element('button', 'button ' + style, t(text));
    node.type = 'button';
    node.onclick = async () => {
      node.disabled = true;
      try { await run(); }
      catch (error) { if (dialog.contains(node)) report(error.message); }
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
    const starter = !source && !imported;
    const draftKey = starter && !load ? path || '' : null;
    if (drafts.has(draftKey)) return drafts.get(draftKey)();
    if (imported && (imported.schema !== 3 || !imported.variants || !imported.presets || !imported.recommended)) {
      throw new Error(t('Recipe JSON must describe one v3 model.'));
    }
    const data = await post('/daemon/local-recipes/draft', {source, path, imported, ...load});
    const revision = copy ? null : data.revision;
    const {model, method_details: methods} = data;
    const originalId = model.id;
    const editing = Boolean(revision);
    const saving = Boolean(data.preset);
    const wizard = starter && !saving;
    const title = saving ? (source && !editing ? 'Copy and save' : 'Save as preset') : editing ? 'Edit recipe' : source ? 'Copy recipe' : 'Create recipe';
    const header = element('div', 'dialog-heading');
    const heading = element('h2', '', t(title));
    heading.id = 'creator-title';
    const cancel = button(wizard ? 'Close' : 'Cancel', () => dialog.close());
    header.append(heading, cancel);
    const steps = element('ol', 'creator-steps');
    steps.hidden = !wizard;
    for (const [index, caption] of ['Select resources', 'Configure presets', 'Done'].entries()) {
      const step = element('li');
      step.append(element('span', '', String(index + 1)), t(caption));
      steps.append(step);
    }
    const form = element('div', 'creator-form');
    const details = element('section', 'creator-model');
    form.append(details);
    if (!wizard && !(saving && editing)) details.append(element('h3', '', t('Model details')));
    if (!saving) details.append(element('p', 'creator-hint', t(editing ? 'Changes apply on the next load.' :
      'Add the main weights for one model. You can also add speculative decoding weights and vision heads.')));
    const location = element('div', 'creator-location');
    const filename = element('code');
    location.append(element('span', '', t('Recipe file location')), filename);
    location.hidden = !data.path_template;
    const message = element('p', 'banner');
    message.setAttribute('role', 'status');
    message.hidden = true;
    const footer = element('div', 'creator-actions');
    const info = element('div', 'creator-grid');
    details.append(info);
    const id = field(info, 'Recipe ID', starter ? '' : copy && data.revision ? model.id + '-copy' : model.id);
    id.placeholder = 'my-model';
    id.readOnly = editing;
    const name = field(info, 'Display name', starter ? '' : model.model);
    name.placeholder = t('Use recipe ID');
    const extra = element('details', 'creator-extra');
    const metadata = element('div', 'creator-grid');
    extra.append(element('summary', '', t('More model settings')), metadata);
    details.append(extra);
    const serve = field(metadata, 'API model name', model.serve_as);
    const family = field(metadata, 'Family', model.family);
    if (saving && editing) {
      info.hidden = extra.hidden = true;
      details.append(element('strong', 'creator-current', model.model + ' · local/' + originalId));
    }
    const settingsEditor = presetSettings({element, post, settings});
    let presets;
    const area = element('section', 'creator-presets');
    const weights = element('div', 'creator-weights');
    details.append(weights);
    const sources = (!saving || starter) && weightEditor({parent: weights, recipeId: id, model, methods, starter, saving,
      allowEmpty: () => wizard && !Object.keys(model.presets).length,
      button, field, element, openDirectory, post, bytes, refresh: () => { if (!area.hidden) presets?.render(); }, updatePrecisions});
    form.append(area);
    if (!wizard) area.append(element('h3', '', t('Preset settings')));
    function updatePrecisions() {
      for (const option of area.querySelectorAll('select[data-variant] option')) {
        if (option.value && model.variants[option.value]) option.text = weightLabel(model, option.value);
      }
    }
    let collect;
    if (saving) {
      const base = load.base;
      const existing = editing && base && Object.hasOwn(model.presets, base);
      const grid = element('div', 'creator-grid');
      area.append(grid);
      const label = field(grid, 'Preset name', '');
      label.placeholder = t('e.g. Long context');
      label.required = true;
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
      let alternate = data.preset.label || base;
      if (overwrite) overwrite.onchange = () => {
        [label.value, alternate] = [alternate, label.value];
      };
      const keep = !editing && !starter && check('Keep existing presets', true);
      const choose = !starter && check('Set as default', !editing);
      if (keep) keep.onchange = () => { choose.parentElement.hidden = !keep.checked; };
      collect = result => {
        if (starter || (keep && !keep.checked)) result.presets = {};
        const name = label.value.trim();
        const value = presetId(name, result.presets, overwrite?.checked ? base : null);
        result.presets[value] = {...data.preset, label: name};
        if (starter || choose.checked || (keep && !keep.checked)) result.recommended = {mode: 'fixed', preset: value};
        return value;
      };
    } else {
      presets = presetEditor({area, model, methods, wizard, selected, settings: settingsEditor, field, button,
        element, bytes, read, showStep: () => goTo(2), updatePrecisions});
      collect = presets.collect;
    }
    const validId = value => typeof value === 'string' && /^[a-zA-Z0-9][\w.-]{0,127}$/.test(value);
    function previewPath() {
      const value = id.value.trim();
      filename.textContent = data.path_template?.replace(/\{id\}(?=\.json$)/, validId(value) ? value : `<${t('Recipe ID')}>`);
    }
    form.oninput = () => { message.hidden = true; };
    id.oninput = previewPath;
    previewPath();
    async function read() {
      const result = structuredClone(model);
      result.id = id.value.trim();
      result.model = name.value.trim() || result.id;
      if (serve.value.trim()) result.serve_as = serve.value.trim();
      else delete result.serve_as;
      if (family.value.trim()) result.family = family.value.trim();
      else delete result.family;
      if (sources) sources.collect(result);
      const key = collect(result);
      return {model: await settingsEditor.apply(result, key), key};
    }
    function showForm() {
      dialog.oncancel = null;
      dialog.replaceChildren(header, steps, form, location, message, footer);
    }
    const preview = button('JSON', async () => {
      const {model} = await read();
      if (!dialog.open || !dialog.contains(header)) return;
      const scroll = dialog.scrollTop;
      const title = element('h2', '', t('JSON preview'));
      title.id = 'creator-title';
      const json = element('textarea', 'creator-json');
      json.readOnly = true;
      json.setAttribute('aria-labelledby', title.id);
      json.value = pretty(model);
      function returnToForm() {
        showForm();
        dialog.scrollTop = scroll;
        preview.focus({preventScroll: true});
      }
      const controls = element('div', 'creator-actions');
      controls.append(button('Return', returnToForm), button('Export', () => download(model), 'primary'));
      dialog.replaceChildren(title, json, controls);
      dialog.oncancel = event => { event.preventDefault(); returnToForm(); };
      dialog.scrollTop = 0;
      json.focus({preventScroll: true});
    });
    const actions = [preview];
    if (editing && !saving) extra.append(button('Delete recipe', async () => {
      if (!confirm(t('Delete local/{0}? Model files will stay in place.', originalId))) return;
      await post('/daemon/local-recipes', {action: 'delete', model: {id: originalId}, revision});
      if (dialog.contains(header)) dialog.close();
      await saved();
    }, 'secondary danger'));
    const submitLabel = saving ? 'Save preset' : wizard ? 'Save recipe' : editing ? 'Save changes' : 'Create recipe';
    actions.push(button('Validate', async () => {
      const {warnings} = await post('/daemon/local-recipes', {action: 'check', model: (await read()).model});
      report(warnings.join('\n') || t('Recipe is valid.'));
    }), button(submitLabel, async () => {
      const {model, key} = await read();
      const result = await post('/daemon/local-recipes', {action: 'save', model, revision});
      drafts.delete(draftKey);
      if (wizard) {
        filename.textContent = result.path;
        const summary = element('div', 'creator-success');
        summary.append(element('h3', '', t('Recipe saved')), element('strong', '', model.model || model.id),
          element('p', '', t('Presets saved · {0}', Object.entries(model.presets).map(([id, p]) => p.label || id).join(', '))));
        form.replaceChildren(summary);
        cancel.hidden = true;
        goTo(3);
      } else if (dialog.contains(header)) dialog.close();
      const catalogue = await saved(result.id, key, card);
      if (wizard && catalogue) {
        for (const preset of Object.keys(model.presets)) {
          const row = catalogue.find(r => r.id === result.id + ':' + preset);
          if (!row) continue;
          const line = element('div', 'creator-result');
          const detail = element('div');
          detail.append(element('strong', '', row.label || preset),
            element('small', '', [row.precision, row.local_path || row.repo,
              row.bytes > 0 && (row.local_path ? t('Auxiliary files · {0}', bytes(row.bytes)) : bytes(row.bytes))].filter(Boolean).join(' · ')));
          line.append(detail);
          if (row.loadable) line.append(button('Load model', () => { dialog.close(); loadRecipe(row.id); }));
          else if (row.local_unavailable || row.repo === 'TBD') line.append(element('small', '', t('Missing local weights')));
          else line.append(button('Download', async () => { await startDownload(row.id); dialog.close(); }));
          form.append(line);
        }
      }
    }, 'primary'));
    const next = button('Next', async () => {
      if (!validId(id.value.trim())) {
        id.focus();
        throw new Error(t('Start the recipe ID with a letter or digit. Use up to 128 letters, digits, dots, hyphens or underscores.'));
      }
      await sources.validate();
      goTo(2);
    }, 'primary');
    const back = button('Back', () => goTo(1));
    back.classList.add('creator-back');
    const close = button('Close', () => dialog.close(), 'primary');
    let stage = wizard ? 1 : 2;
    function goTo(value) {
      stage = value;
      message.hidden = true;
      details.hidden = wizard && stage !== 1;
      area.hidden = stage !== 2;
      for (const [i, step] of Array.from(steps.children).entries()) {
        if (i + 1 === stage) step.setAttribute('aria-current', 'step');
        else step.removeAttribute('aria-current');
        step.classList.toggle('complete', i + 1 < stage);
      }
      if (stage === 1) footer.replaceChildren(next);
      else if (stage === 3) footer.replaceChildren(close);
      else {
        presets?.render();
        footer.replaceChildren(...(wizard ? [back] : []), ...(presets?.actions() || actions));
      }
      if (dialog.open && dialog.contains(header)) focusStep();
    }
    function focusStep() {
      let first = editing ? name : id;
      if (stage === 3) first = close;
      else if (saving) first = area.querySelector('input');
      else if (stage === 2 && (wizard || area.querySelector('input[required]'))) first = area.querySelector('input, button');
      first.focus({preventScroll: true});
      dialog.scrollTop = 0;
    }
    goTo(stage);
    function show() {
      showForm();
      dialog.showModal();
      focusStep();
    }
    // Keep unsaved fields, including incomplete numbers, across dismissals.
    if (draftKey !== null) drafts.set(draftKey, show);
    show();
  }
  return {open};
}
