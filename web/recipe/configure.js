import { t } from '../i18n.js';

const inferenceFields = [
  ['max_model_len', 'context', 'size'],
  ['max_num_seqs', 'concurrency', 'integer', 1, 256],
  ['max_num_batched_tokens', 'prefill', 'size'],
  ['kv_cache_dtype', 'kv', ['bf16', 'int8', 'auto']],
  ['max_gpu_mem', 'gpuMemory', 'memory'],
  ['max_host_mem', 'hostMemory', 'memory'],
  ['max_disk_offload', 'diskMemory', 'disk'],
];
const specLabels = {
  num_spec: 'draftTokens', dflash_block: 'draftBlock', mtp_window: 'draftWindow',
  mtp_adaptive: 'mtpAdaptive', dflash_adaptive: 'draftAdaptive', dspark_adaptive: 'dsparkAdaptive',
  mtp_prompt_lookup: 'promptLookup', mtp_tool_draft: 'toolDraft', mtp_head_shortlist: 'headShortlist',
};

const key = name => 'recipe.config.' + name;
const flag = name => name === 'mtp_tool_draft' ? 'spec-tool-draft' : name.replaceAll('_', '-');
function specName(row) {
  const names = { none: t('recipe.none'), mtp: 'MTP', 'mtp-adaptive': t(key('mtpAdaptive')),
    'mtp-adaptive-shortlist': t(key('headShortlist')), dflash: 'DFlash', dflash2: 'DFlash2', dspark: 'DSpark' };
  return row.spec_label === row.spec ? names[row.spec] || row.spec : row.spec_label.replaceAll('@', ' @ ');
}

function presetName(row) {
  const context = row.inference?.max_model_len;
  const size = context && (context % 1024 === 0 ? context / 1024 + 'K' : String(context));
  const precision = row.precision + (row.defaults?.max_disk_mem_gib > 0 ? ' (disk offload)' : '');
  return [precision, specName(row), size && t(key('contextPreset'), { size })].filter(Boolean).join(' · ');
}
function unique(rows, name) {
  const seen = new Set();
  return rows.filter(row => !seen.has(row[name]) && seen.add(row[name]));
}
const positiveSize = value => /^[1-9]\d*[kKmM]?$/.test(value);
const fraction = value => /^(?:0?\.\d+|1(?:\.0+)?)$/.test(value) && Number(value) > 0 && Number(value) <= 1;

function memoryArgument(value, disk) {
  if (disk ? Number(value) === 0 && /^0+(?:\.0+)?$/.test(value) : fraction(value)) return value;
  const match = /^(\d+)(?:\.(\d+))?\s*(b|[kmgt](?:i?b)?)$/i.exec(value);
  if (!match) return null;
  const [, whole, decimals = '', rawUnit] = match;
  const suffix = rawUnit.toUpperCase();
  const suffixPower = BigInt('BKMGT'.indexOf(suffix[0]));
  const binary = suffix.length === 1 && suffix !== 'B' || suffix.includes('I');
  const scaled = BigInt(whole + decimals) * (binary ? 1024n : 1000n) ** suffixPower;
  if ((!disk && scaled === 0n) || scaled % (10n ** BigInt(decimals.length))) return null;
  const unit = binary ? suffix[0] + 'iB' : suffix;
  return whole + (decimals ? '.' + decimals : '') + unit;
}

function display(value) {
  if (typeof value === 'boolean') return t(key(value ? 'on' : 'off'));
  return value ?? t(key('engineDefault'));
}

function limits(values) {
  const result = { ...values };
  for (const level of ['gpu', 'host']) {
    const name = 'max_' + level + '_mem';
    result[name] = values[name + '_gib'] != null ? values[name + '_gib'] + 'GiB' : values[name + '_util'];
  }
  result.max_disk_offload = values.max_disk_mem_gib != null ? values.max_disk_mem_gib + 'GiB' : undefined;
  result.vision_placement = values.vision_placement ?? 'auto';
  return result;
}

export function configureRecipe(dialog, rows, initial, { el, humanBytes }) {
  const presets = rows.filter(row => row.preset);
  let selected = initial;
  let preset = initial.preset ? initial : null;
  const form = el('div', { class: 'recipe-config' });
  const label = (name, input) => {
    input.setAttribute('aria-label', name);
    return el('label', { class: 'recipe-field' }, [el('span', { text: name }), input]);
  };
  const select = () => el('select');
  const option = (value, text) => el('option', { value, text });
  const fill = (input, options, value) => {
    input.replaceChildren(...options.map(([id, text]) => option(id, text)));
    input.value = value;
  };
  const presetSelect = select(), variantSelect = select(), methodSelect = select(), visionSelect = select();
  const visionField = label(t(key('vision')), visionSelect);
  const overview = el('p', { class: 'recipe-config-summary' });
  const settings = el('div', { class: 'recipe-config-grid' });
  const drafts = el('div', { class: 'recipe-config-grid' });
  const sources = el('div', { class: 'recipe-sources' });
  const error = el('p', { class: 'recipe-config-error', role: 'status' });
  const reset = el('button', { type: 'button', class: 'recipe-reset', text: t(key('reset')) });
  const commandNodes = ['pull', 'run', 'load'].map(name => {
    const code = el('code');
    const copy = el('button', { type: 'button', text: t('common.copy'), 'aria-label': t('common.copy') + ' · ' + t(key(name)) });
    copy.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(code.textContent);
        copy.textContent = t('common.copied');
      } catch {
        const selection = window.getSelection(), range = document.createRange();
        range.selectNodeContents(code);
        selection.removeAllRanges();
        selection.addRange(range);
        copy.textContent = document.execCommand('copy') ? t('common.copied') : t('common.select');
      }
    });
    return { code, copy, element: el('div', {}, [
      el('span', { text: t(key(name)) }), el('div', { class: 'recipe-command' }, [code, copy]),
    ]) };
  });
  const details = (name, node, open = true) => el('details', open ? { open: '' } : {},
    [el('summary', { text: t(key(name)) }), node]);
  const inference = new Map();
  let specControls = new Map();

  function addControl(container, map, name, caption, shape, min, max) {
    const discrete = Array.isArray(shape);
    const input = discrete ? select() : el('input', { type: shape === 'integer' ? 'number' : 'text', inputmode: shape === 'integer' ? 'numeric' : 'text' });
    if (shape === 'integer') {
      input.min = min;
      input.max = max;
      input.step = 1;
    }
    container.appendChild(label(caption, input));
    map.set(name, { input, shape, caption });
    input.addEventListener('input', updateCommands);
    input.addEventListener('change', updateCommands);
    return input;
  }

  inferenceFields.forEach(([name, caption, shape, min, max]) => addControl(settings, inference, name, t(key(caption)), shape, min, max));
  const visionPlacement = addControl(settings, inference, 'vision_placement', t(key('visionPlacement')), ['auto', 'gpu', 'disk']);
  const list = el('div', { class: 'recipe-config-grid' }, [
    label(t(key('preset')), presetSelect), label(t(key('weightPrecision')), variantSelect),
    label(t(key('method')), methodSelect), visionField,
  ]);
  const draftSection = details('draftSettings', drafts);
  const inferenceSection = details('inference', settings, false);
  inferenceSection.appendChild(el('p', { class: 'recipe-memory-hint', text: t(key('memoryHint')) }));
  form.append(list, overview, draftSection, inferenceSection, reset, error,
    el('div', { class: 'recipe-commands' }, commandNodes.map(node => node.element)), sources);
  dialog.appendChild(form);

  function effectiveDefaults() {
    const values = !preset ? selected.base_defaults : preset.id !== selected.id
      ? { ...selected.base_defaults, ...(selected.spec === preset.spec ? preset.draft_params : {}), ...preset.inference }
      : selected.defaults;
    return limits(values);
  }

  function defaultHints(map, defaults) {
    for (const [name, { input, shape }] of map) {
      if (Array.isArray(shape)) {
        const current = input.value;
        fill(input, [['', t(key('default'), { value: display(defaults[name]) })],
          ...shape.map(value => [String(value), display(value)])], current);
      } else input.placeholder = String(defaults[name] ?? '');
    }
  }

  function renderSelection() {
    fill(presetSelect, [['', t(key('noPreset'))], ...presets.map(row => [row.id, presetName(row)])], preset?.id || '');
    const variants = unique([selected, ...rows], 'variant');
    fill(variantSelect, variants.map(row => [row.variant,
      variants.filter(other => other.precision === row.precision).length === 1 ? row.precision
        : row.precision + ' · ' + row.variant,
    ]), selected.variant);
    const methods = unique([selected, ...rows.filter(row => row.variant === selected.variant)], 'spec_label');
    fill(methodSelect, methods.map(row => [row.id, specName(row)]), selected.id);
    const heads = Object.keys(selected.vision_heads || {});
    visionField.hidden = !heads.length;
    const vision = visionSelect.value;
    fill(visionSelect, [['', t(key('default'), { value: selected.vision_head === 'none' ? t('recipe.none') : display(selected.vision_head) })],
      ...heads.map(head => [head, head]), ['none', t('recipe.none')]], heads.length && (heads.includes(vision) || vision === 'none') ? vision : '');
    drafts.replaceChildren();
    specControls = new Map();
    for (const [name, rule] of Object.entries(selected.parameters || {})) {
      addControl(drafts, specControls, name, specLabels[name] ? t(key(specLabels[name])) : name,
        rule.values || 'integer', rule.min, rule.max);
    }
    draftSection.hidden = !specControls.size;
    const defaults = effectiveDefaults();
    defaultHints(specControls, defaults);
    defaultHints(inference, defaults);
    sources.replaceChildren(el('h3', { text: t('recipe.source') }),
      ...unique([selected, ...selected.sources], 'url').map(source => el('a', {
        href: source.url, text: source.repo + ' ↗', target: '_blank', rel: 'noopener',
      })));
    updateCommands();
  }

  function overrides(map) {
    const result = [];
    for (const [name, { input, shape, caption }] of map) {
      if (input.disabled) continue;
      const typed = input.value.trim();
      const value = typed && (shape === 'memory' || shape === 'disk') ? memoryArgument(typed, shape === 'disk') : typed;
      const valid = input.validity.valid && value !== null && (shape !== 'size' || !value || positiveSize(value));
      input.setAttribute('aria-invalid', String(!valid));
      if (!valid) throw new Error(t(key('invalid'), { name: caption }));
      if (!value) continue;
      if (value === 'true' || value === 'false') result.push((value === 'true' ? '--' : '--no-') + flag(name));
      else result.push('--' + flag(name), value);
    }
    return result;
  }

  function updateCommands() {
    const vision = visionSelect.value;
    const visionEnabled = vision ? vision !== 'none' : selected.modalities.some(mode => mode === 'image' || mode === 'vision');
    visionPlacement.disabled = !visionEnabled;
    visionPlacement.closest('label').hidden = !visionEnabled;
    const id = selected.id + (vision ? ':vision=' + vision : '');
    const heads = selected.vision_heads || {};
    const bytes = selected.bytes && vision
      ? selected.bytes - (heads[selected.vision_head]?.bytes || 0) + (heads[vision]?.bytes || 0)
      : selected.bytes;
    overview.textContent = [id, bytes ? humanBytes(bytes) : '', preset?.summary || selected.summary].filter(Boolean).join(' · ');
    const args = preset && preset.id !== selected.id ? ['--recipe-preset', preset.preset]
      : !preset && selected.preset ? ['--no-recipe-preset'] : [];
    let commands = ['snowllm pull ' + id];
    try {
      args.push(...overrides(specControls), ...overrides(inference));
      commands.push(['snowllm', id, ...args].join(' '),
        ['snowllm', 'load', id, ...(args.length ? ['--', ...args] : [])].join(' '));
      error.textContent = '';
    } catch (problem) {
      error.textContent = problem.message;
    }
    commandNodes.forEach(({ code, copy }, index) => {
      code.textContent = commands[index] || '—';
      copy.disabled = !commands[index];
      copy.textContent = t('common.copy');
    });
  }

  presetSelect.addEventListener('change', () => {
    preset = presets.find(row => row.id === presetSelect.value) || null;
    if (preset) selected = preset;
    renderSelection();
  });
  variantSelect.addEventListener('change', () => {
    const variants = rows.filter(row => row.variant === variantSelect.value);
    selected = variants.find(row => row.spec_label === selected.spec_label) || variants[0];
    renderSelection();
  });
  methodSelect.addEventListener('change', () => {
    selected = rows.find(row => row.id === methodSelect.value);
    renderSelection();
  });
  visionSelect.addEventListener('change', updateCommands);
  reset.addEventListener('click', () => {
    selected = initial;
    preset = initial.preset ? initial : null;
    visionSelect.value = '';
    for (const { input } of inference.values()) input.value = '';
    renderSelection();
  });
  renderSelection();
}
