// SPDX-License-Identifier: Apache-2.0
import { t } from './i18n.js';
import { addHubWeights, hubResources, resourcePool } from './creator-resources.js';

export function weightLabel(model, key) {
  const weight = model.variants[key];
  const repo = model.sources[weight.source]?.repo;
  const source = weight.local_path != null || !repo ? t('Local weights') : repo;
  const precision = weight.precision === 'Local' ? '' : weight.precision;
  const duplicate = Object.values(model.variants).some(v =>
    v !== weight && v.precision === weight.precision && model.sources[v.source]?.repo === repo);
  const detail = weight.local_path || [weight.revision?.slice(0, 8), weight.include?.[0]].filter(Boolean).join(' · ');
  return [precision, source, duplicate && (detail || key)].filter(Boolean).join(' · ');
}

export function suggestRecipeId(input, repo) {
  if (input.readOnly || input.value.trim()) return;
  const name = repo.split('/').pop().toLowerCase().replace(/^[^a-z0-9]+/, '');
  const id = (name.replace(/[-_.](gguf|safetensors)$/, '') || name).slice(0, 128).replace(/[.]+$/, '');
  if (!id) return;
  input.value = id;
  input.dispatchEvent(new Event('input', {bubbles: true}));
}

export function weightEditor({parent, recipeId, model, methods, starter, saving, allowEmpty, button, field, element,
                              openDirectory, post, bytes, refresh, updatePrecisions}) {
  const rows = new Map();
  const pool = resourcePool(model, methods);
  const selected = element('div', 'creator-added');
  const localExtras = element('details', 'creator-extra');
  const resourcePath = element('div', 'creator-files');
  const localList = element('div', 'creator-added');
  const tools = element('div', 'creator-sources');
  const local = element('div', 'creator-source');
  const hub = element('div', 'creator-source');
  const list = element('div', 'creator-added');
  const addLocalButton = button('Add local weights', addLocal);
  parent.append(tools, hub, local, list, selected);
  const picked = element('strong', '', t('Main weights'));
  list.append(picked);
  const hubTab = button('Hugging Face', () => switchSource(true));
  const localTab = button('Local weights', () => switchSource(false));
  tools.append(hubTab, localTab);
  tools.hidden = saving;
  function updateList() {
    const locals = [...rows.values()].filter(row => row.local);
    const count = Object.keys(model.variants).length;
    const remoteCount = rows.size - locals.length;
    list.hidden = !remoteCount && (!local.hidden || !count);
    picked.hidden = saving;
    addLocalButton.hidden = saving || locals.some(row => !row.input.value.trim());
    for (const [key, row] of rows) {
      const weight = model.variants[key];
      row.top.hidden = saving || (row.local && locals.length === 1 && !remoteCount);
      row.remove.hidden = Boolean(weight) && count === 1 && !allowEmpty();
      if (row.summary) {
        row.summary.hidden = !local.hidden || !weight;
        row.summary.textContent = weight ? weightLabel(model, key) + ' · ' + row.title.textContent : '';
      }
    }
  }
  function switchSource(remote) {
    local.hidden = remote;
    hub.hidden = !remote;
    localExtras.hidden = saving;
    updateList();
    localTab.setAttribute('aria-pressed', String(!remote));
    hubTab.setAttribute('aria-pressed', String(remote));
  }
  switchSource(!saving && !Object.values(model.variants).some(weight => weight.local_files));

  local.append(element('p', 'creator-hint', t('Use an absolute directory or the first GGUF shard.')),
    localList, addLocalButton, localExtras);
  function addLocal() {
    for (const row of rows.values()) {
      if (row.local && !row.input.value.trim()) return row.input.focus();
    }
    let index = 1;
    while (rows.has('local-' + index)) index++;
    const key = starter && !rows.has('local') ? 'local' : 'local-' + index;
    addRow(key);
    rows.get(key).input.focus();
  }
  function detach(key) {
    const weight = model.variants[key];
    if (!weight) return;
    delete model.variants[key];
    delete methods[key];
    if ((weight.source === key || !weight.source) && !Object.values(model.variants).some(v => v.source === key)) {
      delete model.sources[key];
      if (model.vision_heads) delete model.vision_heads[key];
    }
  }
  function linkedPresets(key) {
    return Object.keys(model.presets).filter(id => model.presets[id].variant === key);
  }
  function remove(key) {
    if (model.variants[key] && Object.keys(model.variants).length === 1 && !allowEmpty()) {
      throw new Error(t('Keep at least one set of weights.'));
    }
    const linked = linkedPresets(key);
    if (linked.length) {
      const names = linked.map(id => model.presets[id].label || id);
      throw new Error(t('Select different weights for these presets before removing this set: {0}', names.join(', ')));
    }
    rows.get(key).node.remove();
    rows.get(key).summary?.remove();
    rows.delete(key);
    detach(key);
    if (!rows.size) addRow('local');
    changed();
  }
  function pathField(node, id, value, remote, placeholder, mode = 'weights') {
    const container = remote ? element('details') : node;
    if (remote) {
      container.open = Boolean(value);
      container.append(element('summary', '', t('Use a local copy instead')));
      node.append(container);
    }
    const files = element('div', 'creator-files');
    container.append(files);
    const input = field(files, 'Local path', value);
    input.placeholder = placeholder;
    input.id = id;
    input.dataset.picker = mode;
    files.append(button('Browse', () => openDirectory(input.id)));
    if (remote) container.append(element('small', '', t('Clear the path to use Hugging Face again.')));
    return {container, files, input};
  }
  function addRow(key) {
    const fresh = !model.variants[key];
    let variant = model.variants[key] || {dir: key, precision: 'Local', modalities: ['text'], local_files: ['*']};
    const node = element('div', 'creator-weight');
    const top = element('div', 'creator-weight-title');
    const remote = variant.source && model.sources[variant.source]?.repo;
    const title = element('strong');
    const row = {node, top, local: !remote, remove: button('Remove weights', () => remove(key), 'secondary danger')};
    rows.set(key, row);
    top.append(title, row.remove);
    node.append(top);
    if (remote) {
      list.append(node);
      const stamp = element('small', '', [variant.revision?.slice(0, 12), variant.include?.[0]].filter(Boolean).join(' · '));
      node.append(stamp);
    } else {
      localList.append(node);
      row.title = title;
      row.summary = element('small');
      list.append(row.summary);
    }
    const {container, files, input} = pathField(node, 'creator-path-' + encodeURIComponent(key),
      variant.local_path, remote, '/models/MyModel');
    row.input = input;
    let precision, detected = false;
    if (!remote) {
      files.classList.add('has-precision');
      precision = field(files, 'Precision label', variant.precision === 'Local' ? '' : variant.precision);
      precision.placeholder = t('Auto-detect');
      precision.oninput = () => {
        detected = false;
        variant.precision = precision.value.trim() || 'Local';
        updatePrecisions();
      };
    }
    const state = element('small');
    row.nearby = element('div', 'creator-nearby');
    node.append(row.nearby);
    container.append(state);
    function updatePath() {
      const path = input.value.trim();
      if (fresh && !linkedPresets(key).length) detach(key);
      row.error = '';
      if (path || !remote) variant.local_path = path;
      else delete variant.local_path;
      title.textContent = remote ? variant.precision + ' · ' + remote
        : path.split(/[/\\]/).filter(Boolean).pop() || t('Local weights');
      if (detected) {
        precision.value = '';
        precision.oninput();
      }
      state.textContent = '';
      row.sidecar = false;
      row.nearby.replaceChildren();
      row.resources = [];
      updateList();
      updatePrecisions();
    }
    input.oninput = updatePath;
    input.onchange = () => row.inspection = inspectPath();
    async function inspectPath() {
      const value = input.value.trim();
      updatePath();
      if (!value) return;
      try {
        const info = await post('/daemon/local-recipes/inspect', {source:'local', value});
        if (input.value.trim() !== value || rows.get(key) !== row) return;
        if (info.resource) {
          row.error = state.textContent = t('Choose the main model here. Add draft or vision files below.');
          row.sidecar = true;
          return;
        }
        // Only validated local inputs participate in preset choices and resource matching.
        if (fresh && !model.variants[key]) {
          variant = model.variants[key] = {dir: key, local_path: value, precision: variant.precision,
            modalities: ['text'], local_files: ['*'], drafts: {auto: {}}};
          methods[key] = variant.drafts;
        }
        if (variant.local_files) variant.local_format = info.format;
        row.resources = info.resources || [];
        renderNearby(row);
        if (precision && !precision.value && info.precision) {
          precision.value = info.precision;
          precision.oninput();
          detected = true;
        }
        state.textContent = [info.format, info.parts && t('{0} files', info.parts), compatibility(info)].filter(Boolean).join(' · ');
        if (fresh) {
          pool.sync();
          updateList();
          refresh();
        }
      } catch (err) {
        if (input.value.trim() === value) row.error = state.textContent = t(err.message);
      }
    }
    title.textContent = remote ? variant.precision + ' · ' + remote : t('Local weights');
    updateList();
    if (input.value) input.onchange();
  }
  function compatibility(info) {
    if (info.supported === false) return t('Unsupported architecture · {0}', info.architectures.join(', '));
    if (info.supported) return info.architectures.join(', ');
    return t('Architecture not verified');
  }
  const types = {mtp: 'MTP', dspark: 'DSpark', dflash: 'DFlash', vision: t('Vision head')};
  function resourceRow(file, added = false) {
    const row = element('div', 'creator-result');
    const info = element('div');
    const size = file.bytes ? bytes(file.bytes) : '';
    const label = [types[file.kind], file.format, size].filter(Boolean).join(' · ');
    const name = file.format === 'Safetensors' ? file.repo : file.name;
    info.append(element('strong', '', label), element('small', '', name));
    if (added && file.format !== 'Safetensors') info.append(element('small', '', file.path || file.repo));
    const exists = pool.has(file);
    const action = added ? button('Remove weights', () => {
      const linked = pool.usedBy(file);
      if (linked.length) throw new Error(t('This resource is used by presets: {0}',
        linked.map(id => model.presets[id].label || id).join(', ')));
      pool.remove(file);
      changed();
    }, 'secondary danger') : button(exists ? 'Added' : 'Add', () => {
      pool.add(file);
      changed();
    });
    action.disabled = !added && exists;
    row.append(info, action);
    if (added && !file.path) {
      const card = element('div', 'creator-weight');
      card.append(row);
      const folder = file.format === 'Safetensors';
      const placeholder = folder ? '/models/Draft' : '/models/' + file.name.split('/').pop();
      const {input} = pathField(card, 'creator-copy-' + encodeURIComponent(file.key || file.name),
        file.local_path, true, placeholder, folder ? 'directory' : 'gguf');
      input.oninput = () => pool.setLocal(file, input.value.trim());
      input.onchange = () => { input.oninput(); refresh(); };
      return card;
    }
    return row;
  }
  function renderNearby(row) {
    if (saving || !row.resources?.length) return;
    const nearby = element('details');
    nearby.open = row.nearby.firstChild?.open ?? true;
    nearby.append(element('summary', '', t('Other files in this directory')));
    for (const file of row.resources) nearby.append(resourceRow(file));
    row.nearby.replaceChildren(nearby);
  }
  function renderSelected() {
    selected.replaceChildren();
    selected.hidden = saving || !pool.selected.size;
    for (const vision of [false, true]) {
      const files = [...pool.selected.values()].filter(file => (file.kind === 'vision') === vision);
      if (!files.length) continue;
      selected.append(element('strong', '', t(vision ? 'Vision heads' : 'Speculative weights')));
      for (const file of files) selected.append(resourceRow(file, true));
    }
  }
  function changed() {
    pool.sync();
    updateList();
    renderSelected();
    for (const row of rows.values()) renderNearby(row);
    renderHub();
    refresh();
  }
  const auxiliary = field(resourcePath, 'Local path', '');
  auxiliary.id = 'creator-local-resource';
  auxiliary.dataset.picker = 'weights';
  resourcePath.append(button('Browse', () => openDirectory(auxiliary.id)));
  const addFile = button('Add', async () => {
    const value = auxiliary.value.trim();
    if (!value) throw new Error(t('Choose a draft checkpoint or a vision head.'));
    const info = await post('/daemon/local-recipes/inspect', {source: 'local', value});
    if (value !== auxiliary.value.trim()) return;
    if (!info.resource) throw new Error(t('Choose a draft checkpoint or a vision head.'));
    if (pool.has(info.resource)) throw new Error(t('These weights have already been added.'));
    pool.add(info.resource);
    auxiliary.value = '';
    changed();
  });
  localExtras.append(element('summary', '', t('Add a local draft or vision head')), resourcePath, addFile);
  const search = element('div', 'creator-lookup');
  const repo = field(search, 'Repository ID or URL', '');
  repo.placeholder = 'owner/model';
  const revision = field(search, 'Revision', '');
  revision.placeholder = 'main';
  const results = element('div', 'creator-results');
  const group = element('details', 'creator-matches');
  const summary = element('summary');
  const matches = element('div', 'creator-match-list');
  let lookup, activeGroup;
  const inspect = button('List weights', async () => {
    const value = repo.value.trim(), ref = revision.value.trim();
    if (!value) throw new Error(t('Enter a repository ID or URL.'));
    results.textContent = t('Reading file list…');
    lookup = null;
    try {
      const data = await post('/daemon/local-recipes/inspect', {source:'huggingface', value, revision:ref});
      if (repo.value.trim() !== value || revision.value.trim() !== ref) return;
      lookup = data;
      activeGroup = null;
      matches.scrollTop = 0;
      group.open = true;
      if (data.weights.some(item => item.supported !== false)) suggestRecipeId(recipeId, data.repo);
    } finally { renderHub(); }
  });
  revision.oninput = repo.oninput = () => { lookup = null; results.replaceChildren(); };
  search.onkeydown = event => {
    if (event.key === 'Enter' && !event.isComposing && event.target !== inspect) {
      event.preventDefault();
      inspect.click();
    }
  };
  search.append(inspect);
  hub.append(element('p', 'creator-hint', t('Only metadata is read. Saving a recipe does not download weights.')), search, results);
  function renderHub() {
    results.replaceChildren();
    if (!lookup) return;
    const {drafts, vision} = hubResources(lookup);
    const groups = [['Main weights', lookup.weights], ['Speculative weights', drafts], ['Vision heads', vision]]
      .filter(([, files]) => files.length);
    const count = lookup.weights.length + drafts.length + vision.length;
    const addedCount = lookup.weights.filter(item => rows.has(item.key)).length +
      [...drafts, ...vision].filter(pool.has).length;
    summary.textContent = lookup.repo + ' @ ' + lookup.revision.slice(0, 12);
    if (count) summary.append(' · ' + t('{0} of {1} added', addedCount, count));
    const offset = matches.scrollTop;
    group.replaceChildren(summary);
    matches.replaceChildren();
    results.append(group);
    if (!count) group.append(element('p', '', t('No supported resources found.')));
    const tabs = element('div', 'creator-sources creator-groups');
    activeGroup ??= groups[0]?.[0];
    for (const [title, files] of groups) {
      const tab = button(title, () => {
        activeGroup = title;
        matches.scrollTop = 0;
        renderHub();
      });
      tab.append(' (' + files.length + ')');
      tab.setAttribute('aria-pressed', String(activeGroup === title));
      tabs.append(tab);
    }
    if (count) group.append(tabs);
    if (activeGroup === 'Main weights' && lookup.weights.some(item => item.format === 'GGUF' && item.supported == null)) {
      group.append(element('small', '', t('GGUF architecture is checked when loading.')));
    }
    if (activeGroup === 'Speculative weights') {
      group.append(element('small', '', t('Choose drafts trained for this model. Compatibility is checked at load time.')));
    }
    if (count) group.append(matches);
    for (const item of groups.find(([title]) => title === activeGroup)?.[1] || []) {
      if (activeGroup !== 'Main weights') {
        matches.append(resourceRow(item));
        continue;
      }
      const row = element('div', 'creator-result');
      const info = element('div');
      const label = [item.format, item.precision, bytes(item.bytes)];
      if (item.files.length > 1) label.push(t('{0} files', item.files.length));
      info.append(element('strong', '', label.join(' · ')));
      if (item.format === 'GGUF') info.append(element('small', '', item.name));
      if (item.format !== 'GGUF' || item.supported != null) info.append(element('small', '', compatibility(item)));
      const added = rows.has(item.key);
      const add = button(added ? 'Added' : 'Add', () => {
        const weight = addHubWeights(model, lookup, item);
        methods[item.key] = weight.drafts;
        addRow(item.key);
        changed();
      });
      add.disabled = added || item.supported === false;
      row.append(info, add);
      matches.append(row);
    }
    matches.scrollTop = offset;
    for (const warning of lookup.warnings) results.append(element('small', '', warning));
  }
  for (const key of Object.keys(model.variants)) addRow(key);
  if (!rows.size) addRow('local');
  renderSelected();
  function checkResources() {
    const unmatched = pool.unmatched();
    if (unmatched) throw new Error(t('No matching main weights for {0}. Add matching weights or remove this resource.', unmatched.name));
    for (const [key, row] of rows) {
      if (!model.variants[key] && !local.hidden && row.input.value.trim()) {
        row.input.focus();
        throw new Error(row.error || t('Use an absolute directory or the first GGUF shard.'));
      }
      if (model.variants[key] && row.sidecar) throw new Error(row.error);
    }
  }
  function collect(result) {
    checkResources();
    for (const [key, {input}] of rows) {
      const weight = result.variants[key];
      if (!weight) continue;
      if (weight.local_files || input.value.trim()) weight.local_path = input.value.trim();
      else delete weight.local_path;
    }
    if (starter && result.variants.local) result.variants.local.dir = result.id;
  }
  async function validate() {
    await Promise.all([...rows.values()].filter(row => row.local).map(row => row.inspection));
    if (!Object.keys(model.variants).length) {
      if (local.hidden) {
        (lookup ? summary : repo).focus();
        throw new Error(t('Add a set of weights from the repository first.'));
      }
      const row = [...rows.values()].find(row => row.local);
      row?.input.focus();
      throw new Error(row?.error || t('Use an absolute directory or the first GGUF shard.'));
    }
    checkResources();
    for (const [key, {input}] of rows) {
      if (!input.value.trim() && model.variants[key]?.local_files) {
        switchSource(false);
        input.focus();
        throw new Error(t('Use an absolute directory or the first GGUF shard.'));
      }
    }
  }
  return {collect, validate};
}
