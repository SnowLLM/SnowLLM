// SPDX-License-Identifier: Apache-2.0
export function addHubWeights(model, lookup, item) {
  const {repo, revision} = lookup;
  const key = item.key;
  if (Object.hasOwn(model.variants, key) || Object.hasOwn(model.sources, key)) {
    throw new Error('These weights have already been added.');
  }
  model.sources[key] = {repo};
  return model.variants[key] = {source: key, revision, dir: key, include: item.files,
    modalities: item.vision ? ['text', 'image'] : ['text'], precision: item.precision,
    drafts: {auto: {}}, download_bytes: {auto: item.bytes}};
}

export function hubResources(lookup) {
  const {repo, revision} = lookup;
  const drafts = lookup.drafts.map(file => ({...file, repo, revision}));
  const vision = Object.entries(lookup.vision).map(([id, head]) => ({
    id, key: head.key, name: head.file, kind: 'vision', bytes: head.bytes, repo, revision,
  }));
  return {drafts, vision};
}

function sameSource(model, weight, file) {
  return file.repo === model.sources[weight.source]?.repo && file.revision === weight.revision;
}

function canUse(model, weight, file) {
  const local = Boolean(weight.local_files);
  const gguf = local ? !weight.local_format || weight.local_format === 'GGUF'
    : weight.include?.some(path => /\.gguf($|\.part)/i.test(path));
  if (file.kind === 'vision') {
    return gguf && (Boolean(file.path) || local || sameSource(model, weight, file));
  }
  return file.kind !== 'mtp' || gguf;
}

function addDraft(model, weight, methodSet, file) {
  const {key, kind, repo, revision, files} = file;
  const name = file.format === 'Safetensors' ? repo : file.name.split('/').pop();
  const method = {spec_label: file.path || name, parameters: {
    [kind + '_adaptive']: {values: [false, true]},
    mtp_tool_draft: {values: [false, true]}, mtp_prompt_lookup: {values: [false, true]},
  }};
  let path = file.path;
  // Keep optional MTP heads outside the engine's automatic search paths.
  if (!path && kind !== 'mtp' && sameSource(model, weight, file) && !weight.draft_source && file.format !== 'Safetensors') {
    method.include = files;
    path = '@model/' + file.name;
  } else if (!path) {
    const source = 'draft-' + key;
    const subdir = 'drafts/' + key;
    model.sources[source] = {repo, revision, include: files, subdir};
    method.sources = [source];
    path = '@model/' + subdir + (file.format === 'Safetensors' ? '' : '/' + file.name);
  }
  method.defaults = {[kind === 'mtp' ? 'mtp_head' : 'dflash']: path};
  weight.drafts ??= {...methodSet};
  weight.drafts[key] = methodSet[key] = method;
  if (weight.local_files) weight.download_bytes ??= {auto: 0};
  const sizes = weight.download_bytes;
  const base = sizes?.auto ?? sizes?.none;
  if (base != null) sizes[key] = base + (file.path ? 0 : file.bytes);
}

// Rebuild the selection from native v3 file lists so a recipe needs no second copy of its download plan.
function existingResources(model) {
  const selected = new Map();
  for (const [id, w] of Object.entries(model.variants)) {
    const repo = model.sources[w.source]?.repo;
    for (const [key, method] of Object.entries(w.drafts || {})) {
      if (!/^(hf|local)-[0-9a-f]{12}$/.test(key)) continue;
      const source = model.sources[method.sources?.[0]];
      const files = source?.include || method.include;
      const path = method.defaults?.mtp_head || method.defaults?.dflash;
      const kind = method.defaults?.mtp_head || files?.[0]?.split('/').pop().startsWith('mtp-') ? 'mtp'
        : method.parameters?.dspark_adaptive ? 'dspark' : 'dflash';
      if (!files && !path) continue;
      const format = files?.includes('config.json') ? 'Safetensors' : 'GGUF';
      const name = format === 'Safetensors' ? source?.repo || repo : files?.[0] || path.split(/[/\\]/).pop();
      const size = w.download_bytes?.[key] - (w.download_bytes?.auto ?? w.download_bytes?.none);
      selected.set(key, {key, kind, name, format, files, bytes: size || 0, path: files ? undefined : path,
        local_path: method.local_path, repo: source?.repo || repo, revision: source?.revision || w.revision});
    }
    if ((id === w.source || w.local_files) && w.default_vision_head === 'none') {
      for (const [head, item] of Object.entries(model.vision_heads?.[id] || {})) {
        const file = {key: item.key, kind: 'vision', id: item.id || head, name: item.file,
          repo: item.repo || repo, revision: item.revision || w.revision, bytes: item.bytes, local_path: item.local_path};
        selected.set(identity(file), file);
      }
    }
    for (const path of w.local_vision_files || []) {
      selected.set(path, {key: path, kind: 'vision', path, name: path.split(/[/\\]/).pop()});
    }
  }
  return selected;
}

function identity(file) {
  if (file.kind !== 'vision') return file.key;
  return file.path || [file.repo, file.revision, file.name].join('/');
}

function visionId(weight, file) {
  return weight.local_files && file.key ? file.key : file.id;
}

function setCopy(item, path) {
  if (path) item.local_path = path;
  else delete item.local_path;
}

export function resourcePool(model, methods) {
  const selected = existingResources(model);
  function sync() {
    for (const file of selected.values()) {
      for (const [id, weight] of Object.entries(model.variants)) {
        if (!canUse(model, weight, file)) continue;
        if (file.kind !== 'vision') {
          if (!Object.hasOwn(methods[id], file.key)) addDraft(model, weight, methods[id], file);
          setCopy(weight.drafts[file.key], file.local_path);
          setCopy(methods[id][file.key], file.local_path);
        } else if (file.path) {
          const paths = weight.local_vision_files ??= [];
          if (!paths.includes(file.path)) paths.push(file.path);
        } else {
          const heads = (model.vision_heads ??= {})[weight.source || id] ??= {};
          const head = heads[visionId(weight, file)] = {file: file.name, bytes: file.bytes, key: file.key};
          if (weight.local_files) Object.assign(head, {id: file.id, repo: file.repo, revision: file.revision});
          setCopy(head, file.local_path);
          if (!weight.modalities?.includes('image')) weight.default_vision_head ??= 'none';
        }
      }
    }
  }
  function usedBy(file) {
    return Object.keys(model.presets).filter(id => {
      const p = model.presets[id];
      if (file.kind !== 'vision') return p.draft === file.key;
      if (file.path) return p.vision_file === file.path;
      const weight = model.variants[p.variant];
      return p.vision_head === visionId(weight, file) && canUse(model, weight, file);
    });
  }
  function remove(file) {
    selected.delete(identity(file));
    for (const [id, w] of Object.entries(model.variants)) {
      if (file.kind !== 'vision') {
        delete methods[id][file.key];
        delete w.drafts?.[file.key];
        delete w.download_bytes?.[file.key];
      } else if (file.path && w.local_vision_files) {
        w.local_vision_files = w.local_vision_files.filter(p => p !== file.path);
        if (!w.local_vision_files.length) delete w.local_vision_files;
      } else if (file.repo && (w.local_files || sameSource(model, w, file))) {
        const source = w.source || id;
        const heads = model.vision_heads?.[source];
        if (!heads) continue;
        delete heads[visionId(w, file)];
        if (!Object.keys(heads).length) {
          delete model.vision_heads[source];
          for (const p of Object.values(model.presets)) {
            if ((model.variants[p.variant].source || p.variant) === source && p.vision_head === 'none') delete p.vision_head;
          }
        }
      }
    }
    if (file.kind !== 'vision') delete model.sources['draft-' + file.key];
  }
  return {
    selected, sync, remove, usedBy,
    has: file => selected.has(identity(file)),
    add(file) { selected.set(identity(file), {...file}); sync(); },
    setLocal(file, path) { setCopy(selected.get(identity(file)), path); sync(); },
    unmatched: () => [...selected.values()].find(file => !Object.values(model.variants).some(w => canUse(model, w, file))),
  };
}
