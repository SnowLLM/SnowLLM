// SPDX-License-Identifier: Apache-2.0
const HISTORY_SECONDS = 10 * 60;

function readings(sample, previous, gpus) {
  const rows = [];
  const add = (label, unit, value, device = '') => {
    if (Number.isFinite(value)) rows.push({id: device + '/' + label, label, device, unit, value});
  };
  add('RAM used', 'GiB', sample.ram_used_gib);
  const cpuTemperature = sample.cpu_temperature_celsius ?? gpus?.find(gpu => Number.isFinite(gpu.cpu_temperature_celsius))?.cpu_temperature_celsius;
  add('CPU temperature', '°C', cpuTemperature);
  if (previous?.cpu && sample.cpu) {
    const total = sample.cpu.total - previous.cpu.total;
    const idle = sample.cpu.idle - previous.cpu.idle;
    const wait = (sample.cpu.wait ?? 0) - (previous.cpu.wait ?? 0);
    if (total > 0 && idle >= 0 && wait >= 0 && idle + wait <= total) {
      add('CPU', '%', 100 * (total - idle - wait) / total);
    }
  }
  for (const gpu of gpus || []) {
    for (const [key, label, unit, divisor] of [
      ['temperature_celsius', 'GPU temperature', '°C', 1],
      ['utilization_percent', 'GPU utilization', '%', 1],
      ['power_watts', 'Device power', 'W', 1],
      ['memory_used_bytes', 'VRAM', 'GiB', 2 ** 30],
    ]) {
      if (Number.isFinite(gpu[key])) add(label, unit, gpu[key] / divisor, gpu.card);
    }
  }
  return rows;
}

function svgElement(tag, attributes, text) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

const colors = {'CPU': '#2365af', 'GPU utilization': '#00866d', 'CPU temperature': '#c25a19',
  'GPU temperature': '#b23b68', 'RAM used': '#704bb0', VRAM: '#827019', 'Device power': '#263b52'};
function readingText(row, value) {
  return Number.isFinite(value) ? Number(value.toFixed(row.unit === 'GiB' ? 3 : 2)) + ' ' + row.unit : '—';
}
function timeLabel(seconds, t) {
  if (seconds <= 0) return t('Now');
  return '−' + (seconds >= 60 ? Number((seconds / 60).toFixed(1)) + ' min' : Math.round(seconds) + ' s');
}
function title(row, t) {
  const labels = {'CPU': 'CPU utilization',
    'VRAM': 'GPU memory', 'Device power': 'GPU power'};
  return [row.showDevice && row.device, t(labels[row.label] || row.label)].filter(Boolean).join(' · ');
}

function trendChart(row, history, now, t) {
  const label = title(row, t);
  const latest = label + ' · ' + readingText(row, history.at(-1).values.get(row.id));
  row.caption.textContent = latest;
  const chart = svgElement('svg', {viewBox: '0 0 360 142', role: 'img', 'aria-label': latest});
  const peak = row.unit === '%' ? 100 : Math.max(0.01, ...history.map(point => point.values.get(row.id) ?? 0));
  const color = colors[row.label];
  const commands = [];
  let last, x, y;
  for (const point of history) {
    const reading = point.values.get(row.id);
    if (reading === undefined) continue;
    x = 344 - 299 * (now - point.time) / HISTORY_SECONDS;
    y = 108 - 96 * reading / peak;
    commands.push((last === undefined ? 'M' : 'L') + x + ' ' + y);
    last = point.time;
  }
  if (commands.length) {
    chart.append(svgElement('path', {d: commands.join(' '), stroke: color}));
    if (last === now) chart.append(svgElement('circle', {cx: x, cy: y, r: 2.5, fill: color}));
  }
  for (const fraction of [0, 0.5, 1]) {
    const y = 108 - 96 * fraction;
    chart.prepend(svgElement('line', {x1: 45, x2: 344, y1: y, y2: y}));
    chart.append(svgElement('text', {x: 39, y: y + 4, 'text-anchor': 'end'},
      Number((peak * fraction).toPrecision(3))),
      svgElement('text', {x: 45 + 299 * fraction, y: 133, 'text-anchor': 'middle'},
        timeLabel((1 - fraction) * HISTORY_SECONDS, t)));
  }
  chart.onpointerdown = chart.onpointermove = event => {
    const matrix = chart.getScreenCTM();
    if (!matrix) return;
    const x = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse()).x;
    const target = now - (344 - x) / 299 * HISTORY_SECONDS;
    const before = history.findLast(p => p.time <= target && p.values.has(row.id));
    const after = history.find(p => p.time >= target && p.values.has(row.id));
    if (!before || !after) { row.caption.textContent = latest; return; }
    const start = before.values.get(row.id);
    const value = before === after ? start : start + (after.values.get(row.id) - start) *
      (target - before.time) / (after.time - before.time);
    row.caption.textContent = label + ' · ' + (before === after ? '' : '≈') + readingText(row, value)
      + ' · ' + timeLabel(now - target, t);
  };
  chart.onpointerleave = () => { row.caption.textContent = latest; };
  return chart;
}

export function createResourceCharts(toggle, container, api, t) {
  const history = [], metrics = new Map();
  const dialog = document.getElementById('resource-fullscreen');
  let expanded = null;
  const fields = document.getElementById('resource-fields');
  const settings = document.getElementById('resource-display');
  let hidden = new Set(), previous, generation = 0, busy = false;
  toggle.checked = false;
  try {
    toggle.checked = localStorage.getItem('snowllm.resource-history') === '1';
    hidden = new Set(JSON.parse(localStorage.getItem('snowllm.resource-hidden') || '[]'));
  } catch {}
  function save(key, value) {
    try { localStorage.setItem('snowllm.resource-' + key, value); } catch {}
  }
  function restore() {
    if (!expanded) return;
    if (dialog.contains(expanded.figure)) expanded.anchor.after(expanded.figure);
    expanded.button.textContent = t('Fullscreen');
    expanded.button.focus({preventScroll: true});
    expanded = null;
  }
  dialog.addEventListener('close', restore);
  document.addEventListener('fullscreenchange', () => {
    if (!document.fullscreenElement && !dialog.open) restore();
  });
  function createCard(row) {
    row.anchor = document.createComment('chart');
    row.figure = document.createElement('figure');
    row.figure.className = 'resource-chart';
    const header = document.createElement('figcaption');
    row.caption = document.createElement('span');
    row.button = document.createElement('button');
    row.button.type = 'button';
    row.button.className = 'button secondary';
    row.button.textContent = t('Fullscreen');
    row.button.onclick = async () => {
      if (dialog.open) { dialog.close(); return; }
      if (document.fullscreenElement === row.figure) { await document.exitFullscreen(); return; }
      expanded = row;
      row.button.textContent = t('Exit fullscreen');
      try {
        await row.figure.requestFullscreen();
      } catch {
        dialog.append(row.figure);
        dialog.showModal();
        row.button.focus();
      }
    };
    header.append(row.caption, row.button);
    row.figure.append(header);
    container.append(row.anchor, row.figure);
  }
  function render() {
    let visible = 0;
    for (const row of metrics.values()) {
      if (!row.figure) createCard(row);
      row.figure.hidden = hidden.has(row.id);
      if (row.figure.hidden) continue;
      visible++;
      const graph = trendChart(row, history, previous.time, t);
      row.figure.querySelector('svg')?.remove();
      row.figure.append(graph);
    }
    const message = container.querySelector('p');
    if (visible) message?.remove();
    else {
      const note = message || document.createElement('p');
      note.textContent = metrics.size ? t('Select metrics to display') : t('Resource readings unavailable');
      container.append(note);
    }
  }
  function updateFields(rows) {
    const devices = new Set(rows.map(row => row.device).filter(Boolean));
    for (const row of rows) {
      let entry = metrics.get(row.id);
      if (!entry) {
        const label = document.createElement('label');
        const input = document.createElement('input');
        input.type = 'checkbox';
        input.checked = !hidden.has(row.id);
        input.onchange = () => {
          if (input.checked) hidden.delete(row.id); else hidden.add(row.id);
          save('hidden', JSON.stringify([...hidden]));
          render();
        };
        const text = document.createElement('span');
        label.append(input, text);
        fields.append(label);
        entry = {...row, text};
        metrics.set(row.id, entry);
      }
      entry.showDevice = devices.size > 1;
      entry.text.textContent = title(entry, t);
    }
  }
  settings.hidden = !toggle.checked;
  toggle.onchange = () => {
    generation++;
    previous = undefined;
    history.length = 0;
    metrics.clear();
    fields.replaceChildren();
    container.replaceChildren();
    settings.hidden = !toggle.checked;
    save('history', toggle.checked ? '1' : '0');
    if (toggle.checked) refresh();
  };
  async function refresh() {
    if (!toggle.checked || document.hidden || busy) return;
    busy = true;
    const request = generation;
    try {
      const sample = await api('/daemon/host-metrics?include_gpu=true&integrated_only=true');
      if (request !== generation) return;
      if (previous && sample.time <= previous.time) { previous = undefined; history.length = 0; }
      const rows = readings(sample, sample.time - previous?.time < 6 ? previous : undefined, sample.gpus);
      previous = sample;
      history.push({time: sample.time, values: new Map(rows.map(row => [row.id, row.value]))});
      while (history[0].time < sample.time - HISTORY_SECONDS) history.shift();
      updateFields(rows);
      if (!container.closest('[hidden]')) render();
    } catch {
      if (request === generation && !metrics.size) render();
    } finally { busy = false; }
  }
  return refresh;
}
