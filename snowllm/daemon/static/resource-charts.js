// SPDX-License-Identifier: Apache-2.0
const HISTORY_SECONDS = 10 * 60;

function readings(sample, previous, gpus, t) {
  const rows = [];
  const add = (name, unit, value) => {
    if (Number.isFinite(value)) rows.push({name, unit, value});
  };
  add(t('RAM used'), 'GiB', sample.ram_used_gib);
  if (previous?.cpu && sample.cpu) {
    const total = sample.cpu.total - previous.cpu.total;
    const idle = sample.cpu.idle - previous.cpu.idle;
    const wait = sample.cpu.wait - previous.cpu.wait;
    if (total > 0 && idle >= 0 && wait >= 0 && idle + wait <= total) {
      add('CPU', '%', 100 * (total - idle - wait) / total);
      add(t('CPU I/O wait'), '%', 100 * wait / total);
    }
  }
  const elapsed = sample.time - previous?.time;
  for (const [disk, counters] of Object.entries(sample.disks)) {
    for (const [key, label] of [['read', 'Disk read'], ['write', 'Disk write']]) {
      const delta = counters[key] - previous?.disks[disk]?.[key];
      if (elapsed > 0 && delta >= 0) add(disk + ' · ' + t(label), 'MiB/s', delta / elapsed / 2 ** 20);
    }
  }
  for (const gpu of gpus || []) {
    for (const [key, label, unit, divisor] of [
      ['temperature_celsius', 'Temperature', '°C', 1], ['utilization_percent', 'Utilization', '%', 1],
      ['power_watts', 'Device power', 'W', 1], ['memory_used_bytes', 'VRAM', 'GiB', 2 ** 30],
      ['shared_memory_used_bytes', 'Shared memory', 'GiB', 2 ** 30],
    ]) {
      if (Number.isFinite(gpu[key])) add(gpu.card + ' · ' + t(label), unit, gpu[key] / divisor);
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

function trendChart({name, unit, value}, history, now) {
  const figure = document.createElement('figure');
  const caption = document.createElement('figcaption');
  caption.textContent = name + ' (' + unit + ')';
  const chart = svgElement('svg', {viewBox: '0 0 360 142', role: 'img',
    'aria-label': caption.textContent + ' · ' + value.toFixed(2)});
  const points = history.filter(point => point.values.has(name));
  const peak = unit === '%' ? 100 : Math.max(0.01, ...points.map(p => p.values.get(name)));
  for (const fraction of [0, 0.5, 1]) {
    const y = 108 - 96 * fraction;
    chart.append(svgElement('line', {x1: 45, x2: 344, y1: y, y2: y}),
      svgElement('text', {x: 39, y: y + 4, 'text-anchor': 'end'}, Number((peak * fraction).toPrecision(3)).toString()),
      svgElement('text', {x: 45 + 299 * fraction, y: 133, 'text-anchor': 'middle'},
        (fraction - 1) * HISTORY_SECONDS / 60 + ' min'));
  }
  const commands = [];
  let last, x, y;
  for (const point of history) {
    const reading = point.values.get(name);
    if (reading === undefined) { last = undefined; continue; }
    x = 344 - 299 * (now - point.time) / HISTORY_SECONDS;
    y = 108 - 96 * reading / peak;
    commands.push((last === undefined || point.time - last > 6 ? 'M' : 'L') + x + ' ' + y);
    last = point.time;
  }
  chart.append(svgElement('path', {d: commands.join(' ')}), svgElement('circle', {cx: x, cy: y, r: 3}));
  figure.append(caption, chart);
  return figure;
}

export function createResourceCharts(toggle, container, api, t) {
  const history = [];
  let previous, generation = 0;
  try { toggle.checked = localStorage.getItem('snowllm.resource-history') === '1'; } catch {}
  toggle.onchange = () => {
    generation++;
    previous = undefined;
    history.length = 0;
    container.replaceChildren();
    try { localStorage.setItem('snowllm.resource-history', toggle.checked ? '1' : '0'); } catch {}
  };
  return async function refresh(gpus) {
    if (!toggle.checked || document.hidden) return;
    const request = ++generation;
    let sample;
    try { sample = await api('/daemon/host-metrics?include_gpu=' + (gpus == null)); }
    catch { if (request === generation) container.textContent = t('Resource readings unavailable'); return; }
    if (request !== generation) return;
    const now = sample.time;
    if (previous && now <= previous.time) { previous = undefined; history.length = 0; }
    const rows = readings(sample, now - previous?.time < 6 ? previous : undefined, gpus ?? sample.gpus, t);
    previous = sample;
    history.push({time: now, values: new Map(rows.map(row => [row.name, row.value]))});
    while (history[0].time < now - HISTORY_SECONDS) history.shift();
    container.replaceChildren();
    if (!rows.length) container.textContent = t('Resource readings unavailable');
    container.append(...rows.map(row => trendChart(row, history, now)));
  };
}
