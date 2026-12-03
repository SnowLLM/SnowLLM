// SPDX-License-Identifier: Apache-2.0
const HISTORY_SECONDS = 10 * 60;
const MAX_SAMPLE_GAP = 6;

function contiguous(before, after) {
  return before && before.segment === after.segment && after.time - before.time < MAX_SAMPLE_GAP;
}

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

function trendChart(row, history, now, t, enlarged) {
  const label = title(row, t);
  const latest = readingText(row, history.at(-1).values.get(row.id));
  row.caption.textContent = label;
  row.value.textContent = latest;
  row.time.textContent = '';
  const width = enlarged ? Math.max(220, row.plot.clientWidth) : 360;
  const height = enlarged ? Math.max(160, row.plot.clientHeight) : 142;
  const left = enlarged ? 52 : 45;
  const right = width - (enlarged ? 26 : 16);
  const top = enlarged ? 26 : 12;
  const bottom = height - (enlarged ? 42 : 34);
  const xAt = seconds => right - (right - left) * seconds / HISTORY_SECONDS;
  const peak = row.unit === '%' ? 100 : Math.max(0.01, ...history.map(point => point.values.get(row.id) ?? 0));
  const yAt = value => bottom - (bottom - top) * value / peak;
  const chart = svgElement('svg', {viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': label + ' · ' + latest});
  for (const fraction of enlarged ? [0, 0.25, 0.5, 0.75, 1] : [0, 0.5, 1]) {
    const y = yAt(peak * fraction);
    chart.append(svgElement('line', {x1: left, x2: right, y1: y, y2: y}),
      svgElement('text', {x: left - (enlarged ? 12 : 6), y: y + 4, 'text-anchor': 'end'},
        Number((peak * fraction).toPrecision(3))));
  }
  for (const fraction of enlarged && width >= 650 ? [1, 0.8, 0.6, 0.4, 0.2, 0] : [1, 0.5, 0]) {
    const seconds = Math.round(fraction * HISTORY_SECONDS);
    const x = xAt(seconds);
    if (enlarged) chart.append(svgElement('line', {x1: x, x2: x, y1: top, y2: bottom, class: 'resource-grid-x'}));
    chart.append(svgElement('text', {x, y: height - (enlarged ? 17 : 9), 'text-anchor': 'middle'}, timeLabel(seconds, t)));
  }
  const color = colors[row.label];
  const commands = [];
  let last, x, y;
  for (const point of history) {
    const reading = point.values.get(row.id);
    if (reading === undefined) continue;
    x = xAt(now - point.time);
    y = yAt(reading);
    commands.push((contiguous(last, point) ? 'L' : 'M') + x + ' ' + y);
    last = point;
  }
  if (commands.length) {
    chart.append(svgElement('path', {d: commands.join(' '), stroke: color}));
    chart.append(svgElement('circle', {cx: x, cy: y, r: 2.5, fill: color}));
  }
  const cursor = svgElement('line', {y1: top, y2: bottom, class: 'resource-chart-cursor', visibility: 'hidden'});
  const marker = svgElement('circle', {r: 4, fill: color, class: 'resource-chart-marker', visibility: 'hidden'});
  if (enlarged) chart.append(cursor, marker);
  function resetReading() {
    row.value.textContent = latest;
    row.time.textContent = '';
    if (enlarged) {
      row.hoverX = undefined;
      cursor.setAttribute('visibility', 'hidden');
      marker.setAttribute('visibility', 'hidden');
    }
  }
  function showReading(fraction) {
    const target = now - fraction * HISTORY_SECONDS;
    const before = history.findLast(p => p.time <= target && p.values.has(row.id));
    const after = history.find(p => p.time >= target && p.values.has(row.id));
    if (!after || !contiguous(before, after)) { resetReading(); return; }
    const start = before.values.get(row.id);
    const value = before === after ? start : start + (after.values.get(row.id) - start) *
      (target - before.time) / (after.time - before.time);
    row.value.textContent = (before === after ? '' : '≈') + readingText(row, value);
    row.time.textContent = timeLabel(now - target, t);
    if (enlarged) {
      row.hoverX = fraction;
      const x = xAt(fraction * HISTORY_SECONDS);
      cursor.setAttribute('x1', x);
      cursor.setAttribute('x2', x);
      cursor.setAttribute('visibility', 'visible');
      marker.setAttribute('cx', x);
      marker.setAttribute('cy', yAt(value));
      marker.setAttribute('visibility', 'visible');
    }
  }
  chart.onpointerdown = chart.onpointermove = event => {
    const matrix = chart.getScreenCTM();
    if (!matrix) return;
    const x = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse()).x;
    showReading((right - x) / (right - left));
  };
  chart.onpointerleave = resetReading;
  if (enlarged && row.hoverX !== undefined) showReading(row.hoverX);
  return chart;
}

export function createResourceCharts(toggle, container, api, t, toast) {
  const history = [], metrics = new Map();
  const dialog = document.getElementById('resource-chart-dialog');
  let expanded = null, pressedBackdrop = false;
  const observer = new ResizeObserver(() => {
    if (expanded) draw(expanded);
  });
  const fields = document.getElementById('resource-fields');
  const settings = document.getElementById('resource-display');
  let hidden = new Set(), previous, now, instance, requestVersion = 0, busy = false, saving = false;
  let recording = false;
  toggle.checked = false;
  toggle.disabled = true;
  try {
    hidden = new Set(JSON.parse(localStorage.getItem('snowllm.resource-hidden') || '[]'));
  } catch {}
  function setChartButton(row, enlarged) {
    const label = enlarged ? 'Close' : 'Expand';
    row.button.dataset.icon = enlarged ? 'close' : 'expand';
    row.button.dataset.i18nAriaLabel = label;
    row.button.setAttribute('aria-label', t(label));
  }
  function restore() {
    if (!expanded) return;
    const row = expanded;
    expanded = null;
    row.hoverX = undefined;
    observer.disconnect();
    row.anchor.after(row.figure);
    setChartButton(row, false);
    draw(row);
    row.button.focus({preventScroll: true});
  }
  dialog.addEventListener('close', restore);
  dialog.addEventListener('pointerdown', event => { pressedBackdrop = event.target === dialog; });
  dialog.addEventListener('click', event => {
    if (pressedBackdrop && event.target === dialog) dialog.close();
  });
  function createCard(row) {
    row.anchor = document.createComment('chart');
    row.figure = document.createElement('figure');
    row.figure.className = 'resource-chart';
    row.figure.style.setProperty('--resource-color', colors[row.label]);
    const header = document.createElement('figcaption');
    const reading = document.createElement('div');
    reading.className = 'resource-chart-reading';
    row.caption = document.createElement('span');
    row.caption.className = 'resource-chart-label';
    row.value = document.createElement('span');
    row.value.className = 'resource-chart-value';
    row.time = document.createElement('span');
    row.time.className = 'resource-chart-time';
    row.button = document.createElement('button');
    row.button.type = 'button';
    row.button.className = 'button secondary icon-button';
    setChartButton(row, false);
    row.button.onclick = () => {
      if (dialog.open) { dialog.close(); return; }
      expanded = row;
      setChartButton(row, true);
      dialog.append(row.figure);
      dialog.showModal();
      row.button.focus({preventScroll: true});
      draw(row);
      observer.observe(row.plot);
    };
    reading.append(row.caption, row.value, row.time);
    header.append(reading, row.button);
    row.plot = document.createElement('div');
    row.plot.className = 'resource-plot';
    row.figure.append(header, row.plot);
    container.append(row.anchor, row.figure);
  }
  function draw(row) {
    if (history.length) {
      row.plot.replaceChildren(trendChart(row, history, now, t, row === expanded));
    }
  }
  function render() {
    let visible = 0;
    for (const row of metrics.values()) {
      if (!row.figure) createCard(row);
      row.figure.hidden = hidden.has(row.id);
      if (row.figure.hidden) continue;
      visible++;
      draw(row);
    }
    const message = container.querySelector('p');
    if (visible || (!recording && !history.length)) message?.remove();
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
          try { localStorage.setItem('snowllm.resource-hidden', JSON.stringify([...hidden])); } catch {}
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
  function clearCharts() {
    if (dialog.open) {
      dialog.close();
      restore();
    }
    metrics.clear();
    fields.replaceChildren();
    container.replaceChildren();
  }
  settings.hidden = true;
  toggle.onchange = async () => {
    requestVersion++;
    saving = true;
    toggle.disabled = true;
    try {
      await api('/daemon/config', {method: 'PUT', body: JSON.stringify({record_resource_history: toggle.checked})});
      recording = toggle.checked;
    } catch (error) {
      toggle.checked = recording;
      toast(t(error.message));
    } finally {
      saving = false;
      toggle.disabled = false;
      refresh();
    }
  };
  async function refresh() {
    if (document.hidden || container.closest('[hidden]') || busy || saving) return;
    busy = true;
    const request = requestVersion;
    try {
      const query = previous ? '?' + new URLSearchParams({after: previous.time, instance}) : '';
      const data = await api('/daemon/resource-history' + query);
      if (request !== requestVersion) return;
      if (data.instance !== instance) {
        instance = data.instance;
        previous = undefined;
        history.length = 0;
        clearCharts();
      }
      for (const sample of data.samples) {
        const rows = readings(sample, contiguous(previous, sample) ? previous : undefined, sample.gpus);
        previous = sample;
        history.push({time: sample.time, segment: sample.segment, values: new Map(rows.map(row => [row.id, row.value]))});
        updateFields(rows);
      }
      now = data.time;
      while (history.length && history[0].time < now - HISTORY_SECONDS) history.shift();
      if (!history.length && metrics.size) clearCharts();
      recording = data.enabled;
      toggle.checked = recording;
      toggle.disabled = false;
      settings.hidden = !recording && !metrics.size;
      render();
    } catch {
      if (recording && request === requestVersion && !metrics.size) render();
    } finally { busy = false; }
  }
  return refresh;
}
