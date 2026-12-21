<template>
  <figure lang="en" aria-label="SnowLLM sandbox architecture">
    <div class="flow">
      <div class="process">
        <small>Host</small>
        <strong>Launcher</strong>
        <span>Web UI · API</span>
        <span>Downloads &amp; credentials</span>
      </div>
      <div class="pipe">
        <span>Pipes</span>
        <svg viewBox="0 0 80 22" aria-hidden="true">
          <path d="M1 6h77l-5-5M79 16H2l5 5"/>
        </svg>
      </div>
      <div class="process isolated">
        <small>Sandbox</small>
        <strong>Inference</strong>
        <span>SnowLLM · PyTorch</span>
        <span>Model loading &amp; inference</span>
      </div>
      <div class="access write">Write</div>
      <div class="access read">Read only</div>
      <div class="models">
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M2 18V6a2 2 0 0 1 2-2h5l3 3h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2Z"/>
        </svg>
        Model directories
      </div>
    </div>
  </figure>
</template>

<style scoped>
figure { container-type: inline-size; margin: 24px 0; }
.flow {
  display: grid;
  grid-template-columns: 1fr 20% 1fr;
  text-align: center;
  font-size: clamp(12px, 2.5cqi, 14px);
  line-height: 1.6;
  color: var(--snow-muted);
}
.process, .models {
  background: var(--snow-panel);
  border: 1px solid var(--snow-line);
  border-radius: 6px;
  padding: 16px 4px;
}
.process { display: grid; align-content: center; }
.process strong { color: var(--snow-ink); font-size: 1.25em; margin-bottom: 6px; }
.process small { font-size: .95em; }
.isolated {
  border: 1px dashed var(--snow-accent);
  background: var(--snow-accent-soft);
}
.isolated small, .pipe { color: var(--snow-accent); }
.pipe { display: grid; align-content: center; justify-items: center; gap: 6px; }
svg { fill: none; stroke: currentColor; stroke-width: 1.6; stroke-linejoin: round; }
.pipe svg { width: 78%; max-width: 80px; }
.access { position: relative; justify-self: center; padding: 17px 0; }
.access::before, .access::after { position: absolute; content: ''; left: -1em; }
.access::before { width: 1px; top: 0; bottom: 0; background: currentColor; }
.access::after {
  width: 7px;
  height: 7px;
  margin-left: -3px;
  border-right: 1px solid;
  border-bottom: 1px solid;
}
.write::after { transform: rotate(45deg); bottom: 1px; }
.read { grid-column: 3; }
.read::after { transform: rotate(225deg); top: 1px; }
.models { grid-column: 1 / -1; display: flex; align-items: center; justify-content: center; gap: 8px; padding: 10px; color: var(--snow-ink); }
.models svg { width: 20px; }
</style>
