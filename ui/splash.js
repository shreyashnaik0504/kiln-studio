(() => {
  'use strict';

  /**
   * 5-second geometric kiln ignition opening animation.
   * Lightweight 60fps requestAnimationFrame timeline (no oil-paint / heavy canvas loops).
   */
  function createKilnOpeningSplash(opts = {}) {
    const DURATION_MS = 5000;
    const STAGES = [
      [0.0, 'INITIALIZING KERNEL'],
      [0.24, 'PROBING GPU & VRAM'],
      [0.52, 'MOUNTING GRAPH MEMORY'],
      [0.80, 'WARMING WORKSPACE'],
      [0.96, 'READY'],
    ];

    const overlay = document.getElementById('splashOverlay');
    const barFill = document.getElementById('splashBarFill');
    const labelEl = document.getElementById('splashStageLabel');
    const pctEl = document.getElementById('splashStagePct');

    let rafId = null;
    let startTs = null;
    let running = false;

    const easeOutCubic = t => 1 - Math.pow(1 - t, 3);

    function frame(ts) {
      if (!running) return;
      if (startTs === null) startTs = ts;
      const elapsed = ts - startTs;
      const raw = Math.min(1, elapsed / DURATION_MS);
      const eased = easeOutCubic(raw);
      const pct = Math.min(100, Math.round(eased * 100));

      if (barFill) barFill.style.width = (eased * 100).toFixed(2) + '%';
      if (pctEl) pctEl.textContent = pct + '%';
      if (labelEl) {
        let stage = STAGES[0][1];
        for (const [at, text] of STAGES) {
          if (raw >= at) stage = text;
        }
        labelEl.textContent = stage;
      }

      if (raw >= 1) {
        running = false;
        if (typeof opts.onFinish === 'function') opts.onFinish();
        return;
      }
      rafId = requestAnimationFrame(frame);
    }

    return {
      start() {
        running = true;
        startTs = null;
        if (overlay) {
          overlay.classList.remove('splash-animate');
          void overlay.offsetWidth;
          overlay.classList.add('splash-animate');
        }
        if (barFill) barFill.style.width = '0%';
        if (pctEl) pctEl.textContent = '0%';
        if (labelEl) labelEl.textContent = STAGES[0][1];
        if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
          if (barFill) barFill.style.width = '100%';
          if (pctEl) pctEl.textContent = '100%';
          if (labelEl) labelEl.textContent = 'READY';
          if (typeof opts.onFinish === 'function') setTimeout(opts.onFinish, 450);
          return;
        }
        rafId = requestAnimationFrame(frame);
      },
      stop() {
        running = false;
        if (rafId) cancelAnimationFrame(rafId);
        rafId = null;
      },
    };
  }

  window.createKilnOpeningSplash = createKilnOpeningSplash;
})();
