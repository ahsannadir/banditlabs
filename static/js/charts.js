/* BanditLabs chart renderer — dependency-free canvas line charts. */
(function () {
  'use strict';

  const MONO = '"Departure Mono", "DM Mono", ui-monospace, monospace';
  const INK = '#0C0A09';
  const MUTED = '#6B665F';
  const GRID = '#E8E5DE';
  const AXIS = '#C4BFB6';
  const CANVAS = '#FBFBFB';

  // One accent blue plus ink and a warm grey. Dashes separate series without new colours.
  const STYLES = [
    { color: '#103DFF', width: 2.4, dash: [] },
    { color: '#0C0A09', width: 2.0, dash: [] },
    { color: '#103DFF', width: 2.1, dash: [7, 5] },
    { color: '#0C0A09', width: 1.9, dash: [7, 4, 2, 4] },
    { color: '#6B665F', width: 2.2, dash: [2, 4] }
  ];

  function escapeHTML(value) {
    return String(value).replace(/[&<>"']/g, function (ch) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch];
    });
  }

  function niceStep(range, target) {
    if (!(range > 0)) return 1;
    const rough = range / Math.max(1, target);
    const magnitude = Math.pow(10, Math.floor(Math.log10(rough)));
    const normalised = rough / magnitude;
    let step;
    if (normalised <= 1) step = 1;
    else if (normalised <= 2) step = 2;
    else if (normalised <= 2.5) step = 2.5;
    else if (normalised <= 5) step = 5;
    else step = 10;
    return step * magnitude;
  }

  function makeTicks(min, max, target) {
    if (!isFinite(min) || !isFinite(max)) return { min: 0, max: 1, ticks: [0, 0.5, 1] };
    if (min === max) {
      if (min === 0) { max = 1; }
      else { const pad = Math.max(Math.abs(min) * 0.1, 0.5); min -= pad; max += pad; }
    }
    const step = niceStep(max - min, target || 5);
    const lo = Math.floor(min / step + 1e-9) * step;
    const hi = Math.ceil(max / step - 1e-9) * step;
    const ticks = [];
    for (let v = lo; v <= hi + step * 0.25 && ticks.length < 14; v += step) {
      ticks.push(Math.abs(v) < step * 1e-7 ? 0 : Number(v.toFixed(10)));
    }
    return { min: lo, max: hi, ticks: ticks };
  }

  function defaultTick(value) {
    const abs = Math.abs(value);
    if (abs >= 100) return value.toFixed(0);
    if (abs >= 10) return value.toFixed(1);
    return value.toFixed(2).replace(/\.?0+$/, '') || '0';
  }

  function defaultTip(value) {
    const abs = Math.abs(value);
    if (abs >= 100) return value.toFixed(1);
    if (abs >= 1) return value.toFixed(3);
    return value.toFixed(3);
  }

  function formatX(value, formatter) {
    if (formatter) return formatter(value);
    const rounded = Math.round(value);
    if (Math.abs(value - rounded) < 1e-6) return rounded.toLocaleString('en-US');
    return String(value);
  }

  function colourFor(series, index) {
    const base = STYLES[((series.style != null ? series.style : index) % STYLES.length + STYLES.length) % STYLES.length];
    return {
      color: series.color || base.color,
      width: series.width != null ? series.width : base.width,
      dash: series.dash != null ? series.dash : base.dash
    };
  }

  class LineChart {
    constructor(canvas, options) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d');
      this.frame = canvas.parentElement;
      this.options = Object.assign({
        yMin: undefined,
        yMax: undefined,
        yTickFormat: null,
        tipFormat: null,
        xTickFormat: null,
        tipTitle: 'Step',
        tipLimit: 8,
        area: false,
        emptyText: 'No data yet.'
      }, options || {});
      this.data = { x: [], series: [] };
      this.hoverIndex = null;
      this.pointer = null;
      this.plot = null;

      this.tip = document.createElement('div');
      this.tip.className = 'chart-tip';
      this.frame.appendChild(this.tip);

      canvas.addEventListener('pointermove', (event) => {
        const rect = canvas.getBoundingClientRect();
        this.pointer = { x: event.clientX - rect.left, y: event.clientY - rect.top };
        this.updateHover();
      });
      canvas.addEventListener('pointerleave', () => {
        this.pointer = null;
        if (this.hoverIndex !== null) {
          this.hoverIndex = null;
          this.render();
        }
        this.tip.classList.remove('is-visible');
      });

      if ('ResizeObserver' in window) {
        this.resizeObserver = new ResizeObserver(() => this.render());
        this.resizeObserver.observe(this.frame);
      } else {
        window.addEventListener('resize', () => this.render());
      }
      this.render();
    }

    setData(data) {
      this.data = {
        x: Array.isArray(data.x) ? data.x : [],
        series: (data.series || []).map((s, i) => Object.assign({ name: 'Series ' + (i + 1), values: [], style: i }, s))
      };
      this.hoverIndex = null;
      this.tip.classList.remove('is-visible');
      this.render();
    }

    setOptions(options) {
      Object.assign(this.options, options || {});
      this.render();
    }

    showMessage(text) {
      const width = this.frame.clientWidth;
      const height = this.frame.clientHeight;
      if (!width || !height) return;
      const ctx = this.ctx;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.canvas.width = Math.round(width * dpr);
      this.canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);
      ctx.save();
      ctx.strokeStyle = GRID;
      ctx.setLineDash([3, 4]);
      ctx.beginPath();
      ctx.moveTo(24, height / 2 + 14.5);
      ctx.lineTo(width - 24, height / 2 + 14.5);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = MUTED;
      ctx.font = '10px ' + MONO;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(text.toUpperCase(), width / 2, height / 2 - 4);
      ctx.restore();
      this.plot = null;
    }

    render() {
      const width = this.frame.clientWidth;
      const height = this.frame.clientHeight;
      if (!width || !height) return;

      const x = this.data.x;
      const series = this.data.series;
      const hasData = x.length >= 1 && series.some((s) => s.values.some((v) => typeof v === 'number' && isFinite(v)));
      if (!hasData) {
        this.plot = null;
        this.tip.classList.remove('is-visible');
        this.showMessage(this.options.emptyText);
        return;
      }

      const ctx = this.ctx;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.canvas.width = Math.round(width * dpr);
      this.canvas.height = Math.round(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      const pad = { left: width < 420 ? 42 : 52, right: 14, top: 14, bottom: 30 };
      const plotL = pad.left;
      const plotT = pad.top;
      const plotW = Math.max(10, width - pad.left - pad.right);
      const plotH = Math.max(10, height - pad.top - pad.bottom);
      const plotR = plotL + plotW;
      const plotB = plotT + plotH;

      let xMin = Infinity;
      let xMax = -Infinity;
      for (let i = 0; i < x.length; i++) {
        if (!isFinite(x[i])) continue;
        if (x[i] < xMin) xMin = x[i];
        if (x[i] > xMax) xMax = x[i];
      }
      if (xMin === Infinity) return;
      if (xMax === xMin) { xMin = Math.max(0, xMin - 1); xMax = xMax + 1; }

      let dataMin = Infinity;
      let dataMax = -Infinity;
      series.forEach((s) => {
        for (let i = 0; i < Math.min(x.length, s.values.length); i++) {
          const v = s.values[i];
          if (typeof v === 'number' && isFinite(v)) {
            if (v < dataMin) dataMin = v;
            if (v > dataMax) dataMax = v;
          }
        }
      });
      if (dataMin === Infinity) { this.showMessage(this.options.emptyText); return; }

      const span = dataMax - dataMin;
      let candidateMin = dataMin;
      let candidateMax = dataMax;
      if (span === 0) {
        const padY = Math.max(Math.abs(dataMax) * 0.1, 0.5);
        candidateMin -= padY;
        candidateMax += padY;
      } else {
        candidateMin -= span * 0.06;
        candidateMax += span * 0.06;
      }
      if (this.options.yMin != null) candidateMin = this.options.yMin;
      if (this.options.yMax != null) candidateMax = this.options.yMax;
      let tickInfo = makeTicks(candidateMin, candidateMax, 5);
      let yMin = tickInfo.min;
      let yMax = tickInfo.max;
      let ticks = tickInfo.ticks;
      if (this.options.yMin != null) yMin = this.options.yMin;
      if (this.options.yMax != null) yMax = this.options.yMax;
      if (yMax <= yMin) yMax = yMin + 1;
      ticks = ticks.filter((t) => t >= yMin - 1e-9 && t <= yMax + 1e-9);

      const sx = (value) => plotL + ((value - xMin) / (xMax - xMin)) * plotW;
      const sy = (value) => plotT + (1 - (value - yMin) / (yMax - yMin)) * plotH;

      // Grid and y labels
      ctx.save();
      ctx.font = '10px ' + MONO;
      ctx.textBaseline = 'middle';
      ctx.textAlign = 'right';
      ticks.forEach((tick) => {
        const py = Math.round(sy(tick)) + 0.5;
        if (py < plotT - 1 || py > plotB + 1) return;
        ctx.strokeStyle = tick === 0 && yMin < 0 && yMax > 0 ? AXIS : GRID;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(plotL, py);
        ctx.lineTo(plotR, py);
        ctx.stroke();
        ctx.fillStyle = MUTED;
        const label = this.options.yTickFormat ? this.options.yTickFormat(tick) : defaultTick(tick);
        ctx.fillText(label, plotL - 8, py);
      });

      // X labels
      const xLabelValues = [];
      if (this.options.xTicks && this.options.xTicks.length) {
        this.options.xTicks.forEach((v) => xLabelValues.push(v));
      } else {
        const divisions = width < 480 ? 2 : 4;
        for (let i = 0; i <= divisions; i++) {
          const target = xMin + ((xMax - xMin) * i) / divisions;
          let bestIndex = 0;
          let bestGap = Infinity;
          for (let j = 0; j < x.length; j++) {
            const gap = Math.abs(x[j] - target);
            if (gap < bestGap) { bestGap = gap; bestIndex = j; }
          }
          const value = x[bestIndex];
          if (!xLabelValues.some((v) => Math.abs(v - value) < (xMax - xMin) * 0.02)) xLabelValues.push(value);
        }
      }
      xLabelValues.forEach((value) => {
        let align = 'center';
        if (value <= xMin + (xMax - xMin) * 0.01) align = 'left';
        else if (value >= xMax - (xMax - xMin) * 0.01) align = 'right';
        ctx.textAlign = align;
        ctx.textBaseline = 'top';
        ctx.fillStyle = MUTED;
        ctx.fillText(formatX(value, this.options.xTickFormat), sx(value), plotB + 10);
      });

      // Baseline
      ctx.strokeStyle = AXIS;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(plotL, Math.round(plotB) + 0.5);
      ctx.lineTo(plotR, Math.round(plotB) + 0.5);
      ctx.stroke();
      ctx.restore();

      // Series
      series.forEach((s, index) => {
        const style = colourFor(s, index);
        const count = Math.min(x.length, s.values.length);
        const points = [];
        for (let i = 0; i < count; i++) {
          const v = s.values[i];
          if (typeof v === 'number' && isFinite(v)) points.push([sx(x[i]), sy(v), i]);
        }
        if (!points.length) return;

        if (this.options.area && index === 0) {
          ctx.save();
          ctx.beginPath();
          ctx.moveTo(points[0][0], plotB);
          points.forEach((p, i) => { if (i === 0) ctx.lineTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]); });
          ctx.lineTo(points[points.length - 1][0], plotB);
          ctx.closePath();
          ctx.fillStyle = 'rgba(16, 61, 255, 0.07)';
          ctx.fill();
          ctx.restore();
        }

        ctx.save();
        ctx.beginPath();
        points.forEach((p, i) => { if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]); });
        ctx.strokeStyle = style.color;
        ctx.lineWidth = style.width;
        ctx.lineJoin = 'round';
        ctx.lineCap = 'round';
        ctx.setLineDash(style.dash.length ? style.dash : []);
        ctx.stroke();
        ctx.setLineDash([]);
        if (points.length === 1) {
          ctx.beginPath();
          ctx.arc(points[0][0], points[0][1], 3, 0, Math.PI * 2);
          ctx.fillStyle = style.color;
          ctx.fill();
        }
        ctx.restore();
      });

      this.plot = { plotL, plotT, plotW, plotH, plotR, plotB, xMin, xMax, yMin, yMax, sx, sy, width, height, x, series };

      // Hover crosshair and points
      if (this.hoverIndex !== null && this.hoverIndex >= 0 && this.hoverIndex < x.length) {
        const hx = sx(x[this.hoverIndex]);
        ctx.save();
        ctx.strokeStyle = 'rgba(12, 10, 9, 0.38)';
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(Math.round(hx) + 0.5, plotT);
        ctx.lineTo(Math.round(hx) + 0.5, plotB);
        ctx.stroke();
        ctx.setLineDash([]);
        series.forEach((s, index) => {
          const v = s.values[this.hoverIndex];
          if (typeof v !== 'number' || !isFinite(v)) return;
          const style = colourFor(s, index);
          ctx.beginPath();
          ctx.arc(hx, sy(v), 3.3, 0, Math.PI * 2);
          ctx.fillStyle = CANVAS;
          ctx.fill();
          ctx.strokeStyle = style.color;
          ctx.lineWidth = 2;
          ctx.stroke();
        });
        ctx.restore();
      }

      this.updateTip();
    }

    updateHover() {
      if (!this.plot || !this.pointer) return;
      const plot = this.plot;
      const inside = this.pointer.x >= plot.plotL - 12 && this.pointer.x <= plot.plotR + 12 && this.pointer.y >= plot.plotT - 8 && this.pointer.y <= plot.plotB + 12;
      let next = null;
      if (inside) {
        const ratio = (this.pointer.x - plot.plotL) / plot.plotW;
        next = Math.max(0, Math.min(plot.x.length - 1, Math.round(ratio * (plot.x.length - 1))));
      }
      if (next !== this.hoverIndex) {
        this.hoverIndex = next;
        this.render();
      } else {
        this.updateTip();
      }
    }

    updateTip() {
      const idx = this.hoverIndex;
      if (idx === null || idx === undefined || !this.plot) {
        this.tip.classList.remove('is-visible');
        return;
      }
      const plot = this.plot;
      const xValue = plot.x[idx];
      const rows = [];
      plot.series.forEach((s, index) => {
        const v = s.values[idx];
        if (typeof v === 'number' && isFinite(v)) {
          const style = colourFor(s, index);
          rows.push({ name: s.name, value: v, color: style.color, order: index });
        }
      });
      if (!rows.length) {
        this.tip.classList.remove('is-visible');
        return;
      }
      const limit = this.options.tipLimit || 8;
      let shown = rows;
      let hidden = 0;
      if (rows.length > limit) {
        const sorted = rows.slice().sort((a, b) => b.value - a.value);
        shown = sorted.slice(0, limit).sort((a, b) => a.order - b.order);
        hidden = rows.length - limit;
      }
      const format = this.options.tipFormat || defaultTip;
      let html = '<div class="chart-tip-head"><span>' + escapeHTML(this.options.tipTitle) + '</span><span>' + escapeHTML(formatX(xValue, this.options.xTickFormat)) + '</span></div>';
      shown.forEach((row) => {
        html += '<div class="chart-tip-row"><span class="chart-tip-name"><span class="tip-swatch" style="background:' + row.color + '"></span>' + escapeHTML(row.name) + '</span><span class="chart-tip-value">' + escapeHTML(format(row.value)) + '</span></div>';
      });
      if (hidden > 0) html += '<div class="chart-tip-more">+' + hidden + ' more arms · top ' + limit + ' shown</div>';
      this.tip.innerHTML = html;
      this.tip.classList.add('is-visible');

      const px = plot.sx(xValue);
      const tipW = this.tip.offsetWidth;
      const tipH = this.tip.offsetHeight;
      let left = px + 14;
      if (left + tipW > plot.width - 4) left = px - tipW - 14;
      left = Math.max(4, Math.min(plot.width - tipW - 4, left));
      let top = 8;
      if (top + tipH > plot.height - 4) top = Math.max(4, plot.height - tipH - 4);
      this.tip.style.left = left + 'px';
      this.tip.style.top = top + 'px';
    }
  }

  function renderLegend(container, items) {
    if (!container) return;
    container.innerHTML = (items || []).map((item) => {
      const cls = item.swatchClass || ('swatch-' + (((item.style || 0) % STYLES.length + STYLES.length) % STYLES.length));
      return '<span class="legend-item"><span class="swatch ' + cls + '" aria-hidden="true"></span>' + escapeHTML(item.name) + '</span>';
    }).join('');
  }

  window.BLCharts = {
    LineChart: LineChart,
    STYLES: STYLES,
    styleFor: function (index) { return STYLES[((index % STYLES.length) + STYLES.length) % STYLES.length]; },
    swatchClass: function (index) { return 'swatch-' + (((index % 5) + 5) % 5); },
    renderLegend: renderLegend
  };
})();
