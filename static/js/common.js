/* BanditLabs shared UI helpers. */
(function () {
  'use strict';

  const doc = document;
  const BL = window.BL = window.BL || {};

  BL.qs = function (selector, root) { return (root || doc).querySelector(selector); };
  BL.qsa = function (selector, root) { return Array.from((root || doc).querySelectorAll(selector)); };
  BL.q = BL.qs;
  BL.qa = BL.qsa;

  BL.escapeHTML = function (value) {
    return String(value == null ? '' : value).replace(/[&<>"']/g, function (ch) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch];
    });
  };

  BL.fmt = function (value, digits) {
    const d = digits == null ? 2 : digits;
    if (value === null || value === undefined || value === '') return '—';
    const n = Number(value);
    return isFinite(n) ? n.toFixed(d) : '—';
  };

  BL.fmtSigned = function (value, digits) {
    const d = digits == null ? 2 : digits;
    if (value === null || value === undefined || !isFinite(Number(value))) return '—';
    const n = Number(value);
    if (Math.abs(n) < 0.5 * Math.pow(10, -d)) return n.toFixed(d);
    return (n > 0 ? '+' : '−') + Math.abs(n).toFixed(d);
  };

  BL.fmtInt = function (value) {
    const n = Number(value);
    return isFinite(n) ? Math.round(n).toLocaleString('en-US') : '—';
  };

  BL.fmtPct = function (value, digits) {
    return BL.fmt(value, digits == null ? 1 : digits) + '%';
  };

  BL.postJSON = async function (url, body) {
    let response;
    try {
      response = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body)
      });
    } catch (networkError) {
      const error = new Error('Cannot reach the lab server. Check that the Flask app is still running.');
      error.network = true;
      throw error;
    }
    let data = null;
    try { data = await response.json(); } catch (parseError) { data = null; }
    if (!response.ok) {
      const message = data && data.error ? data.error : 'The request failed (' + response.status + ').';
      const error = new Error(message);
      error.status = response.status;
      throw error;
    }
    return data;
  };

  BL.toast = function (message, kind) {
    const stack = BL.qs('#toastStack');
    if (!stack) return;
    const toast = doc.createElement('div');
    toast.className = 'toast' + (kind ? ' toast-' + kind : '');
    toast.setAttribute('role', kind === 'error' ? 'alert' : 'status');
    const iconId = kind === 'error' ? '#i-info' : '#i-check';
    toast.innerHTML = '<svg class="icon" aria-hidden="true"><use href="' + iconId + '"></use></svg><span>' + BL.escapeHTML(message) + '</span>';
    stack.appendChild(toast);
    window.setTimeout(function () {
      toast.classList.add('is-leaving');
      window.setTimeout(function () { toast.remove(); }, 260);
    }, 4200);
  };

  BL.setLoading = function (button, loading, labelEl, loadingText, idleText) {
    if (!button) return;
    button.disabled = Boolean(loading);
    button.classList.toggle('is-loading', Boolean(loading));
    if (labelEl) labelEl.textContent = loading ? loadingText : idleText;
  };

  BL.syncRange = function (input) {
    if (!input) return;
    const output = input.dataset.output ? doc.getElementById(input.dataset.output) : null;
    const value = Number(input.value);
    const format = input.dataset.format;
    let text;
    if (format === 'sigma') text = value.toFixed(3);
    else if (format === 'decimal') text = value.toFixed(2);
    else if (format === 'integer') text = String(Math.round(value));
    else text = String(input.value);
    if (output) output.textContent = text;
    const min = Number(input.min || 0);
    const max = Number(input.max || 100);
    const ratio = max > min ? (value - min) / (max - min) : 0;
    input.style.setProperty('--fill', Math.max(0, Math.min(100, ratio * 100)).toFixed(1) + '%');
  };

  BL.initRanges = function (root) {
    BL.qsa('input[type="range"][data-output]', root || doc).forEach(function (input) {
      input.addEventListener('input', function () { BL.syncRange(input); });
      BL.syncRange(input);
    });
  };

  BL.paramSummary = function (row) {
    const p = row.params || {};
    const two = function (value) { return Number(value).toFixed(2); };
    const stepLabel = function () { return p.step_size === 'constant' ? 'α ' + two(p.alpha) : 'sample average'; };
    if (row.name === 'epsilon_greedy') return 'ε ' + two(p.epsilon) + ' · ' + stepLabel();
    if (row.name === 'optimistic') return 'Q₀ ' + Number(p.initial_value).toFixed(1) + ' · α ' + two(p.alpha);
    if (row.name === 'ucb') return 'c ' + Number(p.c).toFixed(1) + ' · ' + stepLabel();
    if (row.name === 'gradient') return 'α ' + two(p.alpha) + ' · ' + (p.baseline ? 'running baseline' : 'no baseline');
    return '';
  };

  // Renders the shared scoreboard table body; returns entries sorted by average reward.
  BL.renderScoreboard = function (tbody, results) {
    const colors = window.BLCharts;
    const entries = results.map(function (row, index) { return { row: row, index: index }; });
    entries.sort(function (a, b) {
      return (b.row.avg_reward - a.row.avg_reward) || (b.row.final_avg_reward - a.row.final_avg_reward);
    });
    tbody.innerHTML = entries.map(function (entry, rank) {
      const row = entry.row;
      const swatch = colors ? colors.swatchClass(entry.index) : 'swatch-0';
      const params = BL.escapeHTML(BL.paramSummary(row));
      const leader = rank === 0 ? '<span class="leader-pip" aria-label="Highest average reward"></span>' : '';
      return (
        '<tr class="' + (rank === 0 ? 'is-leader' : '') + '">' +
          '<td class="rank">' + String(rank + 1).padStart(2, '0') + '</td>' +
          '<td><div class="score-cell"><span class="swatch ' + swatch + '" aria-hidden="true"></span><div><span class="score-name">' + BL.escapeHTML(row.label) + leader + '</span>' +
            (params ? '<span class="score-params">' + params + '</span>' : '') + '</div></div></td>' +
          '<td class="num">' + BL.fmt(row.avg_reward, 3) + '</td>' +
          '<td class="num">' + BL.fmt(row.final_avg_reward, 3) + '</td>' +
          '<td class="num">' + BL.fmt(row.final_optimal_pct, 1) + '%</td>' +
          '<td class="num">' + BL.fmt(row.cumulative_regret, 2) + '</td>' +
          '<td class="num">' + BL.fmt(row.best_arm_accuracy, 1) + '%</td>' +
        '</tr>'
      );
    }).join('');
    return entries;
  };

  // Mobile contents drawer
  function setupNavigation() {
    const toggle = BL.qs('#navToggle');
    const sidebar = BL.qs('#sidebar');
    const scrim = BL.qs('#navScrim');
    const closeButton = BL.qs('#sidebarClose');
    if (!toggle || !sidebar || !scrim) return;

    function setOpen(open, restoreFocus) {
      sidebar.classList.toggle('is-open', open);
      doc.body.classList.toggle('nav-open', open);
      toggle.setAttribute('aria-expanded', String(open));
      toggle.setAttribute('aria-label', open ? 'Close contents' : 'Open contents');
      scrim.hidden = !open;
      if (open) {
        window.setTimeout(function () {
          const target = sidebar.querySelector('.nav-link.is-active') || closeButton || sidebar.querySelector('a');
          if (target) target.focus({ preventScroll: true });
        }, 80);
      } else if (restoreFocus) {
        toggle.focus({ preventScroll: true });
      }
    }

    toggle.addEventListener('click', function () { setOpen(!sidebar.classList.contains('is-open')); });
    if (closeButton) closeButton.addEventListener('click', function () { setOpen(false, true); });
    scrim.addEventListener('click', function () { setOpen(false, true); });
    sidebar.querySelectorAll('a').forEach(function (link) {
      link.addEventListener('click', function () { setOpen(false, false); });
    });
    doc.addEventListener('keydown', function (event) {
      if (event.key === 'Escape' && sidebar.classList.contains('is-open')) setOpen(false, true);
    });
    window.addEventListener('resize', function () {
      if (window.innerWidth > 1024 && sidebar.classList.contains('is-open')) setOpen(false, false);
    });
  }

  BL.initRanges();
  setupNavigation();
})();
