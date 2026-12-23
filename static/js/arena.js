/* BanditLabs — live arena controller. */
(function () {
  'use strict';

  const BL = window.BL;
  const Charts = window.BLCharts;

  const el = {
    tabs: BL.qsa('.strategy-tab'),
    paramGroups: BL.qsa('.param-group'),
    envSeg: BL.q('#arenaEnvSeg'),
    envButtons: BL.qsa('#arenaEnvSeg button'),
    envHelp: BL.q('#arenaEnvHelp'),
    arms: BL.q('#arenaArms'),
    drift: BL.q('#arenaDrift'),
    driftFields: BL.q('#arenaDriftFields'),
    driftStd: BL.q('#arenaDriftStd'),
    seed: BL.q('#arenaSeed'),
    eps: BL.q('#arenaEps'),
    epsStep: BL.q('#arenaEpsStep'),
    epsAlpha: BL.q('#arenaEpsAlpha'),
    optQ0: BL.q('#arenaOptQ0'),
    optAlpha: BL.q('#arenaOptAlpha'),
    ucbC: BL.q('#arenaUcbC'),
    ucbStep: BL.q('#arenaUcbStep'),
    ucbAlpha: BL.q('#arenaUcbAlpha'),
    gradAlpha: BL.q('#arenaGradAlpha'),
    gradBaseline: BL.q('#arenaGradBaseline'),
    play: BL.q('#arenaPlay'),
    playLabel: BL.q('#arenaPlayLabel'),
    playIcon: BL.q('#arenaPlayIcon'),
    step: BL.q('#arenaStep'),
    step10: BL.q('#arenaStep10'),
    restart: BL.q('#arenaRestart'),
    speed: BL.q('#arenaSpeed'),
    status: BL.q('#arenaStatus'),
    statusText: BL.q('#arenaStatusText'),
    loading: BL.q('#arenaLoading'),
    reveal: BL.q('#arenaReveal'),
    t: BL.q('#arenaT'),
    total: BL.q('#arenaTotal'),
    avg: BL.q('#arenaAvg'),
    optimal: BL.q('#arenaOptimal'),
    regret: BL.q('#arenaRegret'),
    armLegend: BL.q('#armLegend'),
    armMap: BL.q('#armMap'),
    recent: BL.q('#arenaRecent'),
    recentCount: BL.q('#arenaRecentCount'),
    lastStep: BL.q('#arenaLastStep'),
    lastArm: BL.q('#arenaLastArm'),
    lastReward: BL.q('#arenaLastReward'),
    lastDetail: BL.q('#arenaLastDetail'),
    lastTags: BL.q('#arenaLastTags'),
    chartCanvas: BL.q('#arenaChart')
  };

  const state = {
    algorithm: 'epsilon_greedy',
    environment: 'normal',
    revealed: false,
    sessionId: null,
    snapshot: null,
    running: false,
    busy: false,
    timer: null,
    token: 0
  };

  const chart = new Charts.LineChart(el.chartCanvas, {
    area: true,
    tipTitle: 'Pull',
    tipLimit: 1,
    tipFormat: function (v) { return BL.fmtSigned(v, 3); },
    xTickFormat: function (v) { return '#' + BL.fmtInt(v); },
    emptyText: 'Step once to draw the running average.'
  });

  const pad2 = function (n) { return String(n + 1).padStart(2, '0'); };
  const clampPct = function (v) { return Math.max(0, Math.min(100, v)); };

  function selectedParams() {
    const alpha = function (input) {
      const value = Number(input.value);
      return isFinite(value) && value > 0 && value <= 1 ? value : null;
    };
    if (state.algorithm === 'epsilon_greedy') {
      const a = el.epsStep.value === 'constant' ? alpha(el.epsAlpha) : Number(el.epsAlpha.value || 0.1);
      if (a === null) return null;
      return { epsilon: Number(el.eps.value), step_size: el.epsStep.value, alpha: a };
    }
    if (state.algorithm === 'optimistic') {
      const a = alpha(el.optAlpha);
      const q0 = Number(el.optQ0.value);
      if (a === null || !isFinite(q0)) return null;
      return { initial_value: q0, alpha: a };
    }
    if (state.algorithm === 'ucb') {
      const a = el.ucbStep.value === 'constant' ? alpha(el.ucbAlpha) : Number(el.ucbAlpha.value || 0.1);
      if (a === null) return null;
      return { c: Number(el.ucbC.value), step_size: el.ucbStep.value, alpha: a };
    }
    const a = alpha(el.gradAlpha);
    if (a === null) return null;
    return { alpha: a, baseline: el.gradBaseline.checked };
  }

  function buildConfig() {
    const params = selectedParams();
    if (!params) {
      BL.toast('α must be a number from 0.01 to 1.', 'error');
      return null;
    }
    const seed = Number(el.seed.value);
    if (!Number.isFinite(seed) || !Number.isInteger(seed) || seed < 0 || seed > 4294967295) {
      BL.toast('Seed must be a whole number from 0 to 4,294,967,295.', 'error');
      return null;
    }
    return {
      algorithm: state.algorithm,
      params: params,
      environment: state.environment,
      arms: Number(el.arms.value),
      drift: el.drift.checked,
      drift_std: Number(el.driftStd.value),
      seed: seed
    };
  }

  function updateEnvUI() {
    el.envButtons.forEach(function (button) {
      const active = button.dataset.env === state.environment;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-pressed', String(active));
    });
    el.envHelp.textContent = state.environment === 'bernoulli'
      ? 'Success chances ~ U(0.1, 0.9). Each pull returns 1 with probability p, else 0.'
      : 'True means ~ N(0, 1). Each pull returns mean + N(0, 1).';
    el.driftFields.hidden = !el.drift.checked;
  }

  function updateParamGroup() {
    el.tabs.forEach(function (tab) {
      const active = tab.dataset.algo === state.algorithm;
      tab.classList.toggle('is-active', active);
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
    });
    el.paramGroups.forEach(function (group) {
      group.hidden = group.dataset.algo !== state.algorithm;
    });
  }

  function syncAlphaFields() {
    BL.qsa('.alpha-wrap[data-alpha-for]').forEach(function (wrap) {
      const select = document.getElementById(wrap.dataset.alphaFor);
      wrap.hidden = !select || select.value !== 'constant';
    });
  }

  function setBusy(busy) {
    state.busy = Boolean(busy);
    const unavailable = state.busy || !state.sessionId;
    el.step.disabled = unavailable;
    el.step10.disabled = unavailable;
    el.play.disabled = unavailable;
    el.restart.disabled = state.busy;
    updateTransportUI();
  }

  function updateTransportUI() {
    el.playLabel.textContent = state.running ? 'Pause' : 'Play';
    if (el.playIcon) el.playIcon.setAttribute('href', state.running ? '#i-pause' : '#i-play');
    el.play.setAttribute('aria-label', state.running ? 'Pause autoplay' : 'Play autoplay');
    el.status.classList.toggle('is-live', state.running);
    if (state.running) el.statusText.textContent = 'Autoplay';
    else if (state.busy) el.statusText.textContent = 'Working';
    else if (!state.snapshot || state.snapshot.t === 0) el.statusText.textContent = 'Ready';
    else el.statusText.textContent = 'Paused';
  }

  function stopAuto() {
    state.running = false;
    if (state.timer) {
      window.clearTimeout(state.timer);
      state.timer = null;
    }
    updateTransportUI();
  }

  function scheduleNext() {
    if (state.timer) window.clearTimeout(state.timer);
    if (!state.running) return;
    state.timer = window.setTimeout(runAutoTick, Number(el.speed.value));
  }

  async function runAutoTick() {
    if (!state.running) return;
    await performStep(1);
    if (state.running) scheduleNext();
  }

  async function startEpisode() {
    stopAuto();
    state.token += 1;
    const token = state.token;
    const config = buildConfig();
    if (!config) return;
    state.sessionId = null;
    state.snapshot = null;
    setBusy(true);
    el.loading.hidden = false;
    try {
      const data = await BL.postJSON('/api/arena/new', config);
      if (token !== state.token) return;
      state.sessionId = data.session_id;
      state.snapshot = data;
      render();
    } catch (error) {
      if (token !== state.token) return;
      BL.toast(error.message, 'error');
      renderEmpty();
    } finally {
      if (token === state.token) {
        el.loading.hidden = true;
        setBusy(false);
      }
    }
  }

  async function performStep(count) {
    if (!state.sessionId || state.busy) return;
    const token = state.token;
    setBusy(true);
    try {
      const data = await BL.postJSON('/api/arena/step', { session_id: state.sessionId, count: count });
      if (token !== state.token) return;
      state.snapshot = data;
      render();
    } catch (error) {
      if (token !== state.token) return;
      stopAuto();
      if (error.status === 404) {
        BL.toast('This episode expired. A fresh bandit is on the table.', 'info');
        await startEpisode();
        return;
      }
      BL.toast(error.message, 'error');
    } finally {
      if (token === state.token) setBusy(false);
    }
  }

  function renderEmpty() {
    el.t.textContent = '0';
    [el.total, el.avg, el.optimal, el.regret].forEach(function (node) { node.textContent = '—'; });
    el.armMap.innerHTML = '';
    el.lastArm.textContent = '—';
    el.lastReward.textContent = '—';
    el.lastReward.style.color = '';
    el.lastStep.textContent = 'Step —';
    el.lastDetail.textContent = 'The episode could not start. Check the settings and try again.';
    el.lastTags.innerHTML = '';
  }

  function renderArmMap(snapshot) {
    const isPolicy = snapshot.signal === 'policy';
    const values = snapshot.signal_values;
    const means = snapshot.true_means;
    const counts = snapshot.counts;
    const selected = snapshot.last_event ? snapshot.last_event.arm : -1;

    let axisMin = 0;
    let axisMax = 1;
    if (!isPolicy) {
      const pool = values.concat(state.revealed ? means : []);
      let lo = Math.min.apply(null, [0].concat(pool));
      let hi = Math.max.apply(null, [0].concat(pool));
      if (lo === hi) { lo -= 1; hi += 1; }
      const pad = (hi - lo) * 0.06;
      axisMin = lo - pad;
      axisMax = hi + pad;
    }
    const toPct = function (v) { return clampPct(((v - axisMin) / (axisMax - axisMin)) * 100); };
    const zeroPct = isPolicy ? 0 : toPct(0);

    let legend = '<span class="legend-key"><span class="key-bar" aria-hidden="true"></span>' + (isPolicy ? 'Policy π(a)' : 'Estimate Q(a)') + '</span>';
    if (state.revealed) {
      legend += isPolicy
        ? '<span class="legend-key">True mean q* shown at right</span>'
        : '<span class="legend-key"><span class="key-tick" aria-hidden="true"></span>True mean q*(a)</span>';
    }
    legend += '<span class="arm-scale">' + (isPolicy ? '0 – 100%' : BL.fmt(axisMin, 2) + ' → ' + BL.fmt(axisMax, 2)) + '</span>';
    el.armLegend.innerHTML = legend;

    el.armMap.innerHTML = values.map(function (value, index) {
      const valuePct = isPolicy ? clampPct(value * 100) : toPct(value);
      const zero = isPolicy ? 0 : zeroPct;
      const left = Math.min(zero, valuePct);
      const width = Math.abs(valuePct - zero);
      const valueLabel = isPolicy ? BL.fmt(value * 100, 1) + '%' : BL.fmtSigned(value, 2);
      const truthTick = !isPolicy && state.revealed
        ? '<span class="truth-tick" style="left:' + toPct(means[index]).toFixed(2) + '%"></span>'
        : '';
      const truthChip = state.revealed ? '<span class="truth-chip">q* ' + BL.fmtSigned(means[index], 2) + '</span>' : '';
      const label = 'Arm A' + pad2(index) + ': ' + (isPolicy ? 'policy ' + BL.fmt(value * 100, 1) + '%' : 'estimate ' + BL.fmtSigned(value, 2)) +
        ', pulled ' + counts[index] + (counts[index] === 1 ? ' time' : ' times') +
        (state.revealed ? ', true mean ' + BL.fmtSigned(means[index], 2) : '');
      return (
        '<div class="arm-row' + (selected === index ? ' is-selected' : '') + '">' +
          '<span class="arm-id">A' + pad2(index) + '</span>' +
          '<div class="arm-track" role="img" aria-label="' + BL.escapeHTML(label) + '">' +
            '<span class="track-bar" style="left:' + left.toFixed(2) + '%; width:' + width.toFixed(2) + '%"></span>' +
            (isPolicy ? '' : '<span class="track-zero" style="left:' + zero.toFixed(2) + '%"></span>' + truthTick) +
          '</div>' +
          '<span class="arm-value">' + valueLabel + '</span>' +
          '<span class="arm-meta">' + truthChip + '<span class="pull-chip">×' + counts[index] + '</span></span>' +
        '</div>'
      );
    }).join('');
  }

  function renderLastPull(snapshot) {
    const event = snapshot.last_event;
    const isPolicy = snapshot.signal === 'policy';
    const fmtSignal = function (v, digits) {
      return isPolicy ? BL.fmt(v * 100, 1) + '%' : BL.fmtSigned(v, digits == null ? 2 : digits);
    };
    if (!event) {
      el.lastStep.textContent = 'Step —';
      el.lastArm.textContent = '—';
      el.lastReward.textContent = '—';
      el.lastReward.style.color = '';
      el.lastDetail.textContent = 'The next arm is chosen by the active strategy. Press “Step once” or “Play” to begin.';
      el.lastTags.innerHTML = '<span class="tag">Episode ready</span>';
      return;
    }
    el.lastStep.textContent = 'Step ' + BL.fmtInt(event.step);
    el.lastArm.textContent = 'A' + pad2(event.arm);
    el.lastReward.textContent = BL.fmtSigned(event.reward, 3);
    el.lastReward.style.color = event.reward < 0 ? 'var(--ink-soft)' : '';
    el.lastDetail.textContent = 'True mean ' + BL.fmtSigned(event.true_mean_before, 2) + '. The ' +
      (isPolicy ? 'policy π(A) moved from ' : 'estimate Q(A) moved from ') +
      fmtSignal(event.signal_before) + ' to ' + fmtSignal(event.signal_after) + '.';
    el.lastTags.innerHTML =
      '<span class="tag ' + (event.was_optimal ? 'tag-blue' : '') + '">' +
        '<svg class="icon" aria-hidden="true"><use href="' + (event.was_optimal ? '#i-check' : '#i-info') + '"></use></svg>' +
        (event.was_optimal ? 'True best arm' : 'Not the best arm') +
      '</span>' +
      '<span class="tag">Regret ' + BL.fmt(event.regret, 2) + '</span>' +
      '<span class="tag">Avg ' + BL.fmtSigned(event.avg_reward, 3) + '</span>';
  }

  function renderRecent(snapshot) {
    if (!snapshot.recent.length) {
      el.recent.innerHTML = '<span class="empty-inline">No pulls yet. Press “Step once” to begin.</span>';
      el.recentCount.textContent = '0 shown';
      return;
    }
    el.recentCount.textContent = 'Latest ' + snapshot.recent.length;
    el.recent.innerHTML = snapshot.recent.map(function (event) {
      return (
        '<span class="pull-chip-item' + (event.was_optimal ? ' is-optimal' : '') + '" title="Step ' + event.step + ' · ' +
          (event.was_optimal ? 'true best arm' : 'not the best arm') + '">' +
          '<span class="pull-dot" aria-hidden="true"></span>' +
          '<span class="step">#' + String(event.step).padStart(3, '0') + '</span>' +
          '<span class="arm">A' + pad2(event.arm) + '</span>' +
          '<span class="rew' + (event.reward < 0 ? ' is-neg' : '') + '">' + BL.fmtSigned(event.reward, 2) + '</span>' +
        '</span>'
      );
    }).join('');
  }

  function render() {
    const snapshot = state.snapshot;
    if (!snapshot) return;
    el.t.textContent = BL.fmtInt(snapshot.t);
    el.total.textContent = snapshot.t ? BL.fmtSigned(snapshot.total_reward, 3) : '—';
    el.avg.textContent = snapshot.avg_reward !== null ? BL.fmtSigned(snapshot.avg_reward, 3) : '—';
    el.optimal.textContent = snapshot.optimal_rate !== null ? BL.fmt(snapshot.optimal_rate, 1) + '%' : '—';
    el.regret.textContent = snapshot.t ? BL.fmt(snapshot.cumulative_regret, 2) : '—';

    renderArmMap(snapshot);
    renderLastPull(snapshot);
    renderRecent(snapshot);

    chart.setData({
      x: snapshot.curve.step,
      series: [{ name: 'Running avg reward', values: snapshot.curve.avg_reward, style: 0 }]
    });
    updateTransportUI();
  }

  // ---------- Events ----------
  el.tabs.forEach(function (tab) {
    tab.addEventListener('click', function () {
      if (state.algorithm === tab.dataset.algo) return;
      state.algorithm = tab.dataset.algo;
      updateParamGroup();
      syncAlphaFields();
      startEpisode();
    });
    tab.addEventListener('keydown', function (event) {
      if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') return;
      event.preventDefault();
      const current = el.tabs.indexOf(tab);
      const next = (current + (event.key === 'ArrowRight' ? 1 : -1) + el.tabs.length) % el.tabs.length;
      el.tabs[next].focus();
      el.tabs[next].click();
    });
  });

  el.envButtons.forEach(function (button) {
    button.addEventListener('click', function () {
      const next = button.dataset.env;
      if (state.environment === next) return;
      state.environment = next;
      const q0 = Number(el.optQ0.value);
      if (next === 'bernoulli' && q0 === 5) el.optQ0.value = '0.9';
      if (next === 'normal' && Math.abs(q0 - 0.9) < 1e-9) el.optQ0.value = '5';
      updateEnvUI();
      startEpisode();
    });
  });

  el.drift.addEventListener('change', function () {
    if (el.drift.checked) {
      let switched = false;
      [el.epsStep, el.ucbStep].forEach(function (select) {
        if (select.value === 'sample') { select.value = 'constant'; switched = true; }
      });
      if (switched) BL.toast('ε-greedy and UCB moved to constant α so their estimates can follow the drift.', 'info');
    } else {
      el.epsStep.value = 'sample';
      el.ucbStep.value = 'sample';
    }
    updateEnvUI();
    syncAlphaFields();
    startEpisode();
  });

  [el.epsStep, el.ucbStep].forEach(function (select) {
    select.addEventListener('change', function () {
      syncAlphaFields();
      startEpisode();
    });
  });

  [
    el.arms, el.driftStd, el.seed, el.eps, el.epsAlpha, el.optQ0, el.optAlpha,
    el.ucbC, el.ucbAlpha, el.gradAlpha, el.gradBaseline
  ].forEach(function (input) {
    input.addEventListener('change', function () {
      if (input === el.seed) {
        const seed = Number(el.seed.value);
        if (!Number.isFinite(seed) || !Number.isInteger(seed) || seed < 0 || seed > 4294967295) {
          BL.toast('Seed must be a whole number from 0 to 4,294,967,295.', 'error');
          return;
        }
      }
      startEpisode();
    });
  });

  el.reveal.addEventListener('change', function () {
    state.revealed = el.reveal.checked;
    render();
  });

  el.play.addEventListener('click', function () {
    if (state.running) {
      stopAuto();
      return;
    }
    if (!state.sessionId || state.busy) return;
    state.running = true;
    updateTransportUI();
    runAutoTick();
  });

  el.step.addEventListener('click', function () {
    stopAuto();
    performStep(1);
  });

  el.step10.addEventListener('click', function () {
    stopAuto();
    performStep(10);
  });

  el.restart.addEventListener('click', function () {
    startEpisode();
  });

  el.speed.addEventListener('change', function () {
    if (state.running) scheduleNext();
  });

  document.addEventListener('visibilitychange', function () {
    if (document.hidden && state.running) stopAuto();
  });

  // ---------- Boot ----------
  updateEnvUI();
  updateParamGroup();
  syncAlphaFields();
  setBusy(true);
  startEpisode();
})();
