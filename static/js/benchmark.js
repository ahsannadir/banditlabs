/* BanditLabs — Monte Carlo benchmark controller. */
(function () {
  'use strict';

  const BL = window.BL;
  const Charts = window.BLCharts;

  const el = {
    form: BL.q('#benchForm'),
    envButtons: BL.qsa('#benchEnvSeg button'),
    envHelp: BL.q('#benchEnvHelp'),
    arms: BL.q('#benchArms'),
    steps: BL.q('#benchSteps'),
    runs: BL.q('#benchRuns'),
    seed: BL.q('#benchSeed'),
    drift: BL.q('#benchDrift'),
    driftFields: BL.q('#benchDriftFields'),
    driftStd: BL.q('#benchDriftStd'),
    enables: BL.qsa('[data-enable]'),
    eps: BL.q('#benchEpsilon'),
    epsStep: BL.q('#benchEpsStep'),
    epsAlpha: BL.q('#benchEpsAlpha'),
    optQ0: BL.q('#benchOptQ0'),
    optAlpha: BL.q('#benchOptAlpha'),
    ucbC: BL.q('#benchUcbC'),
    ucbStep: BL.q('#benchUcbStep'),
    ucbAlpha: BL.q('#benchUcbAlpha'),
    gradAlpha: BL.q('#benchGradAlpha'),
    gradBaseline: BL.q('#benchGradBaseline'),
    run: BL.q('#benchRun'),
    runLabel: BL.q('#benchRunLabel'),
    reset: BL.q('#benchReset'),
    loading: BL.q('#benchLoading'),
    loadingText: BL.q('#benchLoadingText'),
    runMeta: BL.q('#benchRunMeta'),
    runtime: BL.q('#benchRuntime'),
    insight: BL.q('#benchInsight'),
    tableBody: BL.q('#benchTableBody'),
    legendReward: BL.q('#legendReward'),
    legendOptimal: BL.q('#legendOptimal'),
    legendRegret: BL.q('#legendRegret'),
    chartReward: BL.q('#chartReward'),
    chartOptimal: BL.q('#chartOptimal'),
    chartRegret: BL.q('#chartRegret'),
    footnote: BL.q('#benchFootnote')
  };

  const state = { env: 'normal', loading: false, requestId: 0 };

  const chartReward = new Charts.LineChart(el.chartReward, {
    tipTitle: 'Pull',
    tipFormat: function (v) { return BL.fmt(v, 3); },
    xTickFormat: function (v) { return BL.fmtInt(v); },
    yTickFormat: function (v) { return BL.fmt(v, 2); },
    emptyText: 'Run the comparison to draw this figure.'
  });
  const chartOptimal = new Charts.LineChart(el.chartOptimal, {
    tipTitle: 'Pull',
    tipFormat: function (v) { return BL.fmt(v, 1) + '%'; },
    xTickFormat: function (v) { return BL.fmtInt(v); },
    yTickFormat: function (v) { return v.toFixed(0) + '%'; },
    yMin: 0,
    yMax: 100,
    emptyText: 'Run the comparison to draw this figure.'
  });
  const chartRegret = new Charts.LineChart(el.chartRegret, {
    tipTitle: 'Pull',
    tipFormat: function (v) { return BL.fmt(v, 2); },
    xTickFormat: function (v) { return BL.fmtInt(v); },
    yTickFormat: function (v) { return BL.fmt(v, Math.abs(v) >= 100 ? 0 : 1); },
    yMin: 0,
    emptyText: 'Run the comparison to draw this figure.'
  });

  function setEnv(env) {
    state.env = env;
    el.envButtons.forEach(function (button) {
      const active = button.dataset.env === env;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-pressed', String(active));
    });
    el.envHelp.textContent = env === 'bernoulli'
      ? 'Success chances ~ U(0.1, 0.9). Rewards are 0 or 1.'
      : 'True means ~ N(0, 1). Rewards ~ N(mean, 1).';
  }

  function syncAlphaFields() {
    BL.qsa('.alpha-wrap[data-alpha-for]').forEach(function (wrap) {
      const select = document.getElementById(wrap.dataset.alphaFor);
      wrap.hidden = !select || select.value !== 'constant';
    });
  }

  function syncEnableState() {
    el.enables.forEach(function (checkbox) {
      const card = checkbox.closest('.method-config');
      if (card) card.classList.toggle('is-disabled', !checkbox.checked);
    });
  }

  function setLoading(loading, text) {
    state.loading = Boolean(loading);
    BL.setLoading(el.run, loading, el.runLabel, 'Running…', 'Run comparison');
    el.reset.disabled = Boolean(loading);
    el.loading.hidden = !loading;
    if (text) el.loadingText.textContent = text;
  }

  function enabled(name) {
    const checkbox = el.enables.find(function (input) { return input.dataset.enable === name; });
    return Boolean(checkbox && checkbox.checked);
  }

  function readNumber(input, lo, hi, label, integer) {
    const raw = String(input.value).trim();
    const value = Number(raw);
    const valid = raw !== '' && isFinite(value) && value >= lo && value <= hi && (!integer || Number.isInteger(value));
    if (!valid) {
      BL.toast(label + ' must be ' + (integer ? 'a whole number' : 'a number') + ' from ' + lo + ' to ' + hi + '.', 'error');
      input.focus();
      return null;
    }
    return value;
  }

  function buildConfig() {
    const arms = Number(el.arms.value);
    const steps = readNumber(el.steps, 100, 10000, 'Pulls per run', true);
    if (steps === null) return null;
    const runs = readNumber(el.runs, 10, 2000, 'Runs', true);
    if (runs === null) return null;
    const seed = readNumber(el.seed, 0, 4294967295, 'Seed', true);
    if (seed === null) return null;

    const algorithms = [];
    if (enabled('epsilon_greedy')) {
      const eps = readNumber(el.eps, 0.01, 0.5, 'ε', false);
      const a = readNumber(el.epsAlpha, 0.01, 1, 'ε-greedy α', false);
      if (eps === null || a === null) return null;
      algorithms.push({ name: 'epsilon_greedy', params: { epsilon: eps, step_size: el.epsStep.value, alpha: a } });
    }
    if (enabled('optimistic')) {
      const q0 = readNumber(el.optQ0, -10, 10, 'Initial value Q₀', false);
      const a = readNumber(el.optAlpha, 0.01, 1, 'Optimistic α', false);
      if (q0 === null || a === null) return null;
      algorithms.push({ name: 'optimistic', params: { initial_value: q0, alpha: a } });
    }
    if (enabled('ucb')) {
      const c = readNumber(el.ucbC, 0, 5, 'UCB c', false);
      const a = readNumber(el.ucbAlpha, 0.01, 1, 'UCB α', false);
      if (c === null || a === null) return null;
      algorithms.push({ name: 'ucb', params: { c: c, step_size: el.ucbStep.value, alpha: a } });
    }
    if (enabled('gradient')) {
      const a = readNumber(el.gradAlpha, 0.01, 1, 'Gradient α', false);
      if (a === null) return null;
      algorithms.push({ name: 'gradient', params: { alpha: a, baseline: el.gradBaseline.checked } });
    }
    if (!algorithms.length) {
      BL.toast('Enable at least one strategy to run the comparison.', 'error');
      return null;
    }

    return {
      environment: state.env,
      arms: arms,
      steps: steps,
      runs: runs,
      seed: seed,
      drift: el.drift.checked,
      drift_std: Number(el.driftStd.value),
      algorithms: algorithms
    };
  }

  function renderResults(result) {
    const cfg = result.config;
    const results = result.results;
    const entries = results.map(function (row, index) { return { row: row, index: index }; });
    const envLabel = cfg.environment === 'bernoulli' ? 'Bernoulli rewards' : 'Normal rewards';
    const dynamics = cfg.drift ? 'Drifting arms · σ ' + cfg.drift_std.toFixed(3) : 'Stationary arms';
    el.runMeta.textContent = [
      'Seed ' + cfg.seed,
      cfg.arms + ' arms',
      BL.fmtInt(cfg.steps) + ' pulls',
      BL.fmtInt(cfg.runs) + ' runs',
      envLabel,
      dynamics
    ].join(' · ');
    el.runtime.textContent = result.runtime_ms >= 1000
      ? (result.runtime_ms / 1000).toFixed(2) + ' s'
      : Math.round(result.runtime_ms) + ' ms';
    el.insight.textContent = result.insight;

    BL.renderScoreboard(el.tableBody, results);

    const legendItems = entries.map(function (entry) { return { name: entry.row.label, style: entry.index }; });
    Charts.renderLegend(el.legendReward, legendItems);
    Charts.renderLegend(el.legendOptimal, legendItems);
    Charts.renderLegend(el.legendRegret, legendItems);

    chartReward.setData({
      x: result.x,
      series: entries.map(function (entry) {
        return { name: entry.row.label, values: entry.row.series.avg_reward, style: entry.index };
      })
    });
    chartOptimal.setData({
      x: result.x,
      series: entries.map(function (entry) {
        return { name: entry.row.label, values: entry.row.series.optimal_pct, style: entry.index };
      })
    });
    chartRegret.setData({
      x: result.regret_x,
      series: entries.map(function (entry) {
        return { name: entry.row.label, values: [0].concat(entry.row.series.regret), style: entry.index };
      })
    });

    el.footnote.textContent = 'Each line is the mean across ' + BL.fmtInt(cfg.runs) + ' independent runs' +
      (cfg.drift ? ' with drifting arms' : '') + '. Average reward and optimal rate use a trailing ' +
      cfg.smoothing_window + '-pull mean; cumulative regret is averaged per run. Late-window columns cover the last ' +
      BL.fmtInt(cfg.window) + ' pulls. Hover a chart to read exact values.';
  }

  async function runExperiment() {
    if (state.loading) return;
    const config = buildConfig();
    if (!config) return;
    state.requestId += 1;
    const requestId = state.requestId;
    setLoading(true, 'Simulating ' + BL.fmtInt(config.runs) + ' runs × ' + BL.fmtInt(config.steps) + ' pulls across ' +
      config.algorithms.length + ' ' + (config.algorithms.length === 1 ? 'strategy' : 'strategies') + '…');
    try {
      const result = await BL.postJSON('/api/benchmark/run', config);
      if (requestId !== state.requestId) return;
      renderResults(result);
    } catch (error) {
      if (requestId !== state.requestId) return;
      BL.toast(error.message, 'error');
    } finally {
      if (requestId === state.requestId) setLoading(false);
    }
  }

  function resetDefaults() {
    setEnv('normal');
    el.arms.value = '10';
    el.steps.value = '1000';
    el.runs.value = '300';
    el.seed.value = '42';
    el.drift.checked = false;
    el.driftStd.value = '0.01';
    el.driftFields.hidden = true;
    el.enables.forEach(function (checkbox) { checkbox.checked = true; });
    el.eps.value = '0.1';
    el.epsStep.value = 'sample';
    el.epsAlpha.value = '0.1';
    el.optQ0.value = '5';
    el.optAlpha.value = '0.1';
    el.ucbC.value = '2';
    el.ucbStep.value = 'sample';
    el.ucbAlpha.value = '0.1';
    el.gradAlpha.value = '0.1';
    el.gradBaseline.checked = true;
    BL.qsa('input[type="range"]', el.form).forEach(BL.syncRange);
    syncAlphaFields();
    syncEnableState();
    runExperiment();
  }

  // ---------- Events ----------
  el.form.addEventListener('submit', function (event) {
    event.preventDefault();
    runExperiment();
  });

  el.reset.addEventListener('click', resetDefaults);

  el.envButtons.forEach(function (button) {
    button.addEventListener('click', function () {
      const next = button.dataset.env;
      if (state.env === next) return;
      const q0 = Number(el.optQ0.value);
      if (next === 'bernoulli' && q0 === 5) el.optQ0.value = '0.9';
      if (next === 'normal' && Math.abs(q0 - 0.9) < 1e-9) el.optQ0.value = '5';
      setEnv(next);
    });
  });

  el.drift.addEventListener('change', function () {
    el.driftFields.hidden = !el.drift.checked;
    if (el.drift.checked) {
      const switched = [];
      if (el.epsStep.value === 'sample') { el.epsStep.value = 'constant'; switched.push('ε-greedy'); }
      if (el.ucbStep.value === 'sample') { el.ucbStep.value = 'constant'; switched.push('UCB'); }
      syncAlphaFields();
      if (switched.length) {
        BL.toast(switched.join(' and ') + ' switched to constant α so the estimates can track drift.', 'info');
      }
    }
  });

  [el.epsStep, el.ucbStep].forEach(function (select) {
    select.addEventListener('change', syncAlphaFields);
  });

  el.enables.forEach(function (checkbox) {
    checkbox.addEventListener('change', syncEnableState);
  });

  setEnv('normal');
  syncAlphaFields();
  syncEnableState();
  runExperiment();
})();
